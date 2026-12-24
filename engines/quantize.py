"""Native ConvRot converter for known Krea 2 and WAN diffusion checkpoints.

Uses comfy-kitchen's implementation for W4A4 and its normalized Walsh-Hadamard
transform for INT8, then streams a native ComfyUI safetensors state dict.
The optional scaled FP8 route accepts the verified Krea 2 E4M3FN schema.
Optional --bake-lora stream-merges a ComfyUI LoRA in FP32 before quantization.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

KREA_LINEAR = re.compile(
    r"(?:blocks\.\d+|txtfusion\.(?:layerwise_blocks|refiner_blocks)\.\d+)\."
    r"(?:attn\.(?:gate|wk|wo|wq|wv)|mlp\.(?:down|gate|up))\.weight"
)
FLOAT_TYPES = {"F32", "F16", "BF16", "F8_E4M3", "F8_E5M2"}
QUANTIZATION_SUFFIXES = (".comfy_quant", ".weight_scale", ".input_scale")


@dataclass(frozen=True)
class Field:
    dtype: str
    shape: tuple[int, ...]
    nbytes: int


def select(name, shape, architecture):
    if len(shape) != 2 or not name.endswith(".weight"):
        return False
    if architecture == "krea2":
        return KREA_LINEAR.fullmatch(name) is not None
    return True


def source_header(path):
    with path.open("rb") as file:
        size = struct.unpack("<Q", file.read(8))[0]
        if size > 100_000_000:
            raise ValueError("Invalid safetensors header")
        return json.loads(file.read(size))


def int8_quantize(weight):
    # This is the symmetric per-output-channel ConvRot convention used by
    # ComfyUI-GGUF (City96, Apache-2.0) and comfy-kitchen.
    from comfy_kitchen.tensor.int8_utils import _build_hadamard, _rotate_weight

    width = weight.shape[1]
    group = next((g for g in (256, 64, 16, 4) if width % g == 0), None)
    if group:
        matrix = _build_hadamard(group, weight.device, torch.float32)
        weight = _rotate_weight(weight, matrix, group)
    scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-9) / 127
    codes = (weight / scale).round().clamp(-128, 127).to(torch.int8)
    return codes, scale


def layer_config(fmt, width):
    if fmt == "w4a4":
        if width % 256:
            raise ValueError(f"W4A4 requires a multiple of 256 columns, got {width}")
        return {
            "format": "convrot_w4a4",
            "convrot_groupsize": 256,
            "linear_dtype": "int4",
        }
    group = next((g for g in (256, 64, 16, 4) if width % g == 0), None)
    config = {
        "format": "int8_tensorwise",
        "convrot": group is not None,
        "weight_rotated": group is not None,
        "per_row": True,
    }
    if group:
        config["convrot_groupsize"] = group
    return config


def codec(data):
    return json.dumps(data, separators=(",", ":"), ensure_ascii=True).encode()


def tensor_bytes(tensor):
    return memoryview(tensor.detach().contiguous().cpu().numpy()).cast("B")


def scaled_krea_sources(source, names, model_info):
    """Check the BackTo2K layout and recover its scalar FP32 weight scales."""
    scaled = {
        key
        for key, original in names.items()
        if model_info[original]["dtype"] == "F8_E4M3"
    }
    auxiliary = {key for key in names if key.endswith(QUANTIZATION_SUFFIXES)}
    expected = {key + "_scale" for key in scaled} | {
        key.removesuffix("weight") + "comfy_quant" for key in scaled
    }
    if len(scaled) != 224 or auxiliary != expected:
        raise ValueError("Unsupported Krea 2 scaled FP8 layout")
    weights = {key: original for key, original in names.items() if key not in auxiliary}
    if len(weights) != 430 or any(
        model_info[original]["dtype"] not in FLOAT_TYPES
        for original in weights.values()
    ):
        raise ValueError("Unsupported Krea 2 diffusion tensor set")

    scales = {}
    with safe_open(str(source), framework="pt", device="cpu") as src:
        for key in sorted(scaled):
            shape = tuple(model_info[weights[key]]["shape"])
            scale_name = names[key + "_scale"]
            config_name = names[key.removesuffix("weight") + "comfy_quant"]
            scale_info = model_info[scale_name]
            config_info = model_info[config_name]
            if (
                not select(key, shape, "krea2")
                or scale_info["dtype"] != "F32"
                or scale_info["shape"] != []
                or config_info["dtype"] != "U8"
                or len(config_info["shape"]) != 1
                or not 1 <= config_info["shape"][0] <= 1024
            ):
                raise ValueError(f"Unsupported scaled FP8 layer: {key}")
            config = json.loads(bytes(src.get_tensor(config_name).tolist()))
            scale = src.get_tensor(scale_name).clone()
            if (
                config != {"format": "float8_e4m3fn"}
                or not torch.isfinite(scale).item()
                or scale.item() <= 0
            ):
                raise ValueError(f"Invalid scaled FP8 metadata: {key}")
            scales[key] = scale
    return weights, scales


def build_lora_map(lora_path: Path):
    """Parse ComfyUI LoRA keys (lora_down/lora_up + optional alpha) into base weight names."""
    header = source_header(lora_path)
    meta = header.pop("__metadata__", {})
    meta_alpha = None
    for alpha_key in ("lora_alpha", "ss_network_alpha"):
        raw = meta.get(alpha_key)
        if raw is not None:
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid LoRA metadata {alpha_key}={raw!r}") from exc
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid LoRA metadata {alpha_key}={raw!r}")
            meta_alpha = value
            break
    meta_rank = None
    for rank_key in ("lora_rank", "ss_network_dim"):
        raw = meta.get(rank_key)
        if raw is not None:
            try:
                value = float(raw)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid LoRA metadata {rank_key}={raw!r}") from exc
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid LoRA metadata {rank_key}={raw!r}")
            meta_rank = value
            break

    pairs: dict[str, dict[str, str]] = {}
    for key in header:
        normalized = key
        for prefix in ("model.diffusion_model.", "diffusion_model."):
            if normalized.startswith(prefix):
                normalized = normalized.removeprefix(prefix)
                break
        if normalized.endswith(".lora_down.weight"):
            base = normalized.removesuffix(".lora_down.weight") + ".weight"
            pairs.setdefault(base, {})["down"] = key
        elif normalized.endswith(".lora_up.weight"):
            base = normalized.removesuffix(".lora_up.weight") + ".weight"
            pairs.setdefault(base, {})["up"] = key
        elif normalized.endswith(".alpha"):
            base = normalized.removesuffix(".alpha") + ".weight"
            pairs.setdefault(base, {})["alpha"] = key
        else:
            raise ValueError(f"Unsupported LoRA key: {key}")

    if not pairs:
        raise ValueError("LoRA file contains no lora_down/lora_up weight pairs")
    resolved = {}
    for base, entry in pairs.items():
        if "down" not in entry or "up" not in entry:
            raise ValueError(f"Incomplete LoRA pair for {base}")
        resolved[base] = (entry["down"], entry["up"], entry.get("alpha"))
    return resolved, meta_alpha, meta_rank


def convert(
    source: Path,
    target: Path,
    architecture: str,
    fmt: str,
    device: str,
    *,
    scaled_fp8: bool = False,
    bake_lora: Path | None = None,
    lora_strength: float = 1.0,
):
    import comfy_kitchen as ck

    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    if target.suffix != ".safetensors" or source.resolve() == target.resolve():
        raise ValueError("A distinct .safetensors output is required")
    if architecture == "wan" and fmt == "w4a4":
        raise ValueError("WAN W4A4 has not been validated; select int8")
    if scaled_fp8 and architecture != "krea2":
        raise ValueError("The scaled FP8 route supports the checked Krea 2 layout")
    if not math.isfinite(lora_strength):
        raise ValueError(f"Invalid lora_strength: {lora_strength}")
    source_info = source_header(source)
    model_info = {k: v for k, v in source_info.items() if k != "__metadata__"}
    if not model_info:
        raise ValueError("Empty file")
    if not scaled_fp8 and any(
        k.endswith(QUANTIZATION_SUFFIXES) or v["dtype"] not in FLOAT_TYPES
        for k, v in model_info.items()
    ):
        raise ValueError(
            "Provide raw floating-point diffusion weights without external scales or quantization metadata"
        )
    # Strip the model.diffusion_model prefix only for a pure diffusion state dict.
    prefix = "model.diffusion_model."
    prefixed = [key.startswith(prefix) for key in model_info]
    if any(prefixed) and not all(prefixed):
        raise ValueError(
            "Mixed full-checkpoint components detected; extract the diffusion model first"
        )
    names = {key.removeprefix(prefix): key for key in model_info}
    if len(names) != len(model_info):
        raise ValueError("Duplicate normalized keys")
    scales = {}
    if scaled_fp8:
        names, scales = scaled_krea_sources(source, names, model_info)
    lora_map = {}
    lora_meta_alpha = None
    lora_meta_rank = None
    if bake_lora is not None:
        bake_lora = Path(bake_lora)
        lora_map, lora_meta_alpha, lora_meta_rank = build_lora_map(bake_lora)
        missing = set(lora_map) - set(names)
        if missing:
            raise ValueError(
                f"LoRA targets missing in base model: {sorted(missing)[:10]}"
            )
    fields = {}
    configs = {}
    for key, original in names.items():
        shape = tuple(model_info[original]["shape"])
        if any(dim <= 0 for dim in shape):
            raise ValueError(f"Empty dimension {key}")
        if select(key, shape, architecture):
            rows, cols = shape
            config = codec(layer_config(fmt, cols))
            scale_shape = (rows,) if fmt == "w4a4" else (rows, 1)
            fields[key] = Field(
                "I8",
                (rows, cols // 2 if fmt == "w4a4" else cols),
                rows * (cols // 2 if fmt == "w4a4" else cols),
            )
            fields[key + "_scale"] = Field("F32", scale_shape, rows * 4)
            fields[key.removesuffix("weight") + "comfy_quant"] = Field(
                "U8", (len(config),), len(config)
            )
            configs[key] = config
        else:
            fields[key] = Field("F32", shape, 4 * torch.Size(shape).numel())
    if not configs:
        raise ValueError(
            "No compatible linear matrices selected; check the architecture"
        )
    if architecture == "krea2" and len(configs) != 256:
        raise ValueError(
            f"Expected 256 linear matrices for checked Krea2 architecture; found {len(configs)}"
        )
    if architecture == "wan" and len(configs) != 306:
        raise ValueError(
            f"Expected 306 linear matrices for checked WAN 5B architecture; found {len(configs)}"
        )
    stage = target.with_suffix(".safetensors.partial")
    if target.exists() or stage.exists():
        raise FileExistsError(target if target.exists() else stage)
    target.parent.mkdir(parents=True, exist_ok=True)
    metadata = {
        "format": "pt",
        "source": source.name,
        "quantizer": fmt,
        "architecture": architecture,
    }
    if scaled_fp8:
        metadata["source_quantization"] = "scaled_fp8_e4m3fn_dequantized_fp32"
    if bake_lora is not None:
        metadata["baked_lora"] = bake_lora.name
        metadata["baked_lora_strength"] = str(lora_strength)
    header = {"__metadata__": metadata}
    position = 0
    for name, field in fields.items():
        header[name] = {
            "dtype": field.dtype,
            "shape": list(field.shape),
            "data_offsets": [position, position + field.nbytes],
        }
        position += field.nbytes
    raw_header = codec(header)
    raw_header += b" " * ((-(8 + len(raw_header))) % 64)
    digest = hashlib.sha256()
    n_quant = 0
    n_merged = 0
    from contextlib import ExitStack

    with ExitStack() as stack, torch.inference_mode():
        src = stack.enter_context(safe_open(str(source), framework="pt", device="cpu"))
        lor = (
            stack.enter_context(safe_open(str(bake_lora), framework="pt", device="cpu"))
            if bake_lora is not None
            else None
        )
        out = stack.enter_context(stage.open("xb"))
        out.write(struct.pack("<Q", len(raw_header)))
        out.write(raw_header)

        def write(name, data):
            view = memoryview(data)
            start, end = header[name]["data_offsets"]
            if len(view) != end - start or out.tell() != 8 + len(raw_header) + start:
                raise RuntimeError(f"Output layout mismatch: {name}")
            out.write(view)
            digest.update(view)

        for name, original in names.items():
            w = src.get_tensor(original).float()
            if name in scales:
                w.mul_(scales[name])
            if lor is not None and name in lora_map:
                w = w.to(device)
                down_key, up_key, alpha_key = lora_map[name]
                down = lor.get_tensor(down_key).to(device=device, dtype=torch.float32)
                up = lor.get_tensor(up_key).to(device=device, dtype=torch.float32)
                if (
                    down.ndim != 2
                    or up.ndim != 2
                    or down.shape[1] != w.shape[1]
                    or up.shape[0] != w.shape[0]
                    or down.shape[0] != up.shape[1]
                ):
                    raise ValueError(
                        f"LoRA shape mismatch for {name}: base={tuple(w.shape)} "
                        f"down={tuple(down.shape)} up={tuple(up.shape)}"
                    )
                rank = float(down.shape[0])
                if alpha_key is not None:
                    alpha_tensor = lor.get_tensor(alpha_key).float()
                    if alpha_tensor.numel() != 1:
                        raise ValueError(f"Non-scalar LoRA alpha for {name}")
                    alpha_value = float(alpha_tensor.item())
                    if not math.isfinite(alpha_value) or alpha_value <= 0:
                        raise ValueError(f"Invalid LoRA alpha for {name}: {alpha_value}")
                    scale = lora_strength * (alpha_value / rank)
                elif lora_meta_alpha is not None:
                    denom = lora_meta_rank if lora_meta_rank is not None else rank
                    scale = lora_strength * (lora_meta_alpha / denom)
                else:
                    scale = lora_strength
                w.addmm_(up, down, beta=1.0, alpha=scale)
                del down, up
                n_merged += 1
            if not torch.isfinite(w).all().item():
                raise ValueError(f"Nonfinite source: {name}")
            if name in configs:
                w = w.to(device)
                if fmt == "w4a4":
                    q, s = ck.quantize_convrot_w4a4_weight(
                        w, convrot_groupsize=256, stochastic_rounding=0
                    )
                    s = s.reshape(-1)
                else:
                    q, s = int8_quantize(w)
                if (
                    q.dtype != torch.int8
                    or tuple(q.shape) != fields[name].shape
                    or s.dtype != torch.float32
                    or tuple(s.shape) != fields[name + "_scale"].shape
                    or not torch.isfinite(s).all().item()
                    or (s < 0).any().item()
                ):
                    raise RuntimeError(f"Unexpected quantizer output: {name}")
                write(name, tensor_bytes(q))
                write(name + "_scale", tensor_bytes(s))
                write(name.removesuffix("weight") + "comfy_quant", configs[name])
                del q, s
                n_quant += 1
                print(f"{n_quant}/{len(configs)} {name}", flush=True)
            else:
                write(name, tensor_bytes(w))
            del w
        out.flush()
        os.fsync(out.fileno())
    if bake_lora is not None and n_merged != len(lora_map):
        raise RuntimeError(f"Merged {n_merged}/{len(lora_map)} LoRA layers")
    # Read the complete staged payload and validate safetensors metadata.
    with stage.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        if json.loads(handle.read(size)) != header:
            raise RuntimeError("Output header verification failed")
        actual = hashlib.file_digest(handle, "sha256").hexdigest()
    if (
        digest.hexdigest() != actual
        or stage.stat().st_size != 8 + len(raw_header) + position
    ):
        raise RuntimeError("Output payload verification failed")
    with safe_open(str(stage), framework="pt", device="cpu") as checked:
        if set(checked.keys()) != set(fields):
            raise RuntimeError("Output tensor names differ")
        for key, field in fields.items():
            tensor = checked.get_slice(key)
            if (
                tuple(tensor.get_shape()) != field.shape
                or tensor.get_dtype() != field.dtype
            ):
                raise RuntimeError(f"Output tensor metadata differs: {key}")
    stage.rename(target)
    result = {
        "architecture": architecture,
        "mode": fmt,
        "quantized_matrices": n_quant,
        "size_bytes": target.stat().st_size,
        "payload_sha256": actual,
    }
    if scaled_fp8:
        result["scaled_fp8_matrices"] = len(scales)
    if bake_lora is not None:
        result["baked_lora"] = bake_lora.name
        result["baked_lora_strength"] = lora_strength
        result["merged_layers"] = n_merged
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--architecture", choices=("krea2", "wan"), required=True)
    parser.add_argument("--format", choices=("int8", "w4a4"), required=True)
    parser.add_argument(
        "--scaled-fp8",
        action="store_true",
        help="Restore the verified scaled E4M3FN Krea 2 weights to FP32 before ConvRot",
    )
    parser.add_argument(
        "--bake-lora",
        type=Path,
        default=None,
        help="Optional ComfyUI LoRA safetensors to stream-merge in FP32 before quantization",
    )
    parser.add_argument(
        "--lora-strength",
        type=float,
        default=1.0,
        help="Multiplier applied when merging --bake-lora (default: 1.0)",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(
        json.dumps(
            convert(
                args.source,
                args.target,
                args.architecture,
                args.format,
                args.device,
                scaled_fp8=args.scaled_fp8,
                bake_lora=args.bake_lora,
                lora_strength=args.lora_strength,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

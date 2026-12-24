"""Convert Qwen3-VL-4B (scaled FP8, BF16, FP32, or F16) to native per-row INT8 ConvRot.

Auto-detects the source layout from the safetensors header:
- Scaled FP8 (existing 252 float8_e4m3fn comfy_quant matrices): CPU row-chunked
  conversion copying all untouched tensors byte-for-byte.
- Direct BF16 / FP32 / F16: normalizes ``model.language_model.*`` -> ``model.*``,
  quantizes the 252 language linear layers directly in FP32, and preserves all
  remaining tensors verbatim (or keeps embed_tokens and norms in F32 with BF16
  vision weights when ``--keep-f32-embed`` is set).

W4A4 ConvRot is explicitly blocked for Qwen3-VL 4B because it breaks the 12-tap
conditioning stream (23.74% sampled weight rel L2, 53.36% 7-block conditioning
rel L2, and 95.72% error on tap 5).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
from contextlib import ExitStack
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

QWEN3VL_LINEAR = re.compile(
    r"model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight"
)
DTYPE_SIZE = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1}
DIRECT_FLOAT_TYPES = {"BF16", "F16", "F32"}
BLOCK = 16 * 1024**2
W4A4_REJECTION_MESSAGE = (
    "W4A4 ConvRot is rejected for Qwen3-VL 4B: it severely degrades 12-tap "
    "conditioning (23.74% sampled weight rel L2 error, 53.36% 7-block conditioning "
    "rel L2 error, 95.72% error on tap 5). Use --format int8."
)


def normalize_key(name: str) -> str:
    return name.replace("model.language_model.", "model.")


def is_visual_key(name: str) -> bool:
    return "visual" in name or "vision" in name


def read_header(path: Path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 100_000_000:
            raise ValueError("Invalid safetensors header")
        h = json.loads(f.read(n))
        metadata = h.pop("__metadata__", {})
        return h, metadata, f.tell()


def read_bytes(handle, begin: int, info: dict) -> bytes:
    a, b = info["data_offsets"]
    handle.seek(begin + a)
    data = handle.read(b - a)
    assert len(data) == b - a
    return data


def _tensor_bytes(tensor) -> bytes:
    # numpy does not support bfloat16 directly; view as uint8 bytes.
    import torch

    return tensor.detach().contiguous().cpu().view(torch.uint8).numpy().tobytes()


def _quantize_int8_convrot(x, device="cpu"):
    from quantize import int8_quantize, layer_config

    q, s = int8_quantize(x.to(device))
    return q, s, layer_config("int8", x.shape[1]), tuple(x.shape)


def _convert_scaled_fp8(
    source: Path,
    target: Path,
    stage: Path,
    source_header: dict,
    metadata: dict,
    source_begin: int,
    started: float,
):
    import numpy as np
    import torch
    from safetensors import safe_open

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    plan = {
        k: (v["dtype"], v["shape"], v["data_offsets"][1] - v["data_offsets"][0])
        for k, v in source_header.items()
    }
    layers = []
    with source.open("rb") as src:
        for key in source_header:
            if not key.endswith(".comfy_quant"):
                continue
            config = json.loads(read_bytes(src, source_begin, source_header[key]))
            assert config["format"] == "float8_e4m3fn", key
            prefix = key.removesuffix("comfy_quant")
            weight = prefix + "weight"
            scale = prefix + "weight_scale"
            info = source_header[weight]
            assert (
                info["dtype"] == "F8_E4M3"
                and len(info["shape"]) == 2
                and info["shape"][1] % 256 == 0
            )
            assert (
                source_header[scale]["dtype"] == "F32"
                and source_header[scale]["shape"] == []
            )
            factor = struct.unpack(
                "<f", read_bytes(src, source_begin, source_header[scale])
            )[0]
            assert factor > 0 and np.isfinite(factor)
            out_cfg = {
                "format": "int8_tensorwise",
                "convrot": True,
                "weight_rotated": True,
                "per_row": True,
                "convrot_groupsize": 256,
            }
            encoded = json.dumps(out_cfg, separators=(",", ":")).encode()
            n, k = info["shape"]
            plan[weight] = ("I8", [n, k], n * k)
            plan[scale] = ("F32", [n, 1], n * 4)
            plan[key] = ("U8", [len(encoded)], len(encoded))
            layers.append((weight, scale, key, factor, encoded, out_cfg))

    assert len(layers) == 252
    if "model.embed_tokens.weight" in source_header:
        assert source_header["model.embed_tokens.weight"]["shape"] == [151936, 2560]
    changed = {
        key for weight, scale, qkey, *_ in layers for key in (weight, scale, qkey)
    }
    order = sorted(plan, key=lambda k: (-DTYPE_SIZE[plan[k][0]], k))
    header = {"__metadata__": metadata}
    size = 0
    for key in order:
        dtype, shape, nbytes = plan[key]
        assert int(np.prod(shape, dtype=np.int64)) * DTYPE_SIZE[dtype] == nbytes
        header[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [size, size + nbytes],
        }
        size += nbytes
    raw_header = json.dumps(header, separators=(",", ":")).encode()
    raw_header += b" " * ((-(8 + len(raw_header))) % 64)
    target_begin = 8 + len(raw_header)
    hashes = {}

    def write_data(dst, key, data):
        a, b = header[key]["data_offsets"]
        assert len(data) == b - a
        dst.seek(target_begin + a)
        dst.write(data)
        hashes[key] = hashlib.sha256(data).hexdigest()

    with source.open("rb") as src, stage.open("xb+") as dst, torch.inference_mode():
        dst.write(struct.pack("<Q", len(raw_header)))
        dst.write(raw_header)
        # Copy every untouched tensor as exact bytes, including the vision tower.
        for key in order:
            if key in changed:
                continue
            a, b = source_header[key]["data_offsets"]
            target_a, target_b = header[key]["data_offsets"]
            assert b - a == target_b - target_a
            src.seek(source_begin + a)
            dst.seek(target_begin + target_a)
            sha = hashlib.sha256()
            remain = b - a
            while remain:
                block = src.read(min(remain, BLOCK))
                assert block
                dst.write(block)
                sha.update(block)
                remain -= len(block)
            hashes[key] = sha.hexdigest()
        print("Copied", len(hashes), "unchanged tensors", flush=True)
        for index, (weight, scale, key, factor, encoded, out_cfg) in enumerate(
            layers, 1
        ):
            n, k = source_header[weight]["shape"]
            src_a, src_b = source_header[weight]["data_offsets"]
            dst_a, dst_b = header[weight]["data_offsets"]
            src.seek(source_begin + src_a)
            dst.seek(target_begin + dst_a)
            step = max(1, 2 * 1024**2 // k)
            scales = []
            sha = hashlib.sha256()
            for first in range(0, n, step):
                rows = min(step, n - first)
                raw = bytearray(src.read(rows * k))
                assert len(raw) == rows * k
                x = (
                    torch.frombuffer(raw, dtype=torch.float8_e4m3fn)
                    .reshape(rows, k)
                    .float()
                    * factor
                )
                q, s, actual_cfg, _ = _quantize_int8_convrot(x, device="cpu")
                assert (
                    actual_cfg == out_cfg and torch.isfinite(s).all() and (s > 0).all()
                ), weight
                data = q.numpy().tobytes()
                dst.write(data)
                sha.update(data)
                scales.append(s.numpy().copy())
            assert (
                src.tell() == source_begin + src_b
                and dst.tell() == target_begin + dst_b
            )
            hashes[weight] = sha.hexdigest()
            write_data(dst, scale, np.concatenate(scales, axis=0).tobytes())
            write_data(dst, key, encoded)
            if index % 25 == 0 or index == len(layers):
                print(
                    index,
                    "/",
                    len(layers),
                    "layers, elapsed",
                    round(time.monotonic() - started, 1),
                    flush=True,
                )
        dst.flush()

    assert stage.stat().st_size == target_begin + size
    with stage.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        assert json.loads(f.read(n)) == header
        for key in order:
            a, b = header[key]["data_offsets"]
            sha = hashlib.sha256()
            f.seek(target_begin + a)
            remain = b - a
            while remain:
                block = f.read(min(remain, BLOCK))
                assert block
                sha.update(block)
                remain -= len(block)
            assert sha.hexdigest() == hashes[key], key
    assert set(hashes) == set(source_header)
    with safe_open(str(stage), framework="pt", device="cpu") as out:
        assert set(out.keys()) == set(source_header)
        for key in out.keys():
            assert out.get_slice(key).get_dtype() == header[key]["dtype"]
            assert out.get_slice(key).get_shape() == header[key]["shape"]
        # Reconstruct a representative source row for every converted matrix.
        max_code_delta = 0
        max_scale_relative_error = 0.0
        with (
            safe_open(str(source), framework="pt", device="cpu") as src,
            torch.inference_mode(),
        ):
            for weight, scale, key, factor, _, _ in layers:
                row = source_header[weight]["shape"][0] // 2
                x = src.get_slice(weight)[row : row + 1].float() * factor
                q, s, _, _ = _quantize_int8_convrot(x, device="cpu")
                out_q = out.get_slice(weight)[row : row + 1]
                out_s = out.get_slice(scale)[row : row + 1]
                delta = int((out_q.to(torch.int16) - q.to(torch.int16)).abs().max())
                rel = float(((out_s - s).abs() / s).max())
                max_code_delta = max(max_code_delta, delta)
                max_scale_relative_error = max(max_scale_relative_error, rel)
                assert delta <= 1 and rel <= 2e-5, (weight, delta, rel)

    stage.rename(target)
    return {
        "source": source.name,
        "output": target.name,
        "source_route": "scaled_fp8",
        "bytes": target.stat().st_size,
        "native_int8_matrices": len(layers),
        "unchanged_tensors": len(source_header) - len(changed),
        "vision_tensors_copied_exactly": sum(
            is_visual_key(k) and k not in changed for k in source_header
        ),
        "max_sample_code_delta": max_code_delta,
        "max_sample_scale_relative_error": max_scale_relative_error,
        "all_tensor_payloads_sha256_verified": True,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }


def _convert_direct_float(
    source: Path,
    target: Path,
    stage: Path,
    source_header: dict,
    source_begin: int,
    started: float,
    *,
    keep_f32_embed: bool,
    device: str,
):
    import torch
    from safetensors import safe_open
    from quantize import int8_quantize, layer_config

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)

    names = {}
    for raw_key in source_header:
        norm = normalize_key(raw_key)
        if norm in names:
            raise ValueError(f"Duplicate normalized key: {norm}")
        names[norm] = raw_key

    embed_info = source_header.get(names.get("model.embed_tokens.weight", ""), None)
    if embed_info is None or embed_info["shape"] != [151936, 2560]:
        raise ValueError(
            "Expected Qwen3-VL 4B tensor model.embed_tokens.weight with shape [151936, 2560]"
        )

    selected = set()
    for norm, raw_key in names.items():
        info = source_header[raw_key]
        if info["dtype"] not in DIRECT_FLOAT_TYPES:
            raise ValueError(
                f"Unsupported dtype {info['dtype']} for direct conversion: {raw_key}"
            )
        if QWEN3VL_LINEAR.fullmatch(norm):
            shape = info["shape"]
            if len(shape) != 2 or shape[1] % 256 != 0:
                raise ValueError(f"Unsupported layer shape for {norm}: {shape}")
            selected.add(norm)

    if len(selected) != 252:
        raise ValueError(
            f"Expected 252 Qwen3-VL 4B language linear matrices; found {len(selected)}"
        )

    source_dtypes = sorted({source_header[names[k]]["dtype"] for k in selected})
    if source_dtypes == ["F32"]:
        quantizer_tag = "int8_from_fp32"
    elif source_dtypes == ["BF16"]:
        quantizer_tag = "int8_from_bf16"
    elif source_dtypes == ["F16"]:
        quantizer_tag = "int8_from_f16"
    else:
        quantizer_tag = "int8_from_float"

    meta = {
        "format": "pt",
        "source": source.name,
        "quantizer": quantizer_tag,
        "source_dtypes": ",".join(source_dtypes),
    }
    if keep_f32_embed:
        meta["embed_dtype"] = "F32"
        meta["vision_dtype"] = "BF16"

    header = {"__metadata__": meta}
    offset = 0

    def add(key: str, dtype: str, shape: list[int], nbytes: int):
        nonlocal offset
        header[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + nbytes],
        }
        offset += nbytes

    for norm, raw_key in names.items():
        info = source_header[raw_key]
        shape = info["shape"]
        numel = math.prod(shape)
        if norm in selected:
            n, k = shape
            cfg = json.dumps(layer_config("int8", k), separators=(",", ":")).encode()
            add(norm, "I8", [n, k], n * k)
            add(norm + "_scale", "F32", [n, 1], 4 * n)
            add(norm.removesuffix("weight") + "comfy_quant", "U8", [len(cfg)], len(cfg))
        elif keep_f32_embed:
            if is_visual_key(norm):
                add(norm, "BF16", shape, numel * 2)
            else:
                add(norm, "F32", shape, numel * 4)
        else:
            add(norm, info["dtype"], shape, info["data_offsets"][1] - info["data_offsets"][0])

    raw_header = json.dumps(header, separators=(",", ":")).encode()
    raw_header += b" " * ((-(8 + len(raw_header))) % 64)
    prefix = struct.pack("<Q", len(raw_header)) + raw_header
    digest = hashlib.sha256()
    digest.update(prefix)

    counts = {
        "quantized": 0,
        "unchanged": 0,
        "f32_kept": 0,
        "vision_bf16": 0,
        "vision_total": 0,
    }
    with ExitStack() as stack, torch.inference_mode():
        src = stack.enter_context(safe_open(str(source), framework="pt", device="cpu"))
        src_file = stack.enter_context(source.open("rb"))
        out = stack.enter_context(stage.open("xb"))
        out.write(prefix)

        def write(key: str, data: bytes):
            a, b = header[key]["data_offsets"]
            if out.tell() != len(prefix) + a or len(data) != b - a:
                raise RuntimeError(f"Output layout mismatch: {key}")
            out.write(data)
            digest.update(data)

        for norm, raw_key in names.items():
            if norm not in selected:
                if is_visual_key(norm):
                    counts["vision_total"] += 1
                if keep_f32_embed:
                    t = src.get_tensor(raw_key)
                    if is_visual_key(norm):
                        write(norm, _tensor_bytes(t.to(torch.bfloat16)))
                        counts["vision_bf16"] += 1
                    else:
                        write(norm, _tensor_bytes(t.to(torch.float32)))
                        counts["f32_kept"] += 1
                    del t
                else:
                    raw = read_bytes(src_file, source_begin, source_header[raw_key])
                    write(norm, raw)
                    counts["unchanged"] += 1
                continue

            w = src.get_tensor(raw_key).to(device=device, dtype=torch.float32)
            if not torch.isfinite(w).all().item():
                raise ValueError(f"Nonfinite source tensor: {raw_key}")
            _, k = w.shape
            q8, s8 = int8_quantize(w)
            if not torch.isfinite(s8).all().item() or not (s8 > 0).all().item():
                raise RuntimeError(f"Invalid INT8 scale for {norm}")
            cfg = json.dumps(layer_config("int8", k), separators=(",", ":")).encode()
            write(norm, _tensor_bytes(q8))
            write(norm + "_scale", _tensor_bytes(s8))
            write(norm.removesuffix("weight") + "comfy_quant", cfg)
            del w, q8, s8
            counts["quantized"] += 1
            if counts["quantized"] % 25 == 0 or counts["quantized"] == len(selected):
                print(
                    counts["quantized"],
                    "/",
                    len(selected),
                    "layers, elapsed",
                    round(time.monotonic() - started, 1),
                    flush=True,
                )

        out.flush()
        os.fsync(out.fileno())

    assert stage.stat().st_size == len(prefix) + offset
    with stage.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        assert json.loads(f.read(n)) == header
        f.seek(0)
        actual_sha = hashlib.file_digest(f, "sha256").hexdigest()
    assert actual_sha == digest.hexdigest(), "Output SHA-256 verification failed"

    expected_keys = set(header) - {"__metadata__"}
    with safe_open(str(stage), framework="pt", device="cpu") as out:
        assert set(out.keys()) == expected_keys
        for key in expected_keys:
            sl = out.get_slice(key)
            assert sl.get_dtype() == header[key]["dtype"]
            assert sl.get_shape() == header[key]["shape"]

    stage.rename(target)
    return {
        "source": source.name,
        "output": target.name,
        "source_route": quantizer_tag,
        "keep_f32_embed": keep_f32_embed,
        "bytes": target.stat().st_size,
        "sha256": actual_sha,
        "native_int8_matrices": counts["quantized"],
        "unchanged_tensors": counts["unchanged"],
        "f32_kept_tensors": counts["f32_kept"],
        "vision_bf16_tensors": counts["vision_bf16"],
        "vision_tensors": counts["vision_total"],
        "all_tensor_payloads_sha256_verified": True,
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }


def convert_encoder(
    source: Path,
    target: Path,
    *,
    fmt: str = "int8",
    keep_f32_embed: bool = False,
    device: str | None = None,
):
    if fmt == "w4a4":
        raise ValueError(W4A4_REJECTION_MESSAGE)
    if fmt != "int8":
        raise ValueError(f"Unsupported encoder format: {fmt}")
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    source = Path(source)
    target = Path(target)
    if source.resolve() == target.resolve() or target.suffix != ".safetensors":
        raise ValueError("A distinct .safetensors target is required")
    stage = target.with_suffix(".safetensors.partial")
    if target.exists() or stage.exists():
        raise FileExistsError(target if target.exists() else stage)
    target.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    source_header, metadata, source_begin = read_header(source)
    has_comfy_quant = any(k.endswith(".comfy_quant") for k in source_header)
    if has_comfy_quant:
        if keep_f32_embed:
            raise ValueError(
                "--keep-f32-embed applies only to direct BF16/FP32 Qwen3-VL sources"
            )
        return _convert_scaled_fp8(
            source, target, stage, source_header, metadata, source_begin, started
        )

    import torch

    chosen_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return _convert_direct_float(
        source,
        target,
        stage,
        source_header,
        source_begin,
        started,
        keep_f32_embed=keep_f32_embed,
        device=chosen_device,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument(
        "--format",
        choices=("int8", "w4a4"),
        default="int8",
        help="Target encoder format. W4A4 is intentionally blocked for Qwen3-VL.",
    )
    parser.add_argument(
        "--keep-f32-embed",
        action="store_true",
        help="For direct BF16/FP32 sources: keep embed_tokens and non-visual norms in F32 and store vision weights in BF16.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Compute device for direct BF16/FP32 conversion (default: cuda if available, else cpu).",
    )
    args = parser.parse_args()
    report = convert_encoder(
        args.source,
        args.target,
        fmt=args.format,
        keep_f32_embed=args.keep_f32_embed,
        device=args.device,
    )
    print("DONE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

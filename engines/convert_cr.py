"""Convert Qwen3 4B or the official Instruct-2507 BF16 shards to per-output INT8 or W4A4 ConvRot."""

import hashlib
import json
import time
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

BASE = Path(__file__).resolve().parents[1]
W4META = {"format": "convrot_w4a4", "convrot_groupsize": 256, "linear_dtype": "int4"}
SHA = "6c671498573ac2f7a5501502ccce8d2b08ea6ca2f661c458e708f36b36edfc5a"
META = {
    "format": "int8_tensorwise",
    "convrot": True,
    "weight_rotated": True,
    "per_row": True,
    "convrot_groupsize": 256,
}
NAMES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
KEYS = {f"model.layers.{i}.{n}.weight" for i in range(36) for n in NAMES}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hadamard(device="cuda"):
    base = torch.tensor(
        [[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]],
        device=device,
        dtype=torch.float32,
    )
    return torch.kron(torch.kron(base, base), torch.kron(base, base)) / 16


@torch.inference_mode()
def convert(folder, dst, w4a4=False):
    instruct = (folder / "model.safetensors.index.json").exists()
    name = "Qwen3-4B-Instruct-2507" if instruct else "Qwen3-4B"
    if w4a4:
        import comfy_kitchen.backends.cuda as ck
    tmp = dst.with_suffix(".partial")
    if dst.exists() or tmp.exists():
        raise FileExistsError("Refusing to overwrite checkpoint")
    if instruct:
        files = {
            f["file"]: f["sha256"]
            for f in json.loads((BASE / "profiles/verification.json").read_text())[
                "shards"
            ]
        }
        if any(sha(folder / f) != h for f, h in files.items()):
            raise ValueError("BF16 shard mismatch")
        origin = {"source_shards": json.dumps(files, sort_keys=True)}
    else:
        files = {"model.safetensors": SHA}
        origin = {"source_sha256": SHA}
    if not instruct and sha(folder / "model.safetensors") != SHA:
        raise ValueError("BF16 source mismatch")
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    h = hadamard()
    data = {}
    count = 0
    signal = err = 0.0
    start = time.monotonic()
    cfg = torch.tensor(
        list(json.dumps(W4META if w4a4 else META, separators=(",", ":")).encode()),
        dtype=torch.uint8,
    )
    with ExitStack() as stack:
        tensors = {}
        for filename in files:
            path = folder / filename
            f = stack.enter_context(safe_open(path, framework="pt"))
            assert not tensors.keys() & set(f.keys())
            tensors.update(dict.fromkeys(f.keys(), f))
        assert len(tensors) == 398 and KEYS.issubset(tensors)
        for key in tensors if instruct else sorted(tensors):
            w = tensors[key].get_tensor(key)
            assert w.dtype == torch.bfloat16
            if key not in KEYS:
                data[key] = w
                continue
            assert w.ndim == 2 and w.shape[1] % 256 == 0
            x = w.cuda().float()
            y = (x.view(-1, 256) @ h.T).view_as(x)
            if w4a4:
                packed, scale = ck.quantize_convrot_w4a4_weight(
                    x, convrot_groupsize=256
                )
                data[key] = packed.cpu()
                data[key + "_scale"] = scale.cpu()
                s = scale[:, None]
                codes = torch.stack(((packed << 4) >> 4, packed >> 4), -1).view_as(x)
                assert torch.isfinite(s).all()
            else:
                s = y.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
                assert torch.isfinite(s).all()
                codes = (y / s).round().clamp(-128, 127).to(torch.int8)
                data[key] = codes.cpu()
                data[key + "_scale"] = s.cpu()
            data[key[:-6] + "comfy_quant"] = cfg.clone()
            signal += y.square().sum().item()
            err += (codes.float() * s - y).square().sum().item()
            count += 1
            if count % 42 == 0:
                print(count, "of", len(KEYS), flush=True)
        assert count == 252
        save_file(
            data,
            str(tmp),
            metadata={**origin, "model": name, "format": "pt"},
        )
        with safe_open(tmp, framework="pt") as g:
            assert set(g.keys()) == set(data)
            for k, v in data.items():
                assert torch.equal(g.get_tensor(k), v), k
    report = {
        **origin,
        "model": name,
        "output_sha256": sha(tmp),
        "bytes": tmp.stat().st_size,
        "matrices": count,
        "unchanged": 398 - count,
        "tensors": len(data),
        "verified_tensors": len(data),
        "rel_l2_rotated": (err / signal) ** 0.5,
        "group": 256,
        "elapsed_s": round(time.monotonic() - start, 2),
    }
    tmp.rename(dst)
    print(json.dumps(report), flush=True)
    return report

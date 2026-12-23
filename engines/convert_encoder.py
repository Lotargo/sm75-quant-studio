from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import time
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
parser = argparse.ArgumentParser(
    description="Convert the checked Qwen3-VL-4B scaled FP8 encoder to native per-row INT8 ConvRot"
)
parser.add_argument("source", type=Path)
parser.add_argument("target", type=Path)
args = parser.parse_args()
SOURCE = args.source
TARGET = args.target
if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")
if SOURCE.resolve() == TARGET.resolve() or TARGET.suffix != ".safetensors":
    raise ValueError("A distinct .safetensors target is required")
STAGE = TARGET.with_suffix(".safetensors.partial")
import numpy as np
import torch
from quantize import int8_quantize, layer_config


def quantize_int8_convrot(x, device="cpu"):
    q, s = int8_quantize(x.to(device))
    return q, s, layer_config("int8", x.shape[1]), tuple(x.shape)


from safetensors import safe_open

torch.set_num_threads(4)
torch.set_num_interop_threads(1)
DTYPE_SIZE = {"F32": 4, "F16": 2, "BF16": 2, "I8": 1, "U8": 1, "F8_E4M3": 1}
BLOCK = 16 * 1024**2
if TARGET.exists() or STAGE.exists():
    raise FileExistsError(TARGET if TARGET.exists() else STAGE)
TARGET.parent.mkdir(parents=True, exist_ok=True)
started = time.monotonic()


def get_header():
    with SOURCE.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        metadata = h.pop("__metadata__", {})
        return h, metadata, f.tell()


def read_tensor(file, key):
    a, b = source_header[key]["data_offsets"]
    file.seek(source_begin + a)
    data = file.read(b - a)
    assert len(data) == b - a
    return data


source_header, metadata, source_begin = get_header()
plan = {
    k: (v["dtype"], v["shape"], v["data_offsets"][1] - v["data_offsets"][0])
    for k, v in source_header.items()
}
layers = []
with SOURCE.open("rb") as src:
    for key in source_header:
        if not key.endswith(".comfy_quant"):
            continue
        config = json.loads(read_tensor(src, key))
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
        factor = struct.unpack("<f", read_tensor(src, scale))[0]
        assert factor > 0 and np.isfinite(factor)
        config = {
            "format": "int8_tensorwise",
            "convrot": True,
            "weight_rotated": True,
            "per_row": True,
            "convrot_groupsize": 256,
        }
        encoded = json.dumps(config, separators=(",", ":")).encode()
        n, k = info["shape"]
        plan[weight] = ("I8", [n, k], n * k)
        plan[scale] = ("F32", [n, 1], n * 4)
        plan[key] = ("U8", [len(encoded)], len(encoded))
        layers.append((weight, scale, key, factor, encoded, config))
assert len(layers) == 252 and source_header["model.embed_tokens.weight"]["shape"] == [
    151936,
    2560,
]
changed = {key for weight, scale, qkey, *_ in layers for key in (weight, scale, qkey)}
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


with SOURCE.open("rb") as src, STAGE.open("xb+") as dst, torch.inference_mode():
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
    for index, (weight, scale, key, factor, encoded, config) in enumerate(layers, 1):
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
            q, s, actual_config, _ = quantize_int8_convrot(x, device="cpu")
            assert (
                actual_config == config and torch.isfinite(s).all() and (s > 0).all()
            ), weight
            data = q.numpy().tobytes()
            dst.write(data)
            sha.update(data)
            scales.append(s.numpy().copy())
        assert src.tell() == source_begin + src_b and dst.tell() == target_begin + dst_b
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

assert STAGE.stat().st_size == target_begin + size
with STAGE.open("rb") as f:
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
with safe_open(str(STAGE), framework="pt", device="cpu") as out:
    assert set(out.keys()) == set(source_header)
    for key in out.keys():
        assert out.get_slice(key).get_dtype() == header[key]["dtype"]
        assert out.get_slice(key).get_shape() == header[key]["shape"]
    # Reconstruct a representative source row for every converted matrix.
    max_code_delta = 0
    max_scale_relative_error = 0.0
    with (
        safe_open(str(SOURCE), framework="pt", device="cpu") as src,
        torch.inference_mode(),
    ):
        for weight, scale, key, factor, _, config in layers:
            row = source_header[weight]["shape"][0] // 2
            x = src.get_slice(weight)[row : row + 1].float() * factor
            q, s, _, _ = quantize_int8_convrot(x, device="cpu")
            out_q = out.get_slice(weight)[row : row + 1]
            out_s = out.get_slice(scale)[row : row + 1]
            delta = int((out_q.to(torch.int16) - q.to(torch.int16)).abs().max())
            rel = float(((out_s - s).abs() / s).max())
            max_code_delta = max(max_code_delta, delta)
            max_scale_relative_error = max(max_scale_relative_error, rel)
            assert delta <= 1 and rel <= 2e-5, (weight, delta, rel)

STAGE.rename(TARGET)
report = {
    "source": SOURCE.name,
    "output": TARGET.name,
    "bytes": TARGET.stat().st_size,
    "native_int8_matrices": len(layers),
    "unchanged_tensors": len(source_header) - len(changed),
    "vision_tensors_copied_exactly": sum(
        ("visual" in k or "vision" in k) and k not in changed for k in source_header
    ),
    "max_sample_code_delta": max_code_delta,
    "max_sample_scale_relative_error": max_scale_relative_error,
    "all_tensor_payloads_sha256_verified": True,
    "elapsed_seconds": round(time.monotonic() - started, 2),
}

print("DONE", json.dumps(report), flush=True)

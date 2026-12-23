from __future__ import annotations

import argparse
import hashlib
import json
import struct
import time
from pathlib import Path

import gguf
from safetensors import safe_open

BLOCK = 16 * 1024**2
DTYPES = {"F32": 4, "F16": 2, "I8": 1, "U8": 1}


def prepare(source):
    reader = gguf.GGUFReader(str(source))
    quant = {
        key.removeprefix("comfy.gguf.quant."): json.loads(field.contents())
        for key, field in reader.fields.items()
        if key.startswith("comfy.gguf.quant.")
    }
    if not quant:
        raise ValueError("No native ComfyUI Q8_CR metadata found")
    entries = {}
    for tensor in reader.tensors:
        dtype = tensor.tensor_type.name
        assert dtype in DTYPES and dtype != "U8", (tensor.name, dtype)
        shape = list(tensor.data.shape)
        shape_field = reader.fields.get("comfy.gguf.orig_shape." + tensor.name)
        if shape_field is not None:
            shape = [int(x) for x in shape_field.contents()]
        size = tensor.n_bytes
        entries[tensor.name] = (dtype, shape, size, int(tensor.data_offset), None)

    for name, config in quant.items():
        assert name.endswith(".weight")
        assert config["format"] == "int8_tensorwise"
        assert not config.get("convrot") or config.get("weight_rotated")
        assert entries[name][0] == "I8" and entries[name + "_scale"][0] == "F32"
        if config.get("convrot"):
            assert entries[name][1][-1] % config["convrot_groupsize"] == 0
        # The GGUF loader produces this same native state-dict metadata on load.
        encoded = json.dumps(config, separators=(",", ":")).encode("utf-8")
        metadata_key = name.removesuffix("weight") + "comfy_quant"
        assert metadata_key not in entries
        entries[metadata_key] = ("U8", [len(encoded)], len(encoded), None, encoded)
    assert len(entries) == len(reader.tensors) + len(quant)

    metadata = {"format": "pt"}
    if "config" in reader.fields:
        assert isinstance(reader.fields["config"].contents(), str)
        metadata["config"] = reader.fields["config"].contents()
    architecture = reader.fields["general.architecture"].contents()
    del reader

    order = sorted(entries, key=lambda k: (-DTYPES[entries[k][0]], k))
    offset = 0
    header = {"__metadata__": metadata}
    for key in order:
        dtype, shape, size, _, _ = entries[key]
        elements = 1
        for dim in shape:
            elements *= dim
        assert elements * DTYPES[dtype] == size
        header[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + size],
        }
        offset += size
    return entries, order, header, offset, architecture, len(quant)


def repack(source, target):
    stage = target.with_suffix(".safetensors.partial")
    if target.exists() or stage.exists():
        raise FileExistsError(target)
    started = time.monotonic()
    entries, order, header, payload_size, architecture, quant_count = prepare(source)
    raw_header = json.dumps(header, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8"
    )
    raw_header += b" " * ((-(8 + len(raw_header))) % 64)
    digest = hashlib.sha256()
    written = 0
    with source.open("rb") as src, stage.open("xb") as dst:
        dst.write(struct.pack("<Q", len(raw_header)))
        dst.write(raw_header)
        for key in order:
            dtype, shape, size, offset, data = entries[key]
            if data is not None:
                dst.write(data)
                digest.update(data)
            else:
                src.seek(offset)
                remaining = size
                while remaining:
                    chunk = src.read(min(BLOCK, remaining))
                    if not chunk:
                        raise EOFError(f"Truncated GGUF tensor: {key}")
                    dst.write(chunk)
                    digest.update(chunk)
                    remaining -= len(chunk)
            written += size
        assert written == payload_size
        dst.flush()
    packed = time.monotonic()
    # Read every destination byte and verify it against the bytes read from GGUF.
    check = hashlib.sha256()
    with stage.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        assert json.loads(f.read(n)) == header
        remaining = payload_size
        while remaining:
            chunk = f.read(min(BLOCK, remaining))
            if not chunk:
                raise EOFError("Truncated output")
            check.update(chunk)
            remaining -= len(chunk)
        assert not f.read(1)
    assert digest.digest() == check.digest()
    with safe_open(str(stage), framework="np") as file:
        assert set(file.keys()) == set(entries)
        for key in file.keys():
            tensor_slice = file.get_slice(key)
            assert tensor_slice.get_shape() == header[key]["shape"], key
            assert tensor_slice.get_dtype() == header[key]["dtype"], key
    assert stage.stat().st_size == 8 + len(raw_header) + payload_size
    stage.rename(target)
    return {
        "source": source.name,
        "output": target.name,
        "architecture": architecture,
        "int8_convrot_matrices": quant_count,
        "tensors": len(entries),
        "bytes": target.stat().st_size,
        "payload_sha256": check.hexdigest(),
        "packing_seconds": round(packed - started, 2),
        "verification_seconds": round(time.monotonic() - packed, 2),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Repackage native Q8_CR GGUF without requantization"
    )
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    if (
        args.target.suffix != ".safetensors"
        or args.source.resolve() == args.target.resolve()
    ):
        raise ValueError("A distinct .safetensors target is required")
    print(json.dumps(repack(args.source, args.target), indent=2))


if __name__ == "__main__":
    main()

"""Isolated CUDA and safetensors converters, called by the studio dispatcher."""

import json
import sys
from pathlib import Path


def convert(
    src,
    dst,
    arch,
    key,
    scaled,
    scratch,
    *,
    keep_f32_embed=False,
    bake_lora=None,
    lora_strength=1.0,
):
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    if key == "repack":
        from repack_q8cr import repack

        print(json.dumps(repack(src, dst)))
    elif key == "encoder":
        import runpy

        argv = ["convert_encoder.py", str(src), str(dst)]
        if keep_f32_embed:
            argv.append("--keep-f32-embed")
        sys.argv = argv
        runpy.run_path(
            str(Path(__file__).with_name("convert_encoder.py")), run_name="__main__"
        )
    elif arch in ("krea2", "wan"):
        import torch

        torch.set_num_threads(4)
        from quantize import convert as quantize_convert

        print(
            json.dumps(
                quantize_convert(
                    src,
                    dst,
                    arch,
                    key,
                    "cuda",
                    scaled_fp8=scaled,
                    bake_lora=Path(bake_lora) if bake_lora else None,
                    lora_strength=float(lora_strength),
                )
            )
        )
    elif key == "tq":
        from convert_cr import BASE, sha
        from gyro_2507 import encode, pack

        for f in json.loads((BASE / "profiles/verification.json").read_text())[
            "shards"
        ]:
            if sha(src / f["file"]) != f["sha256"]:
                raise ValueError("BF16 shard mismatch")
        parts = scratch / "parts"
        encode(src, parts)
        pack(src, parts, scratch / "dense.gguf", dst)
    else:
        import convert_cr

        if key == "tqcr":
            import convert_tq

            attn = scratch / "attention.safetensors"
            convert_cr.convert(src, attn)
            convert_tq.convert(src / "model.safetensors", attn, dst, scratch / "parts")
        elif key in ("int8", "w4a4"):
            convert_cr.convert(src, dst, key == "w4a4")
        else:
            raise ValueError(key)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("architecture")
    parser.add_argument("mode")
    parser.add_argument("scaled")
    parser.add_argument("tmp", type=Path)
    parser.add_argument("--keep-f32-embed", action="store_true")
    parser.add_argument("--bake-lora", type=Path, default=None)
    parser.add_argument("--lora-strength", type=float, default=1.0)
    args = parser.parse_args()
    convert(
        args.source,
        args.target,
        args.architecture,
        args.mode,
        args.scaled == "1",
        args.tmp,
        keep_f32_embed=args.keep_f32_embed,
        bake_lora=args.bake_lora,
        lora_strength=args.lora_strength,
    )

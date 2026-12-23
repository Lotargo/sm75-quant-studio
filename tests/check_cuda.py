"""Small synthetic smoke tests of the shipped conversion CLI and exact kernels.

Tests create weights only in a temporary directory. They require the verified
ComfyUI Python environment. No user model is needed.
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engines"))
from quantize import convert


def check_quant(tmp):
    names = [
        f"blocks.{i}.{sub}.weight"
        for i in range(28)
        for sub in (
            "attn.gate",
            "attn.wk",
            "attn.wo",
            "attn.wq",
            "attn.wv",
            "mlp.down",
            "mlp.gate",
            "mlp.up",
        )
    ]
    names += [
        f"txtfusion.{branch}.{i}.{sub}.weight"
        for branch in ("layerwise_blocks", "refiner_blocks")
        for i in range(2)
        for sub in (
            "attn.gate",
            "attn.wk",
            "attn.wo",
            "attn.wq",
            "attn.wv",
            "mlp.down",
            "mlp.gate",
            "mlp.up",
        )
    ]
    src = tmp / "krea.safetensors"
    w = {name: torch.randn(16, 256, dtype=torch.bfloat16) for name in names}
    w["first.weight"] = torch.randn(16, 32, dtype=torch.float16)
    save_file(w, str(src))
    for mode in ("int8", "w4a4"):
        out = tmp / f"krea-{mode}.safetensors"
        info = convert(src, out, "krea2", mode, "cuda")
        assert info["quantized_matrices"] == 256
        with safe_open(str(out), framework="pt") as f:
            assert torch.equal(f.get_tensor("first.weight"), w["first.weight"].float())
            tensor_names = f.keys()
            assert len([k for k in tensor_names if k.endswith("comfy_quant")]) == 256
        try:
            convert(src, out, "krea2", mode, "cuda")
        except FileExistsError:
            pass
        else:
            raise AssertionError("Existing output was not protected")
    check_scaled_krea(tmp, names)
    src = tmp / "wan.safetensors"
    w = {
        f"blocks.{i}.self_attn.q.weight": torch.randn(16, 256, dtype=torch.float16)
        for i in range(306)
    }
    w["patch_embedding.weight"] = torch.ones(2, 2, 2, 2, 2)
    save_file(w, str(src))
    assert (
        convert(src, tmp / "wan-int8.safetensors", "wan", "int8", "cpu")[
            "quantized_matrices"
        ]
        == 306
    )


def check_scaled_krea(tmp, names):
    scaled = {}
    restored = {}
    for i, name in enumerate(names):
        weight = torch.randn(4, 256)
        if i < 224:
            weight = weight.to(torch.float8_e4m3fn)
            scale = torch.tensor(0.125, dtype=torch.float32)
            scaled[name + "_scale"] = scale
            scaled[name.removesuffix("weight") + "comfy_quant"] = torch.tensor(
                list(json.dumps({"format": "float8_e4m3fn"}).encode()),
                dtype=torch.uint8,
            )
            restored[name] = weight.float().mul_(scale)
        else:
            weight = weight.to(torch.bfloat16)
            restored[name] = weight.float()
        scaled[name] = weight
    for i in range(174):
        name = f"untouched.{i}.bias"
        scaled[name] = torch.randn(4, dtype=torch.float16)
        restored[name] = scaled[name].float()

    source = tmp / "krea-scaled.safetensors"
    raw_source = tmp / "krea-restored.safetensors"
    save_file(scaled, str(source))
    save_file(restored, str(raw_source))
    for mode in ("int8", "w4a4"):
        output = tmp / f"krea-scaled-{mode}.safetensors"
        raw_output = tmp / f"krea-restored-{mode}.safetensors"
        info = convert(source, output, "krea2", mode, "cuda", scaled_fp8=True)
        assert info["scaled_fp8_matrices"] == 224 and info["quantized_matrices"] == 256
        convert(raw_source, raw_output, "krea2", mode, "cuda")
        with (
            safe_open(str(output), framework="pt") as actual,
            safe_open(str(raw_output), framework="pt") as expected,
        ):
            tensor_names = actual.keys()
            assert set(tensor_names) == set(expected.keys())
            assert all(
                torch.equal(actual.get_tensor(k), expected.get_tensor(k))
                for k in tensor_names
            )

    invalid_output = tmp / "krea-invalid.safetensors"
    try:
        convert(source, invalid_output, "krea2", "int8", "cuda")
    except ValueError:
        pass
    else:
        raise AssertionError("Scaled source accepted without explicit selection")
    scaled[names[0] + "_scale"] = torch.tensor(0.0, dtype=torch.float32)
    invalid_source = tmp / "krea-zero-scale.safetensors"
    save_file(scaled, str(invalid_source))
    try:
        convert(
            invalid_source, invalid_output, "krea2", "int8", "cuda", scaled_fp8=True
        )
    except ValueError:
        pass
    else:
        raise AssertionError("Invalid scale accepted")
    assert (
        not invalid_output.exists()
        and not invalid_output.with_suffix(".safetensors.partial").exists()
    )


def check_q8cr(tmp):
    src = tmp / "q8cr.gguf"
    out = tmp / "native.safetensors"
    writer = gguf.GGUFWriter(src, "krea2")
    name = "blocks.0.attn.wq.weight"
    config = {
        "format": "int8_tensorwise",
        "convrot": True,
        "weight_rotated": True,
        "per_row": True,
        "convrot_groupsize": 256,
    }
    codes = np.arange(1024, dtype=np.int16).reshape(4, 256).astype(np.int8)
    scales = np.ones((4, 1), dtype=np.float32)
    writer.add_string("comfy.gguf.quant." + name, json.dumps(config))
    writer.add_tensor(name, codes)
    writer.add_tensor(name + "_scale", scales)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    subprocess.run(
        [sys.executable, str(ROOT / "engines/repack_q8cr.py"), str(src), str(out)],
        check=True,
    )
    with safe_open(str(out), framework="np") as file:
        assert np.array_equal(file.get_tensor(name), codes)
        assert np.array_equal(file.get_tensor(name + "_scale"), scales)
        assert (
            json.loads(
                file.get_tensor(name.removesuffix("weight") + "comfy_quant").tobytes()
            )
            == config
        )


def check_encoder(tmp):
    src = tmp / "qwen.safetensors"
    w = {}
    for i in range(252):
        prefix = f"model.layers.{i}.test."
        w[prefix + "weight"] = torch.randn(4, 256).to(torch.float8_e4m3fn)
        w[prefix + "weight_scale"] = torch.tensor(0.125, dtype=torch.float32)
        w[prefix + "comfy_quant"] = torch.tensor(
            list(json.dumps({"format": "float8_e4m3fn"}).encode()), dtype=torch.uint8
        )
    w["model.embed_tokens.weight"] = torch.zeros((151936, 2560), dtype=torch.float16)
    w["model.visual.test.weight"] = torch.randn(4, 4, dtype=torch.float16)
    save_file(w, str(src))
    dst = tmp / "qwen-int8.safetensors"
    subprocess.run(
        [sys.executable, str(ROOT / "engines/convert_encoder.py"), str(src), str(dst)],
        check=True,
    )
    with safe_open(str(dst), framework="pt") as f:
        assert torch.equal(
            f.get_tensor("model.visual.test.weight"), w["model.visual.test.weight"]
        )
        assert f.get_tensor("model.layers.0.test.weight").dtype == torch.int8
    print("Encoder untouched tensors and native metadata verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.manual_seed(17)
    with tempfile.TemporaryDirectory(prefix="sm75-tool-test-") as path:
        root = Path(path)
        check_quant(root)
        check_q8cr(root)
        check_encoder(root)
    print("All conversion smoke tests passed")

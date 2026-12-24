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
    check_bake_lora(tmp, names)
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


def check_bake_lora(tmp, names):
    base = {name: torch.randn(16, 256, dtype=torch.bfloat16) for name in names}
    base["time_embed.linear_1.weight"] = torch.randn(16, 32, dtype=torch.bfloat16)
    base_path = tmp / "krea-lora-base.safetensors"
    save_file(base, str(base_path))

    lora_targets = [names[0], names[17], "time_embed.linear_1.weight"]
    lora = {}
    expected = {k: v.float().clone() for k, v in base.items()}
    strength = 0.75
    rank = 4
    alpha = 2.0
    for target in lora_targets:
        w = base[target].float()
        down = torch.randn(rank, w.shape[1], dtype=torch.float32) * 0.05
        up = torch.randn(w.shape[0], rank, dtype=torch.float32) * 0.05
        prefix = f"diffusion_model.{target.removesuffix('.weight')}"
        lora[prefix + ".lora_down.weight"] = down
        lora[prefix + ".lora_up.weight"] = up
        lora[prefix + ".alpha"] = torch.tensor(alpha, dtype=torch.float32)
        expected[target] = w + (strength * (alpha / rank)) * (up @ down)

    lora_path = tmp / "test-lora.safetensors"
    save_file(lora, str(lora_path))
    merged_path = tmp / "krea-lora-merged.safetensors"
    save_file(expected, str(merged_path))

    for mode in ("int8", "w4a4"):
        baked_out = tmp / f"krea-baked-{mode}.safetensors"
        ref_out = tmp / f"krea-ref-{mode}.safetensors"
        info = convert(
            base_path,
            baked_out,
            "krea2",
            mode,
            "cuda",
            bake_lora=lora_path,
            lora_strength=strength,
        )
        assert info["merged_layers"] == len(lora_targets)
        assert info["baked_lora"] == lora_path.name
        convert(merged_path, ref_out, "krea2", mode, "cuda")
        with (
            safe_open(str(baked_out), framework="pt") as actual,
            safe_open(str(ref_out), framework="pt") as ref,
        ):
            assert set(actual.keys()) == set(ref.keys())
            for k in actual.keys():
                if k.endswith(".weight") or k.endswith("_scale"):
                    torch.testing.assert_close(
                        actual.get_tensor(k), ref.get_tensor(k), atol=1e-5, rtol=1e-5
                    )
                else:
                    assert torch.equal(actual.get_tensor(k), ref.get_tensor(k))

    # Verify metadata lora_alpha/lora_rank fallback when no per-layer .alpha tensor is present.
    meta_lora_path = tmp / "test-meta-lora.safetensors"
    meta_lora = {k: v for k, v in lora.items() if not k.endswith(".alpha")}
    save_file(
        meta_lora,
        str(meta_lora_path),
        metadata={"lora_alpha": "2", "lora_rank": "4"},
    )
    meta_out = tmp / "krea-meta-baked-int8.safetensors"
    info_meta = convert(
        base_path,
        meta_out,
        "krea2",
        "int8",
        "cuda",
        bake_lora=meta_lora_path,
        lora_strength=strength,
    )
    assert info_meta["merged_layers"] == len(lora_targets)
    with (
        safe_open(str(meta_out), framework="pt") as actual,
        safe_open(str(tmp / "krea-baked-int8.safetensors"), framework="pt") as ref,
    ):
        assert all(torch.equal(actual.get_tensor(k), ref.get_tensor(k)) for k in ref.keys())
    print("LoRA baking (per-layer alpha + metadata alpha/rank) verified")


def check_encoder_direct(tmp):
    projs = (
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    )
    w_bf16 = {
        f"model.language_model.layers.{layer}.{proj}.weight": torch.randn(
            4, 256, dtype=torch.bfloat16
        )
        for layer in range(36)
        for proj in projs
    }
    w_bf16["model.language_model.embed_tokens.weight"] = torch.zeros(
        (151936, 2560), dtype=torch.bfloat16
    )
    w_bf16["model.language_model.norm.weight"] = torch.ones(4, dtype=torch.bfloat16)
    w_bf16["model.visual.test.weight"] = torch.randn(4, 4, dtype=torch.bfloat16)

    src_bf16 = tmp / "qwen3vl-bf16.safetensors"
    save_file(w_bf16, str(src_bf16))

    # W4A4 must be explicitly rejected for Qwen3-VL.
    bad_out = tmp / "qwen3vl-w4a4.safetensors"
    res = subprocess.run(
        [
            sys.executable,
            str(ROOT / "engines/convert_encoder.py"),
            str(src_bf16),
            str(bad_out),
            "--format",
            "w4a4",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode != 0 and not bad_out.exists()
    assert "23.74%" in res.stderr and "53.36%" in res.stderr and "95.72%" in res.stderr

    # Direct BF16 -> INT8 with key normalization.
    dst_bf16 = tmp / "qwen3vl-bf16-int8.safetensors"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "engines/convert_encoder.py"),
            str(src_bf16),
            str(dst_bf16),
            "--device",
            "cpu",
        ],
        check=True,
    )
    with safe_open(str(dst_bf16), framework="pt") as f:
        keys = set(f.keys())
        assert "model.embed_tokens.weight" in keys
        assert "model.language_model.embed_tokens.weight" not in keys
        assert f.get_slice("model.layers.0.self_attn.q_proj.weight").get_dtype() == "I8"
        assert f.get_slice("model.visual.test.weight").get_dtype() == "BF16"
        assert f.get_slice("model.embed_tokens.weight").get_dtype() == "BF16"
        assert len([k for k in keys if k.endswith(".comfy_quant")]) == 252
    src_bf16.unlink()
    dst_bf16.unlink()

    # Direct FP32 -> INT8 with --keep-f32-embed (F32 embed/norms, BF16 vision).
    w_f32 = {k: v.float() for k, v in w_bf16.items()}
    del w_bf16
    src_f32 = tmp / "qwen3vl-fp32.safetensors"
    save_file(w_f32, str(src_f32))
    del w_f32
    dst_f32 = tmp / "qwen3vl-fp32-int8.safetensors"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "engines/convert_encoder.py"),
            str(src_f32),
            str(dst_f32),
            "--keep-f32-embed",
            "--device",
            "cpu",
        ],
        check=True,
    )
    with safe_open(str(dst_f32), framework="pt") as f:
        assert f.get_slice("model.layers.0.self_attn.q_proj.weight").get_dtype() == "I8"
        assert f.get_slice("model.embed_tokens.weight").get_dtype() == "F32"
        assert f.get_slice("model.norm.weight").get_dtype() == "F32"
        assert f.get_slice("model.visual.test.weight").get_dtype() == "BF16"
    src_f32.unlink()
    dst_f32.unlink()
    print("Direct BF16/FP32 encoder conversion and W4A4 rejection verified")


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
        check_encoder_direct(root)
    print("All conversion smoke tests passed")

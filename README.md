# SM75 Quant Studio

**English** · [Русский](README.ru.md) · [Validation](VALIDATION.md) · [Apache-2.0 License](LICENSE) · [Notices](NOTICE.md) · [Benchmarks](https://github.com/Lotargo/sm75-quant-lab)

Local GUI and CLI model weight converter for **Windows x64**, built for **NVIDIA Turing (SM75, 8 GiB VRAM)** GPUs and compatible `llama.cpp` / `ComfyUI` runtimes.

Drop a Hugging Face folder, `.safetensors`, or `.gguf` file into the window (or directly onto the EXE), pick a method, and confirm the output path. The application detects architecture from configs, headers, and tensor layouts rather than relying on filenames.

![Application window](studio.png)

## Features

- **Verified atomic pipeline:** every output file is written to a staging path, checked for header metadata, dtypes/shapes, and full `SHA-256` checksum, and paired with a JSON sidecar report. Existing files are never overwritten.
- **Direct import without unnecessary re-quantization:**
  - `Qwen3-VL 4B`: direct `BF16`, `FP32`, and `FP8 scaled` input -> `INT8 ConvRot` with `model.language_model.* -> model.*` key normalization. `--keep-f32-embed` preserves `embed_tokens` and non-visual norms in `F32` while storing the vision tower in `BF16`. `W4A4` is intentionally blocked for `Qwen3-VL` (`23.74%` weight error, `53.36%` conditioning error across 7 blocks, and `95.72%` on tap 5).
  - `Krea 2` and `WAN 2.2`: `--bake-lora` with `--lora-strength` stream-merges a ComfyUI LoRA (`lora_down`/`lora_up`, `.alpha` tensors, and `alpha`/`rank` metadata) in `FP32` right before `W4A4` / `INT8 ConvRot` quantization, avoiding `lowvram` LoRA patches at generation time.
- **Explicit guardrails:** experimental and unverified routes are clearly flagged; unknown architectures and re-quantizing regular GGUF files are rejected.

## Supported models

| Input | Output | Notes |
|---|---|---|
| `Qwen4-35B-A3B` (`trunk40 UD-IQ4_XS`) | Dense Mixed for Strata | Requires prepared BF16 files (`engines/qwen4_source.py`) and source trunk |
| Dense `Qwen3` (HF or GGUF) | Dense Mixed GGUF | `BF16`, `F16`, or `F32`; HF input requires the standard tokenizer |
| Dense `Qwen3` or `Gemma 4` | `Q5_K_M` or `Q8_0` GGUF | Standard `llama.cpp` profiles |
| `Gemma 4` with vision (HF) | `BF16` projector (`mmproj`) | Requires preprocessor files; full `Gemma 4 31B` is not yet verified |
| `Qwen3-4B` and `Qwen3-4B-Instruct-2507` | `INT8 CR`, `W4A4 CR` (`safetensors`) | Verified source BF16 by SHA-256; on `Instruct`, `W4A4` passed `1/12` checks |
| `Krea 2` (256 linear matrices) | `INT8 CR`, `W4A4 CR` (`safetensors`) | `BF16`/`FP16`/`F32`/`scaled FP8` (224 scales); optional LoRA baking (`--bake-lora`) |
| `WAN 2.2 TI2V 5B` (306 matrices) | `INT8 CR` (`safetensors`) | Standalone diffusion model weights |
| `Qwen3-VL 4B` encoder (`BF16`, `FP32`, `FP8 scaled`) | `INT8 CR` (`safetensors`) | 252 language matrices; `--keep-f32-embed` for `FP32`; `W4A4` blocked |
| ComfyUI GGUF (`Q8_CR`) | Native `INT8` (`safetensors`) | Lossless repack without re-quantization |
| `Qwen3-4B` and `Instruct-2507` | Experimental `TQ6/7` | Requires compatible loaders and a separate CUDA build |

## Getting started (Windows release bundle)

1. Extract the full archive into a writable folder and launch **SM75 Quant Studio.exe**. Keep `_internal`, `profiles`, `engines`, `licenses`, and `work` alongside it.
2. Select a file or a complete Hugging Face model directory (all shards, index, `config.json`, tokenizer).
3. Choose a conversion method. For `Dense Mixed` on `Qwen3`, the final output size is estimated before starting. In Settings, you can specify a custom [profile](profiles/qwen3-dense-v1.json), CPU thread count, and conversion runtime path.
4. Click Convert. A JSON report containing `SHA-256`, elapsed time, and file size is saved next to the output.

Out of the box (without a separate Python install), the bundle supports `Dense Mixed` from HF and GGUF, plus `Q5_K_M` / `Q8_0` from source GGUF files. Model weights are not included.

## Optional conversion environment (ConvRot, Qwen3-VL, Q8_CR, TQ)

For extended conversion routes, point Settings at an installation root containing `work/runtime/Scripts/python.exe` and `vendor/llama.cpp`. Standalone setup from an extracted archive requires PowerShell 7.3+, Git, `uv`, and Python 3.12 x64 with PyTorch (verified on `PyTorch 2.12.1+cu130` / `2.13.0+cu130` with an RTX 2070 Super):

```powershell
pwsh -NoProfile -File .\setup.ps1 -OnlyRuntime -Python "C:\path\to\python.exe"
```

The script installs dependencies into an isolated environment layered on top of the specified PyTorch install. For experimental `TQ`, add `-Trellis` (requires MSVC and CUDA Toolkit 13). Normal conversion runs offline.

## Command-line usage

Running without `--mode` inspects the model and lists compatible methods without writing output files:

```powershell
# Inspect and run basic Dense Mixed conversion
.\.venv\Scripts\python.exe convert.py "C:\models\Qwen3-4B-Instruct-2507"
.\.venv\Scripts\python.exe convert.py "C:\models\Qwen3-4B-Instruct-2507" --mode dense --threads 4

# Convert Qwen3-VL 4B FP32 directly to INT8 while keeping embed_tokens and norms in F32
.\work\runtime\Scripts\python.exe engines\convert_encoder.py qwen3vl_fp32.safetensors qwen3vl-INT8.safetensors --keep-f32-embed

# Bake a ComfyUI LoRA in FP32 on GPU right before quantizing Krea 2 to W4A4 ConvRot
.\work\runtime\Scripts\python.exe engines\quantize.py moody_bf16.safetensors moody-4step-W4A4.safetensors --architecture krea2 --format w4a4 --bake-lora krea2_turbo_4step_comfyui.safetensors --lora-strength 1.0 --device cuda
```

The same `--keep-f32-embed`, `--bake-lora`, and `--lora-strength` flags are also available through the `convert.py` dispatcher. To verify a generated Dense file, run `python engines/dense.py --verify model.gguf --expect-sha256 HASH` (comparing against [verification.json](profiles/verification.json) applies only to the exact same model revision, folder name, and profile).

## Qwen4-35B-A3B in Strata

The experimental `Dense Mixed · Qwen4` mode takes a prepared `trunk40.gguf` (`UD-IQ4_XS`, 40 layers) from Strata and builds a separate GGUF with dense matrices. Alongside the trunk, keep a `mixed` folder containing the source BF16 matrices from the [official model](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c93e56b88723044caa5fb44d752795e41f7a0cc8):

```powershell
python engines/qwen4_source.py "C:\models\qwen4\mixed"
python convert.py "C:\models\qwen4\trunk40.gguf" --mode q4dense --output "C:\models\qwen4\dense-mixed-v1.gguf"
```

The downloader fetches only the byte ranges of the 121 required matrices (`1,730,150,400` bytes) and verifies their checksums. Pass the resulting file to Strata via `--native-dense-gguf` and `--embd-gguf`, leaving `--native` on the original trunk. Details: 10 full-attention layers and the shared expert gate/up projections are quantized to `Q5_K`, input embeddings to `Q6_K`, and the remaining 780 tensors are copied without re-quantization.

## Building from source and tests

Requires PowerShell 7.3+, Git, `uv`, CMake, Ninja, and Visual Studio 2022 Community (C++):

```powershell
pwsh -NoProfile -File .\setup.ps1
.\.venv\Scripts\python.exe studio.py
pwsh -NoProfile -File .\package.ps1
```

Add `-Runtime` to `setup.ps1` for extended methods (or `-Trellis` for TQ). The bundle is written to `dist/SM75 Quant Studio`.

```powershell
.\.venv\Scripts\python.exe -m unittest tests.test_dense tests.test_qwen4 tests.test_studio -v
.\.venv\Scripts\python.exe -m tests.gui_smoke
.\work\runtime\Scripts\python.exe -u tests\check_cuda.py
.\.venv\Scripts\python.exe -m tests.check_bundle "dist\SM75 Quant Studio\SM75 Quant Studio.exe" --cuda
```

## License and third-party components

Project source code is licensed under [Apache-2.0](LICENSE). Dependency terms (`llama.cpp`, `Qt`/`PySide6` LGPLv3/GPLv3, `Strata`, `Agention Gyro`, `sm75-quant-lab`) and dynamically replaceable libraries inside `_internal` are documented in [NOTICE.md](NOTICE.md) and `licenses/`.

## Companion repositories

- [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab) - benchmark measurements on RTX 2070 Super and cloud T4/L4 (including direct `Qwen3-VL` `BF16`/`FP32 -> INT8` comparisons, 6 VAEs, and baked 4-step `W4A4`).
- [ComfyUI-Krea2-SM75](https://github.com/Lotargo/ComfyUI-Krea2-SM75) - RGB-identical runtime CUDA acceleration for Krea 2 on NVIDIA Turing (SM75).
- [sm75-llm-lab](https://github.com/Lotargo/sm75-llm-lab) - archive of `Qwen3`/`Qwen4` experiments and `krea2-fast-sm75` scripts.

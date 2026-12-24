# SM75 Quant Studio

[Русский](README.md) · **English** · [Validation](VALIDATION.md) · [Apache-2.0](LICENSE) · [Notices](NOTICE.md) · [Benchmarks](https://github.com/Lotargo/sm75-quant-lab)

Local Windows x64 GUI and CLI model converter built for **8 GiB NVIDIA Turing (SM75)** and compatible `llama.cpp` / `ComfyUI` runtimes.

Drop a Hugging Face folder, `.safetensors`, or `.gguf` file into the window (or onto the EXE), pick a compatible quantization method, and confirm the output path. Architecture detection inspects configs, headers, and tensor layouts rather than filenames.

![Application window](studio.png)

## Highlights

- **Verified atomic output:** every conversion writes to a staged file, verifies header metadata, dtypes/shapes, and full `SHA-256`, and saves a JSON sidecar report without overwriting existing files.
- **Direct conversion without chained rounding:**
  - `Qwen3-VL 4B`: accepts `BF16`, `FP32`, and `FP8 scaled` inputs -> native `INT8 ConvRot` (`model.language_model.* -> model.*` normalization, 252 language matrices). Optional `--keep-f32-embed` preserves `embed_tokens` and non-visual norms in `F32` and stores the vision tower in `BF16`. `W4A4` is intentionally blocked on `Qwen3-VL` (`23.74%` weight error, `53.36%` 7-block conditioning error, `95.72%` on tap 5).
  - `Krea 2` and `WAN 2.2`: optional `--bake-lora` and `--lora-strength` stream-merge a ComfyUI LoRA (`lora_down`/`lora_up`, `.alpha` tensors and `alpha`/`rank` metadata) in `FP32` directly before `W4A4` / `INT8 ConvRot` quantization, avoiding runtime `lowvram` LoRA patches.
- **Built-in guardrails:** experimental routes are flagged explicitly; unsupported schemas and double-quantizing regular GGUFs are rejected.

## Supported conversions

| Input | Output | Notes |
|---|---|---|
| `Qwen4-35B-A3B` (`trunk40 UD-IQ4_XS`) | Dense Mixed for Strata | Requires prepared BF16 folder (`engines/qwen4_source.py`) |
| Dense `Qwen3` (HF or GGUF) | Dense Mixed GGUF | `BF16`, `F16`, or `F32` |
| Dense `Qwen3` or `Gemma 4` | `Q5_K_M` or `Q8_0` GGUF | Standard `llama.cpp` profiles |
| `Gemma 4` with vision (HF) | `BF16` projector (`mmproj`) | Full `Gemma 4 31B` not yet verified |
| `Qwen3-4B` / `Instruct-2507` | `INT8 CR`, `W4A4 CR` (`safetensors`) | Verified BF16 SHA-256; `W4A4` passed `1/12` on Instruct |
| `Krea 2` (256 linear matrices) | `INT8 CR`, `W4A4 CR` (`safetensors`) | `BF16`/`FP16`/`F32`/`scaled FP8` (224 scales); optional `--bake-lora` |
| `WAN 2.2 TI2V 5B` (306 matrices) | `INT8 CR` (`safetensors`) | Standalone diffusion weights |
| `Qwen3-VL 4B` (`BF16`, `FP32`, `FP8 scaled`) | `INT8 CR` (`safetensors`) | 252 language matrices; `--keep-f32-embed`; `W4A4` blocked |
| ComfyUI GGUF (`Q8_CR`) | Native `INT8` (`safetensors`) | Lossless repack |
| `Qwen3-4B` / `Instruct-2507` | Experimental `TQ6/7` | Requires compatible loaders and CUDA build |

## Quick CLI examples

```powershell
# Inspect model compatibility without writing output
.\.venv\Scripts\python.exe convert.py "F:\models\Qwen3-4B-Instruct-2507"

# Convert Qwen3-VL 4B FP32 directly to INT8 ConvRot keeping F32 embeddings and norms
.\work\runtime\Scripts\python.exe engines\convert_encoder.py qwen3vl_fp32.safetensors qwen3vl-INT8.safetensors --keep-f32-embed

# Stream-merge a ComfyUI LoRA in FP32 and quantize Krea 2 to W4A4 ConvRot
.\work\runtime\Scripts\python.exe engines\quantize.py moody_bf16.safetensors moody-4step-W4A4.safetensors --architecture krea2 --format w4a4 --bake-lora krea2_turbo_4step_comfyui.safetensors --lora-strength 1.0 --device cuda
```

See the full Russian guide in [README.md](README.md) for Windows release setup, optional CUDA runtime installation (`setup.ps1 -OnlyRuntime`), `Qwen4-35B-A3B` overlay usage, and build instructions.

## License

Project code is licensed under [Apache-2.0](LICENSE). Third-party notices (`llama.cpp`, `Qt`/`PySide6` LGPLv3/GPLv3, `Strata`, `Agention Gyro`, `sm75-quant-lab`) live in [NOTICE.md](NOTICE.md) and `licenses/`. Benchmark methodology and evidence are published in [sm75-quant-lab](https://github.com/Lotargo/sm75-quant-lab).

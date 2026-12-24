# Attribution

**English** · [Русский](https://github.com/Lotargo/sm75-quant-lab/blob/main/NOTICE.ru.md) · [Home](https://github.com/Lotargo/sm75-quant-lab/blob/main/README.md)

SM75 Quant Lab developed the direct source-checkpoint conversion tools, reconstruction and payload verification, and the additional CUDA specializations. The converter uses ConvRot primitives from comfy-kitchen. The CUDA specializations use PyTorch's Memory Efficient Attention templates and NVIDIA CUTLASS. Download these separate upstream dependencies at their specified versions. No upstream template or model weight is vendored.

- [PyTorch](https://github.com/pytorch/pytorch/tree/cf30153c4c131c8164ee7798e5022d810682e2cb) (BSD-3-Clause)
- [NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass/tree/da5e086dab31d63815acafdac9a9c5893b1c69e2) (BSD-3-Clause)
- [ComfyUI](https://github.com/Comfy-Org/ComfyUI) provides standard model loading, caching/offloading and graph execution. [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen) supplies the ConvRot primitives and native operators used by our converter and runtime.
- [ComfyUI Turing Utils](https://github.com/wjie98/comfyui-turing-utils/blob/0b5218fb38ea533bff02658c267ca69273e0cec2/README.md) is the independent implementation evaluated in the [fixed-weight comparison](https://github.com/Lotargo/ComfyUI-Krea2-SM75/blob/main/benchmarks/comparison.md).
- [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) (City96, Apache-2.0). The Q8_CR converter and ConvRot layout conventions are its upstream implementation. The local repacking utility was written for experiments using that format.
- Krea 2, Moody Krea 2 Mix, BackTo2K, WAN 2.2, Juggernaut XL, Qwen3-VL and all LoRA mentioned in reports remain the work of their respective authors. Obtain models under their own licenses. This repository contains no third-party weights, model-derived tensors or downloadable checkpoints.

The repository license covers the original lab tools and source code in this repository. External dependencies retain their respective licenses.

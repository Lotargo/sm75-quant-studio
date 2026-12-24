"""Model identification from bounded headers. No inference or checkpoint code."""

import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from engines import dense as d

QWEN3VL_LINEAR = re.compile(
    r"model\.layers\.\d+\.(?:self_attn\.(?:q|k|v|o)_proj|mlp\.(?:gate|up|down)_proj)\.weight"
)

ROOT = (
    Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
)
WORK = ROOT / "work"
PYTHON = WORK / "runtime/Scripts/python.exe"
NATIVE = WORK / "static/bin"
GGML = WORK / "ggml-base.dll"
GGUF = "gguf"
SAFE = "safetensors"


@dataclass(frozen=True)
class Mode:
    title: str
    hint: str
    ext: str = GGUF
    runtime: str = "CPU"
    experimental: bool = False


MODES = {
    "q4dense": Mode(
        "Dense Mixed · Qwen4",
        "Для Strata · Оставьте исходный GGUF и папку mixed рядом",
        experimental=True,
    ),
    "dense": Mode("Dense Mixed", "Q5_K · Q6_K · Q8_0 · F32   /   Профиль Qwen3 v1"),
    "q5_k_m": Mode("Q5_K_M", "Стандартный профиль llama.cpp для текста"),
    "q8_0": Mode("Q8_0", "Восьмибитные веса для llama.cpp"),
    "int8": Mode(
        "INT8 ConvRot", "Вращение весов и масштаб для каждой строки", SAFE, "CUDA"
    ),
    "w4a4": Mode(
        "W4A4 ConvRot",
        "4 бита для весов и активаций. Проверьте качество.",
        SAFE,
        "CUDA",
        True,
    ),
    "encoder": Mode(
        "INT8 ConvRot",
        "Текстовый энкодер (BF16 / FP32 / FP8). Зрение сохраняется.",
        SAFE,
    ),
    "repack": Mode(
        "Перепаковка Q8_CR", "Перенос кодов и масштабов без переквантования", SAFE
    ),
    "tqcr": Mode(
        "TQ6/7 + INT8 CR",
        "FFN в TQ6/7, attention в INT8 CR. Специальный загрузчик.",
        SAFE,
        "CUDA",
        True,
    ),
    "tq": Mode(
        "TQ6/7 GGUF",
        "FFN в TQ6/7. Нужен совместимый форк llama.cpp.",
        GGUF,
        "CUDA",
        True,
    ),
    "mmproj": Mode(
        "Проектор BF16", "Отдельный проектор Gemma для мультимодального ввода", GGUF
    ),
}


@dataclass
class Model:
    path: Path
    arch: str
    title: str
    kind: str
    count: int
    size: int
    modes: list
    scaled: bool = False
    exact: int = 0
    note: str = ""

    def output(self, key):
        name = self.path.name if self.path.is_dir() else self.path.stem
        suffix = {
            "int8": "INT8-CR",
            "w4a4": "W4A4-CR",
            "encoder": "INT8-CR",
            "repack": "native-INT8",
            "tqcr": "TQ67-CR",
            "tq": "TQ67",
        }.get(key, key)
        return self.path.with_name(f"{name}-{suffix}.{MODES[key].ext}")


def check(value, msg):
    if not value:
        raise ValueError(msg)


def safefile(path):
    with path.open("rb") as f:
        n = d.num(f, "Q")
        h = json.loads(d.exact(f, n), object_pairs_hook=d.unique)
    h.pop("__metadata__", None)
    pos = 0
    for v in sorted(h.values(), key=lambda x: x["data_offsets"]):
        a, b = v["data_offsets"]
        check(
            a == pos and b >= a and all(type(x) == int and x > 0 for x in v["shape"]),
            "Повреждён заголовок safetensors",
        )
        pos = b
    check(
        h and n + 8 + pos == path.stat().st_size,
        "Размер файла не совпадает с заголовком",
    )
    return h


def raw_model(p):
    data = safefile(p)
    h = {k.removeprefix("model.diffusion_model."): v for k, v in data.items()}
    check(
        len(data) == len(h)
        and len({k.startswith("model.diffusion_model.") for k in data}) == 1,
        "Нужен отдельный файл весов без дополнительных компонентов",
    )

    def shape(k):
        return h.get(k, {}).get("shape")

    def model(arch, title, modes, scaled=False, note=""):
        return Model(
            p,
            arch,
            title,
            "Safetensors",
            len(h),
            p.stat().st_size,
            modes,
            scaled,
            note=note,
        )

    meta = [k for k in h if k.endswith(".comfy_quant")]
    floats = all(
        v["dtype"] in {"BF16", "F16", "F32", "F8_E4M3", "F8_E5M2"} for v in h.values()
    )
    if shape("blocks.0.attn.wq.weight") and shape(
        "txtfusion.refiner_blocks.0.attn.wq.weight"
    ):
        mat = [
            k
            for k in h
            if k.startswith(("blocks.", "txtfusion."))
            and k.endswith(
                (
                    ".attn.wq.weight",
                    ".attn.wk.weight",
                    ".attn.wv.weight",
                    ".attn.wo.weight",
                    ".attn.gate.weight",
                    ".mlp.down.weight",
                    ".mlp.gate.weight",
                    ".mlp.up.weight",
                )
            )
            and len(shape(k)) == 2
        ]
        scaled = (
            len(meta) == 224 and sum(h[k]["dtype"] == "F8_E4M3" for k in mat) == 224
        )
        valid = len(mat) == 256 and (scaled or (floats and not meta))
        return model(
            "krea2",
            "Krea 2" + (" · FP8 scaled" if scaled else ""),
            ["int8", "w4a4"] if valid else [],
            scaled,
        )
    if shape("blocks.0.self_attn.q.weight") and shape("blocks.0.cross_attn.k.weight"):
        valid = (
            shape("blocks.0.self_attn.q.weight") == [3072, 3072]
            and sum(k.endswith(".weight") and len(shape(k)) == 2 for k in h) == 306
            and floats
            and not meta
        )
        return model(
            "wan", "WAN 2.2 · 5B" if valid else "WAN", ["int8"] if valid else []
        )
    vl_h = {k.replace("model.language_model.", "model."): v for k, v in h.items()}
    if any("visual." in k or "vision." in k for k in vl_h) and vl_h.get(
        "model.embed_tokens.weight", {}
    ).get("shape"):
        embed_shape = vl_h["model.embed_tokens.weight"]["shape"]
        width = embed_shape[-1]
        vl_meta = [k for k in vl_h if k.endswith(".comfy_quant")]
        ok_fp8 = (
            embed_shape == [151936, 2560]
            and len(vl_meta) == 252
            and all(
                k.startswith("model.layers.")
                and vl_h.get(k.removesuffix("comfy_quant") + "weight", {}).get("dtype")
                == "F8_E4M3"
                for k in vl_meta
            )
        )
        vl_lin = [
            k
            for k, v in vl_h.items()
            if QWEN3VL_LINEAR.fullmatch(k)
            and v["dtype"] in {"BF16", "F16", "F32"}
            and len(v["shape"]) == 2
            and v["shape"][1] % 256 == 0
        ]
        ok_direct = (
            embed_shape == [151936, 2560]
            and not vl_meta
            and len(vl_lin) == 252
            and all(v["dtype"] in {"BF16", "F16", "F32"} for v in vl_h.values())
        )
        ok = ok_fp8 or ok_direct
        suffix = ""
        if ok_fp8:
            suffix = " · FP8 scaled"
        elif ok_direct:
            dtypes = sorted({vl_h[k]["dtype"] for k in vl_lin})
            suffix = f" · {'/'.join(dtypes)}"
        return model(
            "vl",
            "Qwen3-VL · " + {2560: "4B", 4096: "8B"}.get(width, "энкодер") + suffix,
            ["encoder"] if ok else [],
            scaled=ok_fp8,
            note=""
            if ok
            else "Профиль энкодера рассчитан на Qwen3-VL 4B (BF16, FP32 или FP8 scaled).",
        )
    if "model.layers.0.self_attn.q_proj.weight" in h:
        return model(
            "llm",
            "Текстовая модель",
            [],
            note="Нужна полная папка исходной модели с config.json и токенизатором.",
        )
    raise ValueError(
        "Неизвестная структура safetensors. Нужны веса поддерживаемой модели."
    )


def dense_size(meta, ts):
    profile = d.load(d.PROFILE)
    rows, size = d.plan(meta, ts, profile)
    return len(d.header(meta, rows, profile)) + size


def gguf_model(p):
    meta, ts = d.read_gguf(p, inspect_only=True)
    arch = d.value(meta["general.architecture"])

    def model(title, modes, **kwargs):
        return Model(p, arch, title, "GGUF", len(ts), p.stat().st_size, modes, **kwargs)

    if any(k.startswith("comfy.gguf.quant.") for k in meta):
        return model(arch + " · Comfy Q8_CR", ["repack"])
    if arch == "qwen4exp":
        from engines.qwen4_dense import header_size, layout

        try:
            rows, size = layout(meta, ts)
        except (KeyError, ValueError):
            return model(
                "Qwen4",
                [],
                note="Для Dense Mixed нужен подготовленный trunk40 UD-IQ4_XS.",
            )
        return model(
            "Qwen4-35B-A3B · MoE", ["q4dense"], exact=header_size(meta, rows) + size
        )
    name = {"gemma4": "Gemma 4", "qwen3": "Qwen3"}.get(arch, arch)
    if any(t[2] not in (0, 1, 30) for t in ts):
        return model(
            name, [], note="Веса уже квантованы. Выберите исходник BF16, F16 или F32."
        )
    if arch == "qwen3":
        return model(
            name, ["dense", "q8_0", "q5_k_m"], exact=dense_size(*d.read_gguf(p))
        )
    if arch == "gemma4":
        return model(name, ["q5_k_m", "q8_0"])
    return model(name, [], note="Для этой архитектуры пока нет профиля.")


def folder(p):
    cfg = d.load(p / "config.json")
    arch = cfg.get("model_type")
    if arch == "qwen3":
        meta, ts = d.read_hf(p)
        total = dense_size(meta, ts)
        files = {t.path for t in ts}
        size = sum(f.stat().st_size for f in files)
        modes = ["dense", "q8_0", "q5_k_m"]
        is4 = (
            cfg["hidden_size"] == 2560
            and cfg["num_hidden_layers"] == 36
            and cfg["intermediate_size"] == 9728
            and len(ts) == 398
            and all(t.dtype == "BF16" for t in ts)
        )
        shards = d.load(ROOT / "profiles/verification.json")["shards"]
        instruct = {f.name: f.stat().st_size for f in files} == {
            v["file"]: v["bytes"] for v in shards
        }
        if is4 and (
            instruct or (len(files) == 1 and (p / "model.safetensors") in files)
        ):
            modes[1:1] = ["int8", "w4a4"]
            modes.append("tq" if instruct else "tqcr")
        title = (
            "Qwen3" + (" · 4B" if is4 else "") + (" Instruct 2507" if instruct else "")
        )
        return Model(p, arch, title, "Hugging Face", len(ts), size, modes, exact=total)
    if arch in ("gemma4", "gemma4_text") and set(cfg.get("architectures", [])) & {
        "Gemma4ForConditionalGeneration",
        "Gemma4ForCausalLM",
    }:
        idx = p / "model.safetensors.index.json"
        mapping = d.load(idx)["weight_map"] if idx.is_file() else None
        files = set(mapping.values()) if mapping else {"model.safetensors"}
        keys = set()
        for f in files:
            check(
                Path(f).name == f and f.endswith(".safetensors"), "Некорректный индекс"
            )
            h = safefile(p / f)
            check(
                not keys.intersection(h)
                and (not mapping or all(mapping.get(k) == f for k in h)),
                "Неверный индекс частей",
            )
            check(
                not cfg.get("quantization_config")
                and all(x["dtype"] in d.RAW for x in h.values()),
                "Нужна исходная Gemma 4 без квантования",
            )
            keys.update(h)
        check(
            (not mapping or keys == set(mapping))
            and any("embed_tokens.weight" in k for k in keys),
            "Проверьте файлы Gemma 4",
        )
        check(
            (p / "tokenizer.json").is_file() or (p / "tokenizer.model").is_file(),
            "Отсутствует токенизатор",
        )
        modes = ["q5_k_m", "q8_0"]
        if cfg.get("vision_config") and any("vision" in k for k in keys):
            modes.append("mmproj")
        return Model(
            p,
            "gemma4",
            "Gemma 4",
            "Hugging Face",
            len(keys),
            sum((p / f).stat().st_size for f in files),
            modes,
        )
    raise ValueError(f"Нет совместимого конвертера для {arch or 'этой архитектуры'}.")


def inspect(path):
    p = Path(path).expanduser().resolve(strict=True)
    if p.is_file() and p.suffix.lower() == ".gguf":
        return gguf_model(p)
    if p.is_dir():
        if (p / "config.json").is_file() and (
            (p / "model.safetensors").is_file()
            or (p / "model.safetensors.index.json").is_file()
        ):
            return folder(p)
        candidates = [
            f
            for f in p.iterdir()
            if f.suffix.lower() in (".gguf", ".safetensors") and f.is_file()
        ]
        check(
            len(candidates) == 1,
            "В папке нет единственной модели. Выберите конкретный файл или полную папку Hugging Face.",
        )
        return inspect(candidates[0])
    if p.name in ("config.json", "model.safetensors.index.json"):
        return folder(p.parent)
    check(
        p.suffix.lower() == ".safetensors",
        "Поддерживаются GGUF, safetensors и папка Hugging Face.",
    )
    idx = p.parent / "model.safetensors.index.json"
    if (p.parent / "config.json").is_file() and (
        p.name == "model.safetensors"
        or (idx.exists() and p.name in d.load(idx)["weight_map"].values())
    ):
        return folder(p.parent)
    m = raw_model(p)
    if not m.modes and not m.note:
        m.note = (
            "Уже квантованные веса или несовместимая версия. Выберите исходную модель."
        )
    return m

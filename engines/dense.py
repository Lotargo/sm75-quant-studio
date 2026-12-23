"""Offline Qwen3 dense converter. Python 3.11+ standard library and llama.cpp ggml-base."""

import argparse
import ctypes as C
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import sys
import tempfile
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

HERE = (
    Path(sys.executable if getattr(sys, "frozen", False) else __file__).resolve().parent
)
PROFILE = (
    HERE if getattr(sys, "frozen", False) else HERE.parent
) / "profiles/qwen3-dense-v1.json"
# ggml type ID, row block width, bytes per block
TYPES = {
    "F32": (0, 1, 4),
    "F16": (1, 1, 2),
    "BF16": (30, 1, 2),
    "Q5_K": (13, 256, 176),
    "Q6_K": (14, 256, 210),
    "Q8_0": (8, 32, 34),
}
RAW = {"BF16", "F16", "F32"}
FORMATS = "BbHhIif?xxQqd"
LIMIT = 128 * 1024**2


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "Duplicate JSON key")
    return obj


def load(path):
    require(path.stat().st_size <= LIMIT, f"Oversized JSON: {path.name}")
    return json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def exact(f, n):
    require(0 <= n <= LIMIT, "Invalid read size")
    data = f.read(n)
    require(len(data) == n, "Truncated input")
    return data


def pack(fmt, *values):
    return struct.pack("<" + fmt, *values)


def num(f, fmt):
    return struct.unpack("<" + fmt, exact(f, struct.calcsize("<" + fmt)))[0]


def align(size, a=32):
    return (size + a - 1) // a * a


def string(s):
    data = s.encode()
    return pack("Q", len(data)) + data


def read_string(f):
    return exact(f, num(f, "Q")).decode()


def field(t, v):
    if t == 8:
        return pack("I", 8) + string(v)
    if t == 9:
        item, seq = v
        data = (
            b"".join(map(string, seq))
            if item == 8
            else pack(str(len(seq)) + FORMATS[item], *seq)
        )
        return pack("IIQ", 9, item, len(seq)) + data
    return pack("I" + FORMATS[t], t, v)


def value(raw):
    t = struct.unpack_from("<I", raw)[0]
    if t == 8:
        return raw[12:].decode()
    require(t < len(FORMATS) and t != 9, "Expected scalar metadata")
    return struct.unpack("<" + FORMATS[t], raw[4:])[0]


@dataclass(frozen=True)
class Tensor:
    name: str
    dims: tuple
    dtype: str
    path: Path
    offset: int

    @property
    def width(self):
        return self.dims[0]

    def size(self, dtype=None):
        _, block, n = TYPES[dtype or self.dtype]
        require(
            self.width % block == 0,
            f"{self.name}: {self.width} not divisible by {block} for {dtype or self.dtype}",
        )
        return math.prod(self.dims) // block * n


def read_gguf(path, *, inspect_only=False):
    with path.open("rb") as f:
        require(exact(f, 8) == b"GGUF\x03\0\0\0", "Need little-endian GGUF v3")
        count, nkv = num(f, "Q"), num(f, "Q")
        require(0 < count <= 100000 and 0 < nkv < 50000, "Invalid GGUF counts")
        meta = {}
        for _ in range(nkv):
            key = read_string(f)
            require(
                key not in meta and not key.startswith("split."),
                f"Duplicate key or split GGUF: {key}",
            )
            begin = f.tell()
            kind = num(f, "I")
            n = 1
            if kind == 9:
                kind, n = num(f, "I"), num(f, "Q")
            require(
                kind < len(FORMATS) and kind != 9 and n <= 5000000,
                "Unsupported metadata",
            )
            if kind == 8:
                for _ in range(n):
                    size = num(f, "Q")
                    require(size <= LIMIT, "Bad GGUF string")
                    f.seek(size, 1)
            else:
                f.seek(n * struct.calcsize("<" + FORMATS[kind]), 1)
            end = f.tell()
            require(end <= LIMIT, "Oversized GGUF metadata")
            f.seek(begin)
            meta[key] = exact(f, end - begin)
        a = value(meta.get("general.alignment", field(4, 32)))
        require(a == 32, "Only standard 32-byte alignment supported")
        types = {v[0]: k for k, v in TYPES.items()}
        info = []
        for _ in range(count):
            name = read_string(f)
            nd = num(f, "I")
            require(
                1 <= nd <= (5 if inspect_only else 2),
                f"Unsupported rank for {name} (MoE?)",
            )
            dims = tuple(num(f, "Q") for _ in range(nd))
            typ, off = num(f, "I"), num(f, "Q")
            if inspect_only:
                info.append((name, dims, typ, off))
                continue
            require(
                typ in types and off % a == 0,
                f"{name}: unsupported GGML type {typ} or alignment",
            )
            info.append((name, dims, types[typ], off))
        start = align(f.tell())
    if inspect_only:
        size = path.stat().st_size
        require(
            all(0 < math.prod(dims) and start + off < size for _, dims, _, off in info),
            "Truncated GGUF",
        )
        return meta, info
    ts = [Tensor(k, d, t, path, start + o) for k, d, t, o in info]
    validate_ranges(ts)
    return meta, ts


def validate_ranges(ts):
    require(len(ts) == len({t.name for t in ts}) > 0, "Duplicate or empty tensor list")
    ends = {}
    sizes = {p: p.stat().st_size for p in {t.path for t in ts}}
    for t in sorted(ts, key=lambda x: x.offset):
        require(
            t.dtype in TYPES
            and len(t.dims) in (1, 2)
            and all(type(n) is int and 0 < n <= 2000000 for n in t.dims),
            f"Invalid shape/type: {t.name}",
        )
        require(t.offset >= ends.get(t.path, 0), f"Overlapping tensor: {t.name}")
        ends[t.path] = t.offset + t.size()
        require(ends[t.path] <= sizes[t.path], f"Truncated data: {t.name}")


def expected(meta, profile):
    def get(key):
        return value(meta["qwen3." + key])

    require(
        value(meta["general.architecture"]) == profile["architecture"] == "qwen3",
        "Expected dense Qwen3",
    )
    require(
        "tokenizer.ggml.tokens" in meta and "tokenizer.ggml.merges" in meta,
        "Missing tokenizer",
    )
    require(
        not any("expert" in k or k.startswith(("prism.", "agention.")) for k in meta),
        "Unsupported MoE or transformed model",
    )
    n, d, h, kv, m = [
        get(k)
        for k in (
            "block_count",
            "embedding_length",
            "attention.head_count",
            "attention.head_count_kv",
            "feed_forward_length",
        )
    ]
    require(
        all(type(x) is int and x > 0 for x in (n, d, h, kv, m))
        and n <= 1000
        and h % kv == 0,
        "Invalid architecture",
    )
    k = (
        value(meta["qwen3.attention.key_length"])
        if "qwen3.attention.key_length" in meta
        else d // h
    )
    v = (
        value(meta["qwen3.attention.value_length"])
        if "qwen3.attention.value_length" in meta
        else k
    )
    vocab = struct.unpack_from("<Q", meta["tokenizer.ggml.tokens"], 8)[0]
    layout = {
        "token_embd.weight": (d, vocab),
        "output_norm.weight": (d,),
        "output.weight": (d, vocab),
    }
    for i in range(n):
        for role, shape in {
            "attn_q": (d, h * k),
            "attn_k": (d, kv * k),
            "attn_v": (d, kv * v),
            "attn_output": (h * v, d),
            "attn_norm": (d,),
            "attn_q_norm": (k,),
            "attn_k_norm": (k,),
            "ffn_gate": (d, m),
            "ffn_up": (d, m),
            "ffn_down": (m, d),
            "ffn_norm": (d,),
        }.items():
            layout[f"blk.{i}.{role}.weight"] = shape
    require(
        set(profile["types"]) == {key.split(".")[-2] for key in layout},
        "Incomplete or unknown profile role",
    )
    return layout


def plan(meta, ts, profile, verify=False):
    layout = expected(meta, profile)
    names = {t.name for t in ts}
    missing = set(layout) - names - {"output.weight"}
    extra = names - set(layout)
    require(
        not extra and not missing and len(names) == len(ts),
        f"Invalid tensor set. Extra: {sorted(extra)[:3]}, missing: {sorted(missing)[:3]}",
    )

    def order(t):
        m = re.fullmatch(r"blk\.(\d+)\..+", t.name)
        return (int(m[1]) if m else -1, t.name)

    offset = 0
    rows = []
    for t in sorted(ts, key=order):
        require(
            layout[t.name] == t.dims,
            f"Bad dimensions: {t.name} {t.dims} vs {layout[t.name]}",
        )
        dst = profile["types"][t.name.split(".")[-2]]
        require(
            dst in ({"F32"} if len(t.dims) == 1 else {"Q5_K", "Q6_K", "Q8_0"}),
            f"Unsafe type {dst}",
        )
        require(
            t.dtype == dst if verify else t.dtype in RAW,
            f"{t.name}: got {t.dtype}, expected {dst if verify else 'unquantized weights'}",
        )
        rows.append((t, dst, offset))
        offset += align(t.size(dst))
    return rows, offset


def header(meta, rows, profile):
    meta = dict(meta)
    for k in ("general.file_type", "general.quantization_version"):
        meta.pop(k, None)
    meta["general.quantization_version"] = field(4, 2)
    meta["general.file_type"] = field(4, profile["general_file_type"])
    out = io.BytesIO()
    out.write(pack("4sIQQ", b"GGUF", 3, len(rows), len(meta)))
    for k, v in meta.items():
        out.write(string(k) + v)
    for t, kind, offset in rows:
        out.write(
            string(t.name)
            + pack(
                "I" + "Q" * len(t.dims) + "IQ",
                len(t.dims),
                *t.dims,
                TYPES[kind][0],
                offset,
            )
        )
    out.write(bytes(align(out.tell()) - out.tell()))
    return out.getvalue()


ROLES = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "self_attn.q_norm": "attn_q_norm",
    "self_attn.k_norm": "attn_k_norm",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
}


def role_name(key):
    direct = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    }
    if key in direct:
        return direct[key]
    m = re.fullmatch(r"model\.layers\.(\d+)\.(.+)\.weight", key)
    require(m and m[2] in ROLES, f"Not a standard dense Qwen3 tensor: {key}")
    return f"blk.{m[1]}.{ROLES[m[2]]}.weight"


def safetensors(folder):
    idx = folder / "model.safetensors.index.json"
    mapping = load(idx)["weight_map"] if idx.exists() else None
    shards = (
        sorted(set(mapping.values())) if mapping is not None else ["model.safetensors"]
    )
    found = {}
    ts = []
    for name in shards:
        require(
            re.fullmatch(r"[^/\\:]+\.safetensors", name), f"Invalid shard name: {name}"
        )
        path = folder / name
        with path.open("rb") as f:
            config = json.loads(exact(f, num(f, "Q")), object_pairs_hook=unique)
            start = f.tell()
        config.pop("__metadata__", None)
        spans = []
        for key, data in config.items():
            require(key not in found, f"Duplicate shard key: {key}")
            found[key] = name
            begin, end = data["data_offsets"]
            require(
                type(begin) is int and type(end) is int and 0 <= begin < end,
                "Bad safetensors offsets",
            )
            spans.append((begin, end))
            t = Tensor(
                role_name(key),
                tuple(reversed(data["shape"])),
                data["dtype"],
                path,
                start + begin,
            )
            require(
                t.dtype in RAW and len(t.dims) in (1, 2) and end - begin == t.size(),
                f"Bad safetensors type or size: {key}",
            )
            ts.append(t)
        pos = 0
        for begin, end in sorted(spans):
            require(pos == begin, "Noncontiguous safetensors")
            pos = end
        require(pos + start == path.stat().st_size, f"Incorrect shard length: {name}")
    require(mapping is None or mapping == found, "Index does not match model shards")
    validate_ranges(ts)
    return ts


def metadata(folder, c):
    meta = {}

    def add(key, t, x):
        meta[key] = field(t, x)

    add("general.architecture", 8, "qwen3")
    add("general.type", 8, "model")
    gen = folder / "generation_config.json"
    gen = load(gen) if gen.is_file() else {}
    for key, alias, t in [
        ("top_k", "top_k", 5),
        ("top_p", "top_p", 6),
        ("temperature", "temp", 6),
    ]:
        if gen.get(key) is not None:
            add("general.sampling." + alias, t, gen[key])
    m = re.fullmatch(
        r"Qwen3-(\d+(?:\.\d+)?B)(?:-(Instruct|Thinking))?(?:-(\d{4}))?", folder.name
    )
    add("general.name", 8, folder.name.replace("-", " ") if m else folder.name)
    if m:
        if m[3]:
            add("general.version", 8, m[3])
        if m[2]:
            add("general.finetune", 8, m[2])
        add("general.basename", 8, "Qwen3")
        add("general.size_label", 8, m[1])
    for key, hf in [
        ("block_count", "num_hidden_layers"),
        ("context_length", "max_position_embeddings"),
        ("embedding_length", "hidden_size"),
        ("feed_forward_length", "intermediate_size"),
        ("attention.head_count", "num_attention_heads"),
        ("attention.head_count_kv", "num_key_value_heads"),
    ]:
        add("qwen3." + key, 4, c[hf])
    add("qwen3.rope.freq_base", 6, c["rope_theta"])
    add("qwen3.attention.layer_norm_rms_epsilon", 6, c["rms_norm_eps"])
    for k in ("key", "value"):
        add("qwen3.attention." + k + "_length", 4, c["head_dim"])
    tok = load(folder / "tokenizer.json")
    tc = load(folder / "tokenizer_config.json")

    def fingerprint(key):
        return hashlib.sha256(json.dumps(tok[key], sort_keys=True).encode()).hexdigest()

    require(
        tok["model"]["type"] == "BPE"
        and fingerprint("pre_tokenizer")
        == "0b28ecf38f6989dc0b701e582a12941db3d350fa5e5c6dc08691b13ca7599f4e"
        and tok["normalizer"] == {"type": "NFC"},
        "Unsupported tokenizer. Use original llama.cpp HF export and pass an unquantized GGUF.",
    )
    n = c["vocab_size"]
    require(type(n) is int and 0 < n <= 2000000, "Invalid vocab size")
    vocab = [f"[PAD{i}]" for i in range(n)]
    kinds = [5] * n
    for s, i in tok["model"]["vocab"].items():
        require(0 <= i < n and kinds[i] == 5, "Bad vocabulary IDs")
        vocab[i], kinds[i] = s, 1
    for item in tok["added_tokens"]:
        i, s = item["id"], item["content"]
        require(0 <= i < n and (kinds[i] == 5 or vocab[i] == s), "Bad extra token ID")
        vocab[i], kinds[i] = (
            s,
            3 if item["special"] or (s.startswith("<|") and s.endswith("|>")) else 4,
        )
    merges = [" ".join(x) if isinstance(x, list) else x for x in tok["model"]["merges"]]
    add("tokenizer.ggml.model", 8, "gpt2")
    add("tokenizer.ggml.pre", 8, "qwen2")
    add("tokenizer.ggml.tokens", 9, (8, vocab))
    add("tokenizer.ggml.token_type", 9, (5, kinds))
    add("tokenizer.ggml.merges", 9, (8, merges))
    for k, alias in [("eos", "eos"), ("pad", "padding"), ("bos", "bos")]:
        token = tc.get(k + "_token")
        if isinstance(token, dict):
            token = token["content"]
        if token is not None:
            idx = vocab.index(token)
        else:
            idx = c.get(k + "_token_id")
        if idx is not None:
            require(
                type(idx) is int and 0 <= idx < n and kinds[idx] != 5,
                "Bad " + k + " token",
            )
            add("tokenizer.ggml." + alias + "_token_id", 4, idx)
    for k in ("bos", "eos"):
        add(
            "tokenizer.ggml.add_" + k + "_token",
            7,
            tc.get("add_" + k + "_token", False),
        )
    template = folder / "chat_template.jinja"
    chat = (
        template.read_bytes().decode()
        if template.is_file()
        else tc.get("chat_template")
    )
    if chat:
        require(isinstance(chat, str), "Unsupported multi-template tokenizer")
        add("tokenizer.chat_template", 8, chat)
    add("tokenizer.ggml.normalizer.nfc", 7, True)
    add("tokenizer.ggml.clean_spaces", 7, tc.get("clean_up_tokenization_spaces", False))
    return meta


def read_hf(folder):
    c = load(folder / "config.json")
    require(
        c["model_type"] == "qwen3"
        and c["architectures"] == ["Qwen3ForCausalLM"]
        and not any(
            c.get(k)
            for k in (
                "quantization_config",
                "rope_scaling",
                "rope_parameters",
                "use_sliding_window",
                "attention_bias",
                "num_experts",
                "mlp_bias",
            )
        )
        and c["hidden_act"] == "silu",
        "Need unquantized, standard dense Qwen3ForCausalLM. Use GGUF for other tokenizer or RoPE settings.",
    )
    ts = safetensors(folder)
    require(
        any(t.name == "output.weight" for t in ts) != c["tie_word_embeddings"],
        "Mismatched tied embeddings",
    )
    return metadata(folder, c), ts


class Backend:
    def __init__(self, path):
        self.lib = C.CDLL(str(path.resolve()))
        p = C.c_void_p
        n = C.c_int64
        self.quant = self.lib.ggml_quantize_chunk
        self.quant.argtypes = [C.c_int, p, p, n, n, n, p]
        self.quant.restype = C.c_size_t
        self.check = self.lib.ggml_validate_row_data
        self.check.argtypes = [C.c_int, p, C.c_size_t]
        self.check.restype = C.c_bool
        self.width = self.lib.ggml_row_size
        self.width.argtypes = [C.c_int, n]
        self.width.restype = C.c_size_t
        for kind in ["bf16", "fp16"]:
            f = getattr(self.lib, "ggml_" + kind + "_to_fp32_row")
            f.argtypes = [p, p, n]
            f.restype = None
        for code, block, size in TYPES.values():
            require(self.width(code, block) == size, "Incompatible GGML library")

    def encode(self, src, dst, w, rows, raw):
        n = w * rows
        require(self.check(TYPES[src][0], raw, len(raw)), "NaN or invalid source data")
        x = raw
        if src != "F32":
            x = C.create_string_buffer(4 * n)
            convert = (
                self.lib.ggml_bf16_to_fp32_row
                if src == "BF16"
                else self.lib.ggml_fp16_to_fp32_row
            )
            convert(raw, x, n)
        if dst == "F32":
            return x if isinstance(x, bytes) else x.raw
        code, block, size = TYPES[dst]
        out = C.create_string_buffer(n // block * size)
        actual = self.quant(code, x, out, 0, rows, w, None)
        require(
            actual == len(out) and self.check(code, out, actual), f"Invalid {dst} block"
        )
        return out.raw


def convert_file(path, head, rows, backend, threads):
    start = time.monotonic()
    with path.open("xb") as out, ThreadPoolExecutor(threads) as pool:
        out.write(head)
        written = len(head)
        for i, (t, dst, offset) in enumerate(rows, 1):
            require(written == len(head) + offset, "Unaligned output")
            remaining = math.prod(t.dims) // t.width
            chunk = max(1, 262144 // t.width)
            pending = deque()
            with t.path.open("rb") as f:
                f.seek(t.offset)
                while remaining or pending:
                    while remaining and len(pending) < 2 * threads:
                        count = min(remaining, chunk)
                        raw = exact(f, count * t.width * TYPES[t.dtype][2])
                        pending.append(
                            pool.submit(
                                backend.encode, t.dtype, dst, t.width, count, raw
                            )
                        )
                        remaining -= count
                    result = pending.popleft().result()
                    out.write(result)
                    written += len(result)
            require(
                written == len(head) + offset + t.size(dst),
                f"Wrong length for {t.name}",
            )
            out.write(bytes(align(written) - written))
            written = align(written)
            if i == 2 or i % 11 == 0 or i == len(rows):
                print(
                    f"{i}/{len(rows)}  {t.name}  {dst}  {time.monotonic() - start:.1f}s",
                    flush=True,
                )
        out.flush()
        os.fsync(out.fileno())


def validate_file(path, profile):
    meta, ts = read_gguf(path)
    rows, size = plan(meta, ts, profile, True)
    h = header(meta, rows, profile)
    require(path.stat().st_size == len(h) + size, "Unexpected GGUF size")
    with path.open("rb") as f:
        require(exact(f, len(h)) == h, "Header or tensor offsets do not match profile")
    return rows


def default_lib():
    name = "ggml-base.dll" if os.name == "nt" else "libggml-base.so"
    candidates = [HERE / name, HERE.parent / "work" / name]
    return next((p for p in candidates if p.exists()), candidates[0])


def main(argv=None):
    cli = argparse.ArgumentParser(
        description="Dense Qwen3 to mixed GGUF, local CPU. Drag a model folder or full-precision GGUF onto the Windows launcher."
    )
    cli.add_argument("source", type=Path, help="Local HF folder or GGUF file")
    cli.add_argument(
        "output", nargs="?", type=Path, help="New .gguf file (default: next to source)"
    )
    cli.add_argument("--threads", type=int, default=min(6, os.cpu_count() or 1))
    cli.add_argument(
        "--lib", type=Path, default=default_lib(), help="llama.cpp ggml-base DLL or .so"
    )
    cli.add_argument("--profile", type=Path, default=PROFILE)
    cli.add_argument("--expect-sha256", help="Require this output SHA-256")
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--plan",
        action="store_true",
        help="Validate input and predict size without writing",
    )
    modes.add_argument(
        "--verify",
        action="store_true",
        help="Check a converted file against the profile and hash",
    )
    a = cli.parse_args(argv)
    require(
        sys.byteorder == "little" and struct.calcsize("P") == 8,
        "64-bit little-endian host required",
    )
    require(1 <= a.threads <= 32, "Expected 1..32 workers")
    src = a.source.resolve(strict=True)
    profile = load(a.profile)
    require(
        isinstance(profile, dict)
        and isinstance(profile.get("types"), dict)
        and profile.get("name")
        and profile.get("general_file_type") == 16,
        "Invalid profile",
    )
    start = time.monotonic()
    if a.expect_sha256:
        require(re.fullmatch(r"[a-fA-F0-9]{64}", a.expect_sha256), "Invalid SHA-256")

    def check_hash(path):
        actual = sha(path)
        print("SHA-256", actual, flush=True)
        if a.expect_sha256:
            require(actual == a.expect_sha256.lower(), "SHA-256 mismatch")
        return actual

    if a.verify:
        require(not a.output, "--verify only accepts a source")
        rows = validate_file(src, profile)
        print(profile["name"], dict(Counter(dst for t, dst, o in rows)))
        check_hash(src)
        print("OK")
        return
    if src.suffix.lower() == ".safetensors" and src.is_file():
        idx = src.parent / "model.safetensors.index.json"
        valid = (
            set(load(idx)["weight_map"].values())
            if idx.exists()
            else {"model.safetensors"}
        )
        require(
            src.name in valid,
            "Choose model.safetensors, a listed shard or its model directory",
        )
        src = src.parent
    stem = src.name if src.is_dir() else src.stem
    dst = (a.output or src.with_name(stem + "-dense.gguf")).absolute()
    report = dst.with_suffix(".json")
    require(dst.suffix.lower() == ".gguf", "Use a .gguf target")
    require(dst.resolve() != src, "Source and destination are identical")
    if not a.plan:
        for path in (dst, report):
            require(
                not path.exists() and not path.is_symlink(), f"Already exists: {path}"
            )
    meta, ts = read_hf(src) if src.is_dir() else read_gguf(src)
    rows, size = plan(meta, ts, profile)
    head = header(meta, rows, profile)
    total = len(head) + size
    counts = dict(Counter(kind for t, kind, o in rows))
    print(profile["name"], len(ts), "tensors", counts, flush=True)
    print(f"Output: {dst} ({total:,} bytes, {total / 2**30:.3f} GiB)", flush=True)
    if a.plan:
        return
    backend = Backend(a.lib)
    dst.parent.mkdir(parents=True, exist_ok=True)
    require(
        shutil.disk_usage(dst.parent).free >= total + 1024**2, "Insufficient free space"
    )
    sources = {t.path for t in ts}
    if src.is_dir():
        sources.update(
            f
            for f in src.iterdir()
            if f.name
            in (
                "config.json",
                "model.safetensors.index.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "chat_template.jinja",
                "generation_config.json",
            )
        )

    def stamp():
        return {
            f.name: (f.stat().st_size, f.stat().st_mtime_ns) for f in sorted(sources)
        }

    before = stamp()
    with tempfile.TemporaryDirectory(prefix=".dense-", dir=dst.parent) as tmp:
        target = Path(tmp) / "converted.gguf"
        convert_file(target, head, rows, backend, a.threads)
        require(stamp() == before, "Source was modified during conversion")
        validate_file(target, profile)
        with target.open("rb") as f:
            require(exact(f, len(head)) == head, "Metadata changed during write")
        digest = check_hash(target)
        record = {
            "profile": profile,
            "input": src.name,
            "inputs_bytes": {k: v[0] for k, v in before.items()},
            "library_sha256": sha(a.lib),
            "threads": a.threads,
            "output": dst.name,
            "bytes": total,
            "sha256": digest,
            "counts": counts,
            "seconds": round(time.monotonic() - start, 2),
            "tensors": [
                {
                    "name": t.name,
                    "in": t.dtype,
                    "out": kind,
                    "ggml_dims": t.dims,
                    "bytes": t.size(kind),
                }
                for t, kind, o in rows
            ],
        }
        side = Path(tmp) / "manifest.json"
        side.write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        publish(side, report)
        try:
            publish(target, dst)
        except BaseException:
            report.unlink(missing_ok=True)
            raise
    print(f"OK in {record['seconds']} s. Manifest: {report}")


def publish(temp, dst):
    # Windows rename and POSIX hardlink both fail on an existing destination.
    if os.name == "nt":
        temp.rename(dst)
    else:
        os.link(temp, dst)


def interactive():
    if (
        os.name != "nt"
        or not getattr(sys, "frozen", False)
        or not sys.stdin
        or not sys.stdin.isatty()
        or not sys.stdout.isatty()
    ):
        return False
    ids = (C.c_ulong * 2)()
    return C.windll.kernel32.GetConsoleProcessList(ids, 2) == 1


if __name__ == "__main__":
    pause = interactive()
    try:
        if pause and len(sys.argv) == 1:
            print("Dense GGUF | Qwen3 | Q5_K + Q6_K + Q8_0")
            print(
                "Перетащите папку модели, её safetensors или исходный GGUF в это окно."
            )
            path = input("Путь к модели > ").strip().strip('"')
            if not path:
                sys.exit(0)
            main([path])
        else:
            main()
    except (
        ValueError,
        TypeError,
        KeyError,
        IndexError,
        OSError,
        AttributeError,
        struct.error,
        OverflowError,
    ) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    finally:
        if pause:
            input("Нажмите Enter, чтобы закрыть окно.")

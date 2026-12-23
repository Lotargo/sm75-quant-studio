"""Small, deterministic fixtures. No network or model download."""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from engines import dense as d

LIB = Path(os.environ["DENSE_GGML"]) if "DENSE_GGML" in os.environ else d.default_lib()


def tiny(path, dtype="BF16", untied=True):
    meta = {
        "general.architecture": d.field(8, "qwen3"),
        "qwen3.block_count": d.field(4, 1),
        "qwen3.embedding_length": d.field(4, 256),
        "qwen3.attention.head_count": d.field(4, 2),
        "qwen3.attention.head_count_kv": d.field(4, 1),
        "qwen3.feed_forward_length": d.field(4, 512),
        "tokenizer.ggml.tokens": d.field(9, (8, ["a", "b", "c"])),
        "tokenizer.ggml.merges": d.field(9, (8, ["a b"])),
        "tokenizer.chat_template": d.field(8, "test template"),
    }
    p = d.load(d.PROFILE)
    layout = d.expected(meta, p)
    if not untied:
        layout.pop("output.weight")
    rows = []
    data = bytearray()
    for name, dims in layout.items():
        t = d.Tensor(name, dims, dtype, path, 0)
        rows.append((t, dtype, len(data)))
        val = {"F32": b"\0\0\x80?", "F16": b"\0<", "BF16": b"\x80?"}[dtype]
        data.extend(val * (t.size() // len(val)))
        data.extend(bytes(d.align(len(data)) - len(data)))
    path.write_bytes(d.header(meta, rows, p) + data)


class Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "исходник с пробелами.gguf"
        self.dst = self.root / "out.gguf"
        tiny(self.src)

    def cli(self, *args):
        with redirect_stdout(io.StringIO()):
            d.main([str(a) for a in args] + ["--lib", str(LIB)])

    def test_plan_without_writes(self):
        self.cli(self.src, self.dst, "--plan")
        self.assertFalse(self.dst.exists())

    def test_existing(self):
        for f in [self.dst, self.dst.with_suffix(".json")]:
            f.write_bytes(b"keep")
            with self.assertRaises(ValueError):
                self.cli(self.src, self.dst)
            self.assertEqual(f.read_bytes(), b"keep")
            f.unlink()
        with self.assertRaises(ValueError):
            self.cli(self.src, self.src)

    def test_truncation(self):
        self.src.write_bytes(self.src.read_bytes()[:-256])
        with self.assertRaises(ValueError):
            self.cli(self.src, "--plan")

    def test_non_dense(self):
        (self.root / "config.json").write_text('{"model_type":"qwen3_moe"}')
        with self.assertRaisesRegex(ValueError, "dense"):
            self.cli(self.root, "--plan")

    def test_bad_shard(self):
        (self.root / "model.safetensors.index.json").write_text(
            '{"weight_map":{"a":"../other.safetensors"}}'
        )
        with self.assertRaisesRegex(ValueError, "shard"):
            d.safetensors(self.root)

    def test_bad_profile_and_alignment(self):
        p = d.load(d.PROFILE)
        del p["types"]["ffn_down"]
        with self.assertRaises(ValueError):
            d.plan(*d.read_gguf(self.src), p)
        with self.assertRaisesRegex(ValueError, "divisible"):
            d.Tensor("w", (384, 512), "F16", self.src, 0).size("Q5_K")

    @unittest.skipUnless(LIB.exists(), "requires ggml-base")
    def test_native_roundtrip(self):
        for dtype, untied in [("BF16", True), ("F16", True), ("F32", False)]:
            tiny(self.src, dtype, untied)
            out = self.root / (dtype + ".gguf")
            self.cli(self.src, out, "--threads", 2)
            self.cli("--verify", out, "--expect-sha256", d.sha(out))
            with self.assertRaises(ValueError):
                self.cli(out, "--plan")
            meta, tensors = d.read_gguf(out)
            self.assertEqual(d.value(meta["tokenizer.chat_template"]), "test template")
            self.assertEqual(len(tensors), 14 if untied else 13)
            self.assertEqual(
                d.load(out.with_suffix(".json"))["counts"]["Q6_K"], 2 if untied else 1
            )
        self.assertEqual(d.sha(self.root / "BF16.gguf"), d.sha(self.root / "F16.gguf"))

    @unittest.skipUnless(LIB.exists(), "requires ggml-base")
    def test_bad_hash_no_publish(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.cli(self.src, self.dst, "--expect-sha256", "0" * 64)
        self.assertEqual(list(self.root.iterdir()), [self.src])


if __name__ == "__main__":
    unittest.main()

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from catalog import GGML, inspect
from convert import convert
from engines import dense
from tests.test_dense import tiny


def mock_safe(p, fields):
    h = {}
    offset = 0
    for name in fields:
        h[name] = {
            "dtype": "F16",
            "shape": [1, 256],
            "data_offsets": [offset, offset + 512],
        }
        offset += 512
    data = json.dumps(h).encode()
    p.write_bytes(len(data).to_bytes(8, "little") + data + bytes(offset))


class StudioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "образец.gguf"
        self.out = self.root / "файл.gguf"
        self.stage = self.root / "stage"
        self.stage.mkdir()
        tiny(self.src)

    def test_detect_misleading_name(self):
        src = self.src.rename(self.root / "gemma4.gguf")
        m = inspect(src)
        self.assertEqual(m.arch, "qwen3")
        self.assertNotIn("w4a4", m.modes)
        self.assertEqual(inspect(self.root).modes, m.modes)

    def test_ambiguous_folder(self):
        tiny(self.out)
        with self.assertRaises(ValueError):
            inspect(self.root)

    def test_unrelated_weights(self):
        f = self.root / "krea2.safetensors"
        mock_safe(f, ["unknown.weight"])
        with self.assertRaises(ValueError):
            inspect(f)

    def test_gemma_folder(self):
        f = self.root / "model.safetensors"
        mock_safe(f, ["model.embed_tokens.weight"])
        (self.root / "config.json").write_text(
            json.dumps({"model_type": "gemma4", "architectures": ["Gemma4ForCausalLM"]})
        )
        (self.root / "tokenizer.json").write_text("{}")
        self.assertEqual(inspect(f).modes, ["q5_k_m", "q8_0"])

    def test_shard_rules(self):
        (self.root / "config.json").write_text(
            json.dumps({"model_type": "gemma4", "architectures": ["Gemma4ForCausalLM"]})
        )
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"x": "../other.safetensors"}})
        )
        with self.assertRaises(ValueError):
            inspect(self.root)

    def test_reject_mode(self):
        with self.assertRaises(ValueError):
            convert(self.src, "tq", self.out, self.stage)
        self.assertFalse(self.out.exists())

    def test_preserve_sidecar(self):
        f = self.out.with_suffix(".json")
        f.write_text("keep")
        with self.assertRaises(ValueError):
            convert(self.src, "dense", self.out, self.stage)
        self.assertEqual(f.read_text(), "keep")

    @unittest.skipUnless(GGML.is_file(), "Run setup.ps1 first")
    def test_convert(self):
        m = inspect(self.src)
        convert(self.src, "dense", self.out, self.stage)
        self.assertEqual(self.out.stat().st_size, m.exact)
        self.assertFalse(inspect(self.out).modes)
        self.assertEqual(
            dense.sha(self.out), dense.load(self.out.with_suffix(".json"))["sha256"]
        )

    @unittest.skipUnless(GGML.is_file(), "Run setup.ps1 first")
    def test_error_no_output(self):
        with (
            patch("convert.materialize", side_effect=RuntimeError("test")),
            self.assertRaises(RuntimeError),
        ):
            convert(self.src, "dense", self.out, self.stage)
        self.assertFalse(self.out.exists())
        self.assertFalse(self.out.with_suffix(".json").exists())


if __name__ == "__main__":
    unittest.main()

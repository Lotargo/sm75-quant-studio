import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from engines import dense
from engines import qwen4_dense as q
from engines import qwen4_source as source


class Qwen4Test(unittest.TestCase):
    def test_selective_profile(self):
        plan = source.targets()
        self.assertEqual(len(plan), 121)
        self.assertEqual(sum(dst == "Q5_K" for _, dst in plan.values()), 120)
        self.assertEqual(plan["token_embd.weight"][1], "Q6_K")
        self.assertFalse(any("_exps." in name or "down_shexp" in name for name in plan))
        self.assertEqual(
            plan["blk.39.attn_output.weight"][0],
            "model.language_model.layers.39.self_attn.o_proj.weight",
        )
        self.assertNotIn("blk.0.attn_q.weight", plan)
        self.assertEqual(len(source.profile()["parts"]), 151)

    def test_roundtrip(self):
        meta = {"general.architecture": dense.field(8, "qwen4exp")}
        rows = [("token_embd.weight", (256, 1), 14, 0)]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "test.gguf"
            p.write_bytes(q.header(meta, rows) + bytes(210))
            self.assertEqual(dense.read_gguf(p, inspect_only=True), (meta, rows))
            with self.assertRaises((ValueError, KeyError)):
                q.layout(meta, rows)

    def test_corrupt_part(self):
        name = "token_embd.weight"
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / f"{name}.0.bf16"
            file.write_bytes(bytes(512))
            part = {"file": file.name, "size": 512, "sha256": dense.sha(file)}
            data = {
                "name": source.targets()[name][0],
                "shape": [1, 256],
                "size": 512,
                "target": "Q6_K",
                "parts": [part],
            }
            with self.assertRaisesRegex(ValueError, "checksum"):
                list(q.verify_parts(name, data, file.parent, (256, 1), "Q6_K"))
            with patch.object(
                q, "profile", return_value={"parts": {file.name: part["sha256"]}}
            ):
                self.assertEqual(
                    list(q.verify_parts(name, data, file.parent, (256, 1), "Q6_K")),
                    [bytes(512)],
                )
                part["file"] = "../outside"
                with self.assertRaises(ValueError):
                    list(q.verify_parts(name, data, file.parent, (256, 1), "Q6_K"))

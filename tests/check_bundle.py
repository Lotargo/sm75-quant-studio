"""Exercise the actual packaged worker in a new directory."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from catalog import ROOT, inspect
from tests.test_dense import tiny
from tests.test_studio import mock_safe


def run(exe, src, key, home, base):
    model = inspect(src)
    dst = model.output(key)
    assert key in model.modes
    with tempfile.TemporaryDirectory(dir=base) as scratch:
        temp = Path(scratch)
        job = temp / "job.json"
        job.write_text(
            json.dumps(
                {
                    "source": str(src),
                    "key": key,
                    "dest": str(dst),
                    "home": str(home),
                    "threads": 2,
                    "profile": str(exe.parent / "profiles/qwen3-dense-v1.json"),
                }
            ),
            encoding="utf-8",
        )
        result = subprocess.run([exe, "--worker", job], timeout=150, check=False)
        log = (temp / "worker.log").read_text(encoding="utf-8")
        if result.returncode:
            raise RuntimeError(log[-1300:])
        assert dst.exists() and dst.with_suffix(".json").is_file()
        print(model.title, key, dst.stat().st_size, flush=True)
        return dst


def krea(p):
    prefixes = [f"blocks.{i}" for i in range(28)] + [
        f"txtfusion.{b}.{i}"
        for b in ("layerwise_blocks", "refiner_blocks")
        for i in range(2)
    ]
    parts = [
        "attn.gate",
        "attn.wk",
        "attn.wo",
        "attn.wq",
        "attn.wv",
        "mlp.down",
        "mlp.gate",
        "mlp.up",
    ]
    mock_safe(p, [f"{prefix}.{part}.weight" for prefix in prefixes for part in parts])


if __name__ == "__main__":
    exe = Path(sys.argv[1]).resolve(strict=True)
    with tempfile.TemporaryDirectory(prefix="Проверка EXE ") as folder:
        root = Path(folder)
        source = root / "модель.gguf"
        tiny(source)
        result = run(exe, source, "dense", ROOT, root)
        assert not inspect(result).modes
        if "--cuda" in sys.argv:
            file = root / "model.safetensors"
            krea(file)
            run(exe, file, "int8", ROOT, root)

"""Optional TQ experiment. Fetch only the pinned 16 MiB reference header."""

import hashlib
import json
from pathlib import Path

import requests
from gyro_2507 import PREFIX, Header

WORK = Path(__file__).resolve().parents[1] / "work"
URL = "https://huggingface.co/agentionai/Qwen3.8-Flash-Next-Gyro-GGUF/resolve/1ada08422e404aca51ab9df665f089f34c419c6b/Qwen3.8-Flash-Next-Gyro-S-TQ1_0.gguf"
DIGEST = "4099f647b0c2b3d6e219a8bbaa84dfa8da3376f3c647bdde60f27bcc7acbe6de"


def prepare():
    size = 16 * 1024**2
    with requests.get(
        URL, headers={"Range": f"bytes=0-{size - 1}"}, stream=True, timeout=60
    ) as r:
        if r.status_code != 206:
            raise RuntimeError("Range not supported")
        data = r.raw.read(size)
        if hashlib.sha256(data).hexdigest() != DIGEST:
            raise RuntimeError("Unexpected Gyro-S header")
    path = WORK / "gyro-header.gguf.part"
    path.write_bytes(data)
    model = Header(path)
    fields = {k: v.contents() for k, v in model.fields.items() if k.startswith(PREFIX)}
    (WORK / "prism.json").write_text(json.dumps(fields))


if __name__ == "__main__":
    prepare()

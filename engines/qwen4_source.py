"""Download only the BF16 rows required for the Qwen4 35B Dense Mixed profile."""

import argparse
import hashlib
import json
import math
import re
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
BASE = f"https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/{REV}/"


def profile():
    root = (
        Path(sys.executable).parent
        if getattr(sys, "frozen", False)
        else Path(__file__).resolve().parents[1]
    )
    pinned = json.loads((root / "profiles/qwen4-35b-dense-v1.json").read_bytes())
    if pinned["revision"] != REV:
        raise ValueError("Unexpected Qwen4 source revision")
    return pinned


def targets():
    result = {"token_embd.weight": ("embed_tokens.weight", "Q6_K")}
    for i in range(40):
        for role in ("gate", "up"):
            result[f"blk.{i}.ffn_{role}_shexp.weight"] = (
                f"layers.{i}.mlp.shared_expert.{role}_proj.weight",
                "Q5_K",
            )
        if i % 4 == 3:
            for role in "qkvo":
                name = "output" if role == "o" else role
                result[f"blk.{i}.attn_{name}.weight"] = (
                    f"layers.{i}.self_attn.{role}_proj.weight",
                    "Q5_K",
                )
    return {k: ("model.language_model." + v, t) for k, (v, t) in result.items()}


def fetch(fn, start, end):
    import requests

    for attempt in range(6):
        try:
            with requests.get(
                BASE + fn,
                headers={
                    "Range": f"bytes={start}-{end - 1}",
                    "Accept-Encoding": "identity",
                },
                timeout=(15, 100),
                stream=True,
            ) as resp:
                resp.raise_for_status()
                if resp.status_code != 206 or not re.fullmatch(
                    rf"bytes {start}-{end - 1}/\d+",
                    resp.headers.get("Content-Range", ""),
                ):
                    raise ValueError(f"{fn}: invalid range response")
                data = resp.content
                if len(data) != end - start:
                    raise ValueError("short range")
                return data
        except (ValueError, requests.RequestException) as exc:
            print(fn, start, type(exc).__name__, flush=True)
            if attempt == 5:
                raise RuntimeError(f"Failed range at {start}") from None
            time.sleep(2**attempt)


def plan(folder):
    import requests

    idx = folder / "model.safetensors.index.json"
    if (
        not idx.exists()
        or not (folder / "rev").exists()
        or (folder / "rev").read_text() != REV
    ):
        r = requests.get(BASE + idx.name, timeout=30)
        r.raise_for_status()
        idx.write_bytes(r.content)
        (folder / "rev").write_text(REV)
    files = json.loads(idx.read_bytes())["weight_map"]
    headers = {}
    out = {}
    for key, (name, dst) in targets().items():
        fn = files[name]
        if not re.fullmatch(r"model-\d{5}-of-00033\.safetensors", fn):
            raise ValueError(fn)
        if fn not in headers:
            n = struct.unpack("<Q", fetch(fn, 0, 8))[0]
            if not 0 < n < 32 * 1024**2:
                raise ValueError("unreasonable header")
            headers[fn] = (8 + n, json.loads(fetch(fn, 8, 8 + n)))
        off, h = headers[fn]
        a = h[name]
        i, j = a["data_offsets"]
        if (
            a["dtype"] != "BF16"
            or len(a["shape"]) != 2
            or i < 0
            or j - i != 2 * math.prod(a["shape"])
        ):
            raise ValueError(name)
        out[key] = {
            "name": name,
            "shard": fn,
            "offset": off + i,
            "size": j - i,
            "shape": a["shape"],
            "target": dst,
        }
    return out


def download(folder, workers=6):
    folder.mkdir(exist_ok=True, parents=True)
    fingerprints = profile()["parts"]
    metadata = plan(folder)
    print(
        len(metadata),
        "BF16 tensors",
        sum(v["size"] for v in metadata.values()),
        "bytes",
        flush=True,
    )
    parts = []
    for key, row in metadata.items():
        for i in range(0, row["size"], 32 << 20):
            parts.append((key, row, i, min(32 << 20, row["size"] - i)))

    def get(job):
        key, r, i, n = job
        path = folder / f"{key}.{i}.bf16"
        digest = fingerprints[path.name]
        if (
            path.is_file()
            and path.stat().st_size == n
            and hashlib.sha256(path.read_bytes()).hexdigest() == digest
        ):
            data = path.read_bytes()
        else:
            data = fetch(r["shard"], r["offset"] + i, r["offset"] + i + n)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Unexpected SHA-256 for " + path.name)
            tmp = path.with_suffix(".partial")
            tmp.write_bytes(data)
            tmp.replace(path)
        return key, {
            "file": path.name,
            "size": n,
            "sha256": hashlib.sha256(data).hexdigest(),
        }

    with ThreadPoolExecutor(workers) as pool:
        for i, (k, part) in enumerate(pool.map(get, parts), 1):
            metadata[k].setdefault("parts", []).append(part)
            if i % 5 == 0:
                print(i, len(parts), flush=True)
    (folder / "bf16.json").write_text(
        json.dumps({"revision": REV, "tensors": metadata}, indent=2)
    )
    print("Complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    download(parser.parse_args().folder)

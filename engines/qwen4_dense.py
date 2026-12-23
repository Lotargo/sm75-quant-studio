"""Build a Qwen4-35B-A3B Strata overlay. Do not use as a standalone model."""

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

from .dense import (
    TYPES,
    Backend,
    align,
    exact,
    load,
    pack,
    publish,
    read_gguf,
    require,
    sha,
    string,
    value,
)
from .qwen4_source import REV, profile, targets


def header_size(meta, info):
    return align(
        24
        + sum(len(string(k)) + len(v) for k, v in meta.items())
        + sum(len(string(k)) + 16 + 8 * len(d) for k, d, _, _ in info)
    )


def header(meta, rows):
    data = bytearray(b"GGUF" + pack("IQQ", 3, len(rows), len(meta)))
    for k, v in meta.items():
        data.extend(string(k) + v)
    for k, d, t, o in rows:
        data.extend(
            string(k) + pack("I", len(d)) + pack("Q" * len(d), *d) + pack("IQ", t, o)
        )
    data.extend(bytes(align(len(data)) - len(data)))
    require(len(data) == header_size(meta, rows), "Header mismatch")
    return data


def layout(meta, info):
    require(
        value(meta["general.architecture"]) == "qwen4exp"
        and value(meta["qwen4exp.block_count"]) == 40
        and value(meta["qwen4exp.expert_count"]) == 256,
        "Expected 40-layer Qwen4-35B-A3B trunk",
    )
    require(
        hashlib.sha256(header(meta, info)).hexdigest() == profile()["header_sha256"],
        "Unexpected Qwen4 trunk header",
    )
    table = {k: (d, t, o) for k, d, t, o in info}
    require(len(table) == len(info), "Duplicate tensors")
    routed = {
        f"blk.{i}.ffn_{role}_exps.weight"
        for i in range(40)
        for role in ("gate", "up", "down")
    }
    require(
        routed <= table.keys() and len(info) == 1021,
        "Expected the unmerged UD-IQ4_XS trunk40 layout",
    )
    for k in routed:
        d, t, o = table[k]
        require(len(d) == 3 and d[-1] == 256 and t == (12 if "_down_" in k else 23), k)
    dst = targets()
    require(dst.keys() <= table.keys(), "Incomplete source")
    rows = []
    pos = 0
    by_id = {v[0]: v for v in TYPES.values()}
    for k, d, t, o in info:
        if k in routed:
            continue
        if k in dst:
            require(
                t == (13 if k == "token_embd.weight" else 8) and len(d) == 2,
                "Unexpected source type: " + k,
            )
            t = TYPES[dst[k][1]][0]
        _, block, b = by_id[t]
        require(d[0] % block == 0 and o % 32 == 0, "Bad width or offset: " + k)
        rows.append((k, d, t, pos))
        pos += align(math.prod(d) // block * b)
    return rows, pos


def verify_parts(key, src, folder, dims, dst):
    name, kind = targets()[key]
    require(
        src["name"] == name
        and kind == src["target"] == dst
        and tuple(reversed(src["shape"])) == dims
        and src["size"] == math.prod(dims) * 2,
        key,
    )
    fingerprints = profile()["parts"]
    pos = 0
    for part in src["parts"]:
        require(part["file"] == f"{key}.{pos}.bf16", key)
        path = folder / part["file"]
        size = path.stat().st_size
        require(
            0 < size <= 32 << 20 and size == part["size"] and size % (dims[0] * 2) == 0,
            key,
        )
        raw = path.read_bytes()
        require(
            hashlib.sha256(raw).hexdigest()
            == part["sha256"]
            == fingerprints[path.name],
            "BF16 checksum: " + key,
        )
        yield raw
        pos += size
    require(pos == src["size"], "BF16 size: " + key)


def build(trunk, folder, out, lib):
    report = out.with_suffix(".json")
    require(
        not out.exists() and not report.exists() and out.suffix == ".gguf",
        "Use a new GGUF destination",
    )
    meta, info = read_gguf(trunk, inspect_only=True)
    rows, size = layout(meta, info)
    base = header_size(meta, info)
    require(
        trunk.stat().st_size
        == base
        + max(
            o + math.prod(d) // 256 * 176
            for k, d, t, o in info
            if k == "token_embd.weight"
        ),
        "Unexpected trunk size",
    )
    manifest = load(folder / "bf16.json")
    mapping = targets()
    require(
        manifest["revision"] == REV and manifest["tensors"].keys() == mapping.keys(),
        "Wrong BF16 source",
    )
    backend = Backend(lib)
    orig = {k: (t, o) for k, d, t, o in info}
    shape = {v[0]: v[1:] for v in TYPES.values()}
    data = header(meta, rows)
    changed = {}
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        result = Path(tmp) / "dense.gguf"
        with trunk.open("rb") as f, result.open("xb") as g:
            require(
                exact(f, base) == header(meta, info), "Unexpected GGUF header layout"
            )
            g.write(data)
            for k, d, t, o in rows:
                require(g.tell() == len(data) + o, "Wrong offset: " + k)
                old, off = orig[k]
                if k not in mapping:
                    f.seek(base + off)
                    block, b = shape[t]
                    left = math.prod(d) // block * b
                    while left:
                        n = min(8 << 20, left)
                        g.write(exact(f, n))
                        left -= n
                else:
                    name, dst = mapping[k]
                    src = manifest["tensors"][k]
                    h = hashlib.sha256()
                    for raw in verify_parts(k, src, folder, d, dst):
                        chunk = backend.encode(
                            "BF16", dst, d[0], len(raw) // (2 * d[0]), raw
                        )
                        g.write(chunk)
                        h.update(chunk)
                    changed[k] = {
                        "source": name,
                        "old_type": old,
                        "target": dst,
                        "sha256": h.hexdigest(),
                    }
                    if len(changed) % 20 == 0:
                        print(len(changed), k, flush=True)
                g.write(bytes(align(g.tell()) - g.tell()))
            require(g.tell() == len(data) + size, "Wrong final size")
        require(
            read_gguf(result, inspect_only=True) == (meta, rows),
            "GGUF verification failed",
        )
        summary = {
            "profile": "qwen4-35b-a3b-dense-mixed-v1",
            "revision": REV,
            "ggml_sha256": sha(lib),
            "source_header_sha256": hashlib.sha256(header(meta, info)).hexdigest(),
            "overlay_sha256": sha(result),
            "size": result.stat().st_size,
            "changed": changed,
            "unchanged": len(rows) - len(changed),
        }
        infofile = Path(tmp) / "dense.json"
        infofile.write_text(json.dumps(summary, indent=2))
        publish(infofile, report)
        try:
            publish(result, out)
        except OSError:
            report.unlink(missing_ok=True)
            raise
        print(out, len(changed), summary["size"], summary["overlay_sha256"])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    for key in ["trunk", "folder", "out", "lib"]:
        a.add_argument(key, type=Path)
    p = a.parse_args()
    build(p.trunk, p.folder, p.out, p.lib)

"""Adapt Gyro-S bit allocations to the dense Qwen3 FFN. Batch-safe conversion."""

import time

import numpy as np
import torch
from convert_cr import SHA, sha
from safetensors import safe_open
from safetensors.torch import save_file
from trellis import Codec

FF = {"mlp.gate_proj": 6, "mlp.up_proj": 6, "mlp.down_proj": 7}


def h128():
    h = torch.ones((1, 1))
    for _ in range(7):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    return h / 128**0.5


def signs(i, down):
    width = 9728 if down else 2560
    return torch.from_numpy(
        (
            np.random.default_rng(42 + 2 * i + int(down)).integers(0, 2, width) * 2 - 1
        ).astype(np.int8)
    )


@torch.inference_mode()
def convert(SRC, DST, MODEL, PART):
    if MODEL.exists():
        raise FileExistsError(MODEL)
    torch.set_num_threads(4)
    start = time.perf_counter()
    codec = Codec()
    PART.mkdir(exist_ok=True)
    assert sha(SRC) == SHA
    h = h128().cuda()
    data = {}
    rows = []
    with safe_open(SRC, framework="pt") as src:
        for i in range(36):
            for name, k in FF.items():
                key = f"model.layers.{i}.{name}."
                down = k == 7
                sig = signs(i, down)
                f = PART / (key + "safetensors")
                w = src.get_tensor(key + "weight").cuda().float()
                rot = ((w * sig.cuda()).view(-1, 128) @ h).cpu().numpy()
                if not f.exists():
                    q, err = codec.encode(rot, k)
                    tmp = f.with_suffix(".tmp")
                    save_file(
                        {"q": torch.from_numpy(q)},
                        tmp,
                        metadata={"source": SHA, "k": str(k), "err": repr(err)},
                    )
                    tmp.replace(f)
                with safe_open(f, framework="pt") as part:
                    meta = part.metadata()
                    assert meta["source"] == SHA and int(meta["k"]) == k
                    q = part.get_tensor("q").clone()
                decoded = codec.decode(q.numpy(), k)
                err = float(np.square(decoded - rot).sum(dtype=np.float64))
                assert np.isclose(err, float(meta["err"]), rtol=2e-6)
                power = float(np.square(rot).sum(dtype=np.float64))
                rows.append(
                    {
                        "matrix": key[:-1],
                        "k": k,
                        "error": err,
                        "power": power,
                        "sqnr": float(10 * np.log10(power / err)),
                    }
                )
                data[key + "tq"] = q.view(w.shape[0], w.shape[1] // 128, 2 + 4 * k)
                data[key + "sign"] = sig
                print(
                    len(rows),
                    key,
                    round(rows[-1]["sqnr"], 3),
                    round(time.perf_counter() - start, 1),
                    flush=True,
                )
    digest = sha(DST)
    with safe_open(DST, framework="pt") as attn:
        for key in sorted(attn.keys()):
            if ".mlp." not in key:
                data[key] = attn.get_tensor(key)
        tmp = MODEL.with_suffix(".partial")
        save_file(
            data,
            tmp,
            metadata={
                "source": SHA,
                "format": "qwen3-dense-tq67-cr-v1",
                "rotation": "H128 signed",
                "attention": "int8-cr",
            },
        )
        with safe_open(tmp, framework="pt") as result:
            assert set(data) == set(result.keys())
            for key, x in data.items():
                assert torch.equal(x, result.get_tensor(key))
        tmp.rename(MODEL)
    report = {
        "input_sha256": SHA,
        "attention_source_sha256": digest,
        "sha256": sha(MODEL),
        "size": MODEL.stat().st_size,
        "verified": len(data),
        "elapsed_s": time.perf_counter() - start,
        "layers": rows,
    }
    print(report["size"], report["sha256"])

"""Adapt Gyro-S routed-expert types to the dense Qwen3 FFN, without CR."""

import ctypes as C
import json
import time

import gguf
import numpy as np
from trellis import BASE, Codec


class Header(gguf.GGUFReader):
    def _build_tensors(self, start_offs, fields):
        self.info = fields
        self.base = start_offs


PREFIX = "prism.hadamard."


def signs():
    meta = json.loads((BASE / "work/prism.json").read_text())
    assert meta[PREFIX + "sign_widths"] == [640, 2560]
    v = np.array(meta[PREFIX + "sign_values"], dtype=np.int8)
    assert v.size == 3200 and (abs(v) == 1).all()
    return {2560: v[640:], 9728: np.resize(v[:640], 9728)}


def jobs(SRC):
    index = json.loads((SRC / "model.safetensors.index.json").read_text())["weight_map"]
    for i in range(36):
        for proj, k in [("gate", 6), ("up", 6), ("down", 7)]:
            key = f"model.layers.{i}.mlp.{proj}_proj.weight"
            name = f"blk.{i}.ffn_{proj}.weight"
            yield name, k, key, SRC / index[key]


class Reference:
    def __init__(self):
        dll = C.CDLL(str(BASE / "work/gyroref.dll"))
        self.enc = dll.tq_quantize_row_ref
        self.dec = dll.tq_dequantize_row
        self.rot = dll.tq_hadamard_rotate
        p = C.c_void_p
        self.enc.argtypes = [C.c_int, p, p, C.c_int64, p]
        self.enc.restype = C.c_size_t
        self.dec.argtypes = [C.c_int, p, p, C.c_int64]
        self.rot.argtypes = [p, C.c_int64, C.c_int, p]

    def decode(self, q, k):
        decoded = np.empty((len(q), 128), dtype=np.float32)
        assert self.dec(k + 139, q.ctypes.data, decoded.ctypes.data, decoded.size) == 0
        return decoded


def encode(SRC, PART):
    import torch
    from convert_tq import h128
    from safetensors import safe_open

    torch.set_num_threads(3)
    PART.mkdir(exist_ok=True)
    ref = Reference()
    codec = Codec()
    sign = signs()
    h = h128().cuda()
    start = time.perf_counter()
    for i, (name, k, key, path) in enumerate(jobs(SRC), 1):
        output = PART / (name + ".bin")
        if output.exists():
            assert output.stat().st_size == 2560 * 9728 // 128 * (2 + 4 * k)
            continue
        with safe_open(path, framework="pt") as src:
            w = src.get_tensor(key).cuda().float()
            s = sign[w.shape[1]]
            v = w[0].cpu().numpy()
            assert ref.rot(v.ctypes.data, v.size, 128, s.ctypes.data) == 0
            x = ((w * torch.from_numpy(s).cuda()).reshape(-1, 128) @ h).cpu().numpy()
            np.testing.assert_allclose(v, x.flatten()[: v.size], atol=2e-6)
            q, err = codec.encode(x, k)
            check = ref.decode(q[:64], k)
            delta = np.max(abs(check - codec.decode(q[:64], k)))
            assert np.isfinite(delta) and delta < 0.001
            temp = output.with_suffix(".tmp")
            q.tofile(temp)
            temp.replace(output)
            print(
                i,
                name,
                round(10 * np.log10(np.square(x).sum() / err), 4),
                float(delta),
                round(time.perf_counter() - start, 1),
                flush=True,
            )


def pack(SRC, PART, DENSE, OUT):
    if OUT.exists():
        raise FileExistsError(OUT)
    tmp = OUT.with_suffix(".partial")
    model = gguf.GGUFReader(DENSE)
    assert model.fields["general.architecture"].contents() == "qwen3"
    w = gguf.GGUFWriter(tmp, "qwen3")
    for key, f in model.fields.items():
        if key.startswith("GGUF.") or key in (
            "general.architecture",
            "general.name",
            "general.file_type",
        ):
            continue
        w.add_key_value(key, f.contents(), *f.types)
    w.add_name("Qwen3-4B-Instruct-2507 dense TQK6/7 experiment")
    w.add_file_type(1024)
    # Strata tqenc uses 32768 states. Older untagged tensors imply 16-bit states.
    w.add_uint32("agention.trellis.state_bits", 15)
    for k in (6, 7):
        gguf.GGML_QUANT_SIZES[k + 139] = (128, 2 + 4 * k)
    mapping = {name: k for name, k, _, _ in jobs(SRC)}
    sign = signs()
    d = json.loads((BASE / "work/prism.json").read_text())
    for key in ["version", "block_size"]:
        w.add_uint32(PREFIX + key, d[PREFIX + key])
    for key in ["transform", "axis", "sign_mode"]:
        w.add_string(PREFIX + key, d[PREFIX + key])
    w.add_array(PREFIX + "weight_names", list(mapping))
    for key, vals in [
        ("sign_widths", list(sign)),
        ("sign_values", np.concatenate(list(sign.values())).tolist()),
    ]:
        w.add_key_value(
            PREFIX + key, vals, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.INT32
        )
    assert len(model.tensors) == 398 and len(mapping) == 108
    for t in model.tensors:
        name = t.name
        if name in mapping:
            k = mapping.pop(name)
            width, rows = map(int, t.shape)
            q = np.memmap(PART / (name + ".bin"), mode="r", dtype=np.uint8).reshape(
                rows, width // 128 * (2 + 4 * k)
            )
            w.add_tensor(name, q, raw_dtype=139 + k)
        else:
            w.add_tensor(name, t.data, raw_dtype=t.tensor_type)
    assert not mapping
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    g = Header(tmp)
    assert len(g.info) == 398
    del g
    tmp.replace(OUT)
    print(OUT.name, OUT.stat().st_size)

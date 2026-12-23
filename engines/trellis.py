"""Bindings for Strata's trellis reference decoder, CPU and SM75 encoders."""

import ctypes as C
import os
from pathlib import Path

import numpy as np

BASE = Path(os.environ.get("SM75_HOME", Path(__file__).resolve().parents[1]))
P = C.c_void_p
I = C.c_int
L = C.c_int64


class Codec:
    def __init__(self):
        dll = C.CDLL(str(BASE / "work/trellis.dll"))
        self.gpu = dll.tqh_encode
        self.cpu = dll.tqe_encode
        self.decoder = dll.tqe_decode
        self.gpu.argtypes = [I, P, P, L, P, I, I, I, I, P, P, P, I]
        self.cpu.argtypes = [I, P, P, L, P, I, I, I, I, I, P, P]
        self.cpu.restype = self.gpu.restype = C.c_double
        self.decoder.argtypes = [I, P, L, P]
        self.decoder.restype = None

    def encode(self, x, k, gpu=True, iters=0):
        assert (
            x.dtype == np.float32
            and x.flags.c_contiguous
            and x.size % 128 == 0
            and k in (6, 7)
        )
        n = x.size // 128
        y = np.empty((n, 2 + 4 * k), dtype=np.uint8)
        stats = np.zeros(2, dtype=np.int64)
        args = [139 + k, x.ctypes.data, None, n, y.ctypes.data, iters, 1]
        if gpu:
            err = self.gpu(*args, 1, 0, None, stats.ctypes.data, None, 0)
        else:
            err = self.cpu(*args, 0, 1, 4, None, stats.ctypes.data)
        if err < 0 or stats[0] or not np.isfinite(err):
            raise ValueError((stats, err))
        return y, err

    def decode(self, y, k):
        assert (
            y.ndim == 2
            and k in (6, 7)
            and y.dtype == np.uint8
            and y.shape[1] == 2 + 4 * k
            and y.flags.c_contiguous
        )
        out = np.empty((y.shape[0], 128), np.float32)
        self.decoder(139 + k, y.ctypes.data, len(y), out.ctypes.data)
        return out


if __name__ == "__main__":
    import time

    codec = Codec()
    x = np.random.default_rng(42).standard_normal((8192, 128), dtype=np.float32) * 0.02
    x[0] = 0
    for k in (6, 7):
        a, _ = codec.encode(x[:32], k, False)
        b, _ = codec.encode(x[:32], k)
        print(k, "cpu parity", np.mean((a == b).all(1)), flush=True)
        start = time.perf_counter()
        y, e = codec.encode(x, k)
        elapsed = time.perf_counter() - start
        err = np.square(codec.decode(y, k) - x).sum(dtype=np.float64)
        print(
            k,
            elapsed,
            x.size / elapsed / 1e6,
            "M/s",
            10 * np.log10((x * x).sum() / err),
            e,
            err,
            flush=True,
        )
        assert np.isclose(err, e, rtol=1e-5)

"""Native Huber scale loop for FastBatchedGeometry.solve (20/11/2026), bit-identical.

native/huber_scale.c runs the same per-row iterations (same IEEE operations and order,
no FMA contraction) as the numpy loop it replaces.  NativeHuber() installs it for the
session; if the library is missing or its self-test against the numpy loop fails, the
numpy loop stays in use.  No arithmetic outside the Huber scale loop is changed.
"""
from pathlib import Path
import ctypes, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIBRARY = ROOT / ('native/huber_scale_x86.dll' if sys.platform == 'win32' else 'native/huber_scale_pi5.so')


def numpy_huber(d, wd, delta, scale):
    """The 19/11 loop of FastBatchedGeometry.solve (reference)."""
    rows = np.arange(len(scale))
    for _ in range(30):
        sd = d[rows] if len(rows) < len(scale) else d; sc = scale[rows]
        absolute = np.abs(sc[:, None] * sd - wd)
        weights = np.ones_like(absolute)
        mask = absolute > delta
        weights[mask] = delta / absolute[mask]
        wsd = weights * sd
        updated = np.sum(wsd * wd, axis=1) / np.sum(wsd * sd, axis=1)
        converged = np.abs(updated - sc) <= 1e-12 * np.maximum(1., np.abs(sc))
        scale[rows] = updated
        rows = rows[~converged]
        if not len(rows): break
    return scale


class NativeHuber:
    def __init__(self, library=LIBRARY):
        self.library = Path(library); self.calls = 0; self.active = False; self.reason = None

    def __call__(self, d, wd, delta, scale):
        d = np.ascontiguousarray(d, dtype=np.float64); wd = np.ascontiguousarray(wd, dtype=np.float64)
        out = np.array(scale, dtype=np.float64, order='C')
        P = ctypes.c_void_p
        self.fn(ctypes.c_int64(len(out)), P(d.ctypes.data), P(wd.ctypes.data), ctypes.c_double(float(delta)),
                P(out.ctypes.data), ctypes.c_int(30))
        self.calls += 1
        return out

    def _self_test(self):
        rng = np.random.default_rng(20261120)
        for n in (1, 7, 128, 2048):
            wd = rng.uniform(5, 80, 3); d = rng.uniform(.2, 3, (n, 3)) * rng.uniform(.5, 2, (n, 1))
            d[: n // 3] *= np.exp(rng.normal(0, .3, (n // 3, 3)))  # outliers -> Huber weights < 1
            delta = max(.05, .10 * float(np.median(wd)))
            ref = numpy_huber(d, wd, delta, np.median(wd / d, axis=1))
            got = self(d, wd, delta, np.median(wd / d, axis=1))
            if not np.array_equal(ref, got): return False
        self.calls = 0
        return True

    def __enter__(self):
        from . import fast_request_geometry as frg
        self.saved = frg.FastBatchedGeometry.huber
        try:
            lib = ctypes.CDLL(str(self.library)); fn = lib.huber_scale_rows
            fn.restype = ctypes.c_int
            fn.argtypes = [ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_double, ctypes.c_void_p, ctypes.c_int]
            self.fn = fn
            if not self._self_test(): self.reason = 'self_test_mismatch'; return self
        except OSError as e:
            self.reason = 'library_unavailable: ' + str(e); return self
        frg.FastBatchedGeometry.huber = staticmethod(self); self.active = True
        return self

    def __exit__(self, *exc):
        from . import fast_request_geometry as frg
        frg.FastBatchedGeometry.huber = self.saved

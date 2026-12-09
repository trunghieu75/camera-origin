"""Opt-in speed mode (19/11/2026): limit the number of level-768 detail patches of the fast-cut network.

cap=0 -> only the global patch (34) is computed; every detail region uses the existing coarse-feature
completion. Same weights, kernels and geometry. This changes depth and therefore results (16-image laptop
study: network 6.72 -> 3.21 s, mean horizontal error 5.13 -> 5.34 m), so it is never the default.
"""
import numpy as np


class PatchCap:
    def __init__(self, cap=0):
        if cap not in (0, 1, 2): raise ValueError('cap must be 0, 1 or 2')
        self.cap = cap; self.saved = None; self.calls = 0

    def __enter__(self):
        import thu_vien.depth_pro_fast_cut as fc
        self.saved = fc.fast_cut_patch_ids; cap = self.cap
        def ids(core, pixels, size):
            points = np.asarray(pixels, float); width, height = size
            if points.shape != (3, 2) or not np.isfinite(points).all() or min(size) <= 0: raise ValueError('Three finite landmark pixels required')
            if np.any(points < 0) or np.any(points >= np.asarray(size)): raise ValueError('Landmark outside image')
            canonical = (points + .5) * np.array([1536 / width, 1536 / height]) - .5
            self.calls += 1
            return sorted({34, *core._cover_patches([(x / 32, y / 32) for x, y in canonical], 3, 6, cap, 25)})
        fc.fast_cut_patch_ids = ids
        return self

    def __exit__(self, *exc):
        import thu_vien.depth_pro_fast_cut as fc
        fc.fast_cut_patch_ids = self.saved

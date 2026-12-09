"""Opt-in: automatic Up estimated on a smaller working image (20/11/2026 speed study).

The original protocol detects line segments on a thumbnail whose long side is at most
2048 px.  SmallUp(N) uses at most N px instead and scales the minimum segment length by
the same factor, so the same physical segments qualify.  Images whose long side is
already <= N are processed exactly as before.  Every other protocol value (angle
limits, grid, inlier threshold, RANSAC/bootstrap counts, seed, acceptance gates) is
unchanged.  Changes Up and therefore results; never reads camera reference data.
"""
from dataclasses import replace


class SmallUp:
    def __init__(self, max_dimension=1024):
        if type(max_dimension) is not int or not 256 <= max_dimension <= 2048:
            raise ValueError('max_dimension must be an int in [256, 2048]')
        self.max_dimension = max_dimension; self.calls = 0; self.reduced = 0

    def protocol_for(self, size):
        from thu_vien.automatic_image_vertical import AutomaticVerticalProtocol
        base = AutomaticVerticalProtocol(); long_side = max(size)
        old = min(base.max_image_dimension, long_side); new = min(self.max_dimension, long_side)
        if new >= old: return base
        return replace(base, max_image_dimension=self.max_dimension,
                       minimum_line_length_px=base.minimum_line_length_px * new / old)

    def __enter__(self):
        from thu_vien import automatic_vertical_batched as avb
        self.saved = avb.BatchedAutomaticVertical.__call__; saved = self.saved; state = self
        def call(inner, rgb, focal, protocol=None):
            h, w = rgb.shape[:2]; p = state.protocol_for((w, h)); state.calls += 1
            state.reduced += p.max_image_dimension != 2048
            return saved(inner, rgb, focal, p)
        avb.BatchedAutomaticVertical.__call__ = call
        return self

    def __exit__(self, *exc):
        from thu_vien import automatic_vertical_batched as avb
        avb.BatchedAutomaticVertical.__call__ = self.saved

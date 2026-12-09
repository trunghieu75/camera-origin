"""Compact, conservative query-domain certification for the unchanged decoder.

No original-resolution interpolation mask is needed when a superset of every
possible FP32 bilinear neighbour is valid in the canonical omission mask.
Ambiguous certificates use the original dense verifier, preserving its fallback
decision exactly. This module never certifies uncomputed pixels as depth.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np

from .autonomous_geometry import AutonomousProtocol
from .depth_pro_local_decoder import Box, LocalDecoderPlan, expand, parent
from .depth_pro_landmark_sparse import canonical_invalid_mask, output_invalid_mask
from .depth_pro_query_support import _canonical_box, tile_influence_box


def validate_pixels(pixels, size):
    if (len(size) != 2 or any(not isinstance(x, (int, np.integer)) or x < 1 or x > 2**24 for x in size)):
        raise ValueError('Positive integer dimensions no larger than 2**24 required')
    points = np.asarray(pixels, dtype=float)
    if points.shape != (3, 2) or not np.all(np.isfinite(points)):
        raise ValueError('Three finite landmark pixels required')
    if np.any(points < 0) or np.any(points >= np.asarray(size)):
        raise ValueError('Landmark outside image')
    return points


class CompactDomain:
    def __init__(self, size, boxes):
        self.shape = (int(size[1]), int(size[0]))
        self.dtype = np.dtype(bool)
        self.boxes = tuple(boxes)
        width = self.shape[1]
        parts = []
        for box in self.boxes:
            if not (0 <= box.y0 < box.y1 <= self.shape[0] and 0 <= box.x0 < box.x1 <= width):
                raise ValueError('Valid nonempty boxes within the image required')
            ids = np.arange(box.y0, box.y1, dtype=np.int64)[:, None] * width
            parts.append((ids + np.arange(box.x0, box.x1, dtype=np.int64)).reshape(-1))
        if not parts:
            raise ValueError('At least one query box required')
        self.indices = np.unique(np.concatenate(parts))
        self.indices.setflags(write=False)

    def sum(self):
        return len(self.indices)

    def contains(self, rows, cols):
        rows, cols = np.broadcast_arrays(rows, cols)
        found = np.zeros(rows.shape, bool)
        for b in self.boxes:
            found |= (rows >= b.y0) & (rows < b.y1) & (cols >= b.x0) & (cols < b.x1)
        return found

    def __array__(self, *args, **kwargs):
        raise TypeError('Compact query domain must not silently become an image-sized array')


@dataclass
class CompactSupport:
    valid: CompactDomain
    boxes: list
    summary: dict

    def flipped(self):
        height, width = self.valid.shape
        boxes = [Box(b.y0, width - b.x1, b.y1, width - b.x0) for b in self.boxes]
        points = np.asarray(self.summary['pixel_uv_unchanged'], dtype=float).copy()
        points[:, 0] = width - 1 - points[:, 0]
        summary = dict(self.summary, view='horizontal_flip', boxes_yxyx=[b.to_list() for b in boxes],
            source_pixel_uv_unchanged=self.summary['pixel_uv_unchanged'], pixel_uv_unchanged=points.tolist())
        return CompactSupport(CompactDomain((width, height), boxes), boxes, summary)


def compact_depth_support(pixels, size, protocol=AutonomousProtocol(), physical_views=2):
    if physical_views not in (1, 2):
        raise ValueError('Certified support requires one or two physical views')
    points = validate_pixels(pixels, size)
    centres = np.rint(points).astype(np.int64)
    lo, hi = centres - np.array([8, 61]), centres + np.array([8, 61]) + 1
    # Preserve every original draw, including the unused draws that determine
    # the next pixel perturbation. No vectorized RNG or reduced sample count.
    for count, seed in [(protocol.training_samples, protocol.training_seed),
                        (protocol.feasibility_samples, protocol.feasibility_seed),
                        (protocol.audit_samples, protocol.audit_seed)]:
        rng = np.random.default_rng(seed)
        for _ in range(count):
            rng.integers(physical_views)
            shifted = np.rint(points + rng.normal(0, protocol.pixel_sigma_px, points.shape)).astype(np.int64)
            rng.normal(0, protocol.independent_depth_log_sigma, 3)
            lo = np.minimum(lo, shifted - 3)
            hi = np.maximum(hi, shifted + 4)
    width, height = size
    boxes = []
    for lower, upper in zip(lo, hi):
        x0, y0 = np.clip(lower, 0, [width - 1, height - 1])
        x1, y1 = np.clip(upper, 1, [width, height])
        boxes.append(Box(int(y0), int(x0), int(y1), int(x1)))
    domain = CompactDomain(size, boxes)
    summary = {'policy': ('all_fixed_two_view_geometry_draws_plus_original_quality_profiles_v1' if physical_views == 2
                         else 'all_fixed_single_view_geometry_draws_plus_original_quality_profiles_v1'),
        'sampling_protocol': asdict(protocol), 'physical_neural_views': physical_views,
        'quality_patch_sizes': [3, 5, 7, 11, 15], 'quality_profile_half_span_px': 60,
        'quality_profile_band_width_px': 7, 'quality_profile_retained': True,
        'rounded_roi_tie_guard_px': 1, 'view': 'original', 'pixel_uv_unchanged': points.tolist(),
        'valid_output_pixel_count': int(domain.sum()), 'boxes_yxyx': [b.to_list() for b in boxes],
        'camera_reference_used': False, 'landmark_gps_used': False}
    return CompactSupport(domain, boxes, summary)


def conservative_neighbours_clear(mask, size, indices):
    """Certify a larger stencil than the CPU FP32 bilinear kernel can read.

    For supported image dimensions and canonical coordinates in [0,1536),
    coordinate rounding is below one canonical pixel. floor(exact_coordinate)
    plus [-1,0,1,2] therefore contains both neighbours even at integer/tie cases.
    Keeping zero-weight neighbours can only trigger the dense verifier, never
    grant an unsafe certificate. Clamped image boundaries are included.
    """
    width, height = size
    if mask.shape != (1536, 1536):
        raise ValueError('Official canonical certificate size required')
    rows, cols = indices // width, indices % width
    y = np.floor((rows.astype(np.float64) + .5) * (1536 / height) - .5).astype(np.int64)
    x = np.floor((cols.astype(np.float64) + .5) * (1536 / width) - .5).astype(np.int64)
    for dy in (-1, 0, 1, 2):
        yy = np.clip(y + dy, 0, 1535)
        for dx in (-1, 0, 1, 2):
            if np.any(mask[yy, np.clip(x + dx, 0, 1535)]):
                return False
    return True


@dataclass(frozen=True)
class QueryCertificate:
    size: tuple
    indices: np.ndarray
    dense_verifier_used: bool
    fallback_to_all_patches: bool


def compact_patch_plan(pixels, size, support):
    points = validate_pixels(pixels, size)
    if support.valid.shape != (size[1], size[0]):
        raise ValueError('Query domain resolution mismatch')
    wanted = [_canonical_box(b, size) for b in support.boxes]
    def keep(grid):
        return np.array([any((a := tile_influence_box(row, col, grid)).y0 < b.y1
            and a.y1 > b.y0 and a.x0 < b.x1 and a.x1 > b.x0 for b in wanted)
            for row in range(grid) for col in range(grid)], bool)
    high, middle = keep(5), keep(3)
    mask = canonical_invalid_mask(high, middle)
    indices = support.valid.indices
    dense_used = not conservative_neighbours_clear(mask, size, indices)
    fallback = False
    if dense_used:
        invalid = output_invalid_mask(high, size, middle)
        fallback = bool(np.any(invalid.reshape(-1)[indices]))
        if fallback:
            high[:] = True
            middle[:] = True
    selected = np.r_[np.flatnonzero(high), 25 + np.flatnonzero(middle), [34]].astype(int)
    summary = {'planner': 'query_support_exact_tile_influence_plus_forward_certificate_v1',
        'selected_patch_indices': selected.tolist(), 'selected_patch_count': len(selected), 'full_patch_count': 35,
        'selected_high_resolution_patch_count': int(high.sum()), 'selected_middle_resolution_patch_count': int(middle.sum()),
        'high_resolution_keep': high.tolist(), 'middle_resolution_keep': middle.tolist(),
        'coarse_patch_retained': True, 'full_image_encoder_retained': True, 'full_fov_retained': True,
        'support_certified_by_dependency_mask': True, 'fallback_to_all_patches': fallback,
        'requested_support_pixel_count': int(support.valid.sum()), 'query_support': support.summary,
        'pixel_uv_unchanged': points.tolist(), 'camera_reference_used': False, 'landmark_gps_used_in_patch_plan': False}
    return summary, QueryCertificate(tuple(size), indices, dense_used, fallback)


def compact_local_decoder_plan(pixels, size, certificate, support, canonical_size=1536):
    points = validate_pixels(pixels, size)
    if canonical_size != 1536 or certificate.size != tuple(size):
        raise ValueError('Matching original dimensions and official canonical size required')
    if not np.array_equal(certificate.indices, support.valid.indices):
        raise ValueError('Encoder certificate does not cover this query domain')
    rounded = np.rint(points).astype(np.int64)
    width, height = size
    for x, y in rounded:
        if 0 <= x < width and 0 <= y < height and not bool(support.valid.contains(y, x)):
            raise ValueError('Query domain must contain every in-image rounded landmark centre')
    boxes = support.boxes
    c = canonical_size
    y0 = max(0, math.floor((min(b.y0 for b in boxes) + .5) * c / height - .5))
    x0 = max(0, math.floor((min(b.x0 for b in boxes) + .5) * c / width - .5))
    y1 = min(c, math.floor((max(b.y1 for b in boxes) - .5) * c / height - .5) + 2)
    x1 = min(c, math.floor((max(b.x1 for b in boxes) - .5) * c / width - .5) + 2)
    output = Box(y0, x0, y1, x1)
    desired = expand(parent(expand(output, 1, (c, c)), 2), 1, (c // 2, c // 2))
    targets, inputs, encoders = [], [], []
    for i in range(5):
        size_i = c // (2**(i + 1))
        shape = (size_i, size_i)
        targets.append(desired)
        pre = parent(desired, 2) if i else desired
        source = expand(pre, 2 if i == 4 else 4, shape)
        inputs.append(source)
        encoders.append(expand(source, 0 if i == 0 else 1, shape))
        desired = source
    return LocalDecoderPlan(tuple(size), c, support.valid, output, targets, inputs, encoders)

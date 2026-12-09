"""Coordinate-safe test-time augmentation, with no camera-reference access."""
from __future__ import annotations

import numpy as np

VIEW_NAMES = ('original', 'horizontal_flip', 'gamma_0.9', 'gamma_1.1', 'center_crop_90')


def augment_rgb(rgb, name):
    """Return an image and an explicit inverse coordinate mapping."""
    rgb = np.asarray(rgb)
    height, width = rgb.shape[:2]
    transform = {'kind': name, 'original_shape': [height, width]}
    if name == 'original':
        return rgb.copy(), transform
    if name == 'horizontal_flip':
        return np.ascontiguousarray(rgb[:, ::-1]), transform
    if name.startswith('gamma_') and name in VIEW_NAMES:
        gamma = float(name.split('_')[1])
        image = np.clip(np.rint(255 * (rgb.astype(np.float32) / 255)**gamma), 0, 255)
        return image.astype(np.uint8), transform
    if name == 'center_crop_90':
        left, top = round(width * .05), round(height * .05)
        transform['crop_box_xyxy'] = [left, top, width-left, height-top]
        return rgb[top:height-top, left:width-left].copy(), transform
    raise ValueError(f'Unknown augmentation: {name}')


def restore_depth(depth, transform, reference_focal, inferred_focal):
    """Undo crop/flip and normalize Depth Pro's focal-dependent global scale.

    Official infer returns depth proportional to its focal_px. Crop is not
    resized externally: its focal in pixel units equals the original focal.
    Unobserved crop borders remain NaN, never interpolated into fake evidence.
    """
    if min(reference_focal, inferred_focal) <= 0:
        raise ValueError('Focal lengths must be positive')
    depth = np.asarray(depth, dtype=np.float32) * (reference_focal/inferred_focal)
    height, width = transform['original_shape']
    name = transform['kind']
    if name == 'horizontal_flip':
        depth = depth[:, ::-1]
    elif name == 'center_crop_90':
        left, top, right, bottom = transform['crop_box_xyxy']
        if depth.shape != (bottom-top, right-left):
            raise ValueError('Crop output resolution mismatch')
        restored = np.full((height, width), np.nan, dtype=np.float32)
        restored[top:bottom, left:right] = depth
        return restored
    if depth.shape != (height, width):
        raise ValueError('Augmentation output resolution mismatch')
    return np.ascontiguousarray(depth)


def align_global_depth(maps, pixels, patch_size=7):
    """Remove unobservable per-view global scale using image depth only.

    GPS is not involved. Preserve each view's relative landmark depths.
    """
    radius = patch_size//2
    values = []
    for depth in maps:
        row = []
        for u, v in pixels:
            u, v = int(round(u)), int(round(v))
            patch = depth[max(v-radius, 0):v+radius+1, max(u-radius, 0):u+radius+1]
            valid = patch[np.isfinite(patch) & (patch > 0)]
            if not valid.size:
                raise ValueError('No positive depth at landmark in a view')
            row.append(float(np.median(valid)))
        values.append(row)
    values = np.asarray(values)
    factors = np.exp(np.mean(np.log(values[0]/values), axis=1))
    return [np.asarray(d*f, dtype=np.float32) for d, f in zip(maps, factors)], factors, values


def fuse_log_depth(maps, chunk_rows=256):
    """Median log depth, processed in strips to bound RAM for 8K images.

    Each pixel uses the identical per-view reduction as whole-image fusion.
    Crop borders fall back to other available views.
    """
    if not maps or chunk_rows < 1:
        raise ValueError('Require depth maps and a positive chunk size')
    shape = maps[0].shape
    if len(shape) != 2 or any(d.shape != shape for d in maps):
        raise ValueError('All depth maps must have the same 2D resolution')
    fused = np.empty(shape, dtype=np.float32)
    spread = np.empty(shape, dtype=np.float32)
    for start in range(0, shape[0], chunk_rows):
        end = min(start+chunk_rows, shape[0])
        stacked = np.stack([d[start:end] for d in maps])
        valid = np.isfinite(stacked) & (stacked > 0)
        if np.any(~np.any(valid, axis=0)):
            raise ValueError('Fusion contains pixels with no valid view')
        logs = np.full_like(stacked, np.nan)
        np.log(stacked, out=logs, where=valid)
        center = np.nanmedian(logs, axis=0)
        fused[start:end] = np.exp(center)
        spread[start:end] = 1.4826*np.nanmedian(np.abs(logs-center), axis=0)
    return fused, spread


def sample_view_bank(maps, pixels, count, seed, pixel_sigma=2., depth_sigma=.01):
    """Resample an entire augmentation, preserving across-tree correlations.

    These are correlated model perturbations, not independent observations.
    Holdout here means new random draws, NOT independent real-world imagery.
    """
    from refine_accuracy import local_patch
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(count):
        depth = maps[rng.integers(len(maps))]
        perturbed = pixels + rng.normal(0, pixel_sigma, pixels.shape)
        values = np.array([np.nanmedian(local_patch(depth, u, v, 7)) for u, v in perturbed])
        values *= np.exp(rng.normal(0, depth_sigma, len(pixels)))
        samples.append((perturbed, values))
    return samples

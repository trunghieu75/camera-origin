"""Image-only vertical estimation: full-frame lines, fixed spatial grid, no ROIs."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import numpy as np

from .image_vertical import fit_vertical_direction, focal_components


@dataclass(frozen=True)
class AutomaticVerticalProtocol:
    max_image_dimension: int = 2048
    minimum_line_length_px: float = 35.
    maximum_angle_from_image_vertical_deg: float = 15.
    inlier_angle_deg: float = .35
    grid_columns: int = 3
    grid_rows: int = 3
    maximum_lines_per_cell: int = 48
    minimum_inliers: int = 12
    minimum_inliers_per_supported_cell: int = 6
    minimum_supported_cells: int = 3
    minimum_horizontal_span_fraction: float = .25
    maximum_bootstrap_p95_deg: float = .75
    maximum_principal_sigma_deg: float = 1.5
    systematic_floor_deg: float = .25
    seed: int = 20261021


def grid_ids(segments, size, protocol=AutomaticVerticalProtocol()):
    width, height = size
    mid = (np.asarray(segments)[:, :2] + np.asarray(segments)[:, 2:]) / 2
    columns = np.clip((mid[:, 0] / width * protocol.grid_columns).astype(int), 0, protocol.grid_columns - 1)
    rows = np.clip((mid[:, 1] / height * protocol.grid_rows).astype(int), 0, protocol.grid_rows - 1)
    return rows * protocol.grid_columns + columns


def estimate_from_segments(segments, size, focal, pp, protocol=AutomaticVerticalProtocol()):
    """Never consumes pixels, GPS, camera reference, or dataset-specific regions."""
    fx, fy = focal_components(focal)
    segments = np.asarray(segments, dtype=float).reshape(-1, 4)
    result = {'accepted': False, 'manual_regions_used': False, 'protocol': asdict(protocol),
              'selection_scope': 'entire_image_uniform_grid', 'reference_focal_px': fx,
              'fit_focal_xy_px': [fx, fy],
              'rejection_reasons': [], 'segments_working_px': [], 'inlier_mask': []}
    reasons = result['rejection_reasons']
    if len(segments) < 6:
        reasons.append('TOO_FEW_LINES')
        return result
    groups = grid_ids(segments, size, protocol)
    lengths = np.linalg.norm(segments[:, 2:] - segments[:, :2], axis=1)
    keep = []
    for group in sorted(np.unique(groups)):
        indices = np.flatnonzero(groups == group)
        order = np.argsort(-lengths[indices], kind='stable')
        keep.extend(indices[order[:protocol.maximum_lines_per_cell]].tolist())
    segments, groups = segments[keep], groups[keep]
    result.update({'segments_working_px': segments.tolist(), 'grid_cell_ids': groups.tolist()})
    try:
        fit = fit_vertical_direction(segments, focal, pp, seed=protocol.seed,
                                     angular_inlier_deg=protocol.inlier_angle_deg)
        mask = np.asarray(fit['inlier_mask'], dtype=bool)
        supported = [int(g) for g in np.unique(groups)
                     if np.count_nonzero(mask & (groups == g)) >= protocol.minimum_inliers_per_supported_cell]
        result.update({'measurement': fit, 'inlier_mask': mask.tolist(), 'supported_grid_cells': supported})
        if fit['inlier_count'] < protocol.minimum_inliers: reasons.append('TOO_FEW_INLIERS')
        if len(supported) < protocol.minimum_supported_cells: reasons.append('INSUFFICIENT_SPATIAL_SUPPORT')
        if fit['bootstrap_angular_p95_deg'] > protocol.maximum_bootstrap_p95_deg: reasons.append('BOOTSTRAP_UNSTABLE')
        mid = (segments[:, :2] + segments[:, 2:]) / 2
        span = float(np.ptp(mid[mask, 0]) / size[0]) if mask.any() else 0.
        result['horizontal_support_fraction'] = span
        if span < protocol.minimum_horizontal_span_fraction: reasons.append('SUPPORT_TOO_NARROW')
        if reasons:
            return result
        jackknife = {}
        for group in supported:
            jackknife[str(group)] = fit_vertical_direction(segments[groups != group], focal, pp,
                seed=protocol.seed + group + 1, angular_inlier_deg=protocol.inlier_angle_deg)
        values = np.array([x['direction_camera_world_up'] for x in jackknife.values()])[:, [0, 2]]
        centered = values - values.mean(axis=0)
        covariance = (len(values) - 1) / len(values) * centered.T @ centered
        covariance += np.eye(2) * np.deg2rad(protocol.systematic_floor_deg) ** 2
        principal = np.rad2deg(np.sqrt(np.linalg.eigvalsh(covariance)))
        if principal[-1] > protocol.maximum_principal_sigma_deg: reasons.append('SPATIAL_JACKKNIFE_UNSTABLE')
        result.update({'jackknife': jackknife, 'covariance_xz_rad2': covariance.tolist(),
                       'principal_sigma_deg': principal.tolist(),
                       'component_sigma_deg': np.rad2deg(np.sqrt(np.diag(covariance))).tolist(),
                       'accepted': not reasons,
                       'limitations': 'Grid cells are not independent buildings; engineering covariance does not cover lens distortion or nonvertical scene edges.'})
    except (ValueError, np.linalg.LinAlgError) as error:
        reasons.append('VERTICAL_FIT_FAILED: ' + str(error))
    return result


def automatic_vertical(rgb, focal, protocol=AutomaticVerticalProtocol()):
    """Detect candidates across the full image and return optional Up evidence."""
    import cv2
    from PIL import Image
    image = Image.fromarray(np.asarray(rgb, dtype=np.uint8))
    full_width, full_height = image.size
    image.thumbnail((protocol.max_image_dimension, protocol.max_image_dimension))
    working = np.asarray(image)
    height, width = working.shape[:2]
    sx, sy = full_width / width, full_height / height
    gray = cv2.cvtColor(working, cv2.COLOR_RGB2GRAY)
    detected = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD).detect(gray)[0]
    lines = np.empty((0, 4)) if detected is None else detected.reshape(-1, 4)
    vector = lines[:, 2:] - lines[:, :2]
    length = np.linalg.norm(vector, axis=1)
    angle = np.rad2deg(np.arctan2(np.abs(vector[:, 0]), np.abs(vector[:, 1])))
    candidates = lines[(length >= protocol.minimum_line_length_px) &
                       (angle <= protocol.maximum_angle_from_image_vertical_deg)]
    # Integer thumbnail sizes generally have sx != sy. Use the exact resized
    # intrinsic matrix rather than treating ordinary rounding as bad imagery.
    working_focal = (focal / sx, focal / sy)
    result = estimate_from_segments(candidates, (width, height), working_focal,
                                    ((width - 1) / 2, (height - 1) / 2), protocol)
    result.update({'working_resolution': [width, height], 'full_resolution': [full_width, full_height],
                   'reference_focal_px': float(focal), 'working_focal_px': float(focal / sx),
                   'working_focal_xy_px': list(map(float, working_focal)),
                   'resize_full_per_working_xy': [sx, sy],
                   'resize_mapping': 'pixel centers: full = scale * (working + 0.5) - 0.5; separate fx/fy',
                   'candidate_count_before_cell_cap': len(candidates)})
    if result['accepted']:
        vp = result['measurement']['vanishing_point_homogeneous_px']
        result['vanishing_point_full_resolution_homogeneous_px'] = [
            float(sx * vp[0] + (sx - 1) * vp[2] / 2),
            float(sy * vp[1] + (sy - 1) * vp[2] / 2), float(vp[2])]
    return result

"""Landmark-geometry focal self-calibration without camera ground truth."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera_geometry import CameraIntrinsics, reconstruct_landmarks
from .scale_calibration import pairwise_distances


@dataclass(frozen=True)
class FocalCandidate:
    focal_px: float
    camera_points: np.ndarray
    camera_distances: np.ndarray
    world_distances: np.ndarray
    pair_scales: np.ndarray
    scale_cv: float
    relative_spread: float


@dataclass(frozen=True)
class FocalCalibrationResult:
    focal_source: str
    depth_pro_focal_px: float
    calibrated_focal_px: float
    search_bounds_px: tuple[float, float]
    baseline: FocalCandidate
    calibrated: FocalCandidate


def evaluate_focal_candidate(
    focal_px: float,
    pixels_uv: np.ndarray,
    axial_depths_m: np.ndarray,
    principal_point_px: tuple[float, float],
    world_points: np.ndarray,
) -> FocalCandidate:
    """Evaluate pair-scale consistency for one shared fx=fy candidate."""

    focal = float(focal_px)
    if not np.isfinite(focal) or focal <= 0.0:
        raise ValueError("Candidate focal length must be positive and finite")
    cx, cy = map(float, principal_point_px)
    intrinsics = CameraIntrinsics(fx=focal, fy=focal, cx=cx, cy=cy)
    camera_points = reconstruct_landmarks(pixels_uv, axial_depths_m, intrinsics)
    camera_distances = pairwise_distances(camera_points)
    world_distances = pairwise_distances(world_points)
    pair_scales = world_distances / camera_distances
    mean_scale = float(np.mean(pair_scales))
    scale_cv = float(np.std(pair_scales) / mean_scale)
    median_scale = float(np.median(pair_scales))
    relative_spread = float(
        (np.max(pair_scales) - np.min(pair_scales)) / median_scale
    )
    return FocalCandidate(
        focal_px=focal,
        camera_points=camera_points,
        camera_distances=camera_distances,
        world_distances=world_distances,
        pair_scales=pair_scales,
        scale_cv=scale_cv,
        relative_spread=relative_spread,
    )


def _golden_section_minimize(function, lower: float, upper: float) -> float:
    """Deterministic derivative-free refinement inside a bracket."""

    ratio = (np.sqrt(5.0) - 1.0) / 2.0
    left, right = float(lower), float(upper)
    x1 = right - ratio * (right - left)
    x2 = left + ratio * (right - left)
    y1, y2 = function(x1), function(x2)
    for _ in range(100):
        if right - left <= 1e-10 * max(1.0, abs(left), abs(right)):
            break
        if y1 <= y2:
            right, x2, y2 = x2, x1, y1
            x1 = right - ratio * (right - left)
            y1 = function(x1)
        else:
            left, x1, y1 = x1, x2, y2
            x2 = left + ratio * (right - left)
            y2 = function(x2)
    return 0.5 * (left + right)


def calibrate_focal_from_landmarks(
    depth_pro_focal_px: float,
    pixels_uv: np.ndarray,
    axial_depths_m: np.ndarray,
    principal_point_px: tuple[float, float],
    world_points: np.ndarray,
    lower_multiplier: float = 0.5,
    upper_multiplier: float = 1.5,
    grid_samples: int = 2001,
) -> FocalCalibrationResult:
    """Minimize std(pair scales)/mean(pair scales) using landmark geometry only."""

    base_focal = float(depth_pro_focal_px)
    if base_focal <= 0.0 or not np.isfinite(base_focal):
        raise ValueError("Depth Pro focal length must be positive and finite")
    if not 0.0 < lower_multiplier < upper_multiplier:
        raise ValueError("Focal search multipliers must define a positive interval")
    if grid_samples < 3:
        raise ValueError("At least three grid samples are required")

    lower = lower_multiplier * base_focal
    upper = upper_multiplier * base_focal

    def objective(focal: float) -> float:
        return evaluate_focal_candidate(
            focal,
            pixels_uv,
            axial_depths_m,
            principal_point_px,
            world_points,
        ).scale_cv

    grid = np.linspace(lower, upper, grid_samples)
    values = np.array([objective(value) for value in grid])
    best_index = int(np.argmin(values))
    if best_index == 0 or best_index == len(grid) - 1:
        raise ValueError(
            "Focal optimum reached a search boundary; expand the configured interval"
        )
    calibrated_focal = _golden_section_minimize(
        objective,
        float(grid[best_index - 1]),
        float(grid[best_index + 1]),
    )
    baseline = evaluate_focal_candidate(
        base_focal,
        pixels_uv,
        axial_depths_m,
        principal_point_px,
        world_points,
    )
    calibrated = evaluate_focal_candidate(
        calibrated_focal,
        pixels_uv,
        axial_depths_m,
        principal_point_px,
        world_points,
    )
    return FocalCalibrationResult(
        focal_source="landmark_geometry_self_calibration",
        depth_pro_focal_px=base_focal,
        calibrated_focal_px=calibrated_focal,
        search_bounds_px=(lower, upper),
        baseline=baseline,
        calibrated=calibrated,
    )


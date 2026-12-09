"""Metric depth-scale calibration from landmark-to-landmark distances."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

PAIR_NAMES = ("AB", "AC", "BC")
PAIR_INDICES = ((0, 1), (0, 2), (1, 2))


@dataclass(frozen=True)
class ScaleCalibration:
    pair_names: tuple[str, ...]
    camera_distances: np.ndarray
    world_distances: np.ndarray
    pair_scales: np.ndarray
    scale: float
    relative_spread: float
    relative_rmse: float
    status: str
    warnings: tuple[str, ...]

    def to_dict(self) -> dict:
        values = {f"s_{name}": float(value) for name, value in zip(self.pair_names, self.pair_scales)}
        values.update(
            {
                "s_final": float(self.scale),
                "method": "huber_irls_on_pairwise_distances",
                "relative_spread": float(self.relative_spread),
                "relative_rmse": float(self.relative_rmse),
                "status": self.status,
                "warnings": list(self.warnings),
            }
        )
        return values


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=float)
    if points.shape != (3, 3):
        raise ValueError("Exactly three 3D points in fixed A/B/C order are required")
    return np.array([np.linalg.norm(points[j] - points[i]) for i, j in PAIR_INDICES])


def _huber_scale_fit(camera_distances: np.ndarray, world_distances: np.ndarray) -> float:
    """Fit one positive scale with a robust one-dimensional Huber IRLS."""

    if np.any(camera_distances <= 1e-12) or np.any(world_distances <= 1e-12):
        raise ValueError("All pairwise distances must be non-zero")
    ratios = world_distances / camera_distances
    scale = float(np.median(ratios))
    huber_delta = max(0.05, 0.10 * float(np.median(world_distances)))
    for _ in range(30):
        residual = scale * camera_distances - world_distances
        absolute = np.abs(residual)
        weights = np.ones_like(absolute)
        mask = absolute > huber_delta
        weights[mask] = huber_delta / absolute[mask]
        denominator = float(np.sum(weights * camera_distances * camera_distances))
        updated = float(np.sum(weights * camera_distances * world_distances) / denominator)
        if abs(updated - scale) <= 1e-12 * max(1.0, abs(scale)):
            scale = updated
            break
        scale = updated
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Scale calibration produced a non-positive value")
    return scale


def calibrate_scale(
    camera_points: np.ndarray,
    world_points: np.ndarray,
    relative_spread_threshold: float = 0.25,
    depth_geometry_relative_rmse_threshold: float = 0.15,
) -> ScaleCalibration:
    """Calibrate scale using only the three inter-landmark distances."""

    camera_distances = pairwise_distances(camera_points)
    world_distances = pairwise_distances(world_points)
    ratios = world_distances / camera_distances
    scale = _huber_scale_fit(camera_distances, world_distances)

    median_ratio = float(np.median(ratios))
    relative_spread = float((np.max(ratios) - np.min(ratios)) / max(median_ratio, 1e-12))
    residual = scale * camera_distances - world_distances
    relative_rmse = float(
        np.sqrt(np.mean(residual * residual)) / max(float(np.mean(world_distances)), 1e-12)
    )

    warnings: list[str] = []
    if relative_spread > relative_spread_threshold:
        warnings.append("DEPTH_SCALE_INCONSISTENT")
    if relative_rmse > depth_geometry_relative_rmse_threshold:
        warnings.append("DEPTH_GEOMETRY_INCONSISTENT")
    if not warnings:
        status = "GOOD"
    elif "DEPTH_SCALE_INCONSISTENT" in warnings:
        status = "DEPTH_SCALE_INCONSISTENT"
    else:
        status = "DEPTH_GEOMETRY_INCONSISTENT"
    return ScaleCalibration(
        pair_names=PAIR_NAMES,
        camera_distances=camera_distances,
        world_distances=world_distances,
        pair_scales=ratios,
        scale=scale,
        relative_spread=relative_spread,
        relative_rmse=relative_rmse,
        status=status,
        warnings=tuple(warnings),
    )

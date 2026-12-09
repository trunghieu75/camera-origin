"""Geometry and confidence diagnostics that do not alter measured anchors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GeometryResult:
    side_lengths_xy: np.ndarray
    area_xy: float
    score: float
    status: str


def validate_world_geometry(
    world_points: np.ndarray,
    degenerate_threshold: float = 1e-4,
    near_collinear_threshold: float = 0.02,
) -> GeometryResult:
    """Classify degeneracy from the true ENU landmark geometry only."""

    points = np.asarray(world_points, dtype=float)
    if points.shape != (3, 3):
        raise ValueError("Exactly three ENU points are required")
    xy = points[:, :2]
    ab = float(np.linalg.norm(xy[1] - xy[0]))
    ac = float(np.linalg.norm(xy[2] - xy[0]))
    bc = float(np.linalg.norm(xy[2] - xy[1]))
    area = 0.5 * abs(float(np.cross(xy[1] - xy[0], xy[2] - xy[0])))
    longest_squared = max(ab, ac, bc) ** 2
    score = 0.0 if longest_squared <= 1e-18 else 2.0 * area / longest_squared
    if score <= degenerate_threshold:
        status = "DEGENERATE_COLLINEAR"
    elif score < near_collinear_threshold:
        status = "NEAR_COLLINEAR"
    else:
        status = "GOOD_GEOMETRY"
    return GeometryResult(np.array([ab, ac, bc]), area, score, status)


def localization_status(
    geometry_status: str,
    warnings: list[str] | tuple[str, ...],
) -> str:
    if geometry_status == "DEGENERATE_COLLINEAR":
        return "DEGENERATE_COLLINEAR"
    if geometry_status == "NEAR_COLLINEAR" or warnings:
        return "LOW_CONFIDENCE"
    return "GOOD"


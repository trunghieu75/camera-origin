"""Pinhole reconstruction in the Depth Pro camera convention."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraIntrinsics:
    fx: float
    fy: float
    cx: float
    cy: float


def default_principal_point(width: int, height: int) -> tuple[float, float]:
    """Return the centre of the image in pixel-centre coordinates."""

    return (width - 1.0) / 2.0, (height - 1.0) / 2.0


def pixel_depth_to_camera(
    u: float,
    v: float,
    axial_depth_m: float,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Reconstruct [X right, Y down, Z forward] from one pixel and axial depth."""

    z = float(axial_depth_m)
    if not np.isfinite(z) or z <= 0.0:
        raise ValueError(f"Axial depth must be positive and finite, got {z!r}")
    if intrinsics.fx <= 0.0 or intrinsics.fy <= 0.0:
        raise ValueError("Focal lengths must be positive")
    x = (float(u) - intrinsics.cx) / intrinsics.fx * z
    y = (float(v) - intrinsics.cy) / intrinsics.fy * z
    return np.array([x, y, z], dtype=float)


def reconstruct_landmarks(
    pixels_uv: np.ndarray,
    axial_depths_m: np.ndarray,
    intrinsics: CameraIntrinsics,
) -> np.ndarray:
    """Reconstruct camera-frame points without changing correspondence order."""

    pixels = np.asarray(pixels_uv, dtype=float)
    depths = np.asarray(axial_depths_m, dtype=float)
    if pixels.shape != (len(depths), 2):
        raise ValueError("pixels_uv must have shape (N, 2)")
    return np.vstack(
        [pixel_depth_to_camera(u, v, z, intrinsics) for (u, v), z in zip(pixels, depths)]
    )


def slant_ranges(points_camera: np.ndarray) -> np.ndarray:
    return np.linalg.norm(np.asarray(points_camera, dtype=float), axis=1)


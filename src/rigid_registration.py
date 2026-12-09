"""Proper 3D rigid registration using the Kabsch SVD algorithm."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class RegistrationResult:
    rotation: np.ndarray
    translation: np.ndarray
    predicted_world: np.ndarray
    residuals: np.ndarray
    rmse: float
    determinant: float
    singular_values: np.ndarray


def kabsch_register(camera_points: np.ndarray, world_points: np.ndarray) -> RegistrationResult:
    """Find world = R @ camera + t while enforcing det(R)=+1."""

    camera = np.asarray(camera_points, dtype=float)
    world = np.asarray(world_points, dtype=float)
    if camera.shape != world.shape or camera.ndim != 2 or camera.shape[1] != 3:
        raise ValueError("camera_points and world_points must both have shape (N, 3)")
    if len(camera) < 3:
        raise ValueError("At least three correspondences are required")
    if not np.all(np.isfinite(camera)) or not np.all(np.isfinite(world)):
        raise ValueError("Registration inputs must be finite")

    camera_centroid = camera.mean(axis=0)
    world_centroid = world.mean(axis=0)
    camera_centered = camera - camera_centroid
    world_centered = world - world_centroid
    if np.linalg.matrix_rank(camera_centered, tol=1e-10) < 2:
        raise ValueError("Camera-frame landmarks are collinear; rotation is not observable")
    if np.linalg.matrix_rank(world_centered, tol=1e-10) < 2:
        raise ValueError("World landmarks are collinear; rigid registration is degenerate")

    covariance = camera_centered.T @ world_centered
    u, singular_values, vt = np.linalg.svd(covariance)
    rotation = vt.T @ u.T
    if np.linalg.det(rotation) < 0.0:
        vt[-1, :] *= -1.0
        rotation = vt.T @ u.T
    determinant = float(np.linalg.det(rotation))
    if determinant < 0.0 or not np.isclose(determinant, 1.0, atol=1e-8):
        raise RuntimeError(f"Kabsch failed to produce a proper rotation: det={determinant}")

    translation = world_centroid - rotation @ camera_centroid
    predicted = (rotation @ camera.T).T + translation
    residuals = np.linalg.norm(predicted - world, axis=1)
    rmse = float(np.sqrt(np.mean(residuals * residuals)))
    return RegistrationResult(
        rotation=rotation,
        translation=translation,
        predicted_world=predicted,
        residuals=residuals,
        rmse=rmse,
        determinant=determinant,
        singular_values=singular_values,
    )


def rotation_matrix_to_rpy_deg(rotation: np.ndarray) -> tuple[float, float, float]:
    """Return diagnostic roll, pitch, yaw for R=Rz(yaw)Ry(pitch)Rx(roll)."""

    r = np.asarray(rotation, dtype=float)
    if r.shape != (3, 3):
        raise ValueError("rotation must be 3x3")
    sy = math.hypot(r[0, 0], r[1, 0])
    if sy > 1e-9:
        roll = math.atan2(r[2, 1], r[2, 2])
        pitch = math.atan2(-r[2, 0], sy)
        yaw = math.atan2(r[1, 0], r[0, 0])
    else:
        roll = math.atan2(-r[1, 2], r[1, 1])
        pitch = math.atan2(-r[2, 0], sy)
        yaw = 0.0
    return tuple(math.degrees(value) for value in (roll, pitch, yaw))


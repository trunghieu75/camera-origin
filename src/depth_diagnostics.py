"""Read-only diagnostics for Depth Pro sampling and camera intrinsics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .scale_calibration import PAIR_INDICES, PAIR_NAMES


@dataclass(frozen=True)
class PatchStatistics:
    size: int
    median_m: float
    std_m: float
    min_m: float
    max_m: float
    range_m: float
    valid_fraction: float


def extract_square_patch(
    depth_map: np.ndarray,
    u: float,
    v: float,
    size: int,
) -> np.ndarray:
    """Return an odd square patch, edge padded in depth-map pixel coordinates."""

    depth = np.asarray(depth_map, dtype=float)
    if depth.ndim != 2:
        raise ValueError("depth_map must be two-dimensional")
    if size <= 0 or size % 2 != 1:
        raise ValueError("Patch size must be a positive odd integer")
    radius = size // 2
    centre_u = int(round(float(u)))
    centre_v = int(round(float(v)))
    if not (0 <= centre_u < depth.shape[1] and 0 <= centre_v < depth.shape[0]):
        raise ValueError("Patch centre lies outside the depth map")
    padded = np.pad(depth, ((radius, radius), (radius, radius)), mode="edge")
    shifted_u = centre_u + radius
    shifted_v = centre_v + radius
    return padded[
        shifted_v - radius : shifted_v + radius + 1,
        shifted_u - radius : shifted_u + radius + 1,
    ]


def patch_statistics(
    depth_map: np.ndarray,
    u: float,
    v: float,
    size: int,
) -> PatchStatistics:
    patch = extract_square_patch(depth_map, u, v, size)
    valid = patch[np.isfinite(patch) & (patch > 0.0)]
    if valid.size == 0:
        raise ValueError("Depth patch has no positive finite samples")
    minimum = float(np.min(valid))
    maximum = float(np.max(valid))
    return PatchStatistics(
        size=size,
        median_m=float(np.median(valid)),
        std_m=float(np.std(valid)),
        min_m=minimum,
        max_m=maximum,
        range_m=maximum - minimum,
        valid_fraction=float(valid.size / patch.size),
    )


def pairwise_distance_diagnostics(
    camera_points_raw: np.ndarray,
    world_points: np.ndarray,
    scale: float,
) -> list[dict[str, float | str]]:
    """Compare raw and scaled camera sides against unchanged world sides."""

    camera = np.asarray(camera_points_raw, dtype=float)
    world = np.asarray(world_points, dtype=float)
    if camera.shape != (3, 3) or world.shape != (3, 3):
        raise ValueError("Exactly three ordered 3D camera/world points are required")
    rows: list[dict[str, float | str]] = []
    for pair_name, (i, j) in zip(PAIR_NAMES, PAIR_INDICES):
        raw_distance = float(np.linalg.norm(camera[j] - camera[i]))
        world_distance = float(np.linalg.norm(world[j] - world[i]))
        scaled_distance = float(scale * raw_distance)
        signed_mismatch = scaled_distance - world_distance
        absolute_mismatch = abs(signed_mismatch)
        rows.append(
            {
                "pair": pair_name,
                "world_distance_m": world_distance,
                "raw_camera_distance_m": raw_distance,
                "scaled_camera_distance_m": scaled_distance,
                "signed_mismatch_m": signed_mismatch,
                "absolute_mismatch_m": absolute_mismatch,
                "percentage_mismatch": 100.0 * absolute_mismatch / world_distance,
            }
        )
    return rows


def vertical_depth_profile(
    depth_map: np.ndarray,
    u: float,
    v: float,
    half_span: int = 60,
    band_width: int = 7,
) -> dict[str, np.ndarray]:
    """Sample a vertical centre column and horizontal-band statistics around a click."""

    if band_width <= 0 or band_width % 2 != 1:
        raise ValueError("band_width must be a positive odd integer")
    depth = np.asarray(depth_map, dtype=float)
    centre_u = int(round(float(u)))
    centre_v = int(round(float(v)))
    radius = band_width // 2
    offsets = np.arange(-half_span, half_span + 1, dtype=int)
    rows = np.clip(centre_v + offsets, 0, depth.shape[0] - 1)
    columns = np.clip(
        np.arange(centre_u - radius, centre_u + radius + 1, dtype=int),
        0,
        depth.shape[1] - 1,
    )
    band = depth[np.ix_(rows, columns)]
    valid_band = np.where(np.isfinite(band) & (band > 0.0), band, np.nan)
    return {
        "offset_v_px": offsets,
        "absolute_v_px": rows,
        "centre_depth_m": depth[rows, centre_u],
        "band_median_m": np.nanmedian(valid_band, axis=1),
        "band_min_m": np.nanmin(valid_band, axis=1),
        "band_max_m": np.nanmax(valid_band, axis=1),
    }


def summarize_vertical_profile(profile: dict[str, np.ndarray]) -> dict[str, float]:
    offsets = profile["offset_v_px"]
    values = profile["band_median_m"]

    def median_for(low: int, high: int) -> float:
        mask = (offsets >= low) & (offsets <= high)
        return float(np.nanmedian(values[mask]))

    local_mask = (offsets >= -15) & (offsets <= 15)
    local_values = values[local_mask]
    consecutive_steps = np.abs(np.diff(local_values))
    return {
        "median_above_m": median_for(-15, -5),
        "median_at_click_m": median_for(-2, 2),
        "median_below_m": median_for(5, 15),
        "above_below_difference_m": median_for(5, 15) - median_for(-15, -5),
        "max_single_row_step_within_15px_m": float(np.nanmax(consecutive_steps)),
        "range_within_15px_m": float(np.nanmax(local_values) - np.nanmin(local_values)),
    }


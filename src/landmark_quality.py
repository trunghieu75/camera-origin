"""Depth-only landmark visibility quality assessment."""

from __future__ import annotations

from typing import Any

import numpy as np


QUALITY_THRESHOLDS = {
    "clean_boundary_proximity_max": 0.35,
    "uncertain_vertical_range_ratio_min": 0.12,
    "uncertain_vertical_gradient_ratio_min": 0.085,
}


def assess_landmark_quality(
    landmark_id: str,
    pixel_uv: tuple[float, float],
    patch_rows: list[dict[str, Any]],
    vertical_summary: dict[str, float],
) -> dict[str, Any]:
    """Return a warning-oriented quality class and a GT-independent weight."""

    by_size = {int(row["patch_size"]): row for row in patch_rows}
    if 7 not in by_size or 15 not in by_size:
        raise ValueError(f"{landmark_id} requires 7x7 and 15x15 depth statistics")
    patch7 = by_size[7]
    patch15 = by_size[15]
    depth = float(vertical_summary["median_at_click_m"])
    if depth <= 0.0 or not np.isfinite(depth):
        raise ValueError(f"{landmark_id} has invalid local median depth")

    metrics = {
        "local_std_ratio_7x7": float(patch7["std_m"]) / float(patch7["median_m"]),
        "local_range_ratio_15x15": float(patch15["range_m"])
        / float(patch15["median_m"]),
        "vertical_gradient_ratio": abs(
            float(vertical_summary["above_below_difference_m"])
        )
        / depth,
        "vertical_range_ratio_within_15px": float(
            vertical_summary["range_within_15px_m"]
        )
        / depth,
        "max_single_row_step_ratio": float(
            vertical_summary["max_single_row_step_within_15px_m"]
        )
        / depth,
    }
    normalized_severity = {
        "local_std": min(metrics["local_std_ratio_7x7"] / 0.01, 1.0),
        "local_range": min(metrics["local_range_ratio_15x15"] / 0.10, 1.0),
        "vertical_gradient": min(metrics["vertical_gradient_ratio"] / 0.08, 1.0),
        "vertical_range": min(
            metrics["vertical_range_ratio_within_15px"] / 0.12, 1.0
        ),
        "single_row_step": min(metrics["max_single_row_step_ratio"] / 0.012, 1.0),
    }
    boundary_proximity = float(max(normalized_severity.values()))
    raw_quality = float(1.0 - np.mean(list(normalized_severity.values())))

    if (
        metrics["vertical_range_ratio_within_15px"]
        >= QUALITY_THRESHOLDS["uncertain_vertical_range_ratio_min"]
        or metrics["vertical_gradient_ratio"]
        >= QUALITY_THRESHOLDS["uncertain_vertical_gradient_ratio_min"]
    ):
        classification = "OCCLUDED_OR_UNCERTAIN"
        registration_weight = max(0.15, 0.75 * raw_quality)
    elif boundary_proximity >= QUALITY_THRESHOLDS["clean_boundary_proximity_max"]:
        classification = "BOUNDARY"
        registration_weight = max(0.25, raw_quality)
    else:
        classification = "CLEAN"
        registration_weight = max(0.75, raw_quality)

    return {
        "landmark": landmark_id,
        "pixel_uv_unchanged": [float(pixel_uv[0]), float(pixel_uv[1])],
        "classification": classification,
        "quality_score_0_to_1": raw_quality,
        "boundary_proximity_score_0_to_1": boundary_proximity,
        "registration_weight_raw": float(registration_weight),
        "metrics": metrics,
        "normalized_severity": normalized_severity,
        "patch_statistics": {
            str(size): {
                "median_m": float(row["median_m"]),
                "std_m": float(row["std_m"]),
                "range_m": float(row["range_m"]),
            }
            for size, row in sorted(by_size.items())
        },
        "warning_only_pixel_was_not_moved": True,
    }


def normalize_registration_weights(quality_rows: list[dict[str, Any]]) -> np.ndarray:
    """Normalize depth-derived weights to mean one without camera GT."""

    raw = np.array([row["registration_weight_raw"] for row in quality_rows], dtype=float)
    if np.any(raw <= 0.0) or not np.all(np.isfinite(raw)):
        raise ValueError("Registration weights must be positive and finite")
    return raw / float(np.mean(raw))


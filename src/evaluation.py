"""Post-localization evaluation. No function in this module participates in solving."""

from __future__ import annotations

import numpy as np

from .geodesy import EnuFrame, ecef_to_enu, gps_to_ecef


def horizontal_error_m(
    estimated_enu: np.ndarray,
    ground_truth_latitude: float,
    ground_truth_longitude: float,
    frame: EnuFrame,
) -> tuple[float, np.ndarray]:
    """Compare East/North after localization has already completed."""

    gt_ecef = gps_to_ecef(ground_truth_latitude, ground_truth_longitude, 0.0)
    gt_enu = ecef_to_enu(gt_ecef, frame)
    error = float(np.linalg.norm(np.asarray(estimated_enu, dtype=float)[:2] - gt_enu[:2]))
    return error, gt_enu


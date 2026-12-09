"""Opt-in bridge: teammate Depth Pro execution -> original camera-origin solver.

This bridge uses the teammate's trained-model backend and its native 7x7 depth
sampling. It does not import the teammate's fixed-height positioning solver.
The geometry API accepts only pixels, depth, intrinsics and landmark GPS.
It is the core single-view experiment, not the full automatic vertical / two-view
refinement pipeline in run_autonomous.py. Existing defaults are untouched.
"""
from pathlib import Path
import sys
import time

import numpy as np

from .accuracy_refinement import solve_geometry
from .camera_geometry import default_principal_point, CameraIntrinsics, reconstruct_landmarks
from .depth_diagnostics import pairwise_distance_diagnostics
from .focal_calibration import calibrate_focal_from_landmarks
from .geodesy import EnuFrame, gps_to_ecef, ecef_to_enu, enu_to_ecef, ecef_to_gps
from .geometry_validation import validate_world_geometry


def landmark_arrays(config, image_size):
    """Allowlist only the three landmark correspondences, never camera fields."""
    size = np.asarray(image_size)
    if size.shape != (2,) or np.any(size < 1):
        raise ValueError('Positive width and height required')
    items = config['landmarks']
    if len(items) != 3:
        raise ValueError('Exactly three ordered landmarks required')
    pixels, gps, ids = [], [], []
    for i, item in enumerate(items):
        pixel, point = item['pixel'], item['gps']
        pixels.append([pixel['u'], pixel['v']] if isinstance(pixel, dict) else pixel)
        gps.append([point['latitude'], point['longitude'], point.get('height', 0.)]
                   if isinstance(point, dict) else point)
        ids.append(str(item.get('id', i)))
    pixels, gps = np.asarray(pixels, dtype=float), np.asarray(gps, dtype=float)
    if pixels.shape != (3, 2) or gps.shape != (3, 3) or not np.isfinite(pixels).all() or not np.isfinite(gps).all():
        raise ValueError('Three finite pixel and WGS84 triples required')
    if np.any(pixels < 0) or np.any(pixels >= size):
        raise ValueError('Pixel outside original oriented image')
    if np.any(np.abs(gps[:, 0]) > 90) or np.any(np.abs(gps[:, 1]) > 180):
        raise ValueError('Invalid landmark WGS84 coordinates')
    if len(set(ids)) != 3 or len(np.unique(pixels, axis=0)) != 3:
        raise ValueError('Distinct landmark IDs and pixels required')
    return pixels, gps


def solve_camera_origin_depth(pixels_uv, raw_axial_depths_m, focal_px, image_size,
                              landmarks_gps, self_calibrate=False):
    """Run original scale calibration and unweighted Kabsch; Up is estimated.

    Optional focal self-calibration calls the existing CV-of-pair-scales search
    at its unchanged default bounds. A boundary rejection is reported and keeps
    the supplied-focal result; the search is never expanded using camera GT.
    """
    pixels = np.asarray(pixels_uv, dtype=float)
    z = np.asarray(raw_axial_depths_m, dtype=float)
    gps = np.asarray(landmarks_gps, dtype=float)
    if pixels.shape != (3, 2) or z.shape != (3,) or gps.shape != (3, 3):
        raise ValueError('Three pixel/depth/GPS correspondences required')
    if not np.isfinite(z).all() or np.any(z <= 0) or not np.isfinite(focal_px) or focal_px <= 0:
        raise ValueError('Positive finite axial depth and focal required')
    if len(image_size) != 2 or any(int(s) != s or s < 1 for s in image_size):
        raise ValueError('Positive integer image dimensions required')
    pp = default_principal_point(*image_size)
    frame = EnuFrame(*gps[0])
    world = ecef_to_enu(np.array([gps_to_ecef(*point) for point in gps]), frame)
    quality = validate_world_geometry(world)
    focal = float(focal_px)
    calibration = {'requested': bool(self_calibrate), 'accepted': False,
                   'input_focal_px': focal, 'input_focal_source': 'temporary_team_supplied_focal',
                   'independently_calibrated': False}
    if self_calibrate:
        try:
            fit = calibrate_focal_from_landmarks(focal, pixels, z, pp, world)
        except ValueError as error:
            if 'Focal optimum reached a search boundary' not in str(error):
                raise
            calibration.update(rejection_reason='FOCAL_SEARCH_BOUNDARY',
                               search_bounds_px=[.5*focal, 1.5*focal])
        else:
            focal = fit.calibrated_focal_px
            calibration.update(accepted=True, calibrated_focal_px=focal,
                               search_bounds_px=list(fit.search_bounds_px),
                               baseline_scale_cv=fit.baseline.scale_cv,
                               calibrated_scale_cv=fit.calibrated.scale_cv)
    scale, reg = solve_geometry(focal, pixels, z, pp, world)
    geodetic = ecef_to_gps(*enu_to_ecef(reg.translation, frame))
    raw = reconstruct_landmarks(pixels, z, CameraIntrinsics(focal, focal, *pp))
    return {
        'method': 'camera_origin_global_depth_scale_original_unweighted_kabsch_svd',
        'depth_backend': 'apple_depth_pro_teammate_cpu_execution',
        'camera_enu_m': reg.translation.tolist(), 'camera_gps_wgs84': list(geodetic),
        'estimated_up_m': float(reg.translation[2]), 'camera_height_fixed': False,
        'camera_height_or_ground_truth_used_in_solver': False,
        'focal_px': float(focal), 'principal_point_px': list(pp),
        'focal_source': ('landmark_geometry_self_calibration' if calibration['accepted']
                         else 'temporary_team_supplied_focal_not_independent_calibration'),
        'focal_calibration': calibration, 'scale': scale.to_dict(),
        'raw_axial_depths_m': z.tolist(), 'registration_rmse_m': float(reg.rmse),
        'rotation_matrix': reg.rotation.tolist(), 'det_R': float(reg.determinant),
        'registration_residuals_m': reg.residuals.tolist(),
        'pairwise_distances': pairwise_distance_diagnostics(raw, world, scale.scale),
        'landmark_geometry_status': quality.status,
        'negative_estimated_up': bool(reg.translation[2] < 0),
        'scope': 'single_view_camera_origin_core; automatic_vertical_and_two_view_refinement_not_executed',
    }


class TeamDepthProOriginRuntime:
    """Resident, offline model. Fixed global backend policy for all images."""
    def __init__(self, checkpoint, package_root, threads=4, precision='fast_fc2'):
        if precision not in ('fast_fc2', 'fp32') or type(threads) is not int or threads < 1:
            raise ValueError('Explicit backend and positive CPU thread count required')
        self.package_root = Path(package_root).resolve()
        self.checkpoint = Path(checkpoint).resolve()
        sys.path.insert(0, str(self.package_root/'app'))
        import torch
        import google_colab_v3 as core
        torch.set_num_threads(threads)
        fast = precision == 'fast_fc2'
        start = time.perf_counter()
        self.runner = core.DepthRunner('depth_pro', checkpoint=str(self.checkpoint), device='cpu',
            threads=threads, patch_batch=8, depth_pro_repo=str(self.package_root/'third_party/ml-depth-pro'),
            skip_fov=True, patch_mlp_precision='int8' if fast else 'fp32', quant_backend='x86',
            int8_mlp_scope='fc1', patch_execution='selected',
            extra_int8='patch_qkv_proj_image_fc1' if fast else 'none',
            patch_fc2_int8_blocks=list(range(24)) if fast else [], int8_fc2_chunk_rows=64 if fast else 0)
        self.runner.load()
        self.runner.prepare_execution()
        if any(t.device.type != 'cpu' for t in (*self.runner.model.parameters(), *self.runner.model.buffers())):
            raise ValueError('CPU tensors required')
        self.metadata = {'precision': precision, 'torch': torch.__version__, 'threads': threads,
            'device': 'cpu', 'load_seconds': time.perf_counter()-start,
            'checkpoint_sha256': self.runner.checkpoint_sha256,
            'quantization': self.runner.quantization_info, 'fov_loaded': hasattr(self.runner.model, 'fov'),
            'geometry_solver_imported_from_team': False}

    def predict_depth(self, image_path, pixels_uv, image_size, focal_px):
        # An empty camera-config mapping deliberately prevents height/GT access.
        return self.runner.predict(image_path, np.asarray(pixels_uv, dtype=float), tuple(image_size),
                                   {}, focal_px=float(focal_px))

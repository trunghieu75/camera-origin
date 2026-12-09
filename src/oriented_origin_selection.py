"""Preserve accepted original Camera-origin; try an image-Up SVD fallback."""
import numpy as np
from .autonomous_geometry import geometry
from .camera_geometry import default_principal_point
from .geodesy import enu_to_ecef, ecef_to_gps
from .oriented_camera_origin import solve_oriented_origin


def select_oriented_fallback(baseline, landmarks, pixels, focal, size, vertical):
    """Selection sees validity flags only, never evaluation errors or height."""
    if 'pose_accepted' not in baseline:
        raise ValueError('Original baseline must include its reference-free validity check')
    common = {'camera_reference_used_in_solver': False, 'camera_height_input_m': None,
              'team_WNLS_or_range_calibration_used': False,
              'original_kabsch_source_modified': False, 'landmark_GPS_modified': False,
              'pixel_uv_modified': False, 'focal_locked': True,
              'selection_uses_evaluation_error': False,
              'baseline_pose_accepted': bool(baseline['pose_accepted']),
              'baseline_pose_quality': baseline.get('pose_quality')}
    if baseline['pose_accepted']:
        selected = baseline['selected_result']
        return dict(common, pose_accepted=True, selected_branch='original_camera_origin',
                    selection_reason='ORIGINAL_POSE_ACCEPTED_PRESERVE_EXACTLY',
                    selected_result=selected, camera_enu_m=selected['registration']['translation_enu'],
                    camera_gps_wgs84=list(selected['camera']['gps'].values()),
                    oriented_fallback_evaluated=False)
    depths = baseline['raw_result']['axial_depths_m']
    world, frame = geometry(landmarks)
    candidate = solve_oriented_origin(pixels, depths, focal, default_principal_point(*size),
                                     world, vertical, refine_depth=True)
    if not candidate['pose_accepted']:
        return dict(common, pose_accepted=False, selected_branch=None,
                    selection_reason='ORIGINAL_AND_DIRECTION_SVD_REJECTED', selected_result=None,
                    camera_enu_m=None, camera_gps_wgs84=None,
                    oriented_fallback_evaluated=True, oriented_candidate=candidate)
    point = candidate['camera_enu_m']
    gps = list(ecef_to_gps(*enu_to_ecef(np.asarray(point), frame)))
    selected = {'label': 'image_up_augmented_svd_bounded_depth', 'focal_px': float(focal),
        'camera': {'enu': dict(zip(('east', 'north', 'up'), point)),
                   'gps': dict(zip(('latitude', 'longitude', 'height'), gps))},
        'registration': {'solver': 'original_kabsch_with_two_analytical_image_up_constraints',
            'rotation_matrix': candidate['rotation_matrix'], 'translation_enu': point,
            'det_R': candidate['det_R'], 'rmse_m': candidate['registration_rmse_m']},
        'axial_depths_m': candidate['adjusted_axial_depths_m'],
        'scale_calibration': candidate['scale'], 'oriented_diagnostics': candidate}
    return dict(common, pose_accepted=True, selected_branch='image_up_augmented_svd',
                selection_reason='ORIGINAL_POSE_REJECTED_ACCEPT_DIRECTION_SVD',
                selected_result=selected, camera_enu_m=point, camera_gps_wgs84=gps,
                oriented_fallback_evaluated=True, oriented_candidate=candidate)

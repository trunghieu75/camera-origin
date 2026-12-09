"""Research selection using the existing measurement-noise model.

The old gate rejects *any* increase in nominal three-point registration RMSE,
even if the already computed bounded-depth candidate greatly improves the
joint image-direction/geometry/prior objective. This opt-in selector permits
only that one gate to be reconsidered within the existing geometric sigma.
No Kabsch, scale, focal, depth optimizer, input pixel or landmark is changed.
"""
from copy import deepcopy
import math
import numpy as np
from .autonomous_geometry import geometry
from .oriented_camera_origin import OrientedProtocol
from .oriented_origin_selection import select_oriented_fallback
from .scale_calibration import pairwise_distances


def select_noise_budget_origin(baseline, landmarks, pixels, focal, size, vertical):
    previous = select_oriented_fallback(baseline, landmarks, pixels, focal, size, vertical)
    protocol = OrientedProtocol()
    world, _ = geometry(landmarks)
    sigma = max(protocol.minimum_geometry_sigma_m,
                protocol.geometry_sigma_fraction * float(np.mean(pairwise_distances(world))))
    policy = {'version': 'joint_candidate_geometry_noise_budget_v1',
              'only_reconsidered_gate': 'REGISTRATION_WORSE',
              'geometry_sigma_m': sigma,
              'maximum_rmse_increase_m': sigma,
              'maximum_candidate_rmse_m': protocol.maximum_registration_sigma * sigma,
              'requires_existing_bounded_candidate': True,
              'requires_accepted_vertical_and_no_candidate_quality_warnings': True,
              'requires_lower_existing_joint_objective': True,
              'camera_reference_used': False,
              'hyperparameters_from_existing_oriented_protocol': True,
              'original_scale_kabsch_and_depth_optimizer_changed': False}
    previous['experimental_noise_budget_policy'] = policy
    previous['noise_budget_candidate_selected'] = False
    if not vertical or not vertical.get('accepted'):
        return previous
    if not baseline.get('pose_accepted'):
        return previous
    current = baseline['selected_result']
    nominal = baseline['baseline_result']
    eligible = []
    for name, item in baseline.get('candidates', {}).items():
        if not name.startswith('joint_'):
            continue
        if set(item.get('selection_gate_reasons', [])) != {'REGISTRATION_WORSE'}:
            continue
        quality = item.get('pose_quality') or {}
        if not quality.get('accepted') or quality.get('warnings') or quality.get('rejection_reasons'):
            continue
        numbers = [item.get('focal_px'), item['registration']['rmse_m'],
                   nominal['registration']['rmse_m'], item['selection_score']['objective'],
                   current['selection_score']['objective'], quality.get('image_vertical_disagreement_deg')]
        if any(v is None or not math.isfinite(v) for v in numbers):
            continue
        if not math.isclose(item['focal_px'], focal, rel_tol=0, abs_tol=1e-12):
            continue
        if item['registration']['rmse_m'] > nominal['registration']['rmse_m'] + sigma:
            continue
        if item['registration']['rmse_m'] > protocol.maximum_registration_sigma * sigma:
            continue
        if item['selection_score']['objective'] >= current['selection_score']['objective']:
            continue
        old_angle = (current.get('pose_quality') or {}).get('image_vertical_disagreement_deg')
        if old_angle is None or quality['image_vertical_disagreement_deg'] >= old_angle:
            continue
        # All other existing gates, including sensitivity, negative Up,
        # parameter boundary and <=10% depth changes, remain binding above.
        eligible.append((item['selection_score']['objective'], name, item))
    if not eligible:
        return previous
    _, label, candidate = min(eligible, key=lambda x: (x[0], x[1]))
    selected = deepcopy(candidate)
    previous.update(selected_branch='existing_joint_candidate_with_noise_budget',
                    selection_reason='LOWER_EXISTING_JOINT_OBJECTIVE_WITHIN_EXISTING_GEOMETRY_NOISE_BUDGET',
                    selected_result=selected,
                    camera_enu_m=selected['registration']['translation_enu'],
                    camera_gps_wgs84=list(selected['camera']['gps'].values()),
                    selected_existing_candidate_label=label,
                    noise_budget_candidate_selected=True,
                    selected_pose_quality=selected['pose_quality'])
    return previous

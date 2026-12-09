"""Opt-in development policy; no changes to the original geometry solvers.

Contradictory image-Up evidence uses the existing bounded direction-SVD path.
Only warning-free poses may reconsider a bounded joint-depth candidate, and
its existing conditional sensitivity must not increase. No dataset identity or
camera reference enters selection. This is not an absolute accuracy guarantee.
"""
import math
from .low_confidence_origin_selection import select_low_confidence_origin
from .noise_budget_origin_selection import select_noise_budget_origin


def select_guarded_origin(baseline, landmarks, pixels, focal, size, vertical):
    result = select_low_confidence_origin(baseline, landmarks, pixels, focal, size, vertical)
    policy = {'version': 'warning_first_stable_joint_noise_budget_v1',
              'warning_policy': 'Existing image-Up warning takes precedence; no joint-depth override of warnings',
              'clean_pose_policy': 'Existing bounded candidate within geometric sigma, lower joint objective and nonincreasing conditional sensitivity',
              'new_camera_reference_thresholds': False,
              'camera_reference_used': False,
              'original_solver_modified': False,
              'development_policy_not_independent_validation': True}
    result['guarded_selection_policy'] = policy
    result['guarded_joint_selected'] = False
    quality = baseline.get('pose_quality') or {}
    if not baseline.get('pose_accepted') or quality.get('warnings') or not quality.get('accepted'):
        return result
    candidate = select_noise_budget_origin(baseline, landmarks, pixels, focal, size, vertical)
    if not candidate['noise_budget_candidate_selected']:
        return result
    old = (baseline['selected_result'].get('conditional_sensitivity') or {}).get('horizontal_displacement_p95_m')
    new = (candidate['selected_result'].get('conditional_sensitivity') or {}).get('horizontal_displacement_p95_m')
    if old is None or new is None or not math.isfinite(old) or not math.isfinite(new) or new > old:
        result['guarded_joint_rejection'] = 'CONDITIONAL_SENSITIVITY_NOT_NONINCREASING'
        return result
    candidate['guarded_selection_policy'] = policy
    candidate['guarded_joint_selected'] = True
    return candidate

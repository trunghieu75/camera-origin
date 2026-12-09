"""Conservative reference-free comparison of original and V3-adjusted poses.

This is a development policy, not a guarantee of nonincreasing true error.
Noise audits condition on each selected depth/registration branch; they do not
rerun the complete optimizer or selection under every perturbed measurement.
"""
from copy import deepcopy
import math
import numpy as np
from .autonomous_geometry import geometry
from .camera_geometry import default_principal_point
from .pose_acceptance import assess_pose
from .origin_input_sensitivity import audit_inputs


def select_v3_by_quality(original,candidate,landmarks,pixels,focal,size,vertical):
    policy={'version':'v3_nonincreasing_image_up_and_conditional_stress_v1',
        'camera_reference_used':False,'camera_height_input_m':None,'parameters_tuned_to_camera_error':False,
        'development_policy_not_independent_validation':True,
        'requirements':['Accepted original and candidate','Same supplied focal',
            'Candidate passes physical pose acceptance',
            'Nonincreasing landmark RMSE and pair-scale spread',
            'Nonincreasing image-Up disagreement when an accepted image-Up exists',
            'Nonincreasing horizontal AND Up displacement in each shared fixed stress family',
            'At least one measurable quality improvement'],
        'comparison_tolerance_m':1e-8,'comparison_tolerance_deg':1e-8,'comparison_tolerance_relative':1e-10,
        'stress_steps':{'pixel_px':2.,'depth_log_fraction':.01,'landmark_ENU_m':.10},
        'stress_families_compared':['pixel','depth','landmark_enu'],
        'image_Up_stress_not_used_for_cross_branch_comparison':'Branches can use image-Up differently; nominal independent Up agreement is compared instead',
        'stress_is_conditional_not_absolute_error_bound':True,
        'original_Kabsch_Huber_and_depth_optimizers_changed':False}
    audit={'policy':policy,'candidate_selected':False,'rejection_reasons':[],
           'original':{},'candidate':{}}
    reasons=audit['rejection_reasons'];world,_=geometry(landmarks);pp=default_principal_point(*size)
    if not original.get('pose_accepted'):reasons.append('NO_ACCEPTED_ORIGINAL_FOR_COMPARISON')
    if not candidate.get('pose_accepted'):reasons.append('CANDIDATE_NOT_ACCEPTED')
    items={}
    if not reasons:
        for label,result in [('original',original),('candidate',candidate)]:
            item=result.get('selected_result');items[label]=item
            try:
                if item is None or not math.isclose(item['focal_px'],focal,rel_tol=0,abs_tol=1e-10):
                    raise ValueError('Focal mismatch')
                reg=item['registration'];rotation=np.asarray(reg['rotation_matrix']);translation=np.asarray(reg['translation_enu'])
                if rotation.shape!=(3,3) or translation.shape!=(3,) or not np.isfinite(np.r_[rotation.ravel(),translation]).all():
                    raise ValueError('Invalid pose')
                if not np.allclose(rotation.T@rotation,np.eye(3),rtol=0,atol=1e-7) or not np.isclose(np.linalg.det(rotation),1.,atol=1e-7):
                    raise ValueError('Improper rotation')
                quality=assess_pose(pixels,world,item,vertical,focal,pp)
                audit[label]['pose_quality']=quality
                if label=='candidate' and not quality['accepted']:reasons.append('CANDIDATE_FAILS_PHYSICAL_CHECK')
                audit[label].update(registration_rmse_m=float(reg['rmse_m']),
                    pair_scale_spread=float(item['scale_calibration']['relative_spread']),
                    up_disagreement_deg=quality['image_vertical_disagreement_deg'])
                if not np.isfinite([audit[label]['registration_rmse_m'],audit[label]['pair_scale_spread']]).all():
                    raise ValueError('Invalid residual')
            except (KeyError,TypeError,ValueError) as e:
                reasons.append(label.upper()+'_INVALID_COMPARISON_INPUT');audit[label]['error']=str(e)
    if not reasons:
        a,b=audit['original'],audit['candidate']
        if b['registration_rmse_m']>a['registration_rmse_m']+1e-8:reasons.append('REGISTRATION_RMSE_INCREASED')
        if b['pair_scale_spread']>a['pair_scale_spread']+1e-10:reasons.append('PAIR_SCALE_SPREAD_INCREASED')
        if vertical and vertical.get('accepted'):
            if a['up_disagreement_deg'] is None or b['up_disagreement_deg'] is None:
                reasons.append('IMAGE_UP_COMPARISON_UNAVAILABLE')
            elif b['up_disagreement_deg']>a['up_disagreement_deg']+1e-8:reasons.append('IMAGE_UP_DISAGREEMENT_INCREASED')
    # Avoid costly audits for candidates already rejected by simpler checks.
    if not reasons:
        for label,item in items.items():
            try:
                stress=audit_inputs(pixels,item['axial_depths_m'],focal,pp,world,
                    oriented=item.get('oriented_diagnostics'))
                nominal=np.asarray(stress['nominal_translation_enu_m'])
                if np.linalg.norm(nominal-np.asarray(item['registration']['translation_enu']))>1e-7:
                    raise ValueError('Nominal replay does not reproduce selected registration')
                audit[label]['conditional_stress']=stress
            except (ValueError,KeyError,TypeError,np.linalg.LinAlgError) as e:
                audit[label]['stress_error']=str(e);reasons.append(label.upper()+'_STRESS_UNAVAILABLE')
        if not reasons:
            for family in policy['stress_families_compared']:
                a=audit['original']['conditional_stress']['summary'][family]
                b=audit['candidate']['conditional_stress']['summary'][family]
                if a['failed_trials'] or b['failed_trials']:reasons.append(family.upper()+'_STRESS_TRIAL_FAILED')
                for field in ('horizontal_max_m','up_max_m'):
                    if a[field] is None or b[field] is None or not np.isfinite([a[field],b[field]]).all():
                        reasons.append(family.upper()+'_STRESS_INVALID')
                    elif b[field]>a[field]+1e-8:reasons.append(family.upper()+'_'+field.upper()+'_INCREASED')
    if not reasons:
        a,b=audit['original'],audit['candidate']
        improved=(b['registration_rmse_m']<a['registration_rmse_m']-1e-8 or
                  b['pair_scale_spread']<a['pair_scale_spread']-1e-10)
        if a['up_disagreement_deg'] is not None and b['up_disagreement_deg'] is not None:
            improved |= b['up_disagreement_deg']<a['up_disagreement_deg']-1e-8
        if not improved:
            for family in policy['stress_families_compared']:
                for field in ('horizontal_max_m','up_max_m'):
                    improved |= b['conditional_stress']['summary'][family][field]<a['conditional_stress']['summary'][family][field]-1e-8
        if not improved:reasons.append('NO_MEASURABLE_QUALITY_IMPROVEMENT')
    audit['candidate_selected']=not reasons
    result=deepcopy(candidate if not reasons else original)
    result['v3_quality_selection']=audit
    result['v3_quality_candidate_selected']=not reasons
    result['v3_range_compensation_applied']=not reasons
    return result

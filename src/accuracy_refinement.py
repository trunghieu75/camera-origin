"""Optional upstream accuracy experiments; existing scale/Kabsch stay unchanged.

All functions use landmark geometry, depth and pixels only. Camera reference
position and reference height are deliberately absent from the API.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .camera_geometry import CameraIntrinsics, reconstruct_landmarks
from .geometry_validation import validate_world_geometry
from .rigid_registration import kabsch_register
from .scale_calibration import calibrate_scale, pairwise_distances


@dataclass(frozen=True)
class AccuracyProtocol:
    # Explicit assumptions, not estimated from camera-reference errors.
    focal_log_prior_sigma: float = 0.20
    geometry_sigma_fraction: float = 0.05
    lower_focal_multiplier: float = 0.75
    upper_focal_multiplier: float = 1.25
    grid_samples: int = 201
    max_stability_ratio: float = 1.10
    max_negative_up_fraction: float = 0.05


def solve_geometry(focal, pixels, depths, principal_point, world):
    """Call the original scale fit and original unweighted Kabsch."""
    raw = reconstruct_landmarks(
        pixels, depths, CameraIntrinsics(float(focal), float(focal), *principal_point)
    )
    scale = calibrate_scale(raw, world)
    registration = kabsch_register(scale.scale * raw, world)
    return scale, registration


def stability_summary(translations, nominal_translation, rmses):
    """Conditional sensitivity, not an empirical absolute accuracy interval."""
    translations = np.asarray(translations, dtype=float)
    delta = translations - np.asarray(nominal_translation, dtype=float)
    horizontal = np.linalg.norm(delta[:, :2], axis=1)
    return {
        'sample_count': len(translations),
        'horizontal_displacement_p50_m': float(np.percentile(horizontal, 50)),
        'horizontal_displacement_p95_m': float(np.percentile(horizontal, 95)),
        'enu_std_m': np.std(translations, axis=0).tolist(),
        'negative_up_fraction': float(np.mean(translations[:, 2] < 0)),
        'registration_rmse_p50_m': float(np.percentile(rmses, 50)),
        'registration_rmse_p95_m': float(np.percentile(rmses, 95)),
        'interpretation': 'Sensitivity to the specified pixel/depth perturbations only; not an absolute error bound. GPS uncertainty and model bias are not covered.',
    }


def run_stability(focal, pixels, depths, principal_point, world, samples, batch_backend=None):
    _, nominal = solve_geometry(focal, pixels, depths, principal_point, world)
    if batch_backend is not None:
        trial = batch_backend.trials(focal, samples)
        return stability_summary(trial['translation'], nominal.translation, trial['rmse'])
    translations, rmses = [], []
    for sample_pixels, sample_depths in samples:
        _, result = solve_geometry(focal, sample_pixels, sample_depths, principal_point, world)
        translations.append(result.translation)
        rmses.append(result.rmse)
    return stability_summary(translations, nominal.translation, rmses)


def select_regularized_focal(
    base_focal, pixels, depths, principal_point, world, train_samples,
    heldout_samples, protocol=AccuracyProtocol(), batch_backend=None,
):
    """Minimize expected 3D registration loss plus a focal prior, then gate.

    Samples perturb pixels/depth only. Supplied world landmarks are unchanged
    in every solve. Every focal sees the same training samples. Stability gates
    use an independent random sample bank. No camera GPS is available here.
    """
    base_focal = float(base_focal)
    if not np.isfinite(base_focal) or base_focal <= 0:
        raise ValueError('base_focal must be positive and finite')
    if protocol.focal_log_prior_sigma <= 0 or protocol.geometry_sigma_fraction <= 0:
        raise ValueError('Prior and geometry sigma must be positive')
    if not (0 < protocol.lower_focal_multiplier < 1 < protocol.upper_focal_multiplier):
        raise ValueError('Focal search must contain the baseline')
    if protocol.grid_samples < 3 or not train_samples or not heldout_samples:
        raise ValueError('Require a search grid and nonempty sample banks')
    geometry = validate_world_geometry(world)
    geometry_sigma = protocol.geometry_sigma_fraction * float(np.mean(pairwise_distances(world)))
    lower = base_focal * protocol.lower_focal_multiplier
    upper = base_focal * protocol.upper_focal_multiplier
    focals = np.unique(np.r_[np.linspace(lower, upper, protocol.grid_samples), base_focal])
    curve = []
    for focal in focals:
        scale, reg = solve_geometry(focal, pixels, depths, principal_point, world)
        losses = (batch_backend.trials(focal, train_samples)['rmse']**2 if batch_backend is not None
                  else [solve_geometry(focal, p, z, principal_point, world)[1].rmse**2
                        for p, z in train_samples])
        expected_mse = float(np.mean(losses))
        prior = float((np.log(focal / base_focal) / protocol.focal_log_prior_sigma)**2)
        curve.append({'focal_px': float(focal), 'objective': expected_mse/geometry_sigma**2+prior,
                      'expected_registration_mse_m2': expected_mse, 'prior_penalty': prior,
                      'nominal_registration_rmse_m': float(reg.rmse),
                      'pair_scale_spread_percent': float(100*scale.relative_spread)})
    baseline = next(r for r in curve if r['focal_px'] == base_focal)
    index = int(np.argmin([r['objective'] for r in curve]))
    candidate = curve[index]
    base_stability = run_stability(base_focal,pixels,depths,principal_point,world,heldout_samples,batch_backend)
    candidate_stability = run_stability(candidate['focal_px'],pixels,depths,principal_point,world,heldout_samples,batch_backend)
    reasons = []
    if geometry.status != 'GOOD_GEOMETRY':
        reasons.append('LANDMARK_GEOMETRY_NOT_WELL_CONDITIONED')
    if index in (0,len(curve)-1):
        reasons.append('FOCAL_SEARCH_BOUNDARY')
    if candidate['nominal_registration_rmse_m'] > baseline['nominal_registration_rmse_m']+1e-10:
        reasons.append('NOMINAL_REGISTRATION_WORSE')
    if candidate_stability['horizontal_displacement_p95_m'] > protocol.max_stability_ratio*max(base_stability['horizontal_displacement_p95_m'],1e-9):
        reasons.append('POSE_SENSITIVITY_WORSE')
    if candidate_stability['negative_up_fraction'] > protocol.max_negative_up_fraction:
        reasons.append('NEGATIVE_UP_UNDER_PERTURBATION')
    improved = candidate['objective'] < baseline['objective']-1e-10
    if not improved:
        reasons.append('NO_OBJECTIVE_IMPROVEMENT')
    accepted = not reasons
    return {
        'method': 'regularized_expected_3d_registration',
        'focal_source': 'landmark_geometry_regularized_self_calibration',
        'objective': 'mean(training registration RMSE squared)/(geometry sigma squared) + (log(f/f_DepthPro)/focal prior sigma)^2',
        'geometry_sigma_m': geometry_sigma,
        'geometry_status': geometry.status,
        'baseline': baseline, 'candidate': candidate,
        'baseline_stability': base_stability, 'candidate_stability': candidate_stability,
        'accepted_by_geometry_only': accepted, 'rejection_reasons': reasons,
        'selected_focal_px': candidate['focal_px'] if accepted else base_focal,
        'curve': curve,
        'interpretation': 'Experimental focal estimate with a Depth Pro prior; not an independent calibration or proof of absolute pose accuracy.',
    }


def robust_center_depth(patch, spatial_sigma_px=3.0):
    """Estimate depth at the same clicked pixel by a robust local planar fit.

    Local smoothing can reduce sampling noise, but cannot recover hidden roots
    or remove monocular model bias. It never moves the landmark pixel.
    """
    patch = np.asarray(patch, dtype=float)
    if patch.ndim != 2 or patch.shape[0] != patch.shape[1] or patch.shape[0] % 2 != 1:
        raise ValueError('Require a square odd patch')
    n=patch.shape[0]; offset=np.arange(n)-(n-1)/2
    x,y=np.meshgrid(offset,offset)
    valid=np.isfinite(patch)&(patch>0)
    if np.count_nonzero(valid)<6:
        raise ValueError('Too few valid depth samples')
    design=np.column_stack([np.ones(np.count_nonzero(valid)),x[valid],y[valid]])
    z=patch[valid]
    spatial=np.exp(-(x[valid]**2+y[valid]**2)/(2*spatial_sigma_px**2))
    weights=spatial.copy()
    for _ in range(15):
        coef=np.linalg.lstsq(design*np.sqrt(weights[:,None]),z*np.sqrt(weights),rcond=None)[0]
        residual=z-design@coef
        mad=1.4826*np.median(np.abs(residual-np.median(residual)))
        delta=max(1.5*float(mad),1e-5)
        weights=spatial*np.minimum(1,delta/np.maximum(np.abs(residual),1e-12))
    centre=float(coef[0])
    if not np.isfinite(centre) or centre<=0:
        raise ValueError('Invalid fitted centre depth')
    return {'axial_depth_m':centre,'slope_x_m_per_px':float(coef[1]),
            'slope_y_m_per_px':float(coef[2]),'residual_std_m':float(np.std(residual)),
            'method':'spatial_huber_local_plane_at_unchanged_pixel'}

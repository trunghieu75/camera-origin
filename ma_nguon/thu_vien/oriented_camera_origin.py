"""Independent Camera-origin experiment: image-Up-regularized original SVD.

No range calibration, WNLS, measured camera height, or camera reference enters
this module. Original Huber scale and kabsch_register are called unchanged.
Two symmetric analytical direction constraints encode an image-Up penalty;
they are never presented as surveyed physical landmarks.
"""
from dataclasses import dataclass, asdict
import math
import numpy as np
from .camera_geometry import CameraIntrinsics, reconstruct_landmarks
from .scale_calibration import calibrate_scale, pairwise_distances
from .rigid_registration import kabsch_register
from .image_vertical import direction_from_vanishing_point
from .geometry_validation import validate_world_geometry

DEPTH_BASIS = np.array([[1/math.sqrt(2), 1/math.sqrt(6)],
                        [-1/math.sqrt(2), 1/math.sqrt(6)],
                        [0., -2/math.sqrt(6)]])


@dataclass(frozen=True)
class OrientedProtocol:
    version: str = 'independent_camera_origin_image_up_svd_v1'
    geometry_sigma_fraction: float = .05
    minimum_geometry_sigma_m: float = .10
    minimum_up_sigma_deg: float = 1.
    relative_depth_log_sigma: float = .05
    maximum_relative_depth_fraction: float = .10
    iterations: int = 50
    difference_step: float = 1e-4
    maximum_registration_sigma: float = 3.
    minimum_up_gate_deg: float = 5.


def _geometry(camera, world):
    c, w = np.asarray(camera, dtype=float), np.asarray(world, dtype=float)
    if c.shape != (3, 3) or w.shape != (3, 3) or not np.isfinite(np.r_[c.ravel(), w.ravel()]).all():
        raise ValueError('Three finite corresponding camera and world points required')
    return c, w


def fit_direction_augmented_svd(camera, world, up_camera, direction_weight_m2):
    """Minimize sum||R C_i+t-W_i||² + lambda||R up_camera-Up_ENU||².

    Symmetric pairs at the real centroids add exactly the second term and do
    not change translation centering. The original proper Kabsch solves the
    five-point algebraic problem. Only the three real-point residuals are
    reported as registration RMSE. The objective tolerates measurement noise.
    """
    c, w = _geometry(camera, world)
    g = np.asarray(up_camera, dtype=float)
    if g.shape != (3,) or not np.isfinite(g).all() or np.linalg.norm(g) < 1e-12:
        raise ValueError('Nonzero finite camera Up direction required')
    if not np.isfinite(direction_weight_m2) or direction_weight_m2 < 0:
        raise ValueError('Finite nonnegative direction weight required')
    g = g/np.linalg.norm(g); up = np.array([0., 0., 1.])
    if direction_weight_m2 == 0:
        fit = kabsch_register(c, w)
    else:
        arm = math.sqrt(direction_weight_m2/2)
        cc, wc = c.mean(axis=0), w.mean(axis=0)
        fit = kabsch_register(np.vstack((c, cc+arm*g, cc-arm*g)),
                              np.vstack((w, wc+arm*up, wc-arm*up)))
    predicted = c @ fit.rotation.T + fit.translation
    residual = predicted-w
    up_residual = fit.rotation@g-up
    objective = float(np.sum(residual**2) + direction_weight_m2*(up_residual@up_residual))
    return {'rotation': fit.rotation, 'translation': fit.translation,
            'predicted': predicted, 'residual': residual,
            'rmse_m': float(np.sqrt(np.mean(np.sum(residual**2, axis=1)))),
            'up_angle_deg': float(np.degrees(np.arccos(np.clip((fit.rotation@g)@up, -1, 1)))),
            'objective_m2': objective, 'direction_residual': up_residual,
            'direction_weight_m2': float(direction_weight_m2)}


def _pack(fit, scale, z, ratios, protocol, sigma_geometry, sigma_up_deg, objective, trace):
    rotation, translation = fit['rotation'], fit['translation']
    warnings, reasons = [], []
    if translation[2] <= 0: reasons.append('CAMERA_UP_NONPOSITIVE')
    if fit['rmse_m'] > protocol.maximum_registration_sigma*sigma_geometry:
        reasons.append('LARGE_REAL_LANDMARK_REGISTRATION_RESIDUAL')
    if fit['up_angle_deg'] > max(protocol.minimum_up_gate_deg, 3*sigma_up_deg):
        reasons.append('POSE_DISAGREES_WITH_IMAGE_UP')
    if np.max(np.abs(np.log(ratios))) >= .99*np.log1p(protocol.maximum_relative_depth_fraction):
        warnings.append('DEPTH_ADJUSTMENT_NEAR_FIXED_LIMIT')
    return {'method': 'original_kabsch_with_image_up_direction_constraints',
            'pose_accepted': not reasons, 'status': 'EXPERIMENTAL_3D_POSE' if not reasons else 'REJECTED_ORIENTED_POSE',
            'camera_enu_m': translation.tolist() if not reasons else None,
            'diagnostic_camera_enu_m': translation.tolist(),
            'rotation_matrix': rotation.tolist(), 'det_R': float(np.linalg.det(rotation)),
            'registration_rmse_m': fit['rmse_m'], 'real_landmark_residuals_xyz_m': fit['residual'].tolist(),
            'up_disagreement_deg': fit['up_angle_deg'], 'direction_weight_m2': fit['direction_weight_m2'],
            'geometry_sigma_m': sigma_geometry, 'image_up_sigma_deg': sigma_up_deg,
            'scale': scale.to_dict(), 'depth_multipliers': ratios.tolist(),
            'adjusted_axial_depths_m': (np.asarray(z)*ratios).tolist(),
            'objective': float(objective), 'optimization_trace': trace,
            'warnings': warnings, 'rejection_reasons': reasons,
            'protocol': asdict(protocol), 'camera_reference_used_in_solver': False,
            'camera_height_input_m': None, 'team_WNLS_or_range_calibration_used': False,
            'original_kabsch_source_modified': False, 'real_landmarks_count': 3,
            'analytical_direction_constraints_count': 2,
            'direction_constraints_are_surveyed_landmarks': False,
            'interpretation': 'Regularized approximate 3D pose, not an exact fit to noisy GPS and depth. No absolute accuracy guarantee.'}


def solve_oriented_origin(pixels, depths, focal, pp, world, vertical, *, refine_depth=False,
                          protocol=OrientedProtocol()):
    if min(protocol.geometry_sigma_fraction, protocol.minimum_geometry_sigma_m,
           protocol.minimum_up_sigma_deg, protocol.relative_depth_log_sigma,
           protocol.maximum_relative_depth_fraction, protocol.difference_step) <= 0:
        raise ValueError('Positive fixed uncertainty/bound parameters required')
    pixels, z, world = map(lambda x: np.asarray(x, dtype=float), (pixels, depths, world))
    if pixels.shape != (3, 2) or z.shape != (3,) or world.shape != (3, 3):
        raise ValueError('Three ordered pixel/depth/world measurements required')
    if not np.isfinite(np.r_[pixels.ravel(), z, world.ravel(), focal, pp]).all() or focal <= 0 or min(z) <= 0:
        raise ValueError('Finite measurements, positive focal and depth required')
    if not vertical or not vertical.get('accepted'):
        return {'method': 'original_kabsch_with_image_up_direction_constraints',
                'pose_accepted': False, 'camera_enu_m': None, 'status': 'NO_ACCEPTED_IMAGE_VERTICAL',
                'camera_reference_used_in_solver': False, 'camera_height_input_m': None,
                'team_WNLS_or_range_calibration_used': False}
    up = direction_from_vanishing_point(vertical['vanishing_point_full_resolution_homogeneous_px'], focal, pp)
    sigma_g = max(protocol.minimum_geometry_sigma_m,
                  protocol.geometry_sigma_fraction*float(np.mean(pairwise_distances(world))))
    sigma_up_deg = max(protocol.minimum_up_sigma_deg, max(vertical.get('principal_sigma_deg', [1.])))
    sigma_up = math.radians(sigma_up_deg)
    weight = (sigma_g/sigma_up)**2
    limit = math.log1p(protocol.maximum_relative_depth_fraction)
    def evaluate(x):
        dz = DEPTH_BASIS@x; ratios = np.exp(dz)
        raw = reconstruct_landmarks(pixels, z*ratios, CameraIntrinsics(focal, focal, *pp))
        scale = calibrate_scale(raw, world)
        fit = fit_direction_augmented_svd(scale.scale*raw, world, up, weight)
        residual = np.r_[fit['residual'].ravel()/sigma_g,
                         fit['direction_residual']/sigma_up,
                         dz/protocol.relative_depth_log_sigma]
        return residual, fit, scale, ratios
    x = np.zeros(2); residual, fit, scale, ratios = evaluate(x)
    objective = float(residual@residual); damping = .01
    trace = [{'iteration': 0, 'objective': objective, 'log_depth_parameters': x.tolist()}]
    if refine_depth:
        for iteration in range(protocol.iterations):
            columns = []
            for j in range(2):
                delta = np.zeros(2); delta[j] = protocol.difference_step
                columns.append((evaluate(x+delta)[0]-evaluate(x-delta)[0])/(2*protocol.difference_step))
            jacobian = np.column_stack(columns)
            hessian = jacobian.T@jacobian; gradient = jacobian.T@residual
            if np.max(np.abs(gradient)) < 1e-8: break
            step = np.linalg.solve(hessian+damping*np.diag(np.maximum(np.diag(hessian), 1.)), -gradient)
            trial = x+step
            feasible = bool(np.max(np.abs(DEPTH_BASIS@trial)) <= limit)
            if feasible:
                next_residual, next_fit, next_scale, next_ratios = evaluate(trial)
                next_objective = float(next_residual@next_residual)
            if feasible and next_objective < objective:
                improvement = objective-next_objective
                x, residual, fit, scale, ratios, objective = trial, next_residual, next_fit, next_scale, next_ratios, next_objective
                damping = max(damping/3, 1e-12)
                trace.append({'iteration': iteration+1, 'objective': objective, 'log_depth_parameters': x.tolist()})
                if np.linalg.norm(step) < 1e-8 or improvement < 1e-10: break
            else:
                damping = min(damping*10, 1e12)
                if damping >= 1e12: break
    result = _pack(fit, scale, z, ratios, protocol, sigma_g, sigma_up_deg, objective, trace)
    result['relative_depth_refinement_enabled'] = refine_depth
    result['image_up_camera'] = up.tolist()
    result['landmark_geometry'] = validate_world_geometry(world).status
    if result['landmark_geometry'] != 'GOOD_GEOMETRY':
        result['warnings'].append('WEAK_GPS_TRIANGLE_DIRECTION_PRIOR_DOMINATES')
    return result

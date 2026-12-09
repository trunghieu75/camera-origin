"""Bounded relative-depth/focal refinement upstream of unchanged registration.

Only image-derived depth, pixels and world LANDMARKS enter this module.
Three fitting landmarks do not validate the resulting camera independently.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .accuracy_refinement import solve_geometry, AccuracyProtocol
from .scale_calibration import pairwise_distances

DEPTH_BASIS = np.array([[1/np.sqrt(2), 1/np.sqrt(6)],
                        [-1/np.sqrt(2), 1/np.sqrt(6)],
                        [0., -2/np.sqrt(6)]])


@dataclass(frozen=True)
class JointDepthProtocol:
    minimum_depth_log_sigma: float = .01
    maximum_depth_log_sigma: float = .05
    maximum_depth_fraction: float = .10
    maximum_prior_sigmas: float = 3.
    iterations: int = 50
    finite_difference_step: float = 1e-4


def depth_prior_sigmas(aligned_view_depths, protocol=JointDepthProtocol()):
    values = np.asarray(aligned_view_depths, dtype=float)
    if values.ndim != 2 or values.shape[1] != 3 or np.any(values <= 0):
        raise ValueError('Require positive view-by-three landmark depths')
    logs = np.log(values)
    logs -= np.mean(logs, axis=1, keepdims=True)
    return np.clip(np.std(logs, axis=0, ddof=1), protocol.minimum_depth_log_sigma,
                   protocol.maximum_depth_log_sigma)


def optimize_relative_depth(base_focal, initial_focal, pixels, depths, pp, world,
                            training_samples, depth_sigmas,
                            focal_protocol=AccuracyProtocol(), protocol=JointDepthProtocol(),
                            vertical_vp_px=None, vertical_sigma_deg=1.,
                            vertical_covariance_xz=None, vertical_covariance_focal=None,
                            batch_backend=None):
    """Damped least squares on 3 upstream parameters; never alter Kabsch.

    A zero-sum log-depth correction removes the global-scale gauge. The
    landmark-depth prior resists overfitting three points; it is an engineering
    assumption informed by augmentations, not measured sensor uncertainty.
    """
    depth_sigmas = np.asarray(depth_sigmas, dtype=float)
    if depth_sigmas.shape != (3,) or np.any(depth_sigmas <= 0) or not training_samples:
        raise ValueError('Positive depth sigmas and nonempty sample bank required')
    if vertical_vp_px is not None and vertical_sigma_deg <= 0:
        raise ValueError('Vertical orientation sigma must be positive')
    geometry_sigma = focal_protocol.geometry_sigma_fraction*np.mean(pairwise_distances(world))
    norm = geometry_sigma*np.sqrt(3*len(training_samples))
    lower, upper = np.log([focal_protocol.lower_focal_multiplier, focal_protocol.upper_focal_multiplier])
    limit = np.minimum(np.log1p(protocol.maximum_depth_fraction), protocol.maximum_prior_sigmas*depth_sigmas)

    def feasible(x):
        return lower <= x[0] <= upper and np.all(np.abs(DEPTH_BASIS@x[1:]) <= limit)

    def residuals(x):
        f = base_focal*np.exp(x[0])
        dz = DEPTH_BASIS@x[1:]
        ratio = np.exp(dz)
        geometry = []
        if batch_backend is not None:
            predicted = batch_backend.trials(f, training_samples, ratio)['predicted_world']
            geometry = [((predicted-world)/norm).ravel()]
        else:
            for p, z in training_samples:
                _, reg = solve_geometry(f, p, z*ratio, pp, world)
                geometry.append(((reg.predicted_world-world)/norm).ravel())
        extras=[]
        if vertical_vp_px is not None:
            from .image_vertical import direction_from_vanishing_point,image_up_residual
            target=direction_from_vanishing_point(vertical_vp_px,f,pp)
            _,nominal=solve_geometry(f,pixels,np.asarray(depths)*ratio,pp,world)
            estimated=nominal.rotation[2,:]
            extras=image_up_residual(estimated,target,vertical_sigma_deg,vertical_covariance_xz,
                vertical_covariance_focal,f)
        return np.r_[np.concatenate(geometry), x[0]/focal_protocol.focal_log_prior_sigma, dz/depth_sigmas, extras]

    x = np.array([np.log(initial_focal/base_focal), 0., 0.])
    if not feasible(x):
        raise ValueError('Initial focal outside fixed protocol bounds')
    r = residuals(x); value = float(r@r)
    initial_value = value
    damping = .01
    trace = [{'iteration': 0, 'objective': value, 'parameters': x.tolist()}]
    for step in range(protocol.iterations):
        columns = []
        for j in range(3):
            delta = np.zeros(3); delta[j] = protocol.finite_difference_step
            columns.append((residuals(x+delta)-residuals(x-delta))/(2*protocol.finite_difference_step))
        jacobian = np.column_stack(columns)
        hessian = jacobian.T@jacobian
        update = np.linalg.solve(hessian+damping*np.diag(np.maximum(np.diag(hessian), 1.)), -jacobian.T@r)
        accepted = False
        for fraction in [1., .5, .25, .125, .0625, .03125]:
            candidate = x+fraction*update
            if not feasible(candidate):
                continue
            candidate_r = residuals(candidate)
            candidate_value = float(candidate_r@candidate_r)
            if candidate_value < value-1e-12:
                x, r, value = candidate, candidate_r, candidate_value
                accepted = True
                damping = max(damping/3, 1e-8)
                break
        trace.append({'iteration': step+1, 'objective': value, 'parameters': x.tolist()})
        if not accepted:
            damping *= 10
            if damping > 1e6:
                break
        if accepted and np.linalg.norm(fraction*update) < 1e-7:
            break
    correction = DEPTH_BASIS@x[1:]
    bound_hit = bool(np.any(np.abs(correction) > .99*limit) or min(x[0]-lower, upper-x[0]) < 1e-4)
    return {'focal_px': float(base_focal*np.exp(x[0])),
            'adjusted_axial_depths_m': (np.asarray(depths)*np.exp(correction)).tolist(),
            'depth_multipliers': np.exp(correction).tolist(),
            'depth_log_prior_sigmas': depth_sigmas.tolist(),
            'objective': value, 'initial_objective': initial_value,
            'depth_prior_penalty': float(np.sum((correction/depth_sigmas)**2)),
            'image_vertical_constraint_used': vertical_vp_px is not None,
            'anisotropic_image_vertical_uncertainty_used':vertical_covariance_xz is not None,
            'at_parameter_boundary': bound_hit, 'trace': trace,
            'focal_source': 'landmark_geometry_regularized_self_calibration',
            'depth_source': 'augmentation_depth_with_bounded_landmark_geometry_refinement',
            'interpretation': 'Adjusted landmark estimates, NOT measured depth or a fine-tuned neural model.'}

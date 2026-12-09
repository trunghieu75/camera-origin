"""Reference-free, image-independent orchestration of the existing geometry solvers."""
from __future__ import annotations
from dataclasses import asdict, dataclass, replace
from copy import deepcopy
import numpy as np

from .accuracy_refinement import AccuracyProtocol, select_regularized_focal, run_stability, solve_geometry
from .joint_depth_refinement import JointDepthProtocol, depth_prior_sigmas, optimize_relative_depth
from .depth_ensemble import VIEW_NAMES, align_global_depth, fuse_log_depth
from .scale_calibration import pairwise_distances
from .image_vertical import direction_from_vanishing_point, image_up_residual
from .geodesy import EnuFrame, gps_to_ecef, ecef_to_enu, enu_to_ecef, ecef_to_gps
from .camera_geometry import CameraIntrinsics, reconstruct_landmarks
from .depth_diagnostics import pairwise_distance_diagnostics


@dataclass(frozen=True)
class AutonomousProtocol:
    version: str = 'autonomous_camera_origin_v1'
    training_samples: int = 128
    feasibility_samples: int = 512
    audit_samples: int = 2048
    training_seed: int = 20261008
    feasibility_seed: int = 20261009
    audit_seed: int = 20261012
    pixel_sigma_px: float = 2.
    independent_depth_log_sigma: float = .01
    depth_log_prior_sigma_with_vertical: float = .05
    maximum_depth_fraction: float = .10


def patch(depth, u, v, size=7):
    radius = size // 2
    rows = np.clip(np.arange(round(v) - radius, round(v) + radius + 1), 0, depth.shape[0] - 1)
    cols = np.clip(np.arange(round(u) - radius, round(u) + radius + 1), 0, depth.shape[1] - 1)
    return depth[np.ix_(rows, cols)]


def geometry(landmarks):
    g = landmarks[0]['gps']
    frame = EnuFrame(g['latitude'], g['longitude'], g['height'])
    ecef = np.array([gps_to_ecef(x['gps']['latitude'], x['gps']['longitude'], x['gps']['height']) for x in landmarks])
    return ecef_to_enu(ecef, frame), frame


def empirical_bank(depth, maps, pixels, count, seed, protocol):
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(count):
        index = rng.integers(len(maps))
        shifted = pixels + rng.normal(0, protocol.pixel_sigma_px, pixels.shape)
        all_z = np.array([[np.nanmedian(patch(d, u, v)) for u, v in shifted] for d in maps])
        logs = np.log(all_z)
        error = logs[index] - np.median(logs, axis=0)
        error -= error.mean()
        nominal = np.array([np.nanmedian(patch(depth, u, v)) for u, v in shifted])
        samples.append((shifted, nominal * np.exp(error + rng.normal(0, protocol.independent_depth_log_sigma, 3))))
    return samples


def usable_depth_views(maps, pixels, allow_single_view=False):
    """A crop missing a supplied landmark cannot participate in alignment."""
    usable, excluded = [], []
    for i, depth in enumerate(maps):
        good = True
        for u, v in pixels:
            values = patch(depth, u, v)
            if not np.any(np.isfinite(values) & (values > 0)):
                good = False
                break
        if good:
            usable.append(depth)
        else:
            excluded.append(VIEW_NAMES[i] if i < len(VIEW_NAMES) else str(i))
    if allow_single_view and len(maps) == 1:
        if len(usable) != 1:
            raise ValueError('Original view must contain all landmarks')
    elif len(usable) < 2 or any(name in excluded for name in VIEW_NAMES[:2]):
        raise ValueError('Original and flip views must contain all landmarks')
    return usable, excluded


def pose(label, focal, pixels, depths, pp, world, frame, stability=None):
    depths = np.asarray(depths)
    scale, reg = solve_geometry(focal, pixels, depths, pp, world)
    gps = ecef_to_gps(*enu_to_ecef(reg.translation, frame))
    raw = reconstruct_landmarks(pixels, depths, CameraIntrinsics(focal, focal, *pp))
    return {'label': label, 'focal_px': float(focal), 'axial_depths_m': depths.tolist(),
        'focal_source': 'apple_depth_pro_prediction' if label == 'raw_depth_pro' else 'landmark_geometry_regularized_self_calibration',
        'scale_calibration': scale.to_dict(),
        'camera': {'enu': dict(zip(('east', 'north', 'up'), reg.translation.tolist())),
                   'gps': dict(zip(('latitude', 'longitude', 'height'), map(float, gps)))},
        'registration': {'solver': 'original_unweighted_kabsch_svd', 'rotation_matrix': reg.rotation.tolist(),
                         'translation_enu': reg.translation.tolist(), 'det_R': reg.determinant,
                         'rmse_m': reg.rmse, 'residuals_m': reg.residuals.tolist()},
        'pairwise_distances': pairwise_distance_diagnostics(raw, world, scale.scale),
        'conditional_sensitivity': stability}


def score(item, prior_focal, sigma, depth_sigmas, pixels, pp, world, training, vertical, batch_backend=None):
    f = item['focal_px']
    geometry_sigma = .05 * np.mean(pairwise_distances(world))
    losses = (batch_backend.trials(f, training)['rmse']**2 if batch_backend is not None else
              [solve_geometry(f, p, d, pp, world)[1].rmse ** 2 for p, d in training])
    terms = {'geometry': float(np.mean(losses) / geometry_sigma ** 2),
             'focal_prior': float((np.log(f / prior_focal) / sigma) ** 2),
             'relative_depth_prior': float(np.sum((np.log(item.get('depth_multipliers', [1., 1., 1.])) / depth_sigmas) ** 2)),
             'image_vertical': 0.}
    if vertical.get('accepted'):
        target = direction_from_vanishing_point(vertical['vanishing_point_full_resolution_homogeneous_px'], f, pp)
        found = np.asarray(item['registration']['rotation_matrix'])[2, :]
        residual = image_up_residual(found, target, covariance_xz=vertical['covariance_xz_rad2'],
            reference_focal=vertical['reference_focal_px'], focal=f)
        terms['image_vertical'] = float(residual @ residual)
    return {'objective': float(sum(terms.values())), 'terms': terms}


def candidate_gates(item, baseline, boundary, max_change=.10):
    reasons = []
    if boundary: reasons.append('PARAMETER_AT_BOUNDARY')
    if item['registration']['rmse_m'] > baseline['registration']['rmse_m'] + 1e-10: reasons.append('REGISTRATION_WORSE')
    if item['conditional_sensitivity']['horizontal_displacement_p95_m'] > 1.10 * max(baseline['conditional_sensitivity']['horizontal_displacement_p95_m'], 1e-9): reasons.append('SENSITIVITY_WORSE')
    if item['conditional_sensitivity']['negative_up_fraction'] > .05: reasons.append('NEGATIVE_UP')
    if np.max(np.abs(np.asarray(item['axial_depths_m']) / baseline['axial_depths_m'] - 1)) > max_change: reasons.append('DEPTH_CHANGE_EXCEEDS_LIMIT')
    return reasons


def localize(maps, pixels, landmarks, focal, pp, vertical, exif_focal=None,
             protocol=AutonomousProtocol(), progress=print, batch_backend=None,
             reuse_equivalent_sources=False, allow_single_view=False):
    """No evaluation reference, camera height, manual regions or dataset IDs accepted."""
    world, frame = geometry(landmarks)
    maps, excluded_views = usable_depth_views(maps, pixels, allow_single_view)
    single_view = len(maps) == 1
    reuse_two_views=bool(reuse_equivalent_sources and len(maps)==2)
    if batch_backend is not None:
        from .geometry_acceleration import prepare_lazy_depth_views,FusedDepthView
        maps,factors,view_depths=prepare_lazy_depth_views(maps,pixels)
        if not single_view:
            flip,all_views=FusedDepthView(maps[:2]),FusedDepthView(maps)
    else:
        maps, factors, view_depths = align_global_depth(maps, pixels)
        if not single_view:
            flip, _ = fuse_log_depth(maps[:2])
            all_views, _ = fuse_log_depth(maps)
    sources = {'original': maps[0]}
    if not single_view:
        sources.update(original_plus_flip=flip, all_five=all_views)
    focal_protocol = AccuracyProtocol()
    depth_protocol = replace(JointDepthProtocol(), maximum_depth_fraction=protocol.maximum_depth_fraction)
    if vertical.get('accepted'):
        depth_protocol = replace(depth_protocol, minimum_depth_log_sigma=protocol.depth_log_prior_sigma_with_vertical,
                                 maximum_depth_log_sigma=protocol.depth_log_prior_sigma_with_vertical)
    # One prediction cannot measure augmentation disagreement. Use the already
    # defined upper engineering prior and equally broad simulated depth noise;
    # do not duplicate a map or interpret absent disagreement as confidence.
    sampling_protocol = protocol
    if single_view:
        sigmas = np.full(3, depth_protocol.maximum_depth_log_sigma)
        sampling_protocol = replace(protocol, independent_depth_log_sigma=max(
            protocol.independent_depth_log_sigma, depth_protocol.maximum_depth_log_sigma))
    else:
        sigmas = depth_prior_sigmas(view_depths * factors[:, None], depth_protocol)
    make_bank=empirical_bank
    if batch_backend is not None:
        from .geometry_acceleration import empirical_bank_vectorized
        make_bank=empirical_bank_vectorized
    banks, zs = {}, {}
    for name, depth in sources.items():
        if reuse_two_views and name=='all_five':
            zs[name]=zs['original_plus_flip'];banks[name]=banks['original_plus_flip']
            continue
        zs[name] = np.array([np.median(patch(depth, u, v)) for u, v in pixels])
        banks[name] = (make_bank(depth, maps, pixels, protocol.training_samples, protocol.training_seed, sampling_protocol),
                       make_bank(depth, maps, pixels, protocol.feasibility_samples, protocol.feasibility_seed, sampling_protocol))
    raw_z = zs['original']
    raw = pose('raw_depth_pro', focal, pixels, raw_z, pp, world, frame,
               run_stability(focal, pixels, raw_z, pp, world, banks['original'][1], batch_backend))
    raw['fusion_source'] = 'original'
    # All f-only candidates are compared with the same frozen raw baseline.
    # Search feasible grid points in objective order, without evaluation access.
    baselines, curves = {'raw_depth_pro': raw}, {}
    for name, z in zs.items():
        if reuse_two_views and name=='all_five':
            curves[name]=deepcopy(curves['original_plus_flip'])
            previous=baselines.get('original_plus_flip_regularized')
            if previous is not None:
                item=deepcopy(previous);item.update(label=name+'_regularized',fusion_source=name)
                baselines[item['label']]=item
            continue
        train, checks = banks[name]
        refined = select_regularized_focal(focal, pixels, z, pp, world, train, checks, focal_protocol, batch_backend)
        curves[name] = refined
        candidates = sorted(enumerate(refined['curve']), key=lambda pair: (pair[1]['objective'], pair[0]))
        for index, point in candidates:
            if point['nominal_registration_rmse_m'] > raw['registration']['rmse_m'] + 1e-10:
                continue
            if index in (0, len(refined['curve']) - 1) or refined['geometry_status'] != 'GOOD_GEOMETRY':
                continue
            stable = run_stability(point['focal_px'], pixels, z, pp, world, checks, batch_backend)
            item = pose(name + '_regularized', point['focal_px'], pixels, z, pp, world, frame, stable)
            item['fusion_source'] = name
            item['selection_gate_reasons'] = candidate_gates(item, raw, False)
            if not item['selection_gate_reasons']:
                baselines[item['label']] = item
                break
        progress('FOCAL ' + name + ' complete')
    # Pure geometry/prior score defines the baseline, identically for every image.
    empty_vertical = {'accepted': False}
    for item in baselines.values():
        item['selection_score'] = score(item, focal, .20, sigmas, pixels, pp, world, banks[item['fusion_source']][0], empty_vertical, batch_backend)
    baseline = min(baselines.values(), key=lambda item: (item['selection_score']['objective'], item['label']))
    prior_focal, prior_sigma = focal, .20
    if exif_focal is not None:
        precision = np.array([1 / .20 ** 2, 1 / .10 ** 2])
        prior_focal = float(np.exp(np.dot(precision, np.log([focal, exif_focal])) / precision.sum()))
        prior_sigma = float(1 / np.sqrt(precision.sum()))
    candidates, fits = {}, {}
    for name, z in zs.items():
        if reuse_two_views and name=='all_five':
            fits[name]=deepcopy(fits['original_plus_flip'])
            item=deepcopy(candidates['joint_original_plus_flip'])
            item.update(label='joint_'+name,fusion_source=name)
            candidates[item['label']]=item
            continue
        train, checks = banks[name]
        start = float(np.clip(baseline['focal_px'], .75 * prior_focal, 1.25 * prior_focal))
        fit = optimize_relative_depth(prior_focal, start, pixels, z, pp, world, train, sigmas,
            replace(focal_protocol, focal_log_prior_sigma=prior_sigma), depth_protocol,
            vertical_vp_px=vertical.get('vanishing_point_full_resolution_homogeneous_px') if vertical.get('accepted') else None,
            vertical_covariance_xz=vertical.get('covariance_xz_rad2') if vertical.get('accepted') else None,
            vertical_covariance_focal=vertical.get('reference_focal_px') if vertical.get('accepted') else None,
            batch_backend=batch_backend)
        fits[name] = fit
        ratios, depths = np.asarray(fit['depth_multipliers']), np.asarray(fit['adjusted_axial_depths_m'])
        corrected_train = [(p, d * ratios) for p, d in train]
        stable = run_stability(fit['focal_px'], pixels, depths, pp, world, [(p, d * ratios) for p, d in checks], batch_backend)
        item = pose('joint_' + name, fit['focal_px'], pixels, depths, pp, world, frame, stable)
        item.update({'fusion_source': name, 'depth_multipliers': ratios.tolist(),
                     'focal_source': 'landmark_geometry_self_calibration_with_automatic_image_vertical' if vertical.get('accepted') else 'landmark_geometry_regularized_self_calibration'})
        item['selection_gate_reasons'] = candidate_gates(item, baseline, fit['at_parameter_boundary'])
        item['selection_score'] = score(item, prior_focal, prior_sigma, sigmas, pixels, pp, world, corrected_train, vertical, batch_backend)
        candidates[item['label']] = item
        progress('JOINT ' + name + ' complete')
    baseline['selection_gate_reasons'] = []
    baseline['selection_score'] = score(baseline, prior_focal, prior_sigma, sigmas, pixels, pp, world, banks[baseline['fusion_source']][0], vertical, batch_backend)
    candidates['baseline_fallback'] = baseline
    eligible = {name: value['selection_score']['objective'] for name, value in candidates.items() if not value['selection_gate_reasons']}
    label = min(eligible, key=lambda name: (eligible[name], name))
    selected = candidates[label]
    depth = sources[selected['fusion_source']]
    audit_bank = make_bank(depth, maps, pixels, protocol.audit_samples, protocol.audit_seed, sampling_protocol)
    ratios = np.asarray(selected.get('depth_multipliers', [1., 1., 1.]))
    audit = run_stability(selected['focal_px'], pixels, np.asarray(selected['axial_depths_m']), pp, world, [(p, d * ratios) for p, d in audit_bank], batch_backend)
    return {'selected_label': label, 'selected_result': selected, 'raw_result': raw, 'baseline_result': baseline,
            'candidates': candidates, 'eligible_objectives': eligible, 'focal_curves': curves, 'joint_fits': fits,
            'pixel_uv_unchanged': pixels.tolist(), 'landmark_GPS_unchanged': [list(x['gps'].values()) for x in landmarks],
            'image_vertical_used': bool(vertical.get('accepted')), 'EXIF_prior_used': exif_focal is not None,
            'focal_prior_px': prior_focal, 'focal_log_prior_sigma': prior_sigma,
            'depth_protocol': asdict(depth_protocol), 'post_selection_sensitivity': audit,
            'single_view_only': single_view, 'neural_view_count': len(maps),
            'sampling_protocol': asdict(sampling_protocol),
            'camera_reference_used': False, 'camera_height_used': False, 'manual_ROIs_used': False,
            'excluded_neural_views': excluded_views,
            'all_five_label_note': ('No multi-view fusion; one real predicted map only.' if single_view else
                                    'Uses all available views; a crop without landmark support is automatically excluded.')}

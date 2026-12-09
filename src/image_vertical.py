"""Estimate the camera-frame world-up direction from building line segments."""
from __future__ import annotations
import numpy as np


def focal_components(focal):
    """Accept square pixels or an explicitly resized (fx, fy) intrinsic pair."""
    value = np.asarray(focal, dtype=float)
    if value.ndim == 0:
        fx = fy = float(value)
    elif value.shape == (2,):
        fx, fy = map(float, value)
    else:
        raise ValueError('Focal must be a scalar or an (fx, fy) pair')
    if not np.isfinite([fx, fy]).all() or min(fx, fy) <= 0:
        raise ValueError('Positive finite focal lengths required')
    return fx, fy


def line_data(segments, focal, pp):
    fx, fy = focal_components(focal)
    segments = np.asarray(segments, dtype=float).reshape(-1, 4)
    first, second = segments[:, :2], segments[:, 2:]
    vector = second-first
    lengths = np.linalg.norm(vector, axis=1)
    if np.any(lengths < 1e-8):
        raise ValueError('Zero-length line segment')
    normal = np.column_stack([vector[:, 1], -vector[:, 0]])/lengths[:, None]
    midpoint = (first+second)/2
    center_term = (np.sum(normal*(midpoint-np.asarray(pp)), axis=1)/fy)*-1
    # l @ K @ [qx, -1, qz] = 0 => a*qx + d*qz = b.
    a = np.column_stack([normal[:, 0]*(fx/fy), center_term])
    b = normal[:, 1]
    return a, b, normal, midpoint, vector, lengths


def direction_from_vanishing_point(vp, focal, pp):
    fx, fy = focal_components(focal)
    vp = np.asarray(vp, dtype=float)
    direction = np.array([(vp[0]-pp[0]*vp[2])/fx,
                          (vp[1]-pp[1]*vp[2])/fy, vp[2]])
    direction /= np.linalg.norm(direction)
    return direction if direction[1] < 0 else -direction


def vertical_covariance_at_focal(covariance_xz, reference_focal, focal):
    """First-order angular scaling: near -Y, qx ~ roll, qz ~ pitch.

    A fixed image vanishing point keeps roll approximately constant while
    pitch scales with focal. This approximation is for small tilt angles.
    """
    covariance=np.asarray(covariance_xz,dtype=float)
    if covariance.shape!=(2,2) or np.min(np.linalg.eigvalsh(covariance))<=0:
        raise ValueError('Positive-definite 2-by-2 vertical covariance required')
    if min(reference_focal,focal)<=0:raise ValueError('Positive focals required')
    transform=np.diag([1.,focal/reference_focal])
    return transform@covariance@transform.T


def image_up_residual(estimated,target,sigma_deg=1.,covariance_xz=None,
                      reference_focal=None,focal=None):
    if covariance_xz is None:
        return (np.asarray(estimated)-np.asarray(target))/np.deg2rad(sigma_deg)
    covariance=vertical_covariance_at_focal(covariance_xz,reference_focal,focal)
    difference=np.asarray(estimated)-np.asarray(target)
    delta=difference[[0,2]]
    # X/Z alone cannot distinguish [0,-1,0] from [0,+1,0]. Retain the
    # existing covariance whitening and add its missing oriented Y evidence.
    sigma_y=np.sqrt(np.trace(covariance))
    return np.r_[np.linalg.solve(np.linalg.cholesky(covariance),delta),
                 difference[1]/sigma_y]


def image_line_errors(segments, direction, focal, pp):
    fx, fy = focal_components(focal)
    _, _, _, mid, vector, lengths = line_data(segments, focal, pp)
    direction = np.asarray(direction)
    vp = np.array([fx*direction[0]+pp[0]*direction[2],
                   fy*direction[1]+pp[1]*direction[2], direction[2]])
    predicted = vp[:2]-mid*vp[2]
    norm = np.linalg.norm(predicted, axis=1)*lengths
    sine = np.abs(vector[:, 0]*predicted[:, 1]-vector[:, 1]*predicted[:, 0])/np.maximum(norm, 1e-12)
    return np.rad2deg(np.arcsin(np.clip(sine, 0, 1)))


def fit_vertical_direction(segments, focal, pp, seed=20261011, trials=2000,
                           angular_inlier_deg=.35, bootstrap_samples=300):
    fx, fy = focal_components(focal)
    segments = np.asarray(segments, dtype=float).reshape(-1, 4)
    if len(segments) < 6:
        raise ValueError('At least six architectural lines required')
    a, b, _, mid, _, lengths = line_data(segments, focal, pp)
    weights = np.minimum(lengths, 150.)
    # Avoid hundreds of window segments overwhelming another building region.
    cells = np.floor(mid/250.).astype(int)
    _, inverse, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    weights /= np.sqrt(counts[inverse])
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(trials):
        i = rng.choice(len(segments), 2, replace=False)
        if abs(np.linalg.det(a[i])) < 1e-5:
            continue
        pair = np.linalg.solve(a[i], b[i])
        q = np.array([pair[0], -1., pair[1]])
        if abs(q[0]) > .2 or abs(q[2]) > .5:
            continue
        errors = image_line_errors(segments, q, focal, pp)
        score = np.sum(weights*np.maximum(0, 1-(errors/angular_inlier_deg)**2))
        if best is None or score > best[0]:
            best = (score, q, errors < angular_inlier_deg)
    if best is None:
        raise ValueError('No consistent vertical vanishing direction')
    mask = best[2]
    q = best[1]
    for _ in range(10):
        errors = image_line_errors(segments, q, focal, pp)
        robust = weights*mask*np.minimum(1., .10/np.maximum(errors, 1e-9))
        estimate = np.linalg.lstsq(a*np.sqrt(robust[:, None]), b*np.sqrt(robust), rcond=None)[0]
        q = np.array([estimate[0], -1., estimate[1]])
    q /= np.linalg.norm(q)
    errors = image_line_errors(segments, q, focal, pp)
    mask = errors < angular_inlier_deg
    indices = np.flatnonzero(mask)
    bootstrap = []
    for _ in range(bootstrap_samples):
        ids = rng.choice(indices, len(indices), replace=True)
        est = np.linalg.lstsq(a[ids]*np.sqrt(weights[ids, None]), b[ids]*np.sqrt(weights[ids]), rcond=None)[0]
        point = np.array([est[0], -1., est[1]]); point /= np.linalg.norm(point)
        bootstrap.append(np.rad2deg(np.arccos(np.clip(point@q, -1, 1))))
    vp = [float(fx*q[0]+pp[0]*q[2]), float(fy*q[1]+pp[1]*q[2]), float(q[2])]
    return {'direction_camera_world_up': q.tolist(), 'vanishing_point_homogeneous_px': vp,
            'inlier_count': int(np.sum(mask)), 'line_count': len(segments),
            'inlier_mask': mask.tolist(), 'line_errors_deg': errors.tolist(),
            'inlier_median_error_deg': float(np.median(errors[mask])),
            'bootstrap_angular_p95_deg': float(np.percentile(bootstrap, 95)),
            'angular_inlier_threshold_deg': angular_inlier_deg,
            'interpretation': 'Assumes selected architectural edges are vertical; lens distortion and repeated correlated edges are not modeled.'}

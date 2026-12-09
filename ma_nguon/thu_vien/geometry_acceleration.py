"""Batch repeated uncertainty trials; the final pose still uses the original solver.

The equations, Huber iteration limit/tolerance and proper-rotation correction
are identical to scale_calibration.py and rigid_registration.py. This module
does not change the measurement model, objective, samples, search or gates.
"""
from __future__ import annotations

import numpy as np


def empirical_bank_vectorized(depth, maps, pixels, count, seed, protocol):
    """Same random draws and patch medians as the scalar v1 sampler."""
    rng=np.random.default_rng(seed)
    indices=[]; shifted=[]; noise=[]
    for _ in range(count):
        indices.append(rng.integers(len(maps)))
        shifted.append(pixels+rng.normal(0,protocol.pixel_sigma_px,pixels.shape))
        noise.append(rng.normal(0,protocol.independent_depth_log_sigma,3))
    shifted=np.asarray(shifted);indices=np.asarray(indices);noise=np.asarray(noise)
    centers=np.rint(shifted).astype(np.int64)
    rows=np.clip(centers[...,1,None]+np.arange(-3,4),0,depth.shape[0]-1)
    cols=np.clip(centers[...,0,None]+np.arange(-3,4),0,depth.shape[1]-1)
    def sample(view):
        patches=view[rows[..., :,None],cols[...,None,:]]
        return np.nanmedian(patches,axis=(-2,-1))
    all_z=np.stack([sample(d) for d in maps],axis=1)
    logs=np.log(all_z)
    error=logs[np.arange(count),indices]-np.median(logs,axis=1)
    error-=error.mean(axis=1,keepdims=True)
    depths=sample(depth)*np.exp(error+noise)
    return list(zip(shifted,depths))


class ScaledDepthView:
    def __init__(self,depth,factor):
        self.depth,self.factor=depth,factor
        self.shape=depth.shape

    def __getitem__(self,index):
        return np.asarray(self.depth[index]*self.factor,dtype=np.float32)


class FusedDepthView:
    """Evaluate identical per-pixel fusion only where the solver samples it."""
    def __init__(self,maps):
        self.maps=maps;self.shape=maps[0].shape

    def __getitem__(self,index):
        stacked=np.stack([d[index] for d in self.maps])
        valid=np.isfinite(stacked)&(stacked>0)
        if np.any(~np.any(valid,axis=0)):
            raise ValueError('Fusion contains pixels with no valid view')
        logs=np.full_like(stacked,np.nan)
        np.log(stacked,out=logs,where=valid)
        return np.asarray(np.exp(np.nanmedian(logs,axis=0)),dtype=np.float32)


def prepare_lazy_depth_views(maps,pixels):
    values=[]
    for depth in maps:
        row=[]
        for u,v in pixels:
            u,v=int(round(u)),int(round(v))
            patch=depth[max(v-3,0):v+4,max(u-3,0):u+4]
            valid=patch[np.isfinite(patch)&(patch>0)]
            if not valid.size:raise ValueError('No positive depth at landmark in a view')
            row.append(float(np.median(valid)))
        values.append(row)
    values=np.asarray(values)
    factors=np.exp(np.mean(np.log(values[0]/values),axis=1))
    return [ScaledDepthView(d,f) for d,f in zip(maps,factors)],factors,values


class BatchedGeometry:
    def __init__(self, principal_point, world):
        self.pp = np.asarray(principal_point, dtype=float)
        self.world = np.asarray(world, dtype=float)
        if self.world.shape != (3, 3) or not np.all(np.isfinite(self.world)):
            raise ValueError('Require three finite world landmarks')
        self.centroid = self.world.mean(axis=0)
        self.centered = self.world - self.centroid
        if np.linalg.matrix_rank(self.centered, tol=1e-10) < 2:
            raise ValueError('World landmarks are collinear')
        self.world_distances = np.array([np.linalg.norm(self.world[j]-self.world[i])
                                         for i, j in ((0, 1), (0, 2), (1, 2))])
        self.delta = max(.05, .10 * float(np.median(self.world_distances)))

    def solve(self, focal, pixels, depths):
        pixels, depths = np.asarray(pixels, dtype=float), np.asarray(depths, dtype=float)
        if pixels.ndim != 3 or pixels.shape[1:] != (3, 2) or depths.shape != pixels.shape[:2]:
            raise ValueError('Require batch × three pixels and matching axial depths')
        if not np.all(np.isfinite(pixels)) or not np.all(np.isfinite(depths)) or np.any(depths <= 0):
            raise ValueError('Trials must have finite pixels and positive finite depths')
        focal = np.asarray(focal, dtype=float)
        if np.any(~np.isfinite(focal)) or np.any(focal <= 0):
            raise ValueError('Focal must be finite and positive')
        if focal.ndim:
            focal = focal.reshape(-1, 1, 1)
        camera = np.concatenate(((pixels-self.pp)/focal * depths[..., None], depths[..., None]), axis=2)
        d = np.stack([np.linalg.norm(camera[:, j]-camera[:, i], axis=1)
                      for i, j in ((0, 1), (0, 2), (1, 2))], axis=1)
        if np.any(d <= 1e-12):
            raise ValueError('All pairwise distances must be non-zero')
        scale = np.median(self.world_distances/d, axis=1)
        active = np.ones(len(scale), dtype=bool)
        for _ in range(30):
            absolute = np.abs(scale[:, None]*d-self.world_distances)
            weights = np.ones_like(absolute)
            mask = absolute > self.delta
            weights[mask] = self.delta/absolute[mask]
            updated = np.sum(weights*d*self.world_distances, axis=1)/np.sum(weights*d*d, axis=1)
            converged = np.abs(updated-scale) <= 1e-12*np.maximum(1., np.abs(scale))
            scale = np.where(active, updated, scale)
            active &= ~converged
            if not np.any(active):
                break
        metric = scale[:, None, None]*camera
        means = metric.mean(axis=1)
        centered = metric-means[:, None, :]
        if np.any(np.linalg.matrix_rank(centered, tol=1e-10) < 2):
            raise ValueError('Camera-frame landmarks are collinear')
        covariance = np.swapaxes(centered, 1, 2) @ self.centered
        u, singular, vt = np.linalg.svd(covariance)
        rotation = np.swapaxes(vt, 1, 2) @ np.swapaxes(u, 1, 2)
        reflected = np.linalg.det(rotation) < 0
        vt[reflected, -1, :] *= -1
        rotation = np.swapaxes(vt, 1, 2) @ np.swapaxes(u, 1, 2)
        translation = self.centroid-(rotation @ means[..., None])[..., 0]
        predicted = metric @ np.swapaxes(rotation, 1, 2)+translation[:, None, :]
        residuals = np.linalg.norm(predicted-self.world, axis=2)
        rmse = np.sqrt(np.mean(residuals*residuals, axis=1))
        return {'rotation': rotation, 'translation': translation, 'predicted_world': predicted,
                'residuals': residuals, 'rmse': rmse, 'scale': scale, 'singular_values': singular}

    def trials(self, focal, samples, ratios=None):
        pixels, depths = map(np.asarray, zip(*samples))
        if ratios is not None:
            depths = depths*np.asarray(ratios)
        return self.solve(focal, pixels, depths)

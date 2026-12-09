"""Exact-result speedups for the repeated geometry of one Camera-origin request.

Scope (opt-in context, one request at a time):
* Same Huber scale equations/iterations and the same numpy SVD for Kabsch.
* Same random draws (seed, order, count) for every sampling bank; the draws
  are generated once per request and reused by the baseline and the V3
  geometry pass, which use identical seeds and landmark pixels.  Depth values
  are always sampled from the depth object of the current call.
* In one-view mode the nominal depth view and the only augmentation view are
  the same object; its patch medians are computed once instead of twice.
* NaN-free patches use np.median (odd 49-sample count -> same element as
  np.nanmedian); any patch with NaN falls back to np.nanmedian.
* The collinearity guard keeps np.linalg.matrix_rank for every trial whose
  cheap lower bound on the 2nd singular value is not far above the tolerance.

Nothing here reads camera reference data, changes pixels/GPS/focal, or reuses
depth between images (the context is created and closed per request).
"""
from __future__ import annotations
import numpy as np
from . import geometry_acceleration as ga

_RANK_TOL = 1e-10


def _numpy_huber(d,wd,delta,scale):
    # Identical per-row arithmetic; converged rows are frozen exactly as in
    # the original np.where(active, updated, scale) update.
    rows=np.arange(len(scale))
    for _ in range(30):
        sd=d[rows] if len(rows)<len(scale) else d;sc=scale[rows]
        absolute=np.abs(sc[:,None]*sd-wd)
        weights=np.ones_like(absolute)
        mask=absolute>delta
        weights[mask]=delta/absolute[mask]
        wsd=weights*sd
        updated=np.sum(wsd*wd,axis=1)/np.sum(wsd*sd,axis=1)
        converged=np.abs(updated-sc)<=1e-12*np.maximum(1.,np.abs(sc))
        scale[rows]=updated
        rows=rows[~converged]
        if not len(rows):break
    return scale
_SAFE_SIGMA2 = 1e-6  # >> tolerance; below this the exact matrix_rank decides


def _second_singular_lower_bound(a):
    """sigma2 >= ||C2(A)||_F / (sqrt(3) ||A||_F) for 3x3 A (C2: 2x2 minors)."""
    m00=a[:,1,1]*a[:,2,2]-a[:,1,2]*a[:,2,1]
    m01=a[:,1,0]*a[:,2,2]-a[:,1,2]*a[:,2,0]
    m02=a[:,1,0]*a[:,2,1]-a[:,1,1]*a[:,2,0]
    m10=a[:,0,1]*a[:,2,2]-a[:,0,2]*a[:,2,1]
    m11=a[:,0,0]*a[:,2,2]-a[:,0,2]*a[:,2,0]
    m12=a[:,0,0]*a[:,2,1]-a[:,0,1]*a[:,2,0]
    m20=a[:,0,1]*a[:,1,2]-a[:,0,2]*a[:,1,1]
    m21=a[:,0,0]*a[:,1,2]-a[:,0,2]*a[:,1,0]
    m22=a[:,0,0]*a[:,1,1]-a[:,0,1]*a[:,1,0]
    c2=np.sqrt(m00*m00+m01*m01+m02*m02+m10*m10+m11*m11+m12*m12+m20*m20+m21*m21+m22*m22)
    fro=np.sqrt(np.sum(a*a,axis=(1,2)))
    with np.errstate(divide='ignore',invalid='ignore'):
        return np.where(fro>0,c2/(np.sqrt(3.)*fro)*(1-1e-6),0.)


def rank_below_two(centered):
    bound=_second_singular_lower_bound(centered)
    unsure=~(bound>_SAFE_SIGMA2)
    if not np.any(unsure):return False
    return bool(np.any(np.linalg.matrix_rank(centered[unsure],tol=_RANK_TOL)<2))


class FastBatchedGeometry(ga.BatchedGeometry):
    """Same results as BatchedGeometry.solve; cheaper guards and sample stacking."""
    # Huber scale loop; thu_vien/native_huber.NativeHuber swaps in the bit-identical C loop (20/11/2026).
    huber=staticmethod(_numpy_huber)
    def __init__(self,principal_point,world):
        super().__init__(principal_point,world);self._stacked={}

    def solve(self,focal,pixels,depths):
        pixels,depths=np.asarray(pixels,dtype=float),np.asarray(depths,dtype=float)
        if pixels.ndim!=3 or pixels.shape[1:]!=(3,2) or depths.shape!=pixels.shape[:2]:
            raise ValueError('Require batch × three pixels and matching axial depths')
        if not np.all(np.isfinite(pixels)) or not np.all(np.isfinite(depths)) or np.any(depths<=0):
            raise ValueError('Trials must have finite pixels and positive finite depths')
        focal=np.asarray(focal,dtype=float)
        if np.any(~np.isfinite(focal)) or np.any(focal<=0):
            raise ValueError('Focal must be finite and positive')
        if focal.ndim:focal=focal.reshape(-1,1,1)
        camera=np.concatenate(((pixels-self.pp)/focal*depths[...,None],depths[...,None]),axis=2)
        d=np.stack([np.linalg.norm(camera[:,j]-camera[:,i],axis=1)
                    for i,j in ((0,1),(0,2),(1,2))],axis=1)
        if np.any(d<=1e-12):raise ValueError('All pairwise distances must be non-zero')
        wd=self.world_distances;delta=self.delta
        scale=self.huber(d,wd,delta,np.median(wd/d,axis=1))
        metric=scale[:,None,None]*camera
        means=metric.mean(axis=1)
        centered=metric-means[:,None,:]
        if rank_below_two(centered):raise ValueError('Camera-frame landmarks are collinear')
        covariance=np.swapaxes(centered,1,2)@self.centered
        u,singular,vt=np.linalg.svd(covariance)
        rotation=np.swapaxes(vt,1,2)@np.swapaxes(u,1,2)
        reflected=np.linalg.det(rotation)<0
        if np.any(reflected):
            vt[reflected,-1,:]*=-1
            rotation=np.swapaxes(vt,1,2)@np.swapaxes(u,1,2)
        translation=self.centroid-(rotation@means[...,None])[...,0]
        predicted=metric@np.swapaxes(rotation,1,2)+translation[:,None,:]
        residuals=np.linalg.norm(predicted-self.world,axis=2)
        rmse=np.sqrt(np.mean(residuals*residuals,axis=1))
        return {'rotation':rotation,'translation':translation,'predicted_world':predicted,
                'residuals':residuals,'rmse':rmse,'scale':scale,'singular_values':singular}

    def trials(self,focal,samples,ratios=None):
        key=id(samples);hit=self._stacked.get(key)
        if hit is None or hit[0] is not samples or len(samples)!=hit[3]:
            pixels,depths=map(np.asarray,zip(*samples))
            hit=(samples,pixels,depths,len(samples));self._stacked[key]=hit
        pixels,depths=hit[1],hit[2]
        if ratios is not None:depths=depths*np.asarray(ratios)
        return self.solve(focal,pixels,depths)


class _DrawCache:
    def __init__(self):self.items={}
    def get(self,pixels,count,seed,views,protocol):
        key=(np.asarray(pixels,dtype=float).tobytes(),np.shape(pixels),int(count),int(seed),int(views),
             float(protocol.pixel_sigma_px),float(protocol.independent_depth_log_sigma))
        hit=self.items.get(key)
        if hit is None:
            rng=np.random.default_rng(seed);indices=[];shifted=[];noise=[]
            for _ in range(count):
                indices.append(rng.integers(views))
                shifted.append(pixels+rng.normal(0,protocol.pixel_sigma_px,pixels.shape))
                noise.append(rng.normal(0,protocol.independent_depth_log_sigma,3))
            hit=(np.asarray(shifted),np.asarray(indices),np.asarray(noise));self.items[key]=hit
        return hit


def _patch_median(patches):
    nan=np.isnan(patches).any(axis=(-2,-1))
    out=np.median(patches,axis=(-2,-1))
    if np.any(nan):out[nan]=np.nanmedian(patches[nan],axis=(-2,-1))
    return out


def make_fast_bank(cache):
    def empirical_bank_fast(depth,maps,pixels,count,seed,protocol):
        shifted,indices,noise=cache.get(pixels,count,seed,len(maps),protocol)
        shifted=shifted.copy()  # samples own their arrays, as in the original
        centers=np.rint(shifted).astype(np.int64)
        rows=np.clip(centers[...,1,None]+np.arange(-3,4),0,depth.shape[0]-1)
        cols=np.clip(centers[...,0,None]+np.arange(-3,4),0,depth.shape[1]-1)
        memo={}
        def sample(view):
            hit=memo.get(id(view))
            if hit is None or hit[0] is not view:
                hit=(view,_patch_median(view[rows[...,:,None],cols[...,None,:]]));memo[id(view)]=hit
            return hit[1]
        all_z=np.stack([sample(d) for d in maps],axis=1)
        logs=np.log(all_z)
        error=logs[np.arange(count),indices]-np.median(logs,axis=1)
        error-=error.mean(axis=1,keepdims=True)
        depths=sample(depth)*np.exp(error+noise)
        return list(zip(shifted,depths))
    return empirical_bank_fast


class FastGeometryContext:
    """Install exact-result geometry speedups for ONE request; restore on exit."""
    def __enter__(self):
        from . import locked_focal_geometry as lfg
        self.cache=_DrawCache();self.saved=[(ga,'BatchedGeometry',ga.BatchedGeometry),
            (lfg,'empirical_bank_vectorized',lfg.empirical_bank_vectorized)]
        ga.BatchedGeometry=FastBatchedGeometry
        lfg.empirical_bank_vectorized=make_fast_bank(self.cache)
        return self
    def __exit__(self,*args):
        for module,name,value in reversed(self.saved):setattr(module,name,value)
        self.saved.clear();self.cache.items.clear()

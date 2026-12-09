"""Local depth-only sampling experiments; input pixels and model are immutable.

Nominal local corrections are propagated to the existing sampling bank. These
are adjusted measurements, never raw neural predictions or newly inferred depth.
"""
import numpy as np


def local_depth_estimate(depth, u, v, mode):
    if mode not in ('center_component','inverse_plane'):
        raise ValueError('Unknown fixed sampling experiment')
    h,w=depth.shape; x,y=int(round(u)),int(round(v))
    base=np.asarray(depth[max(y-3,0):min(y+4,h),max(x-3,0):min(x+4,w)])
    if not np.isfinite(base).all() or np.any(base<=0):
        raise ValueError('Complete original positive 7x7 support required')
    original=float(np.median(base))
    radius=3 if mode=='center_component' else 7
    if x<radius or y<radius or x+radius>=w or y+radius>=h:
        return original,{'fallback':'IMAGE_EDGE','median7_m':original,'adjustment_multiplier':1.}
    patch=np.asarray(depth[y-radius:y+radius+1,x-radius:x+radius+1],dtype=float)
    if not np.isfinite(patch).all() or np.any(patch<=0):
        return original,{'fallback':'INCOMPLETE_QUERY_SUPPORT','median7_m':original,'adjustment_multiplier':1.}
    if mode=='center_component':
        logs=np.log(patch);center=logs[radius,radius]
        adjacent=np.r_[np.diff(logs,axis=0).ravel(),np.diff(logs,axis=1).ravel()]
        sigma=1.4826*np.median(abs(adjacent-np.median(adjacent)))
        threshold=max(.01,3*sigma)
        allowed=abs(logs-center)<=threshold
        seen=np.zeros_like(allowed);queue=[(radius,radius)];seen[radius,radius]=True
        while queue:
            a,b=queue.pop()
            for da,db in ((-1,0),(1,0),(0,-1),(0,1)):
                i,j=a+da,b+db
                if 0<=i<len(patch) and 0<=j<len(patch) and allowed[i,j] and not seen[i,j]:
                    seen[i,j]=True;queue.append((i,j))
        if seen.sum()<9:
            return original,{'fallback':'TOO_FEW_CONNECTED_SAMPLES','median7_m':original,'adjustment_multiplier':1.}
        estimate=float(np.median(patch[seen]));extra={'connected_samples':int(seen.sum()),'log_threshold':float(threshold)}
    else:
        yy,xx=np.mgrid[-radius:radius+1,-radius:radius+1]
        design=np.c_[np.ones(patch.size),xx.ravel(),yy.ravel()]
        target=(1/patch).ravel();spatial=np.exp(-(xx.ravel()**2+yy.ravel()**2)/(2*3.**2))
        weights=spatial.copy();beta=None
        for _ in range(8):
            root=np.sqrt(weights)
            beta=np.linalg.lstsq(design*root[:,None],target*root,rcond=None)[0]
            residual=target-design@beta
            sigma=max(1e-8,1.4826*np.median(abs(residual-np.median(residual))))
            weights=spatial*np.minimum(1.,1.345*sigma/np.maximum(abs(residual),1e-15))
        inv=float(beta[0]+beta[1]*(u-x)+beta[2]*(v-y))
        if inv<=0 or not np.isfinite(inv):
            return original,{'fallback':'INVALID_LOCAL_PLANE','median7_m':original,'adjustment_multiplier':1.}
        estimate=1/inv;extra={'inverse_depth_plane_coefficients':beta.tolist(),'fit_samples':int(patch.size)}
    ratio=estimate/original
    if abs(np.log(ratio))>np.log1p(.10):
        return original,{'fallback':'EXCEEDS_EXISTING_10_PERCENT_BOUND','median7_m':original,'adjustment_multiplier':1.,'proposal_multiplier':float(ratio)}
    return estimate,dict(extra,fallback=None,median7_m=original,adjusted_depth_m=estimate,adjustment_multiplier=float(ratio))


class RegionalAdjustedDepth:
    """Apply a declared per-landmark correction only to existing valid queries."""
    def __init__(self,depth,pixels,ratios):
        self.depth=depth;self.shape=depth.shape
        self.pixels=np.asarray(pixels,dtype=float);self.ratios=np.asarray(ratios,dtype=float)
        if self.pixels.shape!=(3,2) or self.ratios.shape!=(3,) or not np.isfinite(self.ratios).all() or min(self.ratios)<=0:
            raise ValueError('Three finite positive local multipliers required')
    def __getitem__(self,index):
        if not isinstance(index,tuple) or len(index)!=2:raise TypeError('Explicit 2D query required')
        row,col=index
        if isinstance(row,slice):row=np.arange(*row.indices(self.shape[0]))[:,None]
        if isinstance(col,slice):col=np.arange(*col.indices(self.shape[1]))[None,:]
        row,col=np.broadcast_arrays(row,col)
        distances=(col[...,None]-self.pixels[:,0])**2+(row[...,None]-self.pixels[:,1])**2
        label=np.argmin(distances,axis=-1)
        return np.asarray(self.depth[index]*self.ratios[label],dtype=np.float32)

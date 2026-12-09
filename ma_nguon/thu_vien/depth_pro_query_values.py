"""Evaluate official align_corners=False inverse-depth resampling at queries.

The full original-sized output is never allocated on GPU. Missing CPU samples
remain NaN, exactly as the old certified sparse map; they are not new evidence.
FP32 kernel rounding can differ and is independently measured by the trial.
"""
import numpy as np


class QueryValueMap:
    def __init__(self,shape,flat_indices,values):
        self.shape=tuple(shape);self.dtype=np.dtype('float32')
        self.indices=np.asarray(flat_indices,dtype=np.int64)
        self.values=np.asarray(values,dtype=np.float32)
        if (len(self.shape)!=2 or min(self.shape)<1 or self.indices.ndim!=1
                or self.values.shape!=self.indices.shape or not len(self.indices)
                or np.any(np.diff(self.indices)<=0) or self.indices[0]<0 or self.indices[-1]>=np.prod(self.shape)
                or not np.all(np.isfinite(self.values)&(self.values>0))):
            raise ValueError('Sorted distinct valid query indices and positive finite values required')

    def __getitem__(self,index):
        if isinstance(index,np.ndarray) and index.dtype==np.bool_:
            if index.shape!=self.shape:raise ValueError('Boolean mask resolution mismatch')
            flat=np.flatnonzero(index)
        elif isinstance(index,tuple) and len(index)==2:
            row,col=index
            if isinstance(row,slice):row=np.arange(*row.indices(self.shape[0]))[:,None]
            if isinstance(col,slice):col=np.arange(*col.indices(self.shape[1]))[None,:]
            row,col=np.broadcast_arrays(row,col)
            if np.any(row<0) or np.any(row>=self.shape[0]) or np.any(col<0) or np.any(col>=self.shape[1]):
                raise ValueError('Query outside original image')
            flat=row*self.shape[1]+col
        else:raise TypeError('Two-dimensional index or boolean mask required')
        flat=np.asarray(flat);at=np.searchsorted(self.indices,flat)
        safe=np.minimum(at,len(self.indices)-1)
        known=(at<len(self.indices))&(self.indices[safe]==flat)
        return np.where(known,self.values[safe],np.float32(np.nan))


def query_axial_depth(canonical_inverse_depth,focal_px,original_size,flat_indices):
    """Same scale -> bilinear inverse depth -> clamp -> reciprocal ordering."""
    import torch
    width,height=map(int,original_size)
    inverse=canonical_inverse_depth
    if inverse.ndim!=4 or tuple(inverse.shape[:2])!=(1,1) or inverse.dtype!=torch.float32:
        raise ValueError('One FP32 canonical inverse-depth plane required')
    ids=torch.as_tensor(flat_indices,dtype=torch.int64,device=inverse.device)
    if ids.ndim!=1 or not len(ids) or width<1 or height<1 or bool(((ids<0)|(ids>=width*height)).any()):
        raise ValueError('Valid original-resolution query indices required')
    focal=torch.as_tensor(focal_px,device=inverse.device,dtype=torch.float32)
    if focal.numel()!=1 or not bool(torch.isfinite(focal).all()&(focal>0).all()):
        raise ValueError('One positive finite focal required')
    scaled=(inverse*(width/focal)).reshape(inverse.shape[-2:])
    sh,sw=scaled.shape
    # Match CUDA float accumulation in source-coordinate construction. The
    # float64 product followed by FP32 cast represents one rounded fused step.
    rows=torch.div(ids,width,rounding_mode='floor');cols=ids%width
    sy=float(np.float32(sh/height));sx=float(np.float32(sw/width))
    y=((rows.to(torch.float64)+.5)*sy-.5).to(torch.float32).clamp(min=0)
    x=((cols.to(torch.float64)+.5)*sx-.5).to(torch.float32).clamp(min=0)
    y0=y.floor().to(torch.int64).clamp(max=sh-1);x0=x.floor().to(torch.int64).clamp(max=sw-1)
    y1=(y0+1).clamp(max=sh-1);x1=(x0+1).clamp(max=sw-1)
    wy=y-y0;wx=x-x0
    top=(1-wx)*scaled[y0,x0]+wx*scaled[y0,x1]
    bottom=(1-wx)*scaled[y1,x0]+wx*scaled[y1,x1]
    interpolated=(1-wy)*top+wy*bottom
    return torch.reciprocal(interpolated.clamp(min=1e-4,max=1e4))

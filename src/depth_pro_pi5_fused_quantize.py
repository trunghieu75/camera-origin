"""Pi 5: one native call per Linear for dynamic activation quantisation.

Replaces, inside a context, the PyTorch sequence used by DotLinear and
PiGroupedLinear (min/max -> _choose_qparams_per_tensor -> quantize_per_tensor
-> int_repr, per tensor or per 64-row group) with native/pi5_quantize_groups.so.
The multipliers are still computed with the same PyTorch float32 products and
the SDOT kernels are unchanged, so outputs must be bit-identical; any native
failure (e.g. non-finite input) falls back to the original PyTorch code.
"""
from pathlib import Path
import ctypes
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
LIBRARY=ROOT/'native/pi5_quantize_groups.so'


class FusedQuantizer:
    def __init__(self,threads=4,library=LIBRARY):
        self.lib=ctypes.CDLL(str(library));self.fn=self.lib.depthpro_quantize_groups
        self.fn.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
        self.fn.restype=ctypes.c_int;self.threads=threads;self.calls=0;self.fallbacks=0

    def quantize(self,flat,group_rows):
        m,k=flat.shape;groups=1 if not group_rows else (m+group_rows-1)//group_rows
        q=torch.empty((m,k),dtype=torch.uint8);scales=np.empty(groups,dtype=np.float64);zps=np.empty(groups,dtype=np.int32)
        status=self.fn(flat.data_ptr(),m,k,group_rows,q.data_ptr(),scales.ctypes.data,zps.ctypes.data,self.threads)
        if status:return None
        self.calls+=1;return q,scales,zps


class FusedQuantizeRunner:
    """Patch DotLinear/PiGroupedLinear forward for the duration of the context."""
    def __init__(self,threads=4):self.quantizer=FusedQuantizer(threads);self.saved=None

    def __enter__(self):
        from .depth_pro_pi5_dot import DotLinear
        from .depth_pro_pi5_grouped_dispatch import PiGroupedLinear
        if self.saved is not None:raise RuntimeError('Context already entered')
        fq=self.quantizer;dot_forward,grouped_forward=DotLinear.forward,PiGroupedLinear.forward
        self.saved=(DotLinear,dot_forward,PiGroupedLinear,grouped_forward)

        def dot(this,x):
            if this.chunk_rows or x.device.type!='cpu' or x.dtype!=torch.float32 or torch.is_grad_enabled() or x.shape[-1]!=this.in_features:
                fq.fallbacks+=1;return dot_forward(this,x)
            flat=x.reshape(-1,this.in_features).contiguous()
            if not len(flat):fq.fallbacks+=1;return dot_forward(this,x)
            r=fq.quantize(flat,0)
            if r is None:fq.fallbacks+=1;return dot_forward(this,x)
            q,scales,zps=r
            multiplier=this.scales*float(scales[0])
            output=torch.empty((len(flat),this.out_features),dtype=torch.float32)
            status=this.library.fn(q.data_ptr(),this.packed.data_ptr(),this.sums.data_ptr(),multiplier.data_ptr(),this.bias.data_ptr(),
                output.data_ptr(),len(flat),this.in_features,this.out_features,int(zps[0]),this.threads)
            if status:raise RuntimeError('Native SDOT shape/argument check failed')
            return output.reshape(*x.shape[:-1],this.out_features)

        def grouped(this,x):
            source=this.source
            if x.device.type!='cpu' or x.dtype!=torch.float32 or torch.is_grad_enabled():
                fq.fallbacks+=1;return grouped_forward(this,x)
            flat=x.reshape(-1,this.in_features).contiguous()
            if not len(flat):fq.fallbacks+=1;return grouped_forward(this,x)
            r=fq.quantize(flat,64)
            if r is None:fq.fallbacks+=1;return grouped_forward(this,x)
            q,scales,zps=r
            # same float32 products as source.scales*float(scale) per group, stacked
            factors=torch.stack([source.scales*float(s) for s in scales])
            zeros=torch.from_numpy(zps)
            out=torch.empty((len(flat),this.out_features),dtype=torch.float32)
            status=this.fn(q.data_ptr(),source.packed.data_ptr(),source.sums.data_ptr(),factors.data_ptr(),source.bias.data_ptr(),
                out.data_ptr(),zeros.data_ptr(),len(flat),this.in_features,this.out_features,64,source.threads)
            if status:raise RuntimeError('Pi grouped SDOT arguments rejected')
            return out.reshape(*x.shape[:-1],this.out_features)

        DotLinear.forward=dot;PiGroupedLinear.forward=grouped
        return self

    def __exit__(self,*args):
        if self.saved:
            DotLinear,dot_forward,PiGroupedLinear,grouped_forward=self.saved
            DotLinear.forward=dot_forward;PiGroupedLinear.forward=grouped_forward;self.saved=None

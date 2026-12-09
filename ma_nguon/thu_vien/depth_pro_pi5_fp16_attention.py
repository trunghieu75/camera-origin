"""Opt-in Pi 5 native FP16 attention (native/pi5_attention_f16.cpp) for Depth Pro SDPA.

Replaces F.scaled_dot_product_attention only for CPU FP32 4-D (B,H,N,64) calls
without mask/dropout/causal/explicit scale (the timm ViT path of Depth Pro).
Weights, QKV/proj INT8 layers, blocks, tokens and decoder are unchanged.
Rounding differs from PyTorch FP32; full 16-image validation is required.
"""
from pathlib import Path
import ctypes
import platform
import torch
import torch.nn.functional as F

ROOT=Path(__file__).resolve().parents[1]
LIBRARY=ROOT/'native/pi5_attention_f16.so'
LIBRARY_V3=ROOT/'native/pi5_attention_f16_v3.so'
# v4 = v2 source built with -DFAST_SOFTMAX (same Q.K/P.V, faster softmax)
LIBRARY_V4=ROOT/'native/pi5_attention_f16_v4.so'
# v5 = v4 + -DPV_REG16 (P.V FP32 accumulators in registers; bit-identical to v4)
LIBRARY_V5=ROOT/'native/pi5_attention_f16_v5.so'


class NativeFP16Attention:
    def __init__(self,threads=4,merge=8,merge_pv=8,library=None,version=2):
        if platform.machine().lower() not in ('aarch64','arm64') or 'asimdhp' not in Path('/proc/cpuinfo').read_text():
            raise RuntimeError('ARM64 FP16 vector arithmetic (asimdhp) required')
        if version not in (2,3,4,5):raise ValueError('Kernel version 2-5')
        library=library or {2:LIBRARY,3:LIBRARY_V3,4:LIBRARY_V4,5:LIBRARY_V5}[version]
        self.lib=ctypes.CDLL(str(library));self.fn=getattr(self.lib,'depthpro_attention_f16_v3' if version==3 else 'depthpro_attention_f16');self.version=version
        self.fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*3+[ctypes.c_float]+[ctypes.c_int]*3;self.fn.restype=ctypes.c_int
        self.threads=threads;self.merge=merge;self.merge_pv=merge_pv;self.previous=None;self.calls=0;self.fallbacks=0

    def attention(self,q,k,v):
        b,h,n,d=q.shape
        q,k,v=q.contiguous(),k.contiguous(),v.contiguous()
        out=torch.empty((b,h,n,d),dtype=torch.float32)
        status=self.fn(q.data_ptr(),k.data_ptr(),v.data_ptr(),out.data_ptr(),b*h,n,d,float(d**-.5),self.merge,self.merge_pv,self.threads)
        if status:raise RuntimeError('Native FP16 attention argument check failed')
        return out

    def __enter__(self):
        if self.previous is not None:raise RuntimeError('Context already entered')
        self.previous=F.scaled_dot_product_attention;previous=self.previous;state=self
        def sdpa(q,k,v,*args,**kwargs):
            if (not args and q.device.type=='cpu' and q.dtype==k.dtype==v.dtype==torch.float32 and q.ndim==4
                    and q.shape==k.shape==v.shape and q.shape[-1]==64 and not torch.is_grad_enabled()
                    and kwargs.get('attn_mask') is None and not kwargs.get('is_causal',False)
                    and float(kwargs.get('dropout_p',0.))==0. and kwargs.get('scale') is None
                    and set(kwargs)<= {'attn_mask','dropout_p','is_causal','scale'}):
                state.calls+=1;return state.attention(q,k,v)
            state.fallbacks+=1;return previous(q,k,v,*args,**kwargs)
        F.scaled_dot_product_attention=sdpa
        return self

    def __exit__(self,*args):
        if self.previous is not None:F.scaled_dot_product_attention=self.previous;self.previous=None

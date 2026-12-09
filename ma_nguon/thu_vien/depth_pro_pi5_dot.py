"""Opt-in experimental SDOT kernel; same INT8 values and dynamic grouping."""
from pathlib import Path
import ctypes
import platform
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]


class DotLibrary:
    def __init__(self):
        if platform.machine().lower() not in ('aarch64','arm64') or 'asimddp' not in Path('/proc/cpuinfo').read_text():
            raise RuntimeError('ARM64 dot-product instructions required')
        self.lib=ctypes.CDLL(str(ROOT/'native/pi5_int8_dot.so'))
        self.fn=self.lib.depthpro_dot_u8s8
        self.fn.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*5;self.fn.restype=ctypes.c_int


class DotLinear(nn.Module):
    def __init__(self,source,library,chunk_rows=0,threads=4):
        super().__init__()
        w=source.weight()
        if w.qscheme()!=torch.per_channel_affine or w.q_per_channel_axis()!=0 or torch.count_nonzero(w.q_per_channel_zero_points()):
            raise ValueError('Verified symmetric per-channel INT8 weights required')
        self.out_features,self.in_features=w.shape
        if self.in_features%16 or self.out_features%4 or chunk_rows not in (0,64):raise ValueError('Unsupported dimensions/grouping')
        raw=w.int_repr().contiguous()
        packed=raw.reshape(self.out_features//4,4,self.in_features//16,16).permute(0,2,1,3).contiguous()
        self.register_buffer('packed',packed)
        self.register_buffer('sums',raw.sum(1,dtype=torch.int32).contiguous())
        self.register_buffer('scales',w.q_per_channel_scales().float().contiguous())
        self.register_buffer('bias',source.bias().detach().clone().contiguous())
        self.library=library;self.chunk_rows=chunk_rows;self.threads=threads

    def forward(self,x):
        if x.device.type!='cpu' or x.dtype!=torch.float32 or torch.is_grad_enabled() or x.shape[-1]!=self.in_features:
            raise ValueError('CPU FP32 inference tensor required')
        flat=x.reshape(-1,self.in_features).contiguous()
        output=torch.empty((len(flat),self.out_features),dtype=torch.float32)
        chunk=self.chunk_rows or len(flat)
        if len(flat)==0:raise ValueError('Empty activation not supported')
        for start in range(0,len(flat),chunk):
            value=flat[start:start+chunk]
            scale,zero=torch._choose_qparams_per_tensor(value,False)
            quantized=torch.quantize_per_tensor(value,scale,zero,torch.quint8).int_repr()
            multiplier=self.scales*float(scale)
            target=output[start:start+chunk]
            status=self.library.fn(quantized.data_ptr(),self.packed.data_ptr(),self.sums.data_ptr(),multiplier.data_ptr(),self.bias.data_ptr(),target.data_ptr(),len(value),self.in_features,self.out_features,int(zero),self.threads)
            if status:raise RuntimeError('Native SDOT shape/argument check failed')
        return output.reshape(*x.shape[:-1],self.out_features)


class DotRunner:
    def __init__(self,runner,threads=4):
        self.runner=runner;self.threads=threads;self.library=DotLibrary();self.originals=[]
    def __enter__(self):
        from .depth_pro_active_int8 import expected_linear_names
        try:
            for name in sorted(expected_linear_names()):
                parent,key=name.rsplit('.',1);parent=self.runner.model.get_submodule(parent);old=getattr(parent,key)
                new=DotLinear(old,self.library,64 if name.endswith('.mlp.fc2') else 0,self.threads)
                self.originals.append((parent,key,old));setattr(parent,key,new)
        except BaseException:
            self.__exit__(None,None,None);raise
        return self
    def __exit__(self,*args):
        for parent,key,old in reversed(self.originals):setattr(parent,key,old)
        self.originals.clear()

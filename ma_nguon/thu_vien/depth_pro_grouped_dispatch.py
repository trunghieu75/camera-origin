"""Exactly the old64-row activation groups, fused native dispatch for FC2."""
from pathlib import Path
import os,ctypes
import torch
from torch import nn

class GroupedDispatchLinear(nn.Module):
    def __init__(self,source,fn):
        super().__init__()
        self.source=source;self.in_features=source.in_features;self.out_features=source.out_features;self.fn=fn
        if source.chunk_rows!=64:raise ValueError('Only original FC2 64-row groups are supported')
    def forward(self,x):
        if x.dtype!=torch.float32 or x.device.type!='cpu' or torch.is_grad_enabled():raise ValueError('CPU FP32 inference required')
        flat=x.reshape(-1,self.in_features).contiguous();source=self.source
        raw=[];multipliers=[];zeros=[]
        for value in flat.split(64):
            scale,zero=torch._choose_qparams_per_tensor(value,False)
            raw.append(torch.quantize_per_tensor(value,scale,zero,torch.quint8).int_repr())
            multipliers.append(source.scales*float(scale));zeros.append(zero)
        if not raw:raise ValueError('Nonempty input required')
        a=torch.cat(raw);factors=torch.stack(multipliers);zp=torch.tensor(zeros,dtype=torch.int32)
        output=torch.empty((len(flat),self.out_features),dtype=torch.float32)
        status=self.fn(a.data_ptr(),source.weight_raw.data_ptr(),source.sums.data_ptr(),factors.data_ptr(),source.bias.data_ptr(),output.data_ptr(),zp.data_ptr(),len(flat),self.in_features,self.out_features,64,4)
        if status:raise RuntimeError('Native grouped dispatch rejected arguments')
        return output.reshape(*x.shape[:-1],self.out_features)

class GroupedDispatchRunner:
    def __init__(self,runner):self.runner=runner;self.saved=[];self.library=None;self.directory=None
    def __enter__(self):
        from .depth_pro_portable_int8 import PortableLinear
        if os.name!='nt':raise RuntimeError('Windows x86 prototype, not a measured Pi implementation')
        self.directory=os.add_dll_directory(str(Path(__file__).resolve().parents[1]/'native'))
        self.library=ctypes.CDLL(str(Path(__file__).resolve().parents[1]/'native/portable_int8_x86_grouped.dll'))
        fn=self.library.portable_dot_grouped;fn.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*5;fn.restype=ctypes.c_int
        try:
            for name,op in list(self.runner.model.named_modules()):
                if not isinstance(op,PortableLinear) or not name.endswith('.mlp.fc2'):continue
                parent,key=name.rsplit('.',1);owner=self.runner.model.get_submodule(parent)
                new=GroupedDispatchLinear(op,fn);self.saved.append((owner,key,op));setattr(owner,key,new)
            if len(self.saved)!=24:raise ValueError('Expected24 FC2 modules')
        except BaseException:self.__exit__(None,None,None);raise
        return self
    def __exit__(self,*args):
        for parent,key,old in reversed(self.saved):setattr(parent,key,old)
        self.saved.clear()
        if self.directory:self.directory.close();self.directory=None

"""Pi5 SDOT scheduling experiment with original64-row quantization groups."""
from pathlib import Path
import platform,ctypes
import torch
from torch import nn

class PiGroupedLinear(nn.Module):
    def __init__(self,source,fn):
        super().__init__();self.source=source;self.fn=fn
        self.in_features=source.in_features;self.out_features=source.out_features
        if source.chunk_rows!=64:raise ValueError('Only original64-row FC2 activation groups supported')
    def forward(self,x):
        source=self.source
        if x.device.type!='cpu' or x.dtype!=torch.float32 or torch.is_grad_enabled():raise ValueError('CPU FP32 inference input required')
        flat=x.reshape(-1,self.in_features).contiguous();raw=[];scales=[];zero=[]
        for value in flat.split(64):
            scale,zp=torch._choose_qparams_per_tensor(value,False)
            raw.append(torch.quantize_per_tensor(value,scale,zp,torch.quint8).int_repr())
            scales.append(source.scales*float(scale));zero.append(zp)
        if not raw:raise ValueError('Nonempty input required')
        a=torch.cat(raw);factors=torch.stack(scales);zeros=torch.tensor(zero,dtype=torch.int32)
        out=torch.empty((len(flat),self.out_features),dtype=torch.float32)
        status=self.fn(a.data_ptr(),source.packed.data_ptr(),source.sums.data_ptr(),factors.data_ptr(),source.bias.data_ptr(),out.data_ptr(),zeros.data_ptr(),len(flat),self.in_features,self.out_features,64,source.threads)
        if status:raise RuntimeError('Pi grouped SDOT arguments rejected')
        return out.reshape(*x.shape[:-1],self.out_features)

class PiGroupedRunner:
    def __init__(self,runner):self.runner=runner;self.saved=[];self.library=None
    def __enter__(self):
        from .depth_pro_pi5_dot import DotLinear
        if platform.machine().lower() not in ('aarch64','arm64'):raise RuntimeError('Pi ARM64 SDOT host required')
        self.library=ctypes.CDLL(str(Path(__file__).resolve().parents[1]/'native/pi5_int8_dot_grouped.so'))
        fn=self.library.depthpro_dot_u8s8_grouped;fn.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*5;fn.restype=ctypes.c_int
        try:
            for name,op in list(self.runner.model.named_modules()):
                if not isinstance(op,DotLinear) or not name.endswith('.mlp.fc2'):continue
                parent,key=name.rsplit('.',1);owner=self.runner.model.get_submodule(parent)
                self.saved.append((owner,key,op));setattr(owner,key,PiGroupedLinear(op,fn))
            if len(self.saved)!=24:raise ValueError('Expected24 FC2 SDOT modules')
        except BaseException:self.__exit__(None,None,None);raise
        return self
    def __exit__(self,*args):
        for owner,key,old in reversed(self.saved):setattr(owner,key,old)
        self.saved.clear()

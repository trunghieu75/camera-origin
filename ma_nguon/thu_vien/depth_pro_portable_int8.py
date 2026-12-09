"""Research x86 execution of the Pi's exact weights/activation convention.

Signed INT8 matrix multiplication with INT32 accumulation avoids the x86
dynamic-Linear activation convention. Not a claim of bitwise cross-platform
equality for the remaining FP32 attention, convolutions and image decoding.
"""
import torch
import ctypes, os
from pathlib import Path
from torch import nn


class PortableLinear(nn.Module):
    def __init__(self, source, chunk_rows=0):
        super().__init__()
        weight = source.weight()
        if weight.qscheme() != torch.per_channel_affine or weight.q_per_channel_axis() != 0 or torch.count_nonzero(weight.q_per_channel_zero_points()):
            raise ValueError('Symmetric per-channel INT8 source required')
        raw = weight.int_repr().contiguous()
        self.out_features, self.in_features = raw.shape
        self.register_buffer('weight_t', raw.T.contiguous())
        self.register_buffer('weight_raw', raw)
        self.register_buffer('sums', raw.sum(1, dtype=torch.int32))
        self.register_buffer('scales', weight.q_per_channel_scales().float())
        self.register_buffer('bias', source.bias().detach().clone())
        self.chunk_rows = chunk_rows
        self.native = None
        if os.name == 'nt':
            self.dll_dir = os.add_dll_directory(str(Path(__file__).resolve().parents[1]/'native'))
            self.native_lib = ctypes.CDLL(str(Path(__file__).resolve().parents[1]/'native/portable_int8_x86.dll'))
            self.native = self.native_lib.portable_dot
            self.native.argtypes = [ctypes.c_void_p]*6 + [ctypes.c_int]*5
            self.native.restype = ctypes.c_int

    def forward(self, x):
        if x.device.type != 'cpu' or x.dtype != torch.float32 or torch.is_grad_enabled():
            raise ValueError('CPU FP32 inference tensor required')
        flat = x.reshape(-1, self.in_features).contiguous()
        if not len(flat): raise ValueError('Nonempty input required')
        output = torch.empty((len(flat), self.out_features), dtype=torch.float32)
        chunk = self.chunk_rows or len(flat)
        for start in range(0, len(flat), chunk):
            value = flat[start:start+chunk]
            scale, zero = torch._choose_qparams_per_tensor(value, False)
            raw = torch.quantize_per_tensor(value, scale, zero, torch.quint8).int_repr()
            if self.native:
                multiplier = self.scales*float(scale)
                target = output[start:start+len(value)]
                status = self.native(raw.data_ptr(), self.weight_raw.data_ptr(), self.sums.data_ptr(), multiplier.data_ptr(), self.bias.data_ptr(), target.data_ptr(), len(value), self.in_features, self.out_features, int(zero), 4)
                if status: raise RuntimeError('Portable native arguments rejected')
                continue
            signed = (raw.to(torch.int16)-128).to(torch.int8)
            accum = torch._int_mm(signed, self.weight_t)
            accum += (128-int(zero))*self.sums
            output[start:start+chunk] = accum.float()*(self.scales*float(scale)) + self.bias
        return output.reshape(*x.shape[:-1], self.out_features)


class PortableInt8Loading:
    """Explicit scoped staging; production ARM host restrictions stay default."""
    def __enter__(self):
        from . import depth_pro_active_int8 as loader
        self.loader = loader; self.original = loader.load_prepared_int8
        original = self.original
        def load(runner, torch_module):
            return original(runner, torch_module, research_portable_x86=True)
        loader.load_prepared_int8 = load
        return self

    def __exit__(self, *args):
        self.loader.load_prepared_int8 = self.original


def install_portable(runner):
    from .depth_pro_active_int8 import expected_linear_names
    for name in sorted(expected_linear_names()):
        parent, key = name.rsplit('.', 1)
        owner = runner.model.get_submodule(parent)
        setattr(owner, key, PortableLinear(getattr(owner, key), 64 if name.endswith('.mlp.fc2') else 0))
    runner.quantization_info = {**runner.quantization_info,
                               'backend': 'portable_signed_int_mm_pi_quantization',
                               'weight_requantization_performed': False,
                               'source_quantization_backend': 'qnnpack'}

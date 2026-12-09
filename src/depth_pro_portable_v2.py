"""Opt-in laptop kernel: register-tiled AVX2 INT8 GEMM (native/portable_int8_x86_v2.cpp).

Same weights, same activation quantisation, same integer convention and FP32 epilogue as the
current portable kernels; verified bit-identical (tests/test_portable_int8_v2_kernel.py).
Weights are packed once on entry (extra ~0.3 GB while active). Windows x86 only.
"""
from pathlib import Path
import os, ctypes
import torch

DLL = Path(__file__).resolve().parents[1] / 'native/portable_int8_x86_v2.dll'


class PortableV2Kernel:
    def __init__(self, runner, threads=4):
        self.runner = runner; self.threads = threads; self.saved = []; self.handle = None; self.directory = None
        self.calls = 0; self.packed_bytes = 0

    def __enter__(self):
        from .depth_pro_portable_int8 import PortableLinear
        from .depth_pro_grouped_dispatch import GroupedDispatchLinear
        if os.name != 'nt': raise RuntimeError('Windows x86 AVX2 laptop kernel only')
        self.directory = os.add_dll_directory(str(Path(__file__).resolve().parents[1]/'native'))
        self.handle = ctypes.CDLL(str(DLL)); P, I = ctypes.c_void_p, ctypes.c_int
        pack = self.handle.v2_pack; pack.argtypes = [P, I, I, P]; pack.restype = I
        dot = self.handle.v2_dot; dot.argtypes = [P] * 7 + [I] * 5; dot.restype = I
        try:
            packs = {}
            for op in self.runner.model.modules():
                if isinstance(op, PortableLinear) and id(op) not in packs:
                    n, k = op.out_features, op.in_features
                    if k % 2 or n % 16: raise ValueError(f'Unsupported shape {n}x{k}')
                    buf = torch.empty(n * k, dtype=torch.int8)
                    if pack(op.weight_raw.data_ptr(), k, n, buf.data_ptr()): raise RuntimeError('pack failed')
                    packs[id(op)] = buf; self.packed_bytes += buf.numel()
            def plain(op):
                buf = packs[id(op)]
                def fn(a, _w, sums, mult, bias, out, m, k, n, zero, threads):
                    z = torch.tensor([zero], dtype=torch.int32); self.calls += 1
                    return dot(a, buf.data_ptr(), sums, mult, bias, out, z.data_ptr(), m, k, n, m, self.threads)
                return fn
            def grouped(src):
                buf = packs[id(src)]
                def fn(a, _w, sums, mult, bias, out, zeros, m, k, n, group, threads):
                    self.calls += 1
                    return dot(a, buf.data_ptr(), sums, mult, bias, out, zeros, m, k, n, group, self.threads)
                return fn
            for op in self.runner.model.modules():
                if isinstance(op, PortableLinear):
                    self.saved.append((op, 'native', op.native)); op.native = plain(op)
                elif isinstance(op, GroupedDispatchLinear):
                    self.saved.append((op, 'fn', op.fn)); op.fn = grouped(op.source)
            kinds = [k for _, k, _ in self.saved]
            if kinds.count('native') != 100: raise ValueError('Expected all 100 portable INT8 projections')
            self.packs = packs
        except BaseException:
            self.__exit__(None, None, None); raise
        return self

    def __exit__(self, *args):
        for op, attr, value in reversed(self.saved): setattr(op, attr, value)
        self.saved.clear(); self.packs = {}
        if self.directory: self.directory.close(); self.directory = None

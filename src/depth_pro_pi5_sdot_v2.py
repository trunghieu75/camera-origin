"""Pi 5: swap the SDOT GEMM entry points for native/pi5_int8_dot_v2.so (bit-identical).

Same packed weights, INT8 codes, integer accumulation and float epilogue; the
v2 kernel only converts activations to s8 once per call instead of once per
micro-tile.  Works with both the PyTorch-quantisation and the fused-quantise
paths because both call `DotLinear.library.fn` / `PiGroupedLinear.fn`.
"""
from pathlib import Path
import ctypes

ROOT=Path(__file__).resolve().parents[1]
LIBRARY=ROOT/'native/pi5_int8_dot_v2.so'


class SdotV2Runner:
    def __init__(self,runner,kblock=0,tile_m=64,tile_n=64,library=LIBRARY):
        self.runner=runner;self.config=(kblock,tile_m,tile_n);self.saved=[];self.calls=0
        lib=ctypes.CDLL(str(library))
        self.dot=lib.depthpro_dot_u8s8_v2;self.dot.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*8;self.dot.restype=ctypes.c_int
        self.grouped=lib.depthpro_dot_u8s8_grouped_v2;self.grouped.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*8;self.grouped.restype=ctypes.c_int

    def __enter__(self):
        from .depth_pro_pi5_dot import DotLinear
        from .depth_pro_pi5_grouped_dispatch import PiGroupedLinear
        if self.saved:raise RuntimeError('Context already entered')
        cfg=self.config;state=self;dot=self.dot;grouped=self.grouped
        def dot_fn(*args):
            state.calls+=1;return dot(*args,*cfg)
        def grouped_fn(*args):
            state.calls+=1;return grouped(*args,*cfg)
        libraries={};grouped_count=0
        for module in self.runner.model.modules():
            if isinstance(module,DotLinear) and id(module.library) not in libraries:
                libraries[id(module.library)]=module.library
            if isinstance(module,PiGroupedLinear):
                self.saved.append((module,'fn',module.fn));module.fn=grouped_fn;grouped_count+=1
        for library in libraries.values():
            self.saved.append((library,'fn',library.fn));library.fn=dot_fn
        if not libraries or grouped_count!=24:
            self.__exit__(None,None,None);raise RuntimeError('Expected DotLinear library and 24 grouped FC2 modules')
        return self

    def __exit__(self,*args):
        for owner,key,value in reversed(self.saved):setattr(owner,key,value)
        self.saved.clear()

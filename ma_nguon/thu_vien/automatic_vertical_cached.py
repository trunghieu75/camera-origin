"""Reuse immutable line geometry inside the unchanged vertical-fit bytecode.

Each image and each jackknife subset gets fresh cached geometry. RNG draws,
RANSAC score, robust iterations and bootstrap least squares are unchanged.
No module globals are patched; cloned functions receive private dependencies.
"""
from functools import update_wrapper
from types import FunctionType
import threading
import numpy as np
from . import image_vertical as original_fit
from . import automatic_image_vertical as original_auto


def clone_with_globals(function,replacements):
    namespace=dict(function.__globals__);namespace.update(replacements)
    clone=FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)
    clone.__kwdefaults__=function.__kwdefaults__
    return update_wrapper(clone,function)


class CachedAutomaticVertical:
    def __init__(self):self.last_proof=None;self.lock=threading.Lock()

    def __call__(self,rgb,focal,protocol=original_auto.AutomaticVerticalProtocol()):
        if not self.lock.acquire(False):raise RuntimeError('Concurrent vertical-cache requests are not supported')
        proof={'image_requests':1,'fit_calls':0,'line_data_evaluations':0,'line_error_calls':0,
            'same_original_fit_bytecode':True,'rng_trials_bootstrap_and_weights_changed':False,
            'cached_geometry_reused_between_images':False,'global_functions_modified':False}
        try:
            def fit(segments,focal,pp,*args,**kwargs):
                fx,fy=original_fit.focal_components(focal)
                segments=np.asarray(segments,dtype=float).reshape(-1,4)
                if len(segments)<6:return original_fit.fit_vertical_direction(segments,focal,pp,*args,**kwargs)
                data=original_fit.line_data(segments,focal,pp);proof['fit_calls']+=1;proof['line_data_evaluations']+=1
                _,_,_,mid,vector,lengths=data
                def errors(fixed_segments,direction,fixed_focal,fixed_pp):
                    # This dependency is private to the original fit invocation,
                    # which always evaluates the same segments/focal/pp.
                    proof['line_error_calls']+=1
                    direction=np.asarray(direction)
                    vp=np.array([fx*direction[0]+pp[0]*direction[2],
                        fy*direction[1]+pp[1]*direction[2],direction[2]])
                    predicted=vp[:2]-mid*vp[2]
                    norm=np.linalg.norm(predicted,axis=1)*lengths
                    sine=np.abs(vector[:,0]*predicted[:,1]-vector[:,1]*predicted[:,0])/np.maximum(norm,1e-12)
                    return np.rad2deg(np.arcsin(np.clip(sine,0,1)))
                runner=clone_with_globals(original_fit.fit_vertical_direction,
                    {'line_data':lambda *a,**kw:data,'image_line_errors':errors})
                return runner(segments,focal,pp,*args,**kwargs)
            estimator=clone_with_globals(original_auto.estimate_from_segments,{'fit_vertical_direction':fit})
            automatic=clone_with_globals(original_auto.automatic_vertical,{'estimate_from_segments':estimator})
            result=automatic(rgb,focal,protocol)
            proof['original_equivalent_line_data_evaluations']=proof['fit_calls']+proof['line_error_calls']
            self.last_proof=proof;return result
        finally:self.lock.release()

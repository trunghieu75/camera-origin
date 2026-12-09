"""Batch vertical RANSAC scoring; preserve samples, scoring and refinement.

The camera-origin scale and Kabsch/SVD solvers are not changed. This is a new
opt-in implementation of image vertical fitting, subject to exact-result QA.
"""
import threading
import numpy as np
from .image_vertical import line_data, focal_components
from .automatic_vertical_cached import clone_with_globals
from . import automatic_image_vertical as original_auto


def _errors(directions,mid,vector,lengths,focal,pp):
    fx,fy=focal_components(focal)
    directions=np.asarray(directions,dtype=float).reshape(-1,3)
    vp=np.column_stack([fx*directions[:,0]+pp[0]*directions[:,2],
        fy*directions[:,1]+pp[1]*directions[:,2],directions[:,2]])
    predicted=vp[:,None,:2]-mid[None,:,:]*vp[:,None,2,None]
    norm=np.linalg.norm(predicted,axis=2)*lengths[None,:]
    sine=np.abs(vector[None,:,0]*predicted[:,:,1]-vector[None,:,1]*predicted[:,:,0])/np.maximum(norm,1e-12)
    return np.rad2deg(np.arcsin(np.clip(sine,0,1)))


def fit_vertical_batched(segments,focal,pp,seed=20261011,trials=2000,
                         angular_inlier_deg=.35,bootstrap_samples=300,batch_size=64,_work=None):
    fx,fy=focal_components(focal)
    if type(batch_size) is not int or batch_size<1:raise ValueError('Positive candidate batch size required')
    segments=np.asarray(segments,dtype=float).reshape(-1,4)
    if len(segments)<6:raise ValueError('At least six architectural lines required')
    a,b,_,mid,vector,lengths=line_data(segments,focal,pp)
    weights=np.minimum(lengths,150.)
    cells=np.floor(mid/250.).astype(int)
    _,inverse,counts=np.unique(cells,axis=0,return_inverse=True,return_counts=True)
    weights/=np.sqrt(counts[inverse])
    rng=np.random.default_rng(seed)
    # Exactly the old sequence of 2000 independent choice(..., replace=False)
    # calls, including draws for pairs later rejected by determinant/bounds.
    pairs=np.array([rng.choice(len(segments),2,replace=False) for _ in range(trials)],dtype=np.int64).reshape(-1,2)
    best=None;accepted=0;largest=0;groups=0
    for first in range(0,len(pairs),batch_size):
        ids=pairs[first:first+batch_size];matrix=a[ids]
        keep=np.abs(np.linalg.det(matrix))>=1e-5
        if not np.any(keep):continue
        matrix=matrix[keep];rhs=b[ids[keep]]
        pair=np.linalg.solve(matrix,rhs[...,None])[...,0]
        q=np.column_stack([pair[:,0],-np.ones(len(pair)),pair[:,1]])
        q=q[(np.abs(q[:,0])<=.2)&(np.abs(q[:,2])<=.5)]
        if not len(q):continue
        errors=_errors(q,mid,vector,lengths,focal,pp)
        scores=np.sum(weights[None,:]*np.maximum(0,1-(errors/angular_inlier_deg)**2),axis=1)
        if not np.all(np.isfinite(scores)):raise ValueError('Nonfinite vertical scores')
        index=int(np.argmax(scores)) # first maximum, as in the original > rule
        if best is None or scores[index]>best[0]:
            best=(scores[index],q[index].copy(),(errors[index]<angular_inlier_deg).copy())
        accepted+=len(q);largest=max(largest,len(q));groups+=1
    if best is None:raise ValueError('No consistent vertical vanishing direction')
    mask=best[2];q=best[1]
    # Retain the original ten robust least-squares updates and all bootstrap
    # solves; only redundant line-data computation and RANSAC dispatch change.
    for _ in range(10):
        errors=_errors(q,mid,vector,lengths,focal,pp)[0]
        robust=weights*mask*np.minimum(1.,.10/np.maximum(errors,1e-9))
        estimate=np.linalg.lstsq(a*np.sqrt(robust[:,None]),b*np.sqrt(robust),rcond=None)[0]
        q=np.array([estimate[0],-1.,estimate[1]])
    q/=np.linalg.norm(q)
    errors=_errors(q,mid,vector,lengths,focal,pp)[0]
    mask=errors<angular_inlier_deg;indices=np.flatnonzero(mask);bootstrap=[]
    for _ in range(bootstrap_samples):
        ids=rng.choice(indices,len(indices),replace=True)
        est=np.linalg.lstsq(a[ids]*np.sqrt(weights[ids,None]),b[ids]*np.sqrt(weights[ids]),rcond=None)[0]
        point=np.array([est[0],-1.,est[1]]);point/=np.linalg.norm(point)
        bootstrap.append(np.rad2deg(np.arccos(np.clip(point@q,-1,1))))
    if _work is not None:
        _work['fit_calls']+=1;_work['rng_pair_draws']+=trials;_work['bootstrap_solves']+=bootstrap_samples
        _work['robust_solves']+=10;_work['accepted_hypotheses']+=accepted;_work['scoring_batches']+=groups
        _work['largest_scoring_batch']=max(_work['largest_scoring_batch'],largest)
    vp=[float(fx*q[0]+pp[0]*q[2]),float(fy*q[1]+pp[1]*q[2]),float(q[2])]
    return {'direction_camera_world_up':q.tolist(),'vanishing_point_homogeneous_px':vp,
        'inlier_count':int(np.sum(mask)),'line_count':len(segments),
        'inlier_mask':mask.tolist(),'line_errors_deg':errors.tolist(),
        'inlier_median_error_deg':float(np.median(errors[mask])),
        'bootstrap_angular_p95_deg':float(np.percentile(bootstrap,95)),
        'angular_inlier_threshold_deg':angular_inlier_deg,
        'interpretation':'Assumes selected architectural edges are vertical; lens distortion and repeated correlated edges are not modeled.'}


class BatchedAutomaticVertical:
    def __init__(self,batch_size=64):
        if type(batch_size) is not int or batch_size<1:raise ValueError('Positive candidate batch size required')
        self.batch_size=batch_size;self.last_proof=None;self.lock=threading.Lock()

    def __call__(self,rgb,focal,protocol=original_auto.AutomaticVerticalProtocol()):
        if not self.lock.acquire(False):raise RuntimeError('Concurrent vertical requests are not supported')
        proof={'fit_calls':0,'rng_pair_draws':0,'bootstrap_solves':0,'robust_solves':0,
            'accepted_hypotheses':0,'scoring_batches':0,'largest_scoring_batch':0,
            'candidate_batch_limit':self.batch_size,'samples_or_iterations_reduced':False,
            'same_rng_choice_call_sequence':True,'same_strict_first_maximum_rule':True,
            'vertical_reused_between_images':False,'global_functions_modified':False,
            'same_original_fit_bytecode':False,'new_batched_scoring_implementation':True}
        try:
            def fit(*args,**kwargs):return fit_vertical_batched(*args,**kwargs,batch_size=self.batch_size,_work=proof)
            estimator=clone_with_globals(original_auto.estimate_from_segments,{'fit_vertical_direction':fit})
            automatic=clone_with_globals(original_auto.automatic_vertical,{'estimate_from_segments':estimator})
            result=automatic(rgb,focal,protocol);self.last_proof=proof;return result
        finally:self.lock.release()

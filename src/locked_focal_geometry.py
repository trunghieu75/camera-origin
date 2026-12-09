"""Explicit supplied-focal mode for the complete camera-origin pipeline.

No focal search, EXIF focal blending or focal optimization variable exists in
this mode. The original scale/Kabsch, two-view fusion, relative-depth priors,
vertical observations, Monte Carlo draws and acceptance gates are retained.
The historical modules are not edited; a serial scoped adapter selects this
implementation only for an explicitly requested locked focal.
"""
from copy import deepcopy
from dataclasses import asdict, replace
import math
import threading
import numpy as np

from . import autonomous_geometry as ag
from . import accuracy_refinement as ar
from .joint_depth_refinement import DEPTH_BASIS, JointDepthProtocol, depth_prior_sigmas
from .scale_calibration import pairwise_distances
from .geometry_acceleration import empirical_bank_vectorized, prepare_lazy_depth_views, FusedDepthView
from .image_vertical import direction_from_vanishing_point, image_up_residual
from .pose_acceptance import assess_pose

FOCAL_SOURCE='supplied_locked_focal_not_independent_calibration'


def refine_relative_depth_locked(focal,pixels,depths,pp,world,training_samples,depth_sigmas,
                                 focal_protocol=ar.AccuracyProtocol(),protocol=JointDepthProtocol(),
                                 vertical=None,batch_backend=None):
    """Existing bounded depth loss/LM policy, with two depth variables only."""
    if not math.isfinite(focal) or focal<=0:
        raise ValueError('Positive supplied focal required')
    depth_sigmas=np.asarray(depth_sigmas,dtype=float)
    if depth_sigmas.shape!=(3,) or np.any(depth_sigmas<=0) or not training_samples:
        raise ValueError('Three positive depth prior sigmas and samples required')
    vertical=vertical or {'accepted':False}
    geometry_sigma=focal_protocol.geometry_sigma_fraction*np.mean(pairwise_distances(world))
    norm=geometry_sigma*np.sqrt(3*len(training_samples))
    limit=np.minimum(np.log1p(protocol.maximum_depth_fraction),protocol.maximum_prior_sigmas*depth_sigmas)
    def feasible(x):
        return bool(np.all(np.abs(DEPTH_BASIS@x)<=limit))
    def residuals(x):
        dz=DEPTH_BASIS@x
        ratio=np.exp(dz)
        if batch_backend is not None:
            predicted=batch_backend.trials(focal,training_samples,ratio)['predicted_world']
            geometry=[((predicted-world)/norm).ravel()]
        else:
            geometry=[]
            for p,z in training_samples:
                _,reg=ar.solve_geometry(focal,p,z*ratio,pp,world)
                geometry.append(((reg.predicted_world-world)/norm).ravel())
        extra=[]
        if vertical.get('accepted'):
            target=direction_from_vanishing_point(vertical['vanishing_point_full_resolution_homogeneous_px'],focal,pp)
            _,nominal=ar.solve_geometry(focal,pixels,np.asarray(depths)*ratio,pp,world)
            extra=image_up_residual(nominal.rotation[2,:],target,covariance_xz=vertical.get('covariance_xz_rad2'),
                reference_focal=vertical.get('reference_focal_px'),focal=focal)
        return np.r_[np.concatenate(geometry),dz/depth_sigmas,extra]
    x=np.zeros(2)
    r=residuals(x);value=float(r@r);initial=value;damping=.01
    trace=[{'iteration':0,'objective':value,'depth_parameters':x.tolist(),'focal_px':float(focal)}]
    for step in range(protocol.iterations):
        columns=[]
        for j in range(2):
            delta=np.zeros(2);delta[j]=protocol.finite_difference_step
            columns.append((residuals(x+delta)-residuals(x-delta))/(2*protocol.finite_difference_step))
        jacobian=np.column_stack(columns)
        hessian=jacobian.T@jacobian
        update=np.linalg.solve(hessian+damping*np.diag(np.maximum(np.diag(hessian),1.)),-jacobian.T@r)
        accepted=False
        for fraction in (1.,.5,.25,.125,.0625,.03125):
            candidate=x+fraction*update
            if not feasible(candidate):
                continue
            trial=residuals(candidate);candidate_value=float(trial@trial)
            if candidate_value<value-1e-12:
                x,r,value=candidate,trial,candidate_value
                accepted=True;damping=max(damping/3,1e-8)
                break
        trace.append({'iteration':step+1,'objective':value,'depth_parameters':x.tolist(),'focal_px':float(focal)})
        if not accepted:
            damping*=10
            if damping>1e6:
                break
        if accepted and np.linalg.norm(fraction*update)<1e-7:
            break
    correction=DEPTH_BASIS@x
    return {'focal_px':float(focal),'focal_source':FOCAL_SOURCE,'focal_optimized':False,
        'optimizer_variables':['relative_depth_0','relative_depth_1'],
        'adjusted_axial_depths_m':(np.asarray(depths)*np.exp(correction)).tolist(),
        'depth_multipliers':np.exp(correction).tolist(),'depth_log_prior_sigmas':depth_sigmas.tolist(),
        'objective':value,'initial_objective':initial,
        'depth_prior_penalty':float(np.sum((correction/depth_sigmas)**2)),
        'image_vertical_constraint_used':bool(vertical.get('accepted')),
        'at_parameter_boundary':bool(np.any(np.abs(correction)>.99*limit)),'trace':trace,
        'depth_source':'augmentation_depth_with_bounded_landmark_geometry_refinement',
        'interpretation':'Relative depths may adjust within the existing bounds; supplied focal is immutable.'}


def localize_locked_focal(maps,pixels,landmarks,focal,pp,vertical,exif_focal=None,
                          protocol=ag.AutonomousProtocol(),progress=print,batch_backend=None,
                          reuse_equivalent_sources=False,allow_single_view=False):
    if not math.isfinite(focal) or focal<=0:
        raise ValueError('Explicit positive locked focal required')
    focal=float(focal)
    world,frame=ag.geometry(landmarks)
    maps,excluded=ag.usable_depth_views(maps,pixels,allow_single_view)
    single_view=len(maps)==1
    reuse=bool(reuse_equivalent_sources and len(maps)==2)
    if batch_backend is not None:
        maps,factors,view_depths=prepare_lazy_depth_views(maps,pixels)
        if not single_view:
            flip,all_views=FusedDepthView(maps[:2]),FusedDepthView(maps)
    else:
        maps,factors,view_depths=ag.align_global_depth(maps,pixels)
        if not single_view:
            flip,_=ag.fuse_log_depth(maps[:2]);all_views,_=ag.fuse_log_depth(maps)
    sources={'original':maps[0]}
    if not single_view:
        sources.update(original_plus_flip=flip,all_five=all_views)
    fp=ar.AccuracyProtocol()
    dp=replace(JointDepthProtocol(),maximum_depth_fraction=protocol.maximum_depth_fraction)
    if vertical.get('accepted'):
        dp=replace(dp,minimum_depth_log_sigma=protocol.depth_log_prior_sigma_with_vertical,
                   maximum_depth_log_sigma=protocol.depth_log_prior_sigma_with_vertical)
    sampling=protocol
    if single_view:
        sigmas=np.full(3,dp.maximum_depth_log_sigma)
        sampling=replace(protocol,independent_depth_log_sigma=max(protocol.independent_depth_log_sigma,dp.maximum_depth_log_sigma))
    else:
        sigmas=depth_prior_sigmas(view_depths*factors[:,None],dp)
    make_bank=empirical_bank_vectorized if batch_backend is not None else ag.empirical_bank
    banks,zs={},{}
    for name,depth in sources.items():
        if reuse and name=='all_five':
            zs[name]=zs['original_plus_flip'];banks[name]=banks['original_plus_flip'];continue
        zs[name]=np.array([np.median(ag.patch(depth,u,v)) for u,v in pixels])
        banks[name]=(make_bank(depth,maps,pixels,protocol.training_samples,protocol.training_seed,sampling),
                     make_bank(depth,maps,pixels,protocol.feasibility_samples,protocol.feasibility_seed,sampling))
    raw=ag.pose('raw_depth_pro',focal,pixels,zs['original'],pp,world,frame,
                ar.run_stability(focal,pixels,zs['original'],pp,world,banks['original'][1],batch_backend))
    raw.update(fusion_source='original',focal_source=FOCAL_SOURCE)
    baselines={'raw_depth_pro':raw}
    for name,z in zs.items():
        if name=='original' or (reuse and name=='all_five'):
            continue
        stable=ar.run_stability(focal,pixels,z,pp,world,banks[name][1],batch_backend)
        item=ag.pose(name+'_fixed_focal',focal,pixels,z,pp,world,frame,stable)
        item.update(fusion_source=name,focal_source=FOCAL_SOURCE)
        item['selection_gate_reasons']=ag.candidate_gates(item,raw,False)
        if not item['selection_gate_reasons']:
            baselines[item['label']]=item
    progress('FOCAL LOCKED: no focal grid search or EXIF blending')
    for item in baselines.values():
        item['selection_score']=ag.score(item,focal,.20,sigmas,pixels,pp,world,banks[item['fusion_source']][0],{'accepted':False},batch_backend)
    baseline=min(baselines.values(),key=lambda item:(item['selection_score']['objective'],item['label']))
    candidates,fits={},{}
    for name,z in zs.items():
        if reuse and name=='all_five':
            fits[name]=deepcopy(fits['original_plus_flip'])
            item=deepcopy(candidates['joint_original_plus_flip']);item.update(label='joint_'+name,fusion_source=name)
            candidates[item['label']]=item;continue
        train,checks=banks[name]
        fit=refine_relative_depth_locked(focal,pixels,z,pp,world,train,sigmas,fp,dp,vertical,batch_backend)
        fits[name]=fit
        ratios=np.asarray(fit['depth_multipliers']);depths=np.asarray(fit['adjusted_axial_depths_m'])
        corrected=[(p,d*ratios) for p,d in train]
        stable=ar.run_stability(focal,pixels,depths,pp,world,[(p,d*ratios) for p,d in checks],batch_backend)
        item=ag.pose('joint_'+name,focal,pixels,depths,pp,world,frame,stable)
        item.update(fusion_source=name,depth_multipliers=ratios.tolist(),focal_source=FOCAL_SOURCE)
        item['selection_gate_reasons']=ag.candidate_gates(item,baseline,fit['at_parameter_boundary'])
        item['selection_score']=ag.score(item,focal,.20,sigmas,pixels,pp,world,corrected,vertical,batch_backend)
        candidates[item['label']]=item
        progress('JOINT '+name+' complete (depth only, focal locked)')
    baseline['selection_gate_reasons']=[]
    baseline['selection_score']=ag.score(baseline,focal,.20,sigmas,pixels,pp,world,banks[baseline['fusion_source']][0],vertical,batch_backend)
    candidates['baseline_fallback']=baseline
    # The fallback must meet the same physical checks as every refined pose.
    # Keep failed numerical poses for diagnostics, never call them accepted.
    for item in candidates.values():
        quality=assess_pose(pixels,world,item,vertical,focal,pp)
        item['pose_quality']=quality
        item['selection_gate_reasons']=list(dict.fromkeys(
            item['selection_gate_reasons']+quality['rejection_reasons']))
    eligible={name:item['selection_score']['objective'] for name,item in candidates.items() if not item['selection_gate_reasons']}
    label=min(eligible,key=lambda name:(eligible[name],name)) if eligible else 'baseline_fallback'
    selected=candidates[label]
    accepted=bool(eligible)
    quality=deepcopy(selected['pose_quality'])
    if not accepted:
        quality['accepted']=False;quality['status']='REJECTED_POSE'
        quality['rejection_reasons']=list(dict.fromkeys(quality['rejection_reasons']+selected['selection_gate_reasons']))
    depth=sources[selected['fusion_source']]
    bank=make_bank(depth,maps,pixels,protocol.audit_samples,protocol.audit_seed,sampling)
    ratios=np.asarray(selected.get('depth_multipliers',[1.,1.,1.]))
    audit=ar.run_stability(focal,pixels,np.asarray(selected['axial_depths_m']),pp,world,[(p,d*ratios) for p,d in bank],batch_backend)
    result={'selected_label':label,'selected_result':selected,'raw_result':raw,'baseline_result':baseline,
        'pose_accepted':accepted,'pose_quality':quality,
        'candidates':candidates,'eligible_objectives':eligible,'focal_curves':{},'joint_fits':fits,
        'pixel_uv_unchanged':pixels.tolist(),'landmark_GPS_unchanged':[list(x['gps'].values()) for x in landmarks],
        'image_vertical_used':bool(vertical.get('accepted')),'EXIF_prior_used':False,
        'focal_prior_px':focal,'focal_log_prior_sigma':None,'focal_source':FOCAL_SOURCE,
        'focal_locked':True,'focal_search_enabled':False,'supplied_focal_px':focal,
        'depth_protocol':asdict(dp),'post_selection_sensitivity':audit,
        'single_view_only':single_view,'neural_view_count':len(maps),'sampling_protocol':asdict(sampling),
        'camera_reference_used':False,'camera_height_used':False,'manual_ROIs_used':False,
        'excluded_neural_views':excluded,'all_five_label_note':'Internal alias of original_plus_flip when two views are used.'}
    assert_locked_selection(result,focal)
    return result


def assert_locked_selection(result,focal):
    def visit(value):
        if isinstance(value,dict):
            if 'focal_px' in value and float(value['focal_px'])!=float(focal):
                raise ValueError('Supplied focal changed inside geometry/optimization')
            for item in value.values():
                visit(item)
        elif isinstance(value,list):
            for item in value:
                visit(item)
    visit(result)
    return True


_lock=threading.Lock()


class LockedFocalGeometryContext:
    """Select the explicit mode in app.run, restoring existing defaults on exit."""
    def __init__(self,focal):
        if not math.isfinite(focal) or focal<=0:
            raise ValueError('Positive immutable focal required')
        self.focal=float(focal)
        self.saved=[]
    def __enter__(self):
        if not _lock.acquire(False):
            raise RuntimeError('Locked-focal pipeline requests must be serial')
        import run_autonomous as app
        original_vertical=app.automatic_vertical
        def localizer(maps,pixels,landmarks,focal,pp,vertical,exif_focal=None,**options):
            if float(focal)!=self.focal:
                raise ValueError('Neural depth and geometry must share the supplied focal')
            return localize_locked_focal(maps,pixels,landmarks,self.focal,pp,vertical,None,**options)
        def vertical(rgb,ignored_focal):
            return original_vertical(rgb,self.focal)
        for name,value in [('localize',localizer),('automatic_vertical',vertical)]:
            self.saved.append((name,getattr(app,name)));setattr(app,name,value)
        return self
    def __exit__(self,*args):
        import run_autonomous as app
        for name,value in reversed(self.saved):
            setattr(app,name,value)
        self.saved.clear();_lock.release()

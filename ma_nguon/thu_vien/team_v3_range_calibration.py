"""Height-free range compensation ported from the supplied team's V3 source.

Provenance: inputs/team_v3_cpu_20261027/toi uu v3 gui/app/google_colab_v3.py,
solve_camera_position_gauss_newton, prefix ending before delta_h_arr assignment.
Source SHA256: 8c6ffbdd5ce13b3ebf9ec0436bc6cedcb2ed0cf42588df832141c32ee40d21e9.
Original constants, iteration/Jacobian rules and input order are retained.
No team WNLS position solver, camera height or camera GPS is used here.
"""
import math
import numpy as np

SOURCE_SHA256='8c6ffbdd5ce13b3ebf9ec0436bc6cedcb2ed0cf42588df832141c32ee40d21e9'

def calibrate_v3_ranges(pixels,depths,focal,size,world,*,principal_point=None,max_iters=50,tolerance=1e-6):
    p,z,w=[np.asarray(x,dtype=float) for x in (pixels,depths,world)]
    if p.shape!=(3,2) or z.shape!=(3,) or w.shape!=(3,3):raise ValueError('Three ordered measurements required')
    if not np.isfinite(np.r_[p.ravel(),z,w.ravel(),focal]).all() or min(z)<=0 or focal<=0:
        raise ValueError('Finite inputs and positive depth/focal required')
    if len(size)!=2 or min(size)<=0 or max_iters<1 or tolerance<=0:raise ValueError('Invalid size or stopping rule')
    cx,cy=(float(size[0])*.5,float(size[1])*.5) if principal_point is None else tuple(map(float,principal_point))
    if not np.isfinite([cx,cy]).all():raise ValueError('Finite principal point required')
    inv_f=1./float(focal);inv_diag=1./max(math.hypot(cx,cy),1e-9)
    du,dv=p[:,0]-cx,p[:,1]-cy;ecc=np.hypot(du,dv)*inv_diag
    camera=np.column_stack((du*inv_f*z,dv*inv_f*z,z))
    raw=np.linalg.norm(camera,axis=1);rays=camera/np.maximum(raw[:,None],1e-9)
    cos=np.clip(rays@rays.T,-1.,1.);c01,c02,c12=float(cos[0,1]),float(cos[0,2]),float(cos[1,2])
    l01,l02,l12=[float(np.linalg.norm(w[i]-w[j])) for i,j in ((0,1),(0,2),(1,2))]
    if min(l01,l02,l12)<=1e-9:raise ValueError('Distinct landmarks required')
    denom=raw[0]**2+raw[2]**2-2*raw[0]*raw[2]*c02
    initial_scale=l02/math.sqrt(max(1e-9,float(denom)))
    v10,v12=w[0,:2]-w[1,:2],w[2,:2]-w[1,:2]
    prod=max(float(np.linalg.norm(v10)*np.linalg.norm(v12)),1e-9)
    sin_tri=abs(float(v10[0]*v12[1]-v10[1]*v12[0]))/prod
    cos_tri=float(np.dot(v10,v12))/prod
    near_right=cos_tri>-.25 and sin_tri>.90
    base_lambda=1e-3 if near_right else .35/max(sin_tri*sin_tri,.02)
    calibrated=initial_scale*raw.copy();weights=base_lambda/(1+4*ecc**2)
    inv_norm=1/max(float(np.dot(raw,raw)),1e-9);eye=np.eye(3)
    jac=np.zeros((6,3));jac[3,0],jac[4,1],jac[5,2]=weights
    residual=np.zeros(6);converged=False
    for iteration in range(max_iters):
        d0,d1,d2=map(float,calibrated)
        a=math.sqrt(max(1e-9,d0*d0+d1*d1-2*d0*d1*c01))
        b=math.sqrt(max(1e-9,d0*d0+d2*d2-2*d0*d2*c02))
        c=math.sqrt(max(1e-9,d1*d1+d2*d2-2*d1*d2*c12))
        residual[:3]=[a-l01,b-l02,c-l12]
        current=float(np.dot(calibrated,raw))*inv_norm
        residual[3:]=weights*(calibrated-current*raw)
        jac[0,0],jac[0,1]=(d0-d1*c01)/a,(d1-d0*c01)/a
        jac[1,0],jac[1,2]=(d0-d2*c02)/b,(d2-d0*c02)/b
        jac[2,1],jac[2,2]=(d1-d2*c12)/c,(d2-d1*c12)/c
        normal=jac.T@jac;damping=1e-6*max(float(np.trace(normal)),1e-6)*eye
        step=np.linalg.solve(normal+damping,-(jac.T@residual))
        calibrated=np.maximum(.5,calibrated+step)
        if float(step@step)<tolerance*tolerance:converged=True;break
    adjusted=calibrated/(raw/z);relative=(calibrated/raw)/np.exp(np.mean(np.log(calibrated/raw)))
    if not np.isfinite(adjusted).all() or min(adjusted)<=0:raise ValueError('Invalid calibrated depths')
    return {'adjusted_axial_depths_m':adjusted.tolist(),'raw_axial_depths_m':z.tolist(),
        'raw_slant_ranges_m':raw.tolist(),'calibrated_slant_ranges_m':calibrated.tolist(),
        'multipliers':(adjusted/z).tolist(),'relative_multipliers_without_common_scale':relative.tolist(),
        'initial_outer_pair_scale':initial_scale,'regularization_weights':weights.tolist(),
        'near_right_triangle_branch':near_right,'triangle_sin':sin_tri,
        'iterations':iteration+1,'converged_step_tolerance':converged,
        'principal_point_px':[cx,cy],'input_order_preserved':True,
        'camera_height_input_m':None,'camera_reference_used':False,
        'team_WNLS_position_solver_used':False,'team_V3_range_compensation_used':True,
        'source_SHA256':SOURCE_SHA256,'original_Kabsch_and_Huber_scale_changed':False,
        'not_bounded_by_original_depth_10_percent_prior':True,
        'interpretation':'Geometry-adjusted measurements, not raw neural depth. Separate per-landmark compensation may exceed 10%; subsequent optimizer retains its own bounds. No absolute accuracy guarantee.'}


def compensate_query_geometry(depth,pixels,landmarks,focal,size,vertical):
    """Replay complete current guarded geometry on adjusted existing queries."""
    from .autonomous_geometry import geometry,patch
    from .camera_geometry import default_principal_point
    from .anchored_depth_sampling import RegionalAdjustedDepth
    from .locked_focal_geometry import localize_locked_focal
    from .geometry_acceleration import BatchedGeometry
    from .guarded_origin_selection import select_guarded_origin
    pp=default_principal_point(*size);world,_=geometry(landmarks)
    raw=np.array([np.median(patch(depth,u,v)) for u,v in pixels])
    calibration=calibrate_v3_ranges(pixels,raw,focal,size,world,principal_point=pp)
    adjusted=RegionalAdjustedDepth(depth,pixels,calibration['multipliers'])
    baseline=localize_locked_focal([adjusted],pixels,landmarks,focal,pp,vertical,None,
        progress=lambda *_:None,batch_backend=BatchedGeometry(pp,world),allow_single_view=True)
    result=select_guarded_origin(baseline,landmarks,pixels,focal,size,vertical)
    result['upstream_range_calibration']=calibration
    result['depth_measurement_source']='DepthPro_queries_then_team_V3_height_free_range_compensation'
    result['raw_depth_quality_source']='Original immutable raw query map; see baseline quality report'
    result['full_guarded_geometry_rerun']=True
    return result,calibration

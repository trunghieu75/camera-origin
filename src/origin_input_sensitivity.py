"""Reference-free one-at-a-time stress audit, never a pose correction.

Replays the selected fixed registration objective. Up/depth optimization and
branch selection are NOT rerun, so this is conditional sensitivity only.
"""
import numpy as np
from copy import deepcopy
from .camera_geometry import CameraIntrinsics, reconstruct_landmarks
from .scale_calibration import calibrate_scale
from .rigid_registration import kabsch_register
from .oriented_camera_origin import fit_direction_augmented_svd


def registration_replay(pixels, depths, focal, pp, world, oriented=None):
    raw = reconstruct_landmarks(pixels, depths, CameraIntrinsics(focal, focal, *pp))
    scale = calibrate_scale(raw, world)
    if oriented:
        return fit_direction_augmented_svd(raw*scale.scale, world,
            oriented['image_up_camera'], oriented['direction_weight_m2'])['translation']
    return kabsch_register(raw*scale.scale, world).translation


def audit_inputs(pixels, depths, focal, pp, world, *, oriented=None,
                 pixel_step=2., depth_log_step=.01, gps_step_m=.10):
    p,z,w = [np.array(v,dtype=float,copy=True) for v in (pixels,depths,world)]
    if p.shape!=(3,2) or z.shape!=(3,) or w.shape!=(3,3):
        raise ValueError('Three ordered landmarks required')
    if min(pixel_step,depth_log_step,gps_step_m)<=0:
        raise ValueError('Positive stress steps required')
    nominal=registration_replay(p,z,focal,pp,w,oriented)
    sv=np.linalg.svd(w-w.mean(axis=0),compute_uv=False)
    effects=[]
    for family,axes,step in [('pixel',2,pixel_step),('depth',1,depth_log_step),('landmark_enu',3,gps_step_m)]:
        for i in range(3):
            for axis in range(axes):
                shifts=[];failures=[]
                for sign in (-1,1):
                    ps,zs,ws=p.copy(),z.copy(),w.copy()
                    if family=='pixel': ps[i,axis]+=sign*step
                    elif family=='depth': zs[i]*=np.exp(sign*step)
                    else: ws[i,axis]+=sign*step
                    try:
                        shifts.append(registration_replay(ps,zs,focal,pp,ws,oriented)-nominal)
                    except (ValueError,np.linalg.LinAlgError) as e:
                        failures.append(str(e))
                effects.append({'family':family,'landmark_index':i,'axis':axis,'step':step,
                    'horizontal_max_displacement_m':max([float(np.linalg.norm(v[:2])) for v in shifts],default=None),
                    'up_max_displacement_m':max([float(abs(v[2])) for v in shifts],default=None),
                    'enu_displacements_m':[v.tolist() for v in shifts],'failed_trials':failures})
    families=['pixel','depth','landmark_enu']
    if oriented:
        families.append('image_up')
        for axis in range(3):
            shifts=[];angle=np.deg2rad(1.)
            for sign in (-1,1):
                direction=np.asarray(oriented['image_up_camera'],dtype=float)
                unit=np.eye(3)[axis];theta=sign*angle
                perturbed=deepcopy(oriented)
                perturbed['image_up_camera']=(direction*np.cos(theta)+np.cross(unit,direction)*np.sin(theta)+unit*np.dot(unit,direction)*(1-np.cos(theta))).tolist()
                shifts.append(registration_replay(p,z,focal,pp,w,perturbed)-nominal)
            effects.append({'family':'image_up','landmark_index':None,'axis':axis,'step_deg':1.,
                'horizontal_max_displacement_m':max(float(np.linalg.norm(v[:2])) for v in shifts),
                'up_max_displacement_m':max(float(abs(v[2])) for v in shifts),
                'enu_displacements_m':[v.tolist() for v in shifts],'failed_trials':[]})
    summary={}
    for family in families:
        e=[x for x in effects if x['family']==family]
        valid=[x for x in e if x['horizontal_max_displacement_m'] is not None]
        worst=max(valid,key=lambda x:x['horizontal_max_displacement_m']) if valid else None
        summary[family]={'horizontal_max_m':worst['horizontal_max_displacement_m'] if worst else None,
            'up_max_m':max([x['up_max_displacement_m'] for x in valid],default=None),
            'most_sensitive_landmark_index':worst['landmark_index'] if worst else None,
            'most_sensitive_axis':worst['axis'] if worst else None,
            'failed_trials':sum(len(x['failed_trials']) for x in e)}
    return {'nominal_translation_enu_m':nominal.tolist(), 'summary':summary,'effects':effects,
        'world_centered_second_to_first_singular_ratio':float(sv[1]/sv[0]) if sv[0]>0 else 0.,
        'fixed_steps':{'pixel_px':pixel_step,'relative_depth_log':depth_log_step,'landmark_enu_m':gps_step_m,'image_up_rotation_deg_if_used':1.},
        'camera_reference_used':False,'pose_corrected':False,'focal_held_fixed':True,
        'gps_trials_only_nominal_landmarks_unchanged':True,
        'interpretation':'Fixed branch and adjusted depths; no optimizer/selector rerun. One-at-a-time stress, not combined noise, measured sensor uncertainty, confidence interval or absolute error bound.'}

"""Experimental known-height rigid registration; original Kabsch is untouched.

The original landmark-pair scale is retained. For each scale, minimize the same
unweighted 3D landmark squared residual over SO(3) and East/North translation,
with Up fixed to a separately supplied physical camera height. Kabsch supplies
only the initial rotation. This is not an unconstrained Kabsch solution with its
reported Z overwritten afterwards. All arithmetic is NumPy CPU.
"""
import math
import threading
import numpy as np

from .accuracy_refinement import solve_geometry as _original_solve_geometry
from .geometry_acceleration import BatchedGeometry as _OriginalBatchedGeometry
from .camera_geometry import CameraIntrinsics, reconstruct_landmarks
from .rigid_registration import RegistrationResult


def _skew(v):
    v=np.asarray(v,dtype=float)
    a=np.zeros((*v.shape[:-1],3,3),dtype=float)
    a[...,0,1]=-v[...,2];a[...,0,2]=v[...,1]
    a[...,1,0]=v[...,2];a[...,1,2]=-v[...,0]
    a[...,2,0]=-v[...,1];a[...,2,1]=v[...,0]
    return a


def _exp_so3(v):
    theta2=np.sum(v*v,axis=-1)
    theta=np.sqrt(theta2)
    a=np.ones_like(theta)
    b=np.full_like(theta,.5)
    large=theta2>1e-12
    a[large]=np.sin(theta[large])/theta[large]
    b[large]=(1-np.cos(theta[large]))/theta2[large]
    a[~large]=1-theta2[~large]/6
    b[~large]=.5-theta2[~large]/24
    k=_skew(v)
    return np.eye(3)+a[...,None,None]*k+b[...,None,None]*(k@k)


def fit_fixed_height(camera,world,initial_rotation,height,max_iterations=30):
    """Batched damped Gauss-Newton on rotation; solve optimal E/N analytically.

    Initial/final losses and convergence are returned for audit. The fixed
    iteration/tolerance policy is shared by all images and Monte Carlo samples.
    No camera GPS, target horizontal error or measured answer enters this API.
    """
    x=np.asarray(camera,dtype=float)
    y=np.asarray(world,dtype=float)
    rotation=np.asarray(initial_rotation,dtype=float).copy()
    if x.ndim==2:
        x=x[None]
    if rotation.ndim==2:
        rotation=rotation[None]
    if x.ndim!=3 or x.shape[1:]!=(3,3) or y.shape!=(3,3) or rotation.shape!=(len(x),3,3):
        raise ValueError('Three camera/world correspondences and batched rotations required')
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not np.isfinite(rotation).all() or not math.isfinite(height) or height<=0:
        raise ValueError('Finite geometry and positive input camera height required')
    if not np.allclose(np.linalg.det(rotation),1.,atol=1e-8):
        raise ValueError('Proper initial rotations required')
    world_mean=y.mean(axis=0)
    centered_world=y-world_mean
    def residual(r):
        v=x@np.swapaxes(r,1,2)
        d=v-v.mean(axis=1,keepdims=True)
        error=d-centered_world
        error[:,:,2]=v[:,:,2]+height-y[:,2]
        return error,v,d
    error,v,d=residual(rotation)
    loss=np.sum(error*error,axis=(1,2))
    initial=loss.copy()
    damping=np.full(len(x),1e-3)
    active=np.ones(len(x),dtype=bool)
    iterations=np.zeros(len(x),dtype=int)
    for _ in range(max_iterations):
        if not np.any(active):
            break
        j=-_skew(d)
        j[:,:,2,:]=-_skew(v)[:,:,2,:]
        normal=np.einsum('bnik,bnil->bkl',j,j)
        gradient=np.einsum('bnik,bni->bk',j,error)
        converged=np.max(np.abs(gradient),axis=1)<=1e-10*np.maximum(1.,loss)
        active &= ~converged
        if not np.any(active):
            break
        diagonal=np.maximum(np.diagonal(normal,axis1=1,axis2=2),1.)
        matrix=normal+np.eye(3)[None]*damping[:,None,None]*diagonal[:,None,:]
        step=np.linalg.solve(matrix,-gradient[...,None])[...,0]
        step[~active]=0
        norm=np.linalg.norm(step,axis=1)
        step*=np.minimum(1.,.5/np.maximum(norm,1e-15))[:,None]
        trial=_exp_so3(step)@rotation
        trial_error,trial_v,trial_d=residual(trial)
        trial_loss=np.sum(trial_error*trial_error,axis=(1,2))
        accepted=active&(trial_loss<loss)
        improvement=loss-trial_loss
        rotation=np.where(accepted[:,None,None],trial,rotation)
        error=np.where(accepted[:,None,None],trial_error,error)
        v=np.where(accepted[:,None,None],trial_v,v)
        d=np.where(accepted[:,None,None],trial_d,d)
        loss=np.where(accepted,trial_loss,loss)
        damping=np.where(accepted,np.maximum(damping/3,1e-12),np.minimum(damping*10,1e12))
        iterations+=active
        small_step=np.linalg.norm(step,axis=1)<1e-10
        small_gain=accepted&(improvement<=1e-12*np.maximum(1.,loss))
        active &= ~(small_step|small_gain)
    translation=world_mean-v.mean(axis=1)
    translation[:,2]=float(height)
    predicted=v+translation[:,None,:]
    residuals=np.linalg.norm(predicted-y,axis=2)
    if not np.allclose(np.linalg.det(rotation),1.,atol=1e-8) or np.any(loss>initial+1e-9):
        raise RuntimeError('Fixed-height registration numerical audit failed')
    return {'rotation':rotation,'translation':translation,'predicted_world':predicted,
            'residuals':residuals,'rmse':np.sqrt(np.mean(residuals*residuals,axis=1)),
            'initial_squared_loss':initial,'final_squared_loss':loss,
            'iterations':iterations,'iteration_limit_reached':active}


def solve_geometry_fixed_height(focal,pixels,depths,principal_point,world,height):
    scale,initial=_original_solve_geometry(focal,pixels,depths,principal_point,world)
    raw=reconstruct_landmarks(pixels,depths,CameraIntrinsics(float(focal),float(focal),*principal_point))
    fitted=fit_fixed_height(scale.scale*raw,world,initial.rotation,height)
    reg=RegistrationResult(rotation=fitted['rotation'][0],translation=fitted['translation'][0],
        predicted_world=fitted['predicted_world'][0],residuals=fitted['residuals'][0],
        rmse=float(fitted['rmse'][0]),determinant=float(np.linalg.det(fitted['rotation'][0])),
        singular_values=initial.singular_values)
    return scale,reg


class FixedHeightBatchedGeometry(_OriginalBatchedGeometry):
    def __init__(self,principal_point,world,height):
        super().__init__(principal_point,world)
        if not math.isfinite(height) or height<=0:
            raise ValueError('Positive finite height input required')
        self.height=float(height)

    def solve(self,focal,pixels,depths):
        initial=super().solve(focal,pixels,depths)
        f=np.asarray(focal,dtype=float)
        if f.ndim:
            f=f.reshape(-1,1,1)
        camera=np.concatenate(((np.asarray(pixels)-self.pp)/f*np.asarray(depths)[...,None],np.asarray(depths)[...,None]),axis=2)
        fitted=fit_fixed_height(initial['scale'][:,None,None]*camera,self.world,initial['rotation'],self.height)
        fitted.update(scale=initial['scale'],singular_values=initial['singular_values'])
        return fitted


_context_lock=threading.Lock()


class FixedHeightGeometryContext:
    """Scoped opt-in injection; do not edit baseline modules or permit nesting."""
    def __init__(self,height):
        if not math.isfinite(height) or height<=0:
            raise ValueError('Explicit positive camera height required')
        self.height=float(height)
        self.saved=[]

    def __enter__(self):
        if not _context_lock.acquire(False):
            raise RuntimeError('Fixed-height geometry context is serial and cannot be nested')
        import run_autonomous as app
        from . import accuracy_refinement,autonomous_geometry,joint_depth_refinement,geometry_acceleration
        def solver(f,p,z,pp,w):
            return solve_geometry_fixed_height(f,p,z,pp,w,self.height)
        for module,name,value in [
            (app,'solve_geometry',solver),(accuracy_refinement,'solve_geometry',solver),
            (autonomous_geometry,'solve_geometry',solver),(joint_depth_refinement,'solve_geometry',solver),
            (geometry_acceleration,'BatchedGeometry',lambda pp,w:FixedHeightBatchedGeometry(pp,w,self.height))]:
            self.saved.append((module,name,getattr(module,name)))
            setattr(module,name,value)
        return self

    def __exit__(self,*args):
        for module,name,original in reversed(self.saved):
            setattr(module,name,original)
        self.saved.clear()
        _context_lock.release()


def annotate_fixed_height(value,height):
    """Correct legacy labels before selection/report hashes are computed."""
    if isinstance(value,dict):
        if 'camera_height_fixed' in value:
            value['camera_height_fixed']=True
        if isinstance(value.get('registration'),dict) and 'translation_enu' in value['registration']:
            value['registration']['solver']='fixed_height_so3_registration_kabsch_initialized'
            value['camera_height_fixed']=True
            value['camera_height_input_m']=float(height)
        if isinstance(value.get('conditional_sensitivity'),dict):
            value['conditional_sensitivity']['height_held_fixed_m']=float(height)
            value['conditional_sensitivity']['height_input_uncertainty_modeled']=False
        if 'camera_height_used' in value:
            value['camera_height_used']=True
        if 'same_original_scale_and_registration_solvers' in value:
            value['same_original_scale_and_registration_solvers']=False
        for item in value.values():
            annotate_fixed_height(item,height)
    elif isinstance(value,list):
        for item in value:
            annotate_fixed_height(item,height)

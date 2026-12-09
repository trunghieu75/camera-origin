"""Reference-free pose validity for three observed ground landmarks.

The project observes tree roots and assumes the camera is above their plane.
This assumption is not a supplied camera height. A rejected numerical pose is
retained for diagnostics and must not be exposed as an accepted position.
"""
from dataclasses import dataclass, asdict
import numpy as np
from .geometry_validation import validate_world_geometry
from .image_vertical import direction_from_vanishing_point


@dataclass(frozen=True)
class PoseAcceptanceProtocol:
    camera_above_landmark_plane: bool = True
    minimum_vertical_tolerance_deg: float = 1.5
    vertical_sigma_multiplier: float = 3.


def signed_area_twice(points):
    p=np.asarray(points,dtype=float)
    a,b=p[1]-p[0],p[2]-p[0]
    return float(a[0]*b[1]-a[1]*b[0])


def ground_landmark_side_check(pixels,world,require_above=True):
    """Predict camera side independently of depth, focal or camera reference.

    For positive depths and det(R)=+1, the sign of the camera distance above
    the upward-oriented landmark plane is -sign(area_EN * area_image).
    Intrinsics with positive fx/fy and a principal-point shift preserve this
    sign. This is an input-consistency test, not a position estimator.
    """
    pixels=np.asarray(pixels,dtype=float);world=np.asarray(world,dtype=float)
    if pixels.shape!=(3,2) or world.shape!=(3,3) or not np.isfinite(np.r_[pixels.ravel(),world.ravel()]).all():
        raise ValueError('Three finite pixel/ENU correspondences required')
    en_area=signed_area_twice(world[:,:2]);image_area=signed_area_twice(pixels)
    geometry=validate_world_geometry(world)
    product=en_area*image_area
    predicted_side='above' if product<0 else ('below' if product>0 else 'on_or_unobservable')
    reasons=[]
    if geometry.status=='DEGENERATE_COLLINEAR':reasons.append('WORLD_LANDMARKS_DEGENERATE')
    if image_area==0:reasons.append('IMAGE_LANDMARK_BEARINGS_COLLINEAR')
    if require_above and product>0:reasons.append('PIXEL_GPS_ORIENTATION_CONFLICT_FOR_ABOVE_GROUND_CAMERA')
    if require_above and product==0:reasons.append('ABOVE_PLANE_CAMERA_NOT_OBSERVABLE')
    return {'consistent':not reasons,'reasons':reasons,'geometry_status':geometry.status,
        'geometry_score':geometry.score,'signed_twice_area_EN_m2':en_area,'signed_twice_area_image_px2':image_area,
        'predicted_camera_side_for_positive_depth':predicted_side,'camera_above_landmark_plane_required':bool(require_above),
        'assumption':'Three supplied landmarks are ground points; camera should lie above their upward-oriented plane.',
        'camera_reference_used':False,'camera_height_used':False,'pixels_or_GPS_modified':False}


def assess_pose(pixels,world,item,vertical,focal,pp,protocol=PoseAcceptanceProtocol()):
    check=ground_landmark_side_check(pixels,world,protocol.camera_above_landmark_plane)
    reasons=list(check['reasons']);notes=[]
    reg=item['registration'];rotation=np.asarray(reg['rotation_matrix']);camera=np.asarray(reg['translation_enu'])
    world=np.asarray(world,dtype=float)
    normal=np.cross(world[1]-world[0],world[2]-world[0]);length=np.linalg.norm(normal)
    distance=None
    if length>0 and normal[2]!=0:
        normal=normal/length*np.sign(normal[2]);distance=float(normal@(camera-world[0]))
        if protocol.camera_above_landmark_plane and distance<=0:reasons.append('CAMERA_NOT_ABOVE_LANDMARK_PLANE')
    angle=None;limit=None
    if vertical.get('accepted'):
        target=direction_from_vanishing_point(vertical['vanishing_point_full_resolution_homogeneous_px'],focal,pp)
        angle=float(np.degrees(np.arccos(np.clip(rotation[2]@target,-1,1))))
        sigmas=vertical.get('principal_sigma_deg',[protocol.minimum_vertical_tolerance_deg])
        limit=max(protocol.minimum_vertical_tolerance_deg,protocol.vertical_sigma_multiplier*max(sigmas))
        # This covariance is an engineering estimate, not independently
        # calibrated accuracy. Moderate disagreement is a warning; an Up
        # vector in the opposite hemisphere is a physical rejection.
        if angle>=90.:reasons.append('CAMERA_UP_DIRECTION_REVERSED')
        elif angle>limit:notes.append('POSE_DISAGREES_WITH_IMAGE_VERTICAL')
    else:notes.append('NO_ACCEPTED_IMAGE_VERTICAL')
    if check['geometry_status']=='NEAR_COLLINEAR':notes.append('NEAR_COLLINEAR_GROUND_LANDMARKS')
    stable=item.get('conditional_sensitivity') or {}
    if stable.get('negative_up_fraction',0)>.05:notes.append('HEIGHT_SIGN_UNSTABLE_UNDER_INPUT_PERTURBATION')
    return {'accepted':not reasons,'status':'REJECTED_POSE' if reasons else ('LOW_CONFIDENCE' if notes else 'GEOMETRY_CHECKS_PASSED'),
        'rejection_reasons':list(dict.fromkeys(reasons)),'warnings':notes,'input_geometry':check,
        'camera_distance_above_landmark_plane_m':distance,'image_vertical_disagreement_deg':angle,
        'maximum_image_vertical_disagreement_deg':limit,'protocol':asdict(protocol),
        'interpretation':'Acceptance checks measurement consistency only; it is not an absolute positioning-accuracy guarantee.',
        'camera_reference_used':False,'camera_height_used':False}

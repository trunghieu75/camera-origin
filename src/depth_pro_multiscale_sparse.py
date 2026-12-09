"""Certified high+middle patch selection for unchanged Apple Depth Pro.

Reverse local convolution support is checked again by forward propagation of
omitted-tile influence. The coarse full-image patch, image encoder and FOV
stay complete. This path does not produce a dense full-image depth map.
"""
import numpy as np
from .depth_pro_landmark_sparse import requested_mask,output_invalid_mask
from .depth_pro_local_decoder import local_decoder_plan,parent


def _intersecting_tiles(box,edges):
    count=len(edges)-1
    return [row*count+col for row in range(count) for col in range(count)
            if edges[row]<box.y1 and edges[row+1]>box.y0
            and edges[col]<box.x1 and edges[col+1]>box.x0]


def multiscale_patch_plan(pixels,size,radius=90):
    """Pixels and image dimensions only; no GPS, reference, RGB semantics or tuning."""
    if radius<0:raise ValueError('Nonnegative support radius required')
    wanted=requested_mask(pixels,size,radius)
    high=np.zeros(25,bool);middle=np.zeros(9,bool)
    per_landmark=[]
    for point in np.asarray(pixels,dtype=float):
        # Three copies isolate this ROI without changing the decoder proof.
        plan=local_decoder_plan([point,point,point],size,radius=radius)
        high_boxes=[parent(plan.encoder_inputs[i],factor) for i,factor in enumerate([8,4,2])]
        middle_box=parent(plan.encoder_inputs[3],2)
        for box in high_boxes:high[_intersecting_tiles(box,[0,21,39,57,75,96])]=True
        middle[_intersecting_tiles(middle_box,[0,18,30,48])]=True
        per_landmark.append({'pixel_uv':point.tolist(),
            'high_token_boxes_yxyx':[b.to_list() for b in high_boxes],
            'middle_token_box_yxyx':middle_box.to_list()})
    invalid=output_invalid_mask(high,size,middle)
    fallback=bool(np.any(invalid&wanted))
    if fallback:
        # Never trade valid requested pixels for speed if the two proofs disagree.
        high[:]=True;middle[:]=True;invalid=np.zeros_like(wanted)
    selected=np.r_[np.flatnonzero(high),25+np.flatnonzero(middle),[34]].astype(int)
    result={'planner':'reverse_local_support_plus_forward_omission_certificate_v1',
        'high_resolution_keep':high.tolist(),'middle_resolution_keep':middle.tolist(),
        'selected_patch_indices':selected.tolist(),'selected_patch_count':len(selected),
        'full_patch_count':35,'selected_high_resolution_patch_count':int(high.sum()),
        'selected_middle_resolution_patch_count':int(middle.sum()),'coarse_patch_retained':True,
        'full_image_encoder_retained':True,'full_fov_retained':True,
        'omitted_high_resolution_patch_count':int(25-high.sum()),
        'omitted_middle_resolution_patch_count':int(9-middle.sum()),
        'requested_support_pixel_count':int(wanted.sum()),
        'certified_output_pixel_count':int((~invalid).sum()),
        'support_certified_by_dependency_mask':True,'fallback_to_all_patches':fallback,
        'support_radius_px':radius,'pixel_uv_unchanged':np.asarray(pixels,dtype=float).tolist(),
        'per_landmark_support':per_landmark,
        'camera_reference_used':False,'landmark_gps_used_in_patch_plan':False}
    return result,invalid

"""Depth support for every existing geometry query and quality diagnostic.

No sampling, solver, measurement or quality statistic is changed. This only
avoids predicting unused pixels in the former 181x181 support squares.
"""
from dataclasses import asdict,dataclass,replace
import math
import numpy as np
from .autonomous_geometry import AutonomousProtocol
from .depth_pro_landmark_sparse import requested_mask,output_invalid_mask
from .depth_pro_local_decoder import Box


@dataclass
class QuerySupport:
    valid:np.ndarray
    boxes:list
    summary:dict

    def flipped(self):
        width=self.valid.shape[1]
        boxes=[Box(b.y0,width-b.x1,b.y1,width-b.x0) for b in self.boxes]
        pixels=np.asarray(self.summary['pixel_uv_unchanged'],dtype=float).copy()
        pixels[:,0]=width-1-pixels[:,0]
        summary=dict(self.summary,view='horizontal_flip',boxes_yxyx=[b.to_list() for b in boxes],
            source_pixel_uv_unchanged=self.summary['pixel_uv_unchanged'],pixel_uv_unchanged=pixels.tolist())
        return QuerySupport(self.valid[:,::-1].copy(),boxes,summary)


class CertifiedQueryDepth:
    """Reject actual solver reads outside the certified domain, never drop NaNs."""
    def __init__(self,depth,valid):
        if np.shape(depth)!=np.shape(valid):raise ValueError('Depth/query certificate dimensions differ')
        self.depth=depth;self.valid=valid;self.shape=depth.shape
        self.read_calls=0

    def __getitem__(self,index):
        if not np.all(self.valid[index]):
            raise ValueError('Solver requested depth outside its certified query support')
        self.read_calls+=1
        return self.depth[index]


def query_sampling_protocol(physical_views, protocol=AutonomousProtocol()):
    """Describe the existing single/two-view sampling rule without changing it."""
    if physical_views not in (1, 2):
        raise ValueError('Certified query support requires one or two physical views')
    if physical_views == 1:
        from .joint_depth_refinement import JointDepthProtocol
        return replace(protocol, independent_depth_log_sigma=max(
            protocol.independent_depth_log_sigma, JointDepthProtocol().maximum_depth_log_sigma))
    return protocol


def required_depth_support(pixels,size,protocol=AutonomousProtocol(),physical_views=2):
    """Audit actual view-count RNG draws plus existing patches/vertical profiles."""
    if physical_views not in (1, 2):
        raise ValueError('Certified query support requires one or two physical views')
    requested_mask(pixels,size,0) # Validate, never move a supplied pixel.
    points=np.asarray(pixels,dtype=float);centres=np.rint(points).astype(np.int64)
    # quality() uses a padded local ROI; allow one extra rounded pixel for
    # half-integer ties after translating coordinates into that ROI.
    lo=centres-np.array([8,61]);hi=centres+np.array([8,61])+1
    batches=[(protocol.training_samples,protocol.training_seed),
             (protocol.feasibility_samples,protocol.feasibility_seed),
             (protocol.audit_samples,protocol.audit_seed)]
    for count,seed in batches:
        rng=np.random.default_rng(seed)
        for _ in range(count):
            rng.integers(physical_views)
            shifted=np.rint(points+rng.normal(0,protocol.pixel_sigma_px,points.shape)).astype(np.int64)
            rng.normal(0,protocol.independent_depth_log_sigma,3) # preserve exact draw order
            lo=np.minimum(lo,shifted-3);hi=np.maximum(hi,shifted+4)
    width,height=size;valid=np.zeros((height,width),bool);boxes=[]
    for lower,upper in zip(lo,hi):
        x0,y0=np.clip(lower,0,[width-1,height-1]);x1,y1=np.clip(upper,1,[width,height])
        box=Box(int(y0),int(x0),int(y1),int(x1));boxes.append(box)
        valid[box.y0:box.y1,box.x0:box.x1]=True
    summary={'policy':('all_fixed_two_view_geometry_draws_plus_original_quality_profiles_v1' if physical_views == 2
                       else 'all_fixed_single_view_geometry_draws_plus_original_quality_profiles_v1'),
        'sampling_protocol':asdict(protocol),'physical_neural_views':physical_views,
        'quality_patch_sizes':[3,5,7,11,15],'quality_profile_half_span_px':60,
        'quality_profile_band_width_px':7,'quality_profile_retained':True,
        'rounded_roi_tie_guard_px':1,'view':'original','pixel_uv_unchanged':points.tolist(),
        'valid_output_pixel_count':int(valid.sum()),'boxes_yxyx':[b.to_list() for b in boxes],
        'camera_reference_used':False,'landmark_gps_used':False}
    return QuerySupport(valid,boxes,summary)


def _canonical_box(box,size):
    width,height=size
    return Box(max(0,math.floor((box.y0+.5)*1536/height-.5)),
        max(0,math.floor((box.x0+.5)*1536/width-.5)),
        min(1536,math.floor((box.y1-.5)*1536/height-.5)+2),
        min(1536,math.floor((box.x1-.5)*1536/width-.5)+2))


def tile_influence_box(row,col,grid):
    # Exact conservative binary propagation through original local layers:
    # high final tokens -> upsample2 -> skip/fusions/head: radius 55;
    # middle tokens -> upsample2 -> skip/fusions/head: radius 111.
    if grid==5:edges=[0,21,39,57,75,96];scale=16;radius=55
    elif grid==3:edges=[0,18,30,48];scale=32;radius=111
    else:raise ValueError('Official high/middle token grid required')
    return Box(max(0,edges[row]*scale-radius),max(0,edges[col]*scale-radius),
        min(1536,edges[row+1]*scale+radius),min(1536,edges[col+1]*scale+radius))


def query_patch_plan(pixels,size,support):
    requested_mask(pixels,size,0)
    if support.valid.shape!=(size[1],size[0]):raise ValueError('Query domain resolution mismatch')
    wanted=[_canonical_box(b,size) for b in support.boxes]
    def keep(grid):
        flags=[]
        for row in range(grid):
            for col in range(grid):
                a=tile_influence_box(row,col,grid)
                flags.append(any(a.y0<b.y1 and a.y1>b.y0 and a.x0<b.x1 and a.x1>b.x0 for b in wanted))
        return np.array(flags,bool)
    high,middle=keep(5),keep(3)
    invalid=output_invalid_mask(high,size,middle)
    fallback=bool(np.any(invalid&support.valid))
    if fallback:
        high[:]=True;middle[:]=True;invalid=np.zeros_like(support.valid)
    indices=np.r_[np.flatnonzero(high),25+np.flatnonzero(middle),[34]].astype(int)
    summary={'planner':'query_support_exact_tile_influence_plus_forward_certificate_v1',
        'selected_patch_indices':indices.tolist(),'selected_patch_count':len(indices),'full_patch_count':35,
        'selected_high_resolution_patch_count':int(high.sum()),'selected_middle_resolution_patch_count':int(middle.sum()),
        'high_resolution_keep':high.tolist(),'middle_resolution_keep':middle.tolist(),
        'coarse_patch_retained':True,'full_image_encoder_retained':True,'full_fov_retained':True,
        'support_certified_by_dependency_mask':True,'fallback_to_all_patches':fallback,
        'requested_support_pixel_count':int(support.valid.sum()),'query_support':support.summary,
        'pixel_uv_unchanged':np.asarray(pixels).tolist(),'camera_reference_used':False,
        'landmark_gps_used_in_patch_plan':False}
    return summary,invalid

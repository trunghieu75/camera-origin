"""Opt-in team fast-cut depth backend with unchanged Camera-origin geometry.

All original quality/profile/geometry queries are retained. Fine-scale features
are approximate, explicitly declared, and never confused with the exact backend.
"""
from pathlib import Path
import gc
import importlib.util
import math
import sys
import time
import numpy as np

from .depth_pro_locked_single_view import LockedSinglePipeline
from .depth_pro_team_full import TeamFullPipelineRuntime, query_box_coordinates, sample_evaluated_box
from .depth_pro_query_values import QueryValueMap

ROOT=Path(__file__).resolve().parents[1]
DEFAULT_BACKEND=ROOT/'backends/team_depth_pro_fast_cut_20261109'
CORE_SHA='4d0571d93a4cfed87bd6fbc289368a3a4a99703cb4d082d679c93a356fed3f98'
COMPACT_BACKEND=ROOT/'backends/pi5_depth_pro_fast_cut_compact_20261114'
COMPACT_CORE_SHA='885d20c89965c89749a09d645597473aed6d245fdf807df87bfc5bc056a9a197'

def load_depth_only_core(backend_root=DEFAULT_BACKEND):
    import hashlib
    root=Path(backend_root).resolve();path=root/'app/google_colab_v3.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() not in (CORE_SHA,COMPACT_CORE_SHA):raise ValueError('Unrecognized fast-cut source')
    previous=sys.modules.get('google_colab_v3')
    if previous is not None and Path(previous.__file__).resolve()!=path:
        raise RuntimeError('Run baseline and fast-cut in separate processes; core versions must not mix')
    if previous is not None:return previous
    spec=importlib.util.spec_from_file_location('google_colab_v3',path)
    core=importlib.util.module_from_spec(spec);sys.modules['google_colab_v3']=core;spec.loader.exec_module(core)
    def forbidden(*args,**kwargs):raise RuntimeError('Team position, height-input and evaluation pipeline are forbidden in the depth-only bridge')
    for name in ('read_inputs','solve_camera_position_gauss_newton','run_pipeline','evaluate_position'):
        setattr(core,name,forbidden)
    core._camera_origin_position_functions_blocked=True
    return core

def fast_cut_patch_ids(core,pixels,size):
    points=np.asarray(pixels,dtype=float);width,height=size
    if points.shape!=(3,2) or not np.isfinite(points).all() or min(size)<=0:raise ValueError('Three finite landmark pixels required')
    if np.any(points<0) or np.any(points>=np.asarray(size)):raise ValueError('Landmark outside image')
    canonical=(points+.5)*np.array([1536/width,1536/height])-.5
    return sorted({34,*core._cover_patches([(x/32,y/32) for x,y in canonical],3,6,2,25)})

def coarse_feature_reader(core,feat,positions):
    """Declared approximation: no fine patches; interpolate coarser features."""
    import torch.nn.functional as F
    grid={0:(96,5,3,0),1:(48,3,6,25)}
    has={0:any(i<25 for i in positions),1:any(25<=i<34 for i in positions)}
    def read(level,rect):
        y0,y1,x0,x1=rect
        if level==2:return feat[positions[34]:positions[34]+1,:,y0:y1,x0:x1]
        size,steps,padding,offset=grid[level]
        if has[level]:return core._merge_region_approx(feat,positions,rect,steps,padding,offset)
        cy0,cy1=max(0,y0//2-1),min(size//2,(y1-1)//2+2)
        cx0,cx1=max(0,x0//2-1),min(size//2,(x1-1)//2+2)
        up=F.interpolate(read(level+1,(cy0,cy1,cx0,cx1)),scale_factor=2,mode='bilinear',align_corners=False)
        return up[...,y0-2*cy0:y1-2*cy0,x0-2*cx0:x1-2*cx0]
    return read

def evaluate_fast_cut_support(runner,normalized_rgb,support,size,focal,pixels):
    import torch
    import torch.nn.functional as F
    core=sys.modules['google_colab_v3'];model=runner.model
    if normalized_rgb.device.type!='cpu' or normalized_rgb.dtype!=torch.float32 or torch.is_grad_enabled():
        raise ValueError('CPU FP32 inference-mode input required')
    if model.img_size!=1536 or model.encoder.out_size!=24:raise ValueError('Official Depth Pro geometry required')
    root,leaves=core._depth_pro_spatial_graph(model);requests=[]
    for box in support.boxes:
        coordinates=query_box_coordinates(box,size);plan={};root.plan(coordinates[-1],plan)
        requests.append((box,coordinates,plan))
    ids=fast_cut_patch_ids(core,pixels,size);positions={v:i for i,v in enumerate(ids)}
    encoder=model.encoder
    pyramid=encoder._create_pyramid(F.interpolate(normalized_rgb.unsqueeze(0),size=(1536,1536),mode='bilinear',align_corners=False))
    selected=core.select_pyramid_patches(pyramid,ids)
    with core._fp32_phase(encoder.patch_encoder,runner.lossless_half_storage):encoded=encoder.patch_encoder(selected)
    final=encoder.reshape_feature(encoded,24,24)
    latent0=encoder.reshape_feature(encoder.backbone_highres_hook0,24,24)
    latent1=encoder.reshape_feature(encoder.backbone_highres_hook1,24,24)
    low=final[positions[34]:positions[34]+1]
    with core._fp32_phase(encoder.image_encoder,runner.lossless_half_storage):raw_global=encoder.reshape_feature(encoder.image_encoder(pyramid[2]),24,24)
    global_node=leaves['global'];parts=[]
    for _,_,plan in requests:
        if global_node not in plan:continue
        rect=plan[global_node];y0,y1,x0,x1=rect[0]//2,(rect[1]+1)//2,rect[2]//2,(rect[3]+1)//2
        feature=encoder.fuse_lowres(torch.cat((encoder.upsample2(low[...,y0:y1,x0:x1]),encoder.upsample_lowres(raw_global[...,y0:y1,x0:x1])),dim=1))
        parts.append(((2*y0,2*y1,2*x0,2*x1),feature))
    def global_read(rect):
        for available,feature in parts:
            if available[0]<=rect[0] and rect[1]<=available[1] and available[2]<=rect[2] and rect[3]<=available[3]:
                return core._crop_region(feature,available,rect)
        raise ValueError('Global ROI does not cover the requested query')
    read0=coarse_feature_reader(core,latent0,positions);read1=coarse_feature_reader(core,latent1,positions);readf=coarse_feature_reader(core,final,positions)
    readers={'latent0':lambda r:read0(0,r),'latent1':lambda r:read1(0,r),'high':lambda r:readf(0,r),'middle':lambda r:readf(1,r),'global':global_read}
    native_width=normalized_rgb.shape[-1]
    inverse_scale=native_width/torch.tensor(float(focal)*native_width/size[0],dtype=torch.float32)
    output_ids=[];values=[]
    for box,coordinates,plan in requests:
        inverse=root.evaluate(plan,{},readers)
        sampled=sample_evaluated_box(inverse,coordinates,inverse_scale).numpy()
        rows=np.arange(box.y0,box.y1,dtype=np.int64)[:,None]*size[0]
        output_ids.append((rows+np.arange(box.x0,box.x1,dtype=np.int64)).reshape(-1));values.append(sampled.reshape(-1))
    unique,at=np.unique(np.concatenate(output_ids),return_index=True);values=np.concatenate(values)[at].astype(np.float32,copy=False)
    if not np.array_equal(unique,support.valid.indices) or not np.isfinite(values).all() or np.any(values<=0):
        raise ValueError('Incomplete or invalid depth query support')
    return unique,values,{'computed_patch_ids':ids,'patches_computed':len(ids),'full_pyramid_patches':35,
        'image_encoder_blocks_kept':[0,1,22,23],'patch_encoder_blocks_kept':24,'tokens_per_computed_patch':577,
        'approximate_feature_completion':True,'fine_patch_features_replaced_by_coarse_upsampling':True,
        'exact_equivalence_to_uncut_network_claimed':False,'full_query_support_retained':True,
        'requested_query_count':len(unique),'query_boxes_yxyx':[b.to_list() for b in support.boxes],
        'patch_selection_uses_camera_reference':False,'patch_selection_uses_landmark_GPS':False}

class FastCutRuntime(TeamFullPipelineRuntime):
    def __init__(self,checkpoint,backend_root,threads,focal_px,reference_size,low_memory=False,fc2_workers=None,compact_checkpoint=False,prequantized_checkpoint=False,pi5_dot=False):
        import torch
        workers=threads if fc2_workers is None else fc2_workers
        if type(workers) is not int or workers<0:raise ValueError('FC2 workers must be a nonnegative integer')
        self.compact_checkpoint=bool(compact_checkpoint)
        self.prequantized_checkpoint=bool(prequantized_checkpoint)
        self.pi5_dot=bool(pi5_dot);self.dot_context=None
        if self.pi5_dot and not self.prequantized_checkpoint:raise ValueError('Experimental Pi SDOT requires the verified prepared-INT8 checkpoint')
        if self.prequantized_checkpoint and (self.compact_checkpoint or low_memory):raise ValueError('Prepared INT8 uses a separate format and verified FP32 execution storage')
        if self.compact_checkpoint or self.prequantized_checkpoint:
            if Path(backend_root).resolve()==DEFAULT_BACKEND.resolve():backend_root=COMPACT_BACKEND
            elif Path(backend_root).resolve()!=COMPACT_BACKEND.resolve():raise ValueError('Use the verified compact backend')
        elif Path(backend_root).resolve()==COMPACT_BACKEND.resolve():raise ValueError('Compact backend requires explicit checkpoint policy')
        core=load_depth_only_core(backend_root)
        self.checkpoint=Path(checkpoint).resolve();self.repository=Path(backend_root).resolve()/'third_party/ml-depth-pro'
        self.threads=threads;self.focal_reference=float(focal_px);self.reference_size=tuple(reference_size)
        self.low_memory=bool(low_memory)
        start=time.perf_counter()
        runner=core.DepthRunner('depth_pro',checkpoint=str(self.checkpoint),device='cpu',threads=threads,patch_batch=8,
            depth_pro_repo=str(self.repository),skip_fov=True,patch_mlp_precision='int8',quant_backend='auto',int8_mlp_scope='fc1',
            patch_execution='selected',extra_int8='patch_qkv_proj_image_fc1',patch_fc2_int8_blocks=list(range(24)),int8_fc2_chunk_rows=64,
            patch_policy={'mode':'cover','k0':0,'k1':2},image_skip_blocks=list(range(2,22)),
            f_opts={'chunk_pool':workers,'roi_global':True,'lean_io':True})
        if self.prequantized_checkpoint:
            import types
            from .depth_pro_active_int8 import load_prepared_int8
            runner._load_depth_pro=types.MethodType(load_prepared_int8,runner)
            def forbid_weight_conversion(this,*args,**kwargs):
                raise RuntimeError('Prepared INT8 must reuse stored weights without runtime re-quantization')
            runner._quantize_patch_mlp=types.MethodType(forbid_weight_conversion,runner)
        runner.load();runner.prepare_execution()
        if not low_memory:
            runner.model.encoder.patch_encoder.float();runner.model.encoder.image_encoder.float();runner.lossless_half_storage=False
        if self.pi5_dot:
            from .depth_pro_pi5_dot import DotRunner
            self.dot_context=DotRunner(runner,threads)
            self.dot_context.__enter__()
            runner.quantization_info={**runner.quantization_info,'backend':'pi5_sdot_experimental',
                'source_quantization_backend':'qnnpack','weight_requantization_performed':False,
                'fc2_activation_chunk_rows':64,'native_kernel_threads':threads}
        self.model=runner.model;self.load_seconds=time.perf_counter()-start
        if hasattr(self.model,'fov') or any(t.device.type!='cpu' for t in self.model.parameters()):raise ValueError('CPU-only no-FOV model required')
        self.backend=SimpleBackend(runner,{'checkpoint_sha256':runner.checkpoint_sha256,'quantization':runner.quantization_info,'device':'cpu','load_seconds':self.load_seconds})
        self.requests=0;self.source=None;self.last_arrays=None

    def infer(self,rgb,checkpoint,repository,requested_device,out,image_hash,checkpoint_hash,view_names=('original',),**options):
        import torch
        from run_autonomous import save
        from .depth_pro_compact_planning import compact_depth_support
        if requested_device!='cpu' or tuple(view_names)!=('original',):raise ValueError('Exactly one real CPU view required')
        if Path(checkpoint).resolve()!=self.checkpoint or Path(repository).resolve()!=self.repository:raise ValueError('Backend identity mismatch')
        if self.source is None or self.source[1]!=image_hash or checkpoint_hash!=self.backend.metadata['checkpoint_sha256']:raise ValueError('Image/checkpoint binding mismatch')
        if options.get('write_depth_cache',True) or not options.get('landmark_query_support'):raise ValueError('Sparse query support without dense cache required')
        width,height=rgb.shape[1],rgb.shape[0]
        if not np.isclose(width/height,self.reference_size[0]/self.reference_size[1],rtol=0,atol=1e-9):raise ValueError('Focal reference aspect ratio mismatch')
        focal=self.focal_reference*width/self.reference_size[0];pixels=options['sparse_landmark_pixels']
        support=compact_depth_support(pixels,(width,height),physical_views=1)
        self.requests+=1;started=time.perf_counter();core=sys.modules['google_colab_v3']
        decoded,_=core._decode_depth_pro(self.source[0],lean=True)
        tensor=torch.from_numpy(decoded).permute(2,0,1).float()/255.;tensor=(tensor-.5)/.5
        preprocessing=time.perf_counter()-started;neural_start=time.perf_counter()
        with torch.inference_mode():ids,values,plan=evaluate_fast_cut_support(self.backend.runner,tensor,support,(width,height),focal,pixels)
        neural_seconds=time.perf_counter()-neural_start;result=QueryValueMap((height,width),ids,values)
        runtime={'device':'cpu','torch_version':str(torch.__version__),'cpu_threads':self.threads,'fc2_worker_pool_threads':self.backend.runner.f_opts.get('chunk_pool',0),
          'model_load_seconds':self.load_seconds if self.requests==1 else 0.,'model_load_count':1,'image_request_in_session':self.requests,
          'neural_results_reused':False,'approximate_neural_inference':True,'camera_height_fixed':False,'camera_height_input_m':None,
          'fov_branch_executed':False,'fov_branch_loaded':False,'prequantized_checkpoint':self.prequantized_checkpoint,'runtime_weight_quantization_performed':not self.prequantized_checkpoint,
          'experimental_pi5_dot':self.pi5_dot,
          'checkpoint_sha256':checkpoint_hash,'decoded_input_shape_hw':list(decoded.shape[:2]),'quantization':self.backend.metadata['quantization'],
          'compact_active_fp16_checkpoint':self.compact_checkpoint,
          'compact_checkpoint_metadata':getattr(self.backend.runner,'compact_checkpoint_metadata',None),
          'all_original_quality_queries_retained':True,'single_real_neural_view':True,'flip_depth_synthesized':False,
          'image_encoder_blocks_kept':4,'patch_encoder_blocks_kept':24,'low_memory_weights':self.low_memory,'dense_depth_map_produced':False,
          'approximate_fine_features':True,'team_geometry_functions_blocked':True,'precision':'mixed_fp32_dynamic_int8_fast_cut'}
        metadata={'original':{'focal_predicted_px':focal,'reference_focal_px':focal,'focal_px_source':'supplied_locked_focal_not_independent_calibration',
          'focal_predicted_px_is_legacy_numeric_alias':True,'mapping':{'kind':'original','original_shape':[height,width]},'device':'cpu','runtime':runtime,
          'preprocess_seconds':preprocessing,'neural_and_query_seconds':neural_seconds,'elapsed_seconds':time.perf_counter()-started,
          'sparse_landmark_support':{'selected_patch_count':plan['patches_computed'],'selected_patch_indices':plan['computed_patch_ids'],'query_support':support.summary},
          'fast_cut_query_plan':plan,'tokens_per_selected_patch':577,'token_pooling':False,
          'depth_output_domain':'complete_geometry_and_original_quality_query_support_only','original_resolution_depth_allocated':False,'query_values_bytes':values.nbytes}}
        self.last_arrays={'flat_indices':ids.copy(),'original':values.copy()};save(Path(out)/'inference_metadata.json',metadata)
        del tensor,values
        for key in ('backbone_highres_hook0','backbone_highres_hook1'):
            if hasattr(self.model.encoder,key):delattr(self.model.encoder,key)
        gc.collect()
        print(f'FAST-CUT: {plan["patches_computed"]}/35 patches, Up estimated, {metadata["original"]["elapsed_seconds"]:.3f}s',flush=True)
        return [result],metadata,{'inference_rerun':True,'device':'cpu','runtime':runtime,'depth_cache_saved':False,'map_sha256':{}}

    def close(self):
        if self.dot_context:
            self.dot_context.__exit__(None,None,None);self.dot_context=None
        if self.backend:
            pool=getattr(self.backend.runner,'_f_pool',None)
            if pool:pool.shutdown(wait=True)
            self.backend.runner.model=None
        super().close()

class SimpleBackend:
    def __init__(self,runner,metadata):self.runner=runner;self.metadata=metadata

class FastCutPipeline(LockedSinglePipeline):
    def __init__(self,checkpoint,backend_root=DEFAULT_BACKEND,threads=4,focal_px=6627.008,reference_size=(8192,6144),low_memory=False,fc2_workers=None,compact_checkpoint=False,prequantized_checkpoint=False,pi5_dot=False):
        import run_autonomous as app
        from .verified_checkpoint_session import VerifiedCheckpointSession
        if type(threads)is not int or threads<1 or not math.isfinite(focal_px) or focal_px<=0:raise ValueError('Positive threads and focal required')
        self.original_digest=app.digest;self.checkpoint=Path(checkpoint).resolve();self.guard=VerifiedCheckpointSession(self.checkpoint,self.original_digest)
        self.runtime=FastCutRuntime(checkpoint,backend_root,threads,focal_px,reference_size,low_memory,fc2_workers,compact_checkpoint,prequantized_checkpoint,pi5_dot)
        self.threads=threads;self.focal_px=float(focal_px);self.reference_size=tuple(reference_size);self.closed=False;self.audit=None

    def run(self,*args,**kwargs):
        import run_autonomous as app
        original=app.save
        def writer(path,value):
            if Path(path).name in ('protocol_before_inference.json','selection_before_evaluation.json','result.json'):
                value.update(depth_backend_policy='experimental_team_fast_cut_depth_only_v1',prequantized_checkpoint=self.runtime.prequantized_checkpoint,
                    runtime_weight_quantization_performed=not self.runtime.prequantized_checkpoint,approximate_fine_features=True,image_encoder_blocks_kept=4,
                    team_position_solver_used=False,camera_height_fixed=False,camera_height_input_m=None)
            return original(path,value)
        app.save=writer
        try:return super().run(*args,**kwargs)
        finally:app.save=original

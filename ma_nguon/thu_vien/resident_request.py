"""One resident-model request: legacy (15/11 code path) or fast (exact-result overhead cuts).

Both paths call the same Depth Pro inference, automatic vertical, original guarded
geometry, V3 compensation and V3 quality selection, in the same order, on fresh
depth.  'fast' only adds: FastGeometryContext (exact geometry speedups),
OrientedSizeOnly (no extra full-image decodes for size) and the session source
digest cache.  Stage timers are recorded for both paths.
"""
from pathlib import Path
from contextlib import ExitStack
import time
import numpy as np


def oriented_size_without_decode(image):
    from PIL import Image
    with Image.open(image) as im:
        orientation=int(im.getexif().get(274,1) or 1);w,h=im.size
    return orientation,((h,w) if orientation in (5,6,7,8) else (w,h))


def run_request(pipe,job,folder,mode,session_digest=None,write_research_files=True):
    import run_autonomous as app
    from thu_vien.depth_pro_query_values import QueryValueMap
    from thu_vien.guarded_origin_pipeline import run_guarded_case
    from thu_vien.team_v3_range_calibration import compensate_query_geometry
    from thu_vien.v3_quality_selection import select_v3_by_quality
    if mode not in ('legacy','fast'):raise ValueError('mode must be legacy or fast')
    f,size,landmarks=job['focal'],tuple(job['size']),job['landmarks'];folder=Path(folder)
    pipe.focal_px=f;pipe.reference_size=size;pipe.runtime.focal_reference=f;pipe.runtime.reference_size=size
    saved=(app.digest,pipe.guard.original_digest,pipe.original_digest)
    stages={};size_check=None
    with ExitStack() as stack:
        if mode=='fast':
            from thu_vien.fast_request_geometry import FastGeometryContext
            from thu_vien.fast_request_session import OrientedSizeOnly
            sizes=stack.enter_context(OrientedSizeOnly());stack.enter_context(FastGeometryContext())
            app.digest=pipe.guard.original_digest=pipe.original_digest=session_digest
        try:
            start=time.perf_counter()
            base=run_guarded_case(pipe,job['config'],job['image'],folder/'pipeline')
            t_guarded=time.perf_counter()
            arrays=pipe.runtime.last_arrays;depth=QueryValueMap((size[1],size[0]),arrays['flat_indices'],arrays['original'])
            vertical=app.read(folder/'pipeline/baseline/original_pipeline/automatic_vertical.json')
            pixels=np.array([[l['pixel']['u'],l['pixel']['v']] for l in landmarks])
            t0=time.perf_counter()
            candidate,calibration=compensate_query_geometry(depth,pixels,landmarks,f,size,vertical)
            t1=time.perf_counter()
            result=select_v3_by_quality(base['result'],candidate,landmarks,pixels,f,size,vertical)
            t2=time.perf_counter()
            if mode=='fast':
                size_check=sizes.check()
                real=[s for c,fn,s in sizes.decoded if c=='run_autonomous.py']
                if real!=[size]:raise RuntimeError('Batch size without decode differs from real oriented decode')
        finally:
            app.digest,pipe.guard.original_digest,pipe.original_digest=saved
    result.update(focal_px=f,focal_locked=True,input_resolution_wh=list(size),
        neural_inference_performed=True,depth_backend='Apple Depth Pro',camera_height_input_m=None,
        exact_grouped_FC2_dispatch=True,session_model_load_count=1,request_path=mode,
        camera_reference_used=False,result_pending_final_checkpoint_audit=True)
    t3=time.perf_counter()
    app.save(folder/'prediction_before_evaluation.json',result);app.save(folder/'result.json',result)
    if write_research_files:
        app.save(folder/'original_result.json',base['result']);app.save(folder/'candidate_V3_result.json',candidate)
        app.save(folder/'v3_quality_selection.json',result['v3_quality_selection'])
    t4=time.perf_counter()
    run_timing=base['timing']['original_pipeline_timing']
    meta=app.read(folder/'pipeline/baseline/original_pipeline/inference_metadata.json')['original']
    stages={'depth_preprocess_s':meta['preprocess_seconds'],'depth_neural_and_query_s':meta['neural_and_query_seconds'],
        'depth_stage_total_s':run_timing['depth_inference_or_cache_seconds'],
        'automatic_vertical_s':run_timing['automatic_vertical_seconds'],
        'baseline_geometry_s':run_timing['geometry_seconds'],
        'guarded_and_oriented_selection_s':base['timing']['guarded_selection_seconds']+base['timing']['extra_direction_selection_seconds'],
        'baseline_request_wall_s':t_guarded-start,
        'v3_compensated_geometry_s':t1-t0,'v3_quality_selection_s':t2-t1,'result_files_write_s':t4-t3,
        'request_wall_s':t4-start}
    accounted=sum(stages[k] for k in ('depth_stage_total_s','automatic_vertical_s','baseline_geometry_s',
        'guarded_and_oriented_selection_s','v3_compensated_geometry_s','v3_quality_selection_s','result_files_write_s'))
    stages['integrity_io_and_orchestration_s']=stages['request_wall_s']-accounted
    return {'result':result,'stages':stages,'arrays':{k:v.copy() for k,v in arrays.items()},
            'size_only_check':size_check}

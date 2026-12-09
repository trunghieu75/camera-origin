"""Experimental one-real-view locked-focal localization; no synthetic flip.

Preserves original quality profiles, full selected-patch tokens/blocks, original
scale/Kabsch and the existing broader one-view uncertainty rule. Two-view mode
is still the baseline and is not modified by this module.
"""
from pathlib import Path
import gc
import time
import numpy as np

from .depth_pro_prequantized_cpu import PrequantizedFullRuntime
from .depth_pro_team_full import evaluate_team_support
from .depth_pro_query_values import QueryValueMap
from .hybrid_locked_pipeline import HybridLockedPipeline


class LockedSingleRuntime(PrequantizedFullRuntime):
    def infer(self, rgb, checkpoint, repository, requested_device, out, image_hash,
              checkpoint_hash, view_names=('original',), **options):
        import torch
        import google_colab_v3 as core
        from run_autonomous import save
        from .depth_pro_compact_planning import compact_depth_support
        if (requested_device!='cpu' or tuple(view_names)!=('original',)
                or Path(checkpoint).resolve()!=self.checkpoint or Path(repository).resolve()!=self.repository):
            raise ValueError('Explicit one-real-view CPU mode required')
        if (self.source is None or self.source[1]!=image_hash
                or checkpoint_hash!=self.backend.metadata['checkpoint_sha256']):
            raise ValueError('Image/checkpoint binding mismatch')
        if options.get('write_depth_cache',True) or not options.get('landmark_query_support'):
            raise ValueError('Complete sparse query domain without dense cache required')
        width,height=rgb.shape[1],rgb.shape[0]
        if not np.isclose(width/height,self.reference_size[0]/self.reference_size[1],rtol=0,atol=1e-9):
            raise ValueError('Reference aspect ratio mismatch')
        focal=self.focal_reference*width/self.reference_size[0]
        support=compact_depth_support(options['sparse_landmark_pixels'],(width,height),physical_views=1)
        self.requests+=1
        started=time.perf_counter()
        decoded,_=core._decode_depth_pro(self.source[0])
        tensor=torch.from_numpy(decoded).permute(2,0,1).float()/255.
        tensor=(tensor-.5)/.5
        preprocessing=time.perf_counter()-started
        neural_start=time.perf_counter()
        with torch.inference_mode():
            ids,values,plan=evaluate_team_support(self.backend.runner,tensor,support,(width,height),focal)
        result=QueryValueMap((height,width),ids,values)
        runtime={'device':'cpu','torch_version':str(torch.__version__),'cpu_threads':self.threads,
            'patch_batch_size':8,'model_load_seconds':self.load_seconds if self.requests==1 else 0.,
            'model_load_count':1,'image_request_in_session':self.requests,'neural_results_reused':False,
            'precision':'mixed_fp32_int8_dynamic_projections','approximate_neural_inference':True,
            'query_resampling_fp32_rounding_may_differ':True,'camera_height_fixed':False,
            'fov_branch_executed':False,'fov_branch_loaded':False,
            'supplied_focal_is_independent_calibration':False,
            'decoded_input_shape_hw':list(decoded.shape[:2]),'quantization':self.backend.metadata['quantization'],
            'all_original_quality_queries_retained':True,'full_two_view_pipeline':False,
            'single_real_neural_view':True,'flip_depth_synthesized':False,
            'prequantized_checkpoint':True,'runtime_weight_quantization_performed':False,
            'parent_checkpoint_required':False,'checkpoint_sha256':checkpoint_hash}
        metadata={'original':{'focal_predicted_px':focal,'reference_focal_px':focal,
            'focal_px_source':'supplied_locked_focal_not_independent_calibration',
            'focal_predicted_px_is_legacy_numeric_alias':True,'mapping':{'kind':'original','original_shape':[height,width]},
            'device':'cpu','runtime':runtime,'preprocess_seconds':preprocessing,
            'neural_and_query_seconds':time.perf_counter()-neural_start,
            'elapsed_seconds':time.perf_counter()-started,
            'sparse_landmark_support':{'selected_patch_count':plan['patches_computed'],
                'selected_patch_indices':plan['computed_patch_ids'],'query_support':support.summary},
            'team_exact_dependency_plan':plan,'tokens_per_selected_patch':577,'token_pooling':False,
            'depth_output_domain':'complete_geometry_and_original_quality_query_support_only',
            'original_resolution_depth_allocated':False,'query_values_bytes':values.nbytes}}
        print(f'TEAM SINGLE original: {plan["patches_computed"]}/35 patches, {metadata["original"]["elapsed_seconds"]:.3f}s',flush=True)
        self.last_arrays={'flat_indices':ids.copy(),'original':values.copy()}
        save(Path(out)/'inference_metadata.json',metadata)
        del tensor,values
        for key in ('backbone_highres_hook0','backbone_highres_hook1'):
            if hasattr(self.model.encoder,key):delattr(self.model.encoder,key)
        gc.collect()
        return [result],metadata,{'inference_rerun':True,'device':'cpu','runtime':runtime,
                                  'depth_cache_saved':False,'map_sha256':{}}


class LockedSinglePipeline(HybridLockedPipeline):
    def __init__(self,checkpoint,team_package,threads=4,focal_px=6627.008,reference_size=(8192,6144)):
        import run_autonomous as app
        from .verified_checkpoint_session import VerifiedCheckpointSession
        self.original_digest=app.digest;self.checkpoint=Path(checkpoint).resolve()
        self.guard=VerifiedCheckpointSession(self.checkpoint,self.original_digest)
        self.runtime=LockedSingleRuntime(checkpoint,team_package,threads,focal_px,reference_size)
        self.threads=threads;self.focal_px=float(focal_px);self.reference_size=tuple(reference_size)
        self.closed=False;self.audit=None

    def run(self,config,image,outputs,*,skip_evaluation=True,image_sha256=None):
        import run_autonomous as app
        from PIL import Image,ImageOps
        from run_autonomous_batch import job_arguments
        from .automatic_vertical_batched import BatchedAutomaticVertical
        from .locked_focal_geometry import LockedFocalGeometryContext,assert_locked_selection,FOCAL_SOURCE
        from .team_depth_pro_origin import landmark_arrays
        if self.closed:raise RuntimeError('Model session is closed')
        config=Path(config).resolve();image=Path(image).resolve();outputs=Path(outputs).resolve()
        with Image.open(image) as source:size=ImageOps.exif_transpose(source).size
        if not np.isclose(size[0]/size[1],self.reference_size[0]/self.reference_size[1],rtol=0,atol=1e-9):
            raise ValueError('Supplied focal reference aspect ratio mismatch')
        supplied=self.focal_px*size[0]/self.reference_size[0]
        landmark_arrays(app.read(config),size)
        self.runtime.set_image(image,image_sha256 or self.original_digest(image))
        args=job_arguments({'config':config,'image':image},outputs,self.threads,
                           skip_evaluation=skip_evaluation,depth_views='original')
        args.checkpoint=self.checkpoint;args.depth_pro_repo=self.runtime.repository
        args.cpu_fast=args.cpu_fast_load=False
        old=app.infer,app.digest,app.automatic_vertical,app.save
        app.infer=self.runtime.infer;app.digest=self.guard.digest;app.automatic_vertical=BatchedAutomaticVertical()
        def writer(path,value):
            if Path(path).name in ('protocol_before_inference.json','selection_before_evaluation.json','result.json'):
                value.update(focal_locked=True,focal_search_enabled=False,supplied_focal_px=supplied,
                    focal_source=FOCAL_SOURCE,initial_focal_source=FOCAL_SOURCE,EXIF_prior_used=False,
                    approximate_neural_inference=True,camera_height_fixed=False,camera_height_input_m=None,
                    camera_GPS_used_in_solver=False,single_view_experiment=True,
                    single_view_uncertainty_rule='Existing upper depth prior and at least5% log-depth simulated noise; not empirically calibrated.',
                    flip_depth_synthesized=False,prequantized_checkpoint=True,runtime_weight_quantization_performed=False)
                if Path(path).name=='protocol_before_inference.json':
                    value['focal']={'mode':'supplied_locked','focal_px':supplied,'search_enabled':False,
                        'optimized_variables':['relative_depth_0','relative_depth_1'],
                        'EXIF_blending_enabled':False,'independent_calibration':False}
                else:assert_locked_selection(value,supplied)
            return old[3](path,value)
        app.save=writer
        try:
            with LockedFocalGeometryContext(supplied):
                started=time.perf_counter();app.run(args);wall=time.perf_counter()-started
            result=app.read(outputs/'result.json');metadata=app.read(outputs/'inference_metadata.json')
            assert_locked_selection(result,supplied)
            if set(metadata)!= {'original'} or result['depth_views_actually_used']!=['original']:
                raise ValueError('Exactly one real depth view required')
            selected=result['selected_result']
            if (selected['registration']['solver']!='original_unweighted_kabsch_svd'
                    or not result['verification']['pose_reproduces'] or result['camera_height_fixed']):
                raise ValueError('Free-height original Kabsch reproduction failed')
            return {'result':result,'inference':metadata,'timing':app.read(outputs/'timing.json'),
                'wall_seconds':wall,'height_input_m':None,'supplied_focal_px':supplied}
        finally:app.infer,app.digest,app.automatic_vertical,app.save=old

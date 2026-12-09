"""Reusable full two-view hybrid with explicitly immutable supplied focal."""
from contextlib import ExitStack
from pathlib import Path
import time

from PIL import Image,ImageOps


class HybridLockedPipeline:
    def __init__(self,checkpoint,team_package,threads=4,focal_px=6627.008,reference_size=(8192,6144)):
        import run_autonomous as app
        from .depth_pro_team_full import TeamFullPipelineRuntime
        from .verified_checkpoint_session import VerifiedCheckpointSession
        self.original_digest=app.digest
        self.checkpoint=Path(checkpoint).resolve()
        self.guard=VerifiedCheckpointSession(self.checkpoint,self.original_digest)
        self.runtime=TeamFullPipelineRuntime(self.checkpoint,team_package,threads,focal_px,reference_size)
        self.threads=threads
        self.focal_px=float(focal_px)
        self.reference_size=tuple(reference_size)
        self.closed=False
        self.audit=None

    def run(self,config,image,outputs,*,height=None,skip_evaluation=True,image_sha256=None):
        import run_autonomous as app
        from run_autonomous_batch import job_arguments
        from .automatic_vertical_batched import BatchedAutomaticVertical
        from .locked_focal_geometry import LockedFocalGeometryContext,assert_locked_selection,FOCAL_SOURCE
        from .fixed_height_registration import FixedHeightGeometryContext,annotate_fixed_height
        from .team_depth_pro_origin import landmark_arrays
        import sys
        sys.path.insert(0,str(self.runtime.repository.parent.parent/'app'))
        from main_v3 import scaled_focal
        if self.closed:
            raise RuntimeError('Hybrid model session is closed')
        config=Path(config).resolve();image=Path(image).resolve();outputs=Path(outputs).resolve()
        with Image.open(image) as source:
            size=ImageOps.exif_transpose(source).size
        supplied=scaled_focal(self.focal_px,self.reference_size,size)
        # Validate correspondences only. Camera GPS cannot cross this boundary.
        landmark_arrays(app.read(config),size)
        self.runtime.set_image(image,image_sha256 or self.original_digest(image))
        args=job_arguments({'config':config,'image':image},outputs,self.threads,skip_evaluation=skip_evaluation)
        args.checkpoint=self.checkpoint;args.depth_pro_repo=self.runtime.repository
        args.cpu_fast=args.cpu_fast_load=False
        old=app.infer,app.digest,app.automatic_vertical,app.save
        app.infer=self.runtime.infer;app.digest=self.guard.digest
        app.automatic_vertical=BatchedAutomaticVertical()
        def writer(path,value):
            name=Path(path).name
            if height is not None:
                annotate_fixed_height(value,height)
            if name in ('protocol_before_inference.json','selection_before_evaluation.json','result.json'):
                value.update(focal_locked=True,focal_search_enabled=False,supplied_focal_px=supplied,
                    focal_source=FOCAL_SOURCE,initial_focal_source=FOCAL_SOURCE,
                    EXIF_prior_used=False,approximate_neural_inference=True,
                    camera_height_fixed=height is not None,camera_height_input_m=height,
                    camera_GPS_used_in_solver=False)
                if name=='protocol_before_inference.json':
                    value['focal']={'mode':'supplied_locked','focal_px':supplied,'search_enabled':False,
                                    'optimized_variables':['relative_depth_0','relative_depth_1'],
                                    'EXIF_blending_enabled':False,'independent_calibration':False}
                else:
                    assert_locked_selection(value,supplied)
            return old[3](path,value)
        app.save=writer
        try:
            with ExitStack() as stack:
                if height is not None:
                    stack.enter_context(FixedHeightGeometryContext(height))
                stack.enter_context(LockedFocalGeometryContext(supplied))
                start=time.perf_counter()
                app.run(args)
                wall=time.perf_counter()-start
            result=app.read(outputs/'result.json')
            metadata=app.read(outputs/'inference_metadata.json')
            assert_locked_selection(result,supplied)
            if set(metadata)!={'original','horizontal_flip'}:
                raise ValueError('Complete two-view neural inference required')
            if any(float(row['focal_predicted_px'])!=supplied for row in metadata.values()):
                raise ValueError('Depth and geometry focal do not match exactly')
            if result['selected_result']['focal_px']!=supplied or not result['verification']['pose_reproduces']:
                raise ValueError('Locked focal or pose verification failed')
            if height is not None and result['selected_result']['camera']['enu']['up']!=float(height):
                raise ValueError('Explicit fixed height changed')
            return {'result':result,'inference':metadata,'timing':app.read(outputs/'timing.json'),
                    'wall_seconds':wall,'supplied_focal_px':supplied,'height_input_m':height,
                    'focal_immutable_verified':True}
        finally:
            app.infer,app.digest,app.automatic_vertical,app.save=old

    def finish(self):
        if self.audit is None:
            self.audit=self.guard.finish()
        return self.audit

    def close(self):
        self.runtime.close()
        self.closed=True

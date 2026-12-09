"""CPU Camera-origin, request-path v2 (16/11/2026): one resident model, fresh depth per image.

Same Apple Depth Pro fast-cut INT8 checkpoint, grouped FC2, automatic vertical,
original guarded Kabsch/SVD + Huber geometry, V3 compensation and V3 quality
selection as run_camera_origin_fast_cpu.py.  Request overhead reduced with
exact-result changes only (thu_vien/fast_request_geometry.py, thu_vien/fast_request_session.py).
--legacy-request-path runs the 15/11 request code with the same resident model.
Default since 16/11: ConvTranspose2d (k=2, s=2 upsamplers) computed as one FP32
GEMM (thu_vien/depth_pro_gemm_conv_transpose.py): same weights/precision, summation
order differs, so depth agrees to FP32 rounding (~1e-6 rel.), not bit for bit;
16-image check: positions within 0.14 mm on Pi, 0.1 mm on laptop, no decision
changed.  --exact-conv-transpose restores PyTorch's own (bit-exact) path.
Pi only, default: activation quantisation in one native call per Linear
(thu_vien/depth_pro_pi5_fused_quantize.py), bit-identical (16/16 images);
--no-fused-quantize uses the PyTorch quantisation calls.
Pi only, default: SDOT GEMM v2 (native/pi5_int8_dot_v2.cpp; activations
sign-flipped once per call), bit-identical (16/16 images); --no-sdot-v2 disables.
Laptop only, default since 16/11: register-tiled AVX2 INT8 GEMM v2
(native/portable_int8_x86_v2.cpp), bit-identical (16/16); --no-portable-v2 disables.
Laptop default since 16/11: automatic Up computed in a thread while depth runs
(thu_vien/parallel_vertical.py), bit-identical (16/16); --no-parallel-up disables.
Pi default since 18/11 as well (same-session -6.1%, bit-identical, no extra RAM).
Laptop batches, default since 16/11: the next image's depth is computed while the
current image finishes (thu_vien/pipelined_depth.py); bit-identical; --no-pipeline disables.
Pi since 18/11 as well (same-session -4.9%), with malloc_trim between images and the single-copy
image decode in run_autonomous.run: peak RSS about 2.6-2.9 GiB on the 8K set, results bit-identical.
Default since 19/11/2026: only the global patch of the fast-cut network is computed
(thu_vien/fast_cut_patch_cap.py); Pi 16 images: 8.71 -> 4.99 s/image, mean horizontal 5.06 -> 5.42 m.
--detail-patches restores the 3-patch network.
Pi default since 20/11/2026: NEON FP16 attention kernel v5, Q.K/P.V merged to FP32 every 8
(thu_vien/depth_pro_pi5_fp16_attention.py); changes results: Pi 16 images 4.75 -> 4.41 s/image, mean horizontal
5.42 -> 5.27 m, mean |Up| 1.80 -> 1.89 m.  --no-fp16-attention restores PyTorch FP32 attention.
Default since 20/11/2026: Huber scale loop of the batched geometry in C (native/huber_scale.c,
thu_vien/native_huber.py), bit-identical; --no-native-huber uses the numpy loop.
--minimal-files writes only the prediction/result per image (research JSON of
the original pipeline is still written by the unchanged inner pipeline).
No camera reference, camera height or online service is used.
"""
from pathlib import Path
from contextlib import nullcontext
import argparse,gc,os,platform,sys,time
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
LAPTOP_THREADS=min(8,os.cpu_count() or 4)  # laptop: 8 since 21/11/2026 (pipelined 16-image ABBA on Ryzen 5 4600H: 12 -> 8 threads 3.19 -> 2.84 s/image, positions within 3e-5 m); was all logical CPUs (16/11)

def main():
    process_start=time.perf_counter()
    p=argparse.ArgumentParser(description=__doc__)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument('--config',type=Path);g.add_argument('--batch-configs',type=Path,nargs='+')
    p.add_argument('--outputs',type=Path,required=True)
    p.add_argument('--legacy-request-path',action='store_true')
    p.add_argument('--minimal-files',action='store_true')
    p.add_argument('--no-sdot-v2',action='store_true',help='Pi: use the original SDOT kernels (bit-identical either way)')
    p.add_argument('--threads',type=int,help='CPU compute threads (default: 4 on the Pi; laptop default set from the 16/11 measurement)')
    p.add_argument('--no-portable-v2',action='store_true',help='Laptop: use the previous AVX2 INT8 kernel (bit-identical either way)')
    p.add_argument('--no-fp16-attention',action='store_true',help='Pi: use PyTorch FP32 attention (the default since 20/11/2026 is the NEON FP16 kernel v5, merge 8/8)')
    p.add_argument('--fp16-attention',action='store_true',help='Kept for compatibility: FP16 attention is the Pi default since 20/11/2026')
    p.add_argument('--fp16-merge-pv',type=int,default=8,choices=[8,32],help='FP16 attention: keys per FP32 merge in P.V (Q.K merges every 8 dims)')
    p.add_argument('--up-max-dim',type=int,default=2048,help='Opt-in study (20/11/2026): automatic Up on a thumbnail of at most this long side (default 2048 = original protocol); changes results')
    p.add_argument('--no-native-huber',action='store_true',help='Use the numpy Huber scale loop instead of native/huber_scale (bit-identical either way)')
    p.add_argument('--detail-patches',action='store_true',help='Restore the 3-patch network (global + 2 level-768 detail patches); slower, better for far scenes')
    p.add_argument('--global-patch-only',action='store_true',help='Kept for compatibility: global-patch-only is the default since 19/11/2026')
    p.add_argument('--no-pipeline',action='store_true',help='Batches: do not compute the next image depth during the current one (bit-identical either way)')
    p.add_argument('--pipeline',action='store_true',help='Kept for compatibility: pipelining is the default for batches on laptop and Pi')
    p.add_argument('--no-parallel-up',action='store_true',help='Compute Up after depth, sequentially (bit-identical either way)')
    p.add_argument('--parallel-up',action='store_true',help='Kept for compatibility: parallel Up is the default on laptop and Pi')
    p.add_argument('--no-fused-quantize',action='store_true',help='Pi: use the PyTorch activation quantisation calls (bit-identical either way)')
    p.add_argument('--exact-conv-transpose',action='store_true',help="Use PyTorch's own ConvTranspose2d (bit-identical to 15/11; slower on Pi)")
    a=p.parse_args()
    if a.fp16_attention and a.no_fp16_attention:p.error('--fp16-attention and --no-fp16-attention conflict')
    machine=platform.machine().lower();is_pi=machine in ('aarch64','arm64') and sys.platform=='linux'
    if not is_pi and (machine not in ('amd64','x86_64') or os.name!='nt'):p.error('Windows x86 or Raspberry Pi 5 ARM64 required')
    threads=a.threads or (4 if is_pi else LAPTOP_THREADS)
    if not 1<=threads<=(4 if is_pi else os.cpu_count()):p.error('Unsupported thread count')
    if threads>4 and a.no_portable_v2:p.error('The previous laptop INT8 kernel supports at most 4 threads')
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',USE_FLAX='0')
    for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]=str(threads)
    import torch,numpy as np
    torch.set_num_threads(threads);torch.set_num_interop_threads(1)
    import run_autonomous as app
    from run_camera_origin_checked import resolve_image
    from thu_vien.depth_pro_fast_cut import FastCutPipeline
    from thu_vien.fast_request_session import SessionSourceDigest,preload_request_modules,freeze_long_lived_objects
    from thu_vien.resident_request import run_request,oriented_size_without_decode
    if is_pi:
        from thu_vien.pi5_measurement import hardware_identity
        if not hardware_identity()['actual_pi5_arm64']:p.error('This ARM entrypoint requires an actual Raspberry Pi 5')
        from thu_vien.depth_pro_pi5_grouped_dispatch import PiGroupedRunner as Dispatch
    else:
        from thu_vien.depth_pro_portable_int8 import PortableInt8Loading,install_portable
        from thu_vien.depth_pro_grouped_dispatch import GroupedDispatchRunner as Dispatch
    mode='legacy' if a.legacy_request_path else 'fast'
    gemm_convt=mode=='fast' and not a.exact_conv_transpose
    fused_q=is_pi and mode=='fast' and not a.no_fused_quantize
    sdot_v2=is_pi and mode=='fast' and not a.no_sdot_v2
    portable_v2=not is_pi and mode=='fast' and not a.no_portable_v2
    pipeline=mode=='fast' and not a.no_pipeline
    parallel_up=mode=='fast' and not a.no_parallel_up
    out=a.outputs.resolve();out.mkdir(parents=True,exist_ok=False);jobs=[]
    for i,path in enumerate(a.batch_configs or [a.config]):
        path=path.resolve();d=app.read(path);image=resolve_image(path,d,None)
        orientation,size=oriented_size_without_decode(image)
        if orientation!=1 and d.get('pixel_coordinate_system')!='exif_oriented':raise ValueError('Explicit EXIF-oriented pixels required')
        landmarks=app.normalize_landmarks(d,size);focal=d.get('camera_focal_px')
        reference=d.get('camera_focal_source',{}).get('image_size_wh',size)
        if focal is None or focal<=0 or not np.isfinite(focal) or len(reference)!=2 or min(reference)<=0:raise ValueError('Supplied positive focal/reference size required')
        if not np.isclose(size[0]/size[1],reference[0]/reference[1],rtol=0,atol=1e-9):raise ValueError('Focal reference aspect ratio mismatch')
        focal=float(focal)*size[0]/reference[0];del d
        folder=out/(str(i+1).zfill(3)+'_'+path.stem);folder.mkdir()
        config=folder/'solver_input_no_camera_reference.json'
        app.save(config,{'image':str(image),'landmarks':landmarks,'camera_focal_px':focal,'pixel_resolution':list(size),'pixel_coordinate_system':'exif_oriented'})
        jobs.append({'config':config,'image':image,'landmarks':landmarks,'focal':focal,'size':size,'folder':folder,'name':path.stem})
    app.save(out/'protocol_before_inference.json',{'image_count':len(jobs),'model_load_count':1,'request_path':mode,
        'fresh_neural_inference_per_image':True,'neural_outputs_reused_between_images':False,'depth_cache_used':False,
        'camera_reference_used':False,'camera_height_input_m':None,'GPU_used':False,'cpu_threads':threads,'actual_Pi5':is_pi,
        'policy':'Exact grouped FC2 + original guarded + V3 nonincreasing quality selector (unchanged)',
        'conv_transpose':'fp32_gemm_rounding_level' if gemm_convt else 'pytorch_exact',
        'activation_quantisation':'native_bit_identical' if fused_q else 'pytorch',
        'sdot_kernel':'v2_bit_identical' if sdot_v2 else ('v1' if is_pi else None)})
    session=SessionSourceDigest(app.digest);pipe=None;ctx=None;rows=[];convt=None;fq=None;sd2=None;pup=None;pv2=None;pre=None;pcap=None;nh=None;f16=None;sup=None
    try:
        load=time.perf_counter()
        with nullcontext() if is_pi else PortableInt8Loading():
            pipe=FastCutPipeline(ROOT.parent/'checkpoints/depth_pro_fast_cut_active_qnnpack_int8.pt',threads=threads,
                focal_px=jobs[0]['focal'],reference_size=jobs[0]['size'],prequantized_checkpoint=True,pi5_dot=is_pi)
        if not is_pi:install_portable(pipe.runtime.backend.runner)
        ctx=Dispatch(pipe.runtime.backend.runner);ctx.__enter__()
        load=time.perf_counter()-load;preload=0.;frozen_gc=None
        if mode=='fast':preload=preload_request_modules();frozen_gc=freeze_long_lived_objects()
        if gemm_convt:
            from thu_vien.depth_pro_gemm_conv_transpose import GemmConvTranspose
            convt=GemmConvTranspose().__enter__()
        if sdot_v2:
            from thu_vien.depth_pro_pi5_sdot_v2 import SdotV2Runner
            sd2=SdotV2Runner(pipe.runtime.backend.runner).__enter__()
        if fused_q:
            from thu_vien.depth_pro_pi5_fused_quantize import FusedQuantizeRunner
            fq=FusedQuantizeRunner(threads).__enter__()
        if portable_v2:
            from thu_vien.depth_pro_portable_v2 import PortableV2Kernel
            pv2=PortableV2Kernel(pipe.runtime.backend.runner,threads).__enter__()
        pcap=None
        if not a.detail_patches:  # default since 19/11/2026 (user accepted the speed/accuracy trade)
            from thu_vien.fast_cut_patch_cap import PatchCap
            pcap=PatchCap(0).__enter__()
        if is_pi and mode=='fast' and not a.no_fp16_attention:  # Pi default since 20/11/2026 (user accepted)
            from thu_vien.depth_pro_pi5_fp16_attention import NativeFP16Attention
            f16=NativeFP16Attention(threads=threads,merge=8,merge_pv=a.fp16_merge_pv,version=5).__enter__()
        if a.up_max_dim!=2048:
            from thu_vien.small_up import SmallUp
            sup=SmallUp(a.up_max_dim).__enter__()
        if mode=='fast' and not a.no_native_huber:
            from thu_vien.native_huber import NativeHuber
            nh=NativeHuber().__enter__()
        if pipeline and len(jobs)>1:
            from thu_vien.pipelined_depth import DepthPrefetch
            pre=DepthPrefetch(pipe).__enter__()
        if parallel_up:
            from thu_vien.parallel_vertical import ParallelVertical
            pup=ParallelVertical(pipe).__enter__()
        if is_pi:
            from thu_vien import memory_tuning;memory_tuning.apply_trim_only()
        for index,job in enumerate(jobs):
            if pre and index+1<len(jobs):pre.next_job=jobs[index+1]
            r=run_request(pipe,job,job['folder'],mode,session,write_research_files=not a.minimal_files)
            print('IMAGE_DONE',job['name'],round(r['stages']['request_wall_s'],3),'s; camera ENU',r['result']['camera_enu_m'],
                  'accepted',r['result']['pose_accepted'],flush=True)
            rows.append({'case':job['name'],'outputs':str(job['folder']),'stages':r['stages'],
                'request_seconds_excluding_shared_load':r['stages']['request_wall_s'],'fresh_neural_inference':True,'result':r['result']})
            app.save(out/'progress.json',{'completed':len(rows),'planned':len(jobs)})
            if is_pi:memory_tuning.trim()  # return freed heap pages between images (no arithmetic change)
        audit=pipe.finish();sources=session.finish() if mode=='fast' else None
        app.save(out/'checkpoint_audit.json',{'checkpoint':audit,'sources':sources})
        if not audit['verified'] or (sources and not sources['verified']):raise RuntimeError('Session verification failed')
        for row in rows:
            row['result']['result_pending_final_checkpoint_audit']=False
            app.save(Path(row['outputs'])/'result.json',row['result'])
        app.save(out/'predictions_frozen_before_evaluation.json',{'rows':rows,'request_path':mode,'model_load_seconds':load,
            'module_preload_seconds':preload,'gc_freeze':frozen_gc,'conv_transpose_gemm':gemm_convt,
            'conv_transpose_gemm_calls':convt.calls if convt else 0,'conv_transpose_fallbacks':convt.fallbacks if convt else 0,
            'fused_quantize':fused_q,'sdot_v2':sdot_v2,'portable_v2':portable_v2,'portable_v2_calls':pv2.calls if pv2 else 0,'global_patch_only':not a.detail_patches,'fp16_attention':({'kernel':'v5','merge_qk':8,'merge_pv':a.fp16_merge_pv,'calls':f16.calls,'fallbacks':f16.fallbacks} if f16 else None),'up_max_dimension':a.up_max_dim,'up_reduced_calls':sup.reduced if sup else 0,'native_huber':bool(nh and nh.active),'native_huber_calls':nh.calls if nh else 0,'native_huber_unavailable_reason':nh.reason if nh else None,'pipeline':bool(pre),'pipeline_prefetch_used':pre.used if pre else 0,'pipeline_prefetch_fallbacks':pre.fallbacks if pre else 0,'parallel_up':parallel_up,'parallel_up_overlapped':pup.overlapped if pup else 0,'parallel_up_sequential_fallbacks':pup.sequential if pup else 0,'sdot_v2_calls':sd2.calls if sd2 else 0,'fused_quantize_calls':fq.quantizer.calls if fq else 0,'fused_quantize_fallbacks':fq.quantizer.fallbacks if fq else 0,'model_load_count':1,'fresh_neural_inferences':pipe.runtime.requests,
            'camera_reference_used':False,'checkpoint_verified':True,'new_Pi_execution':is_pi,
            'process_wall_seconds_including_imports_load_and_audit':time.perf_counter()-process_start})
        print('BATCH_COMPLETE',len(rows),'images; model loaded once; depth computed fresh for every image; total',
              round(time.perf_counter()-process_start,2),'s',flush=True)
        return 0 if all(r['result']['pose_accepted'] for r in rows) else 2
    finally:
        if fq:fq.__exit__(None,None,None)
        if sd2:sd2.__exit__(None,None,None)
        if pup:pup.__exit__(None,None,None)
        if pcap:pcap.__exit__(None,None,None)
        if nh:nh.__exit__(None,None,None)
        if f16:f16.__exit__(None,None,None)
        if sup:sup.__exit__(None,None,None)
        if pre:pre.__exit__(None,None,None)
        if pv2:pv2.__exit__(None,None,None)
        if convt:convt.__exit__(None,None,None)
        if ctx:ctx.__exit__(None,None,None)
        if pipe:pipe.close()
if __name__=='__main__':sys.exit(main())

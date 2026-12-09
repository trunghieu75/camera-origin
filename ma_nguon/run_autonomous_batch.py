"""Process independent image/landmark jobs with one resident Apple Depth Pro CPU model."""
import argparse
from argparse import Namespace
import gc
import os
from pathlib import Path
import time
from run_autonomous import ROOT, read, save, run, digest
from thu_vien.depth_pro_session import DepthProCpuSession


def load_jobs(path):
    path=Path(path).resolve()
    jobs=read(path)
    if not isinstance(jobs,list) or not jobs:
        raise ValueError('Jobs JSON must be a nonempty list of {config, image?} objects')
    result=[]
    for item in jobs:
        if not isinstance(item,dict) or 'config' not in item or set(item)-{'config','image'}:
            raise ValueError('Every job requires config and permits only optional image')
        current={}
        for key,value in item.items():
            if not isinstance(value,str) or not value:
                raise ValueError('Job paths must be nonempty strings')
            target=Path(value)
            if not target.is_absolute():target=path.parent/target
            target=target.resolve()
            if not target.is_file():raise FileNotFoundError(target)
            current[key]=target
        result.append(current)
    return result


def job_arguments(job,out,threads,skip_evaluation=False,late_token_pool=False,openvino_runtime_dir=None,
                  full_token_openvino=False,depth_views='original_flip'):
    # Same opt-in time preset as the single-image command, no new geometry.
    if depth_views not in ('original', 'original_flip'):
        raise ValueError('Resident CPU batch supports original or original_flip views')
    return Namespace(config=job['config'],image=job.get('image'),outputs=out,
        device='cpu',checkpoint=ROOT.parent/'checkpoints/depth_pro.pt',
        depth_pro_repo=ROOT/'third_party/ml-depth-pro',depth_cache=None,
        depth_views=depth_views,cpu_fast=True,cpu_fast_load=True,cpu_stream_load=False,
        cpu_threads=threads,cpu_patch_batch_size=None,cpu_channels_last=False,
        landmark_sparse=True,landmark_local_decoder=True,landmark_multiscale=True,
        landmark_query_support=True,no_depth_cache=True,skip_evaluation=skip_evaluation,
        accelerate_geometry=True,no_plots=True,experimental_late_token_pool=bool(late_token_pool),
        openvino_runtime_dir=openvino_runtime_dir,experimental_openvino_full_tokens=bool(full_token_openvino))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs',type=Path,required=True,help='JSON list; paths relative to this JSON file')
    parser.add_argument('--outputs',type=Path,required=True,help='New batch output folder')
    parser.add_argument('--cpu-threads',type=int,default=min(os.cpu_count() or 1,12))
    parser.add_argument('--depth-views',choices=['original_flip','original'],default='original_flip',
                        help='Two-view baseline by default; original is an explicit single-view experiment with the existing broader uncertainty prior')
    parser.add_argument('--skip-evaluation',action='store_true')
    parser.add_argument('--reload-each-image',action='store_true',help='Control experiment: discard the model after each image')
    parser.add_argument('--experimental-late-token-pool',action='store_true',help='Explicit approximate fine-token budget; full tokens remain the default')
    parser.add_argument('--experimental-openvino-stages',action='store_true',help='Research FP32 grouped CPU backend; requires late pooling and resident model; extra setup/RAM cost')
    parser.add_argument('--experimental-openvino-full-tokens',action='store_true',help='Research FP32 CPU backend preserving all 577 tokens and 24 blocks; no token pooling; resident mode only')
    parser.add_argument('--openvino-runtime-dir',type=Path,help='Isolated OpenVINO 2026.4.1 directory; only with --experimental-openvino-stages')
    args=parser.parse_args()
    if args.cpu_threads<1:parser.error('Positive thread count required')
    if args.experimental_openvino_full_tokens:
        if args.experimental_late_token_pool or args.experimental_openvino_stages or args.reload_each_image:
            parser.error('--experimental-openvino-full-tokens requires resident mode without token pooling or the late-pool backend')
        args.openvino_runtime_dir=(args.openvino_runtime_dir or ROOT/'.runtime-openvino-20261022').resolve()
        if not (args.openvino_runtime_dir/'openvino').is_dir():parser.error('Isolated OpenVINO runtime directory is missing')
    elif args.experimental_openvino_stages:
        if not args.experimental_late_token_pool or args.reload_each_image:
            parser.error('--experimental-openvino-stages requires --experimental-late-token-pool and resident mode, without --reload-each-image')
        args.openvino_runtime_dir=(args.openvino_runtime_dir or ROOT/'.runtime-openvino-20261022').resolve()
        if not (args.openvino_runtime_dir/'openvino').is_dir():parser.error('Isolated OpenVINO runtime directory is missing')
    elif args.openvino_runtime_dir is not None:
        parser.error('--openvino-runtime-dir requires --experimental-openvino-stages')
    jobs=load_jobs(args.jobs)
    out=args.outputs.resolve()
    out.mkdir(parents=True,exist_ok=False)
    protocol={'jobs_manifest_sha256':digest(args.jobs),'model_persistence':not args.reload_each_image,
        'precision':'float32','threads':args.cpu_threads,'neural_result_cache':False,
        'geometry_unchanged':True,'camera_reference_used_in_solver':False,
        'experimental_late_token_pool':args.experimental_late_token_pool,
        'experimental_openvino_grouped_stages':args.experimental_openvino_stages,
        'experimental_openvino_full_tokens':args.experimental_openvino_full_tokens,
        'openvino_runtime_dir':str(args.openvino_runtime_dir) if args.openvino_runtime_dir is not None else None,
        'jobs':[{k:str(v) for k,v in job.items()} for job in jobs]}
    if args.depth_views == 'original':
        protocol.update(depth_views=['original'],single_view_only=True,
                        single_view_uncertainty_rule='Existing upper depth prior and at least 5% log-depth simulated noise; not empirically calibrated.')
    save(out/'batch_protocol_before_inference.json',protocol)
    session=DepthProCpuSession()
    summary={'jobs':[],'model_persistence':not args.reload_each_image}
    started=time.perf_counter()
    try:
        for i,job in enumerate(jobs):
            current=job_arguments(job,out/f'image_{i+1:04d}',args.cpu_threads,args.skip_evaluation,
                args.experimental_late_token_pool,args.openvino_runtime_dir,args.experimental_openvino_full_tokens,args.depth_views)
            print(f'BATCH image {i+1}/{len(jobs)}; fresh neural inference',flush=True)
            if args.reload_each_image:
                path=run(current)
            else:
                with session:path=run(current,cpu_session=session)
            timing=read(path/'timing.json')
            runtime=read(path/'depth_cache_provenance.json')['runtime']
            summary['jobs'].append({'output':str(path),'timing':timing,
                'model_load_seconds':runtime['model_load_seconds'],
                'model_reused':runtime['model_reused_from_prior_image'],
                'patch_cpu_backend':runtime['patch_cpu_backend'],
                'compiled_backend_setup_seconds_this_request':runtime.get('compiled_backend_setup_seconds_this_request',0.),
                'neural_inference_rerun':True,'depth_cache_used':False})
            summary['batch_elapsed_seconds']=time.perf_counter()-started
            save(out/'batch_summary.json',summary)
            gc.collect()
        summary['model_load_count']=len(jobs) if args.reload_each_image else session.model_load_count
        summary['batch_elapsed_seconds']=time.perf_counter()-started
        summary['mean_job_total_seconds']=sum(j['timing']['total_run_seconds'] for j in summary['jobs'])/len(jobs)
        summary['timing_scope']='One Python process, excludes startup/import before main; each job includes input hashes, inference and geometry.'
        save(out/'batch_summary.json',summary)
    finally:
        session.close()


if __name__=='__main__':
    main()

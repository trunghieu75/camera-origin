"""CPU Camera-origin with ground-landmark preflight and explicit pose rejection."""
from pathlib import Path
import argparse
import json
import os
import sys
import time

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))


def resolve_image(config_path,data,override):
    name=Path(override or data.get('image') or data.get('image_path',''))
    if not str(name) or str(name)=='.':raise ValueError('Input JSON must name an image')
    p=name if name.is_absolute() else config_path.parent/name
    if p.is_file():return p.resolve()
    candidates={p.with_name(p.name.replace(' ','_')),p.with_name(p.name.replace('_',' '))}
    matches=[x for x in candidates if x.is_file()]
    if len(matches)!=1:raise ValueError('Image path missing or ambiguous: '+str(p))
    return matches[0].resolve()


def main():
    package=ROOT.parent if (ROOT.parent/'checkpoints/depth_pro_fast_fc2_int8.pt').is_file() else ROOT/'.package-short-path-20261029/CameraCPU'
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True)
    parser.add_argument('--image',type=Path)
    parser.add_argument('--outputs',type=Path,required=True)
    parser.add_argument('--focal-px',type=float,help='Immutable focal; default reads camera_focal_px from JSON')
    parser.add_argument('--reference-size',type=int,nargs=2,metavar=('WIDTH','HEIGHT'))
    parser.add_argument('--threads',type=int,default=4)
    parser.add_argument('--checkpoint',type=Path,default=package/'checkpoints/depth_pro_fast_fc2_int8.pt')
    parser.add_argument('--team-package',type=Path,default=package/'backend')
    parser.add_argument('--check-only',action='store_true',help='Validate correspondences without loading Depth Pro')
    parser.add_argument('--diagnose-invalid',action='store_true',help='Run rejected input for diagnostics; never bypass final pose checks')
    parser.add_argument('--evaluate',action='store_true',help='Read optional camera reference only after pose is saved')
    args=parser.parse_args()
    if args.threads<1:parser.error('Positive CPU thread count required')
    os.environ.update(CUDA_VISIBLE_DEVICES='-1',PYTHONDONTWRITEBYTECODE='1',PYTHONUTF8='1',
        HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',USE_TF='0',USE_FLAX='0')
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]=str(args.threads)
    import numpy as np
    from PIL import Image,ImageOps
    import run_autonomous as app
    from thu_vien.autonomous_geometry import geometry
    from thu_vien.pose_acceptance import ground_landmark_side_check
    started=time.perf_counter();source=args.config.resolve();data=app.read(source)
    image=resolve_image(source,data,args.image)
    with Image.open(image) as im:
        orientation=int(im.getexif().get(274,1) or 1);size=ImageOps.exif_transpose(im).size
    if orientation not in (1,) and data.get('pixel_coordinate_system')!='exif_oriented':
        raise ValueError('Rotated EXIF requires explicitly oriented landmark pixels')
    landmarks=app.normalize_landmarks(data,size)
    focal=args.focal_px if args.focal_px is not None else data.get('camera_focal_px')
    if focal is None or not np.isfinite(focal) or focal<=0:raise ValueError('Provide a positive focal in JSON or --focal-px')
    if args.reference_size:
        reference=tuple(args.reference_size)
    elif args.focal_px is None:
        reference=tuple(data.get('camera_focal_source',{}).get('image_size_wh',size))
    else:reference=size
    if len(reference)!=2 or min(reference)<=0 or not np.isclose(size[0]/size[1],reference[0]/reference[1],rtol=0,atol=1e-9):
        raise ValueError('Focal reference resolution/aspect ratio does not match the image')
    focal_native=float(focal)*size[0]/reference[0]
    pixels=np.array([[l['pixel']['u'],l['pixel']['v']] for l in landmarks]);world,_=geometry(landmarks)
    check=ground_landmark_side_check(pixels,world)
    normalized={'image':str(image),'pixel_resolution':list(size),'pixel_coordinate_system':'exif_oriented','landmarks':landmarks}
    out=args.outputs.resolve();out.mkdir(parents=True,exist_ok=False)
    app.save(out/'input_camera_origin.json',normalized)
    preflight={'input_usable':check['consistent'],'input_geometry':check,'focal_px':focal_native,
        'source_input':str(source),'source_sha256':app.digest(source),'image':str(image),'image_sha256':app.digest(image),
        'camera_reference_used_in_solver':False,'height_input_m':None,'pixels_or_GPS_modified':False}
    app.save(out/'preflight.json',preflight)
    del data
    if args.check_only or (not check['consistent'] and not args.diagnose_invalid):
        result={'version':'camera_origin_checked_v2','status':'READY_FOR_INFERENCE' if check['consistent'] else 'INPUT_GEOMETRY_CONFLICT',
            'input_usable':check['consistent'],'pose_accepted':False,'camera':None,'neural_inference_performed':False,
            'preflight':preflight,'preflight_seconds':time.perf_counter()-started,
            'message':'Input validation only; no position estimated.' if check['consistent'] else 'No accepted position: check pixel/GPS correspondence or use better-spread ground landmarks.'}
        app.save(out/'result.json',result);print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0 if check['consistent'] else 2
    import torch
    from thu_vien.depth_pro_locked_single_view import LockedSinglePipeline
    torch.set_num_threads(args.threads);torch.set_num_interop_threads(1)
    pipeline=LockedSinglePipeline(args.checkpoint,args.team_package,args.threads,float(focal),reference)
    try:
        record=pipeline.run(out/'input_camera_origin.json',image,out/'pipeline',skip_evaluation=True,image_sha256=preflight['image_sha256'])
        audit=pipeline.finish();result=record['result']
        result.update(neural_inference_performed=True,preflight=preflight,checkpoint_audit=audit)
        # Publish the accepted-position field before optional evaluation reads.
        app.save(out/'result.json',result)
        if args.evaluate:
            evaluation=app.post_evaluate(source,result['selected_result'],geometry(landmarks)[1])
            evaluation['pose_accepted']=result['pose_accepted'];evaluation['diagnostic_only']=not result['pose_accepted']
            app.save(out/'evaluation_after_pose_saved.json',evaluation)
        summary={'outputs':str(out),'status':result['status'],'pose_accepted':result['pose_accepted'],
            'camera':result['camera'],'rejection_reasons':result['pose_quality']['rejection_reasons'],
            'camera_height_estimated':True,'focal_locked':True,'camera_reference_used_in_solver':False,
            'height_input_m':None,'real_neural_views':['original']}
        print(json.dumps(summary,ensure_ascii=False,indent=2))
        return 0 if result['pose_accepted'] else 2
    finally:pipeline.close()


if __name__=='__main__':raise SystemExit(main())

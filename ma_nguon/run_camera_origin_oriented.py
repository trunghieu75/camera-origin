"""Independent Camera-origin: original checked pipeline + image-Up SVD fallback."""
from pathlib import Path
import argparse
import os
import sys
import time
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
SOURCES = ['run_camera_origin_oriented.py', 'thu_vien/oriented_camera_origin.py',
           'thu_vien/oriented_origin_selection.py', 'thu_vien/rigid_registration.py', 'thu_vien/scale_calibration.py']


def run_oriented_case(pipeline, config, image, out):
    """Configs are sanitized; no measured camera height or reference accepted."""
    import numpy as np
    from PIL import Image, ImageOps
    import run_autonomous as app
    from thu_vien.oriented_origin_selection import select_oriented_fallback
    out = Path(out); out.mkdir(parents=True, exist_ok=False)
    source_hashes = {p: app.digest(ROOT/p) for p in SOURCES}
    data = app.read(config)
    with Image.open(image) as im: size = ImageOps.exif_transpose(im).size
    landmarks = app.normalize_landmarks(data, size)
    pixels = np.array([[l['pixel']['u'], l['pixel']['v']] for l in landmarks])
    focal = float(data['camera_focal_px'])
    image_hash = app.digest(image)
    app.save(out/'protocol_before_inference.json', {'source_sha256': source_hashes,
        'image': str(image), 'image_sha256': image_hash, 'focal_px': focal,
        'landmarks': landmarks, 'camera_height_input_m': None,
        'camera_reference_used_in_solver': False, 'team_WNLS_or_range_calibration_used': False,
        'selection_policy': 'Preserve accepted original pose exactly; otherwise try image-Up-regularized SVD.',
        'neural_results_replayed': False, 'device': 'cpu'})
    base_record = pipeline.run(config, image, out/'original_pipeline', skip_evaluation=True, image_sha256=image_hash)
    baseline = app.read(out/'original_pipeline/selection_before_evaluation.json')
    vertical = app.read(out/'original_pipeline/automatic_vertical.json')
    start = time.perf_counter()
    result = select_oriented_fallback(baseline, landmarks, pixels, focal, size, vertical)
    extra = time.perf_counter()-start
    assert result['baseline_pose_accepted'] == base_record['result']['pose_accepted']
    if result['baseline_pose_accepted']:
        assert result['selected_result'] == baseline['selected_result']
    result.update(neural_inference_performed=True, depth_backend='Apple Depth Pro',
                  focal_px=focal, input_resolution_wh=list(size),
                  WNLS_geometry_modules_imported=sorted(n for n in sys.modules if n.startswith('thu_vien.wnls')))
    assert not result['WNLS_geometry_modules_imported']
    assert all(app.digest(ROOT/p) == h for p, h in source_hashes.items())
    timing = {'original_pipeline_timing': base_record['timing'],
              'original_pipeline_wall_seconds': base_record['wall_seconds'],
              'extra_direction_selection_seconds': extra,
              'scope': 'Actual fresh inference; wall includes baseline integrity/output work. Not a Pi/video or steady-state throughput benchmark.'}
    app.save(out/'timing.json', timing)
    app.save(out/'prediction_before_evaluation.json', result)
    app.save(out/'result.json', result)
    return {'result': result, 'timing': timing, 'baseline_record': base_record}


def main():
    package = ROOT.parent if (ROOT.parent/'checkpoints/depth_pro_fast_fc2_int8.pt').is_file() else ROOT/'.package-short-path-20261029/CameraCPU'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--image', type=Path)
    parser.add_argument('--outputs', type=Path, required=True)
    parser.add_argument('--focal-px', type=float)
    parser.add_argument('--reference-size', type=int, nargs=2)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--checkpoint', type=Path, default=package/'checkpoints/depth_pro_fast_fc2_int8.pt')
    parser.add_argument('--team-package', type=Path, default=package/'backend')
    parser.add_argument('--evaluate', action='store_true')
    args = parser.parse_args()
    if args.threads < 1: parser.error('Positive CPU thread count required')
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1',
        TRANSFORMERS_OFFLINE='1', USE_TF='0', USE_FLAX='0')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = str(args.threads)
    import torch
    torch.set_num_threads(args.threads); torch.set_num_interop_threads(1)
    import numpy as np
    from PIL import Image, ImageOps
    import run_autonomous as app
    from run_camera_origin_checked import resolve_image
    from thu_vien.autonomous_geometry import geometry
    from thu_vien.depth_pro_locked_single_view import LockedSinglePipeline
    data = app.read(args.config)
    image = resolve_image(args.config.resolve(), data, args.image)
    with Image.open(image) as im:
        orientation = int(im.getexif().get(274, 1) or 1); size = ImageOps.exif_transpose(im).size
    if orientation != 1 and data.get('pixel_coordinate_system') != 'exif_oriented':
        raise ValueError('EXIF-rotated input requires explicitly oriented pixels')
    landmarks = app.normalize_landmarks(data, size)
    focal = args.focal_px if args.focal_px is not None else data.get('camera_focal_px')
    reference = tuple(args.reference_size or (data.get('camera_focal_source', {}).get('image_size_wh', size)
                                             if args.focal_px is None else size))
    if focal is None or not np.isfinite(focal) or focal <= 0 or len(reference) != 2 or min(reference) <= 0:
        raise ValueError('Positive supplied focal and reference size required')
    if not np.isclose(size[0]/size[1], reference[0]/reference[1], rtol=0, atol=1e-9):
        raise ValueError('Focal reference aspect ratio mismatch')
    native = float(focal)*size[0]/reference[0]
    del data
    out = args.outputs.resolve(); out.mkdir(parents=True, exist_ok=False)
    config = out/'solver_input_no_camera_reference.json'
    app.save(config, {'image': str(image), 'landmarks': landmarks, 'camera_focal_px': native,
                     'pixel_resolution': list(size), 'pixel_coordinate_system': 'exif_oriented'})
    pipeline = LockedSinglePipeline(args.checkpoint, args.team_package, args.threads, native, size)
    try:
        record = run_oriented_case(pipeline, config, image, out/'pipeline')
        audit = pipeline.finish(); app.save(out/'checkpoint_audit.json', audit)
        result = record['result']; app.save(out/'result.json', result)
        if args.evaluate and result['pose_accepted']:
            app.save(out/'evaluation_after_prediction_saved.json', app.post_evaluate(args.config, result['selected_result'], geometry(landmarks)[1]))
        import json
        print(json.dumps({'outputs': str(out), 'pose_accepted': result['pose_accepted'],
            'selected_branch': result['selected_branch'], 'camera_enu_m': result['camera_enu_m'],
            'team_WNLS_used': False, 'camera_height_input_m': None}, ensure_ascii=False, indent=2))
        return 0 if result['pose_accepted'] else 2
    finally:
        pipeline.close()


if __name__ == '__main__': raise SystemExit(main())

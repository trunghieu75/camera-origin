"""Ablation (03/12/2026): Camera-origin geometry + selection unchanged, depth from the official full FP32 Depth Pro.
Laptop only. Same jobs, focal scaling, request path (run_request, 'fast') and frozen-prediction format as
run_camera_origin_fast_cpu_v2.py. Accuracy experiment only: the full map is computed once per image and
reused for that image's sets, so no timing here is a latency claim. No camera reference is read.
Cần checkpoint gốc của Apple: checkpoints/depth_pro.pt (tải từ https://ml-site.cdn-apple.com/models/depth-pro/depth_pro.pt)
hoặc đặt biến môi trường DEPTH_PRO_CHECKPOINT. Cần khoảng 8 GiB RAM; khoảng 65 s mỗi ảnh trên laptop.
Chạy từ thư mục Code: python danh_gia/ablation_depth_pro_day_du.py ket_qua_moi/depth_pro_day_du du_lieu/solver_inputs/*.json
Sau đó: python danh_gia/ablation_cac_buoc.py ket_qua_moi/depth_pro_day_du ket_qua_moi/fullfp32_frozen.json
        python danh_gia/danh_gia_ablation.py ket_qua_moi/fullfp32_frozen.json ket_qua_moi/fullfp32_eval.json"""
from pathlib import Path
import os, sys, time
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'ma_nguon'))
THREADS = 8


def main():
    out = Path(sys.argv[1]).resolve(); configs = [Path(p).resolve() for p in sys.argv[2:]]
    os.environ.update(CUDA_VISIBLE_DEVICES='-1', PYTHONDONTWRITEBYTECODE='1', HF_HUB_OFFLINE='1')
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[k] = str(THREADS)
    import torch, numpy as np
    import pillow_heif; pillow_heif.register_heif_opener()  # 4 HEIC images, as in the 25/11 laptop run
    torch.set_num_threads(THREADS); torch.set_num_interop_threads(1)
    import run_autonomous as app
    from run_camera_origin_checked import resolve_image
    from thu_vien.fast_request_session import SessionSourceDigest, preload_request_modules
    from thu_vien.resident_request import run_request, oriented_size_without_decode
    from thu_vien.depth_pro_full_fp32_ablation import FullFP32Pipeline
    out.mkdir(parents=True, exist_ok=False); jobs = []
    for i, path in enumerate(configs):
        d = app.read(path); image = resolve_image(path, d, None)
        orientation, size = oriented_size_without_decode(image)
        if orientation != 1 and d.get('pixel_coordinate_system') != 'exif_oriented': raise ValueError('EXIF-oriented pixels required')
        landmarks = app.normalize_landmarks(d, size); focal = d.get('camera_focal_px')
        reference = d.get('camera_focal_source', {}).get('image_size_wh', size)
        if not np.isclose(size[0] / size[1], reference[0] / reference[1], rtol=0, atol=1e-9): raise ValueError('aspect')
        focal = float(focal) * size[0] / reference[0]; del d
        folder = out / (str(i + 1).zfill(3) + '_' + path.stem); folder.mkdir()
        config = folder / 'solver_input_no_camera_reference.json'
        app.save(config, {'image': str(image), 'landmarks': landmarks, 'camera_focal_px': focal,
                          'pixel_resolution': list(size), 'pixel_coordinate_system': 'exif_oriented'})
        jobs.append({'config': config, 'image': image, 'landmarks': landmarks, 'focal': focal, 'size': size, 'folder': folder, 'name': path.stem})
    app.save(out / 'protocol_before_inference.json', {'experiment': 'ablation_full_fp32_depth_pro', 'image_sets': len(jobs),
        'depth_network': 'official Apple Depth Pro FP32 (third_party/ml-depth-pro, depth_pro.pt), 35 patches, 24 image-encoder blocks, no FOV head',
        'geometry_and_selection': 'unchanged (thu_vien.resident_request.run_request, fast path)', 'focal': 'supplied, locked',
        'canonical_map_reused_for_sets_of_same_image': True, 'timing_is_not_a_latency_claim': True,
        'camera_reference_used': False, 'camera_height_input_m': None, 'cpu_threads': THREADS})
    session = SessionSourceDigest(app.digest); rows = []
    load = time.perf_counter()
    pipe = FullFP32Pipeline(Path(os.environ.get('DEPTH_PRO_CHECKPOINT', ROOT / 'checkpoints/depth_pro.pt')), ROOT / 'ma_nguon/third_party/ml-depth-pro', THREADS, jobs[0]['focal'], jobs[0]['size'])
    load = time.perf_counter() - load; preload_request_modules()
    try:
        for job in jobs:
            r = run_request(pipe, job, job['folder'], 'fast', session, write_research_files=True)
            print('SET_DONE', job['name'], round(r['stages']['request_wall_s'], 1), 's; forwards', pipe.runtime.map.forwards,
                  'accepted', r['result']['pose_accepted'], flush=True)
            rows.append({'case': job['name'], 'outputs': str(job['folder']), 'result': r['result']})
            app.save(out / 'progress.json', {'completed': len(rows), 'planned': len(jobs)})
        audit = pipe.finish(); sources = session.finish()
        app.save(out / 'checkpoint_audit.json', {'checkpoint': audit, 'sources': sources})
        if not audit['verified'] or not sources['verified']: raise RuntimeError('Session verification failed')
        for row in rows: row['result']['result_pending_final_checkpoint_audit'] = False
        app.save(out / 'predictions_frozen_before_evaluation.json', {'rows': rows, 'model_load_seconds': load,
            'full_forwards': pipe.runtime.map.forwards, 'full_forward_seconds': pipe.runtime.map.forward_seconds,
            'camera_reference_used': False})
        print('BATCH_COMPLETE', len(rows), flush=True)
    finally:
        pipe.close()


if __name__ == '__main__': main()

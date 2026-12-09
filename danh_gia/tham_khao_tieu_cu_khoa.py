"""Reference method [11] with the SAME locked focal as Camera-origin (fairness check, 03/12/2026).

The 27/11 reference run (ket_qua/phuong_phap_tham_khao_120_bo) called the reference's unmodified
run_apple_depth_pro(), which passes f_px = EXIF focal (scaled) to Depth Pro's infer() and returns that focal.
Depth Pro's metric depth is depth = f_px / (W * canonical_inverse_depth), i.e. exactly proportional to f_px,
so the depth the reference would obtain with the locked focal is depth_saved * f_locked / f_used. The solver
(reference's unmodified solve_camera_position_gauss_newton) then receives the locked focal for its rays.
Everything else (pixels, GPS, H_fixed read as the reference does) is unchanged. No new inference.
Predictions are frozen and hashed before evaluation.
Chạy từ thư mục Code: python danh_gia/tham_khao_tieu_cu_khoa.py ket_qua_moi/tham_khao_tieu_cu_khoa
rồi: python danh_gia/danh_gia_120_bo.py ket_qua_moi/tham_khao_tieu_cu_khoa/predictions_frozen_before_evaluation.json danh_gia.json"""
import hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'danh_gia'))
import chay_phuong_phap_tham_khao as base  # reuses load_ref / pix / INP exactly

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=False)
ref = base.load_ref()
dep = json.load(open(ROOT / 'ket_qua/phuong_phap_tham_khao_120_bo/depth_stage.json', encoding='utf-8'))
rows, focal_log = [], {}
for p in sorted((base.INP / 'solver_inputs').glob('*.json')):
    d = json.load(open(p, encoding='utf-8')); key = p.name.split('__')[0]
    orig = json.load(open(base.INP / 'original_json' / (key + '.json'), encoding='utf-8'))
    gt = orig.get('ground_truth_gps')  # height only, exactly as the reference loader / 27/11 run
    h_fixed = float(gt['height']) if isinstance(gt, dict) else float(orig.get('camera_height', orig.get('camera_height_m', 0.0)))
    if h_fixed <= 0: h_fixed = 10.0
    info = dep[key]; W, H = info['pil_size_wh']
    refsize = d.get('camera_focal_source', {}).get('image_size_wh', [W, H])
    assert abs(W / H - refsize[0] / refsize[1]) < 1e-9, key
    f_lock = float(d['camera_focal_px']) * W / refsize[0]
    ratio = f_lock / float(info['predicted_focal_px'])
    focal_log[key] = {'focal_used_27_11_px': info['predicted_focal_px'], 'focal_locked_px': f_lock, 'depth_ratio': ratio}
    lms = []
    for l in d['landmarks']:
        u, v = base.pix(l); k = [tuple(x) for x in info['tree_pixels']].index((u, v))
        g = l['gps']; gps = (float(g['latitude']), float(g['longitude']), float(g.get('height', 0.0))) if isinstance(g, dict) else tuple(map(float, g))
        lm = ref.LandmarkData(id=l.get('id', 'tree'), description='', pixel_uv=(u, v), gps=gps)
        lm.depth_m = float(info['tree_depths_m'][k]) * ratio; lms.append(lm)
    ref_gps = lms[0].gps
    for lm in lms: lm.enu = ref.wgs84_to_enu(lm.gps, ref_gps)
    cam, s, cosa, ang, l02, rmse = ref.solve_camera_position_gauss_newton(landmarks=lms, focal_px=f_lock, image_size=(W, H), h_fixed=h_fixed)
    rows.append({'case': p.stem, 'image': key, 'result': {'pose_accepted': True, 'camera_enu_m': [float(x) for x in cam]},
                 'h_fixed_input_m': h_fixed, 'focal_px': f_lock, 'scale_s': s, 'residual_rmse_m': rmse})
blob = json.dumps({'method': 'reference NLS [11], unmodified functions, locked focal (Camera-origin focal) for depth and rays',
                   'camera_latlon_used': False, 'camera_height_input': 'ground_truth_gps.height (reference design)',
                   'focal_per_image': focal_log, 'rows': rows}, ensure_ascii=False, indent=1)
(out / 'predictions_frozen_before_evaluation.json').write_text(blob, encoding='utf-8')
(out / 'frozen_sha256.txt').write_text(hashlib.sha256(blob.encode('utf-8')).hexdigest() + '\n')
for k, v in focal_log.items(): print(k, round(v['focal_used_27_11_px'], 1), '->', round(v['focal_locked_px'], 1), 'x', round(v['depth_ratio'], 4))
print('FROZEN', len(rows))

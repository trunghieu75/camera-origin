"""Run the reference method (ma_nguon/phuong_phap_tham_khao/google_colab (1).py, imported unmodified) on the 15-image / 120-triple set.

Stage A (depth): for each image, one full Depth Pro FP32 inference through the reference's own
run_apple_depth_pro(); the median patch depth is sampled at every tree pixel of that image
(sampling one pixel does not depend on which other trees are in the triple).
Stage B (solve): for each of the 120 triples, the reference's solve_camera_position_gauss_newton()
with the reference's inputs: Depth Pro predicted focal, PIL image size, and H_fixed read the way the
reference's load_input_data() does (ground_truth_gps.height, else camera_height_m).
The camera latitude/longitude is never passed to the solver. The reference's simulation fallback
(which fabricates depths) is refused: the run aborts unless a real depth map is returned.
Predictions are written and hashed before any evaluation; evaluation is a separate step (--evaluate).
"""
import argparse, hashlib, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / 'ma_nguon' / 'phuong_phap_tham_khao' / 'google_colab (1).py'
INP = ROOT / 'du_lieu'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load_ref():
    sys.path.insert(0, str(ROOT / 'ma_nguon/third_party/ml-depth-pro/src'))
    spec = importlib.util.spec_from_file_location('reference_nls', REF)
    m = importlib.util.module_from_spec(spec); sys.modules['reference_nls'] = m; spec.loader.exec_module(m)
    return m


def pix(l):
    p = l['pixel']
    return (float(p['u']), float(p['v'])) if isinstance(p, dict) else (float(p[0]), float(p[1]))


def stage_a(ref, out):
    import depth_pro  # must be the real package, else abort (no simulation)
    ckpt = ROOT / 'checkpoints/depth_pro.pt'
    assert ckpt.is_file(), 'missing full Depth Pro checkpoint'
    solver = sorted((INP / 'solver_inputs').glob('*.json'))
    images = {}
    for p in solver:
        d = json.load(open(p, encoding='utf-8')); key = p.name.split('__')[0]
        img = (p.parent / d['image']).resolve()  # package configs use relative paths
        if img.name.endswith('_cpuRGB.png'):  # the reference run read the original HEIC (EXIF kept)
            img = img.with_name(img.name[:-len('_cpuRGB.png')] + '.HEIC')
        images.setdefault(key, str(img))
    res = {}
    for key, img in images.items():
        orig = json.load(open(INP / 'original_json' / (key + '.json'), encoding='utf-8'))
        pixels = [pix(l) for l in orig['landmarks']]
        t = time.perf_counter()
        dmap, focal, depths = ref.run_apple_depth_pro(img, pixels, checkpoint_path=str(ckpt),
                                                      fallback_landmarks_enu=None, fallback_camera_enu=None)
        dt = time.perf_counter() - t
        if dmap is None:
            raise SystemExit('ABORT: reference fell back to simulated depth for ' + key)
        from PIL import Image
        with Image.open(img) as im: size = im.size
        res[key] = {'image': img, 'image_sha256': sha(img), 'pil_size_wh': list(size), 'depth_map_hw': list(dmap.shape),
                    'predicted_focal_px': focal, 'tree_pixels': pixels, 'tree_depths_m': depths, 'depth_seconds': dt}
        print('DEPTH_DONE', key, round(dt, 1), 's focal', round(focal, 1), flush=True)
        json.dump(res, open(out / 'depth_stage.json', 'w', encoding='utf-8'), indent=1)
    return res


def stage_b(ref, out, dep):
    rows = []
    for p in sorted((INP / 'solver_inputs').glob('*.json')):
        d = json.load(open(p, encoding='utf-8')); key = p.name.split('__')[0]
        orig = json.load(open(INP / 'original_json' / (key + '.json'), encoding='utf-8'))
        gt = orig.get('ground_truth_gps')  # read only for the height, exactly as the reference's loader does
        h_fixed = float(gt['height']) if isinstance(gt, dict) else float(orig.get('camera_height', orig.get('camera_height_m', 0.0)))
        if h_fixed <= 0: h_fixed = 10.0
        info = dep[key]; lms = []
        for l in d['landmarks']:
            u, v = pix(l); k = info['tree_pixels'].index([u, v]) if isinstance(info['tree_pixels'][0], list) else info['tree_pixels'].index((u, v))
            g = l['gps']; gps = (float(g['latitude']), float(g['longitude']), float(g.get('height', 0.0))) if isinstance(g, dict) else tuple(map(float, g))
            lm = ref.LandmarkData(id=l.get('id', 'tree'), description='', pixel_uv=(u, v), gps=gps)
            lm.depth_m = float(info['tree_depths_m'][k]); lms.append(lm)
        ref_gps = lms[0].gps
        for lm in lms: lm.enu = ref.wgs84_to_enu(lm.gps, ref_gps)
        t = time.perf_counter()
        cam, s, cosa, ang, l02, rmse = ref.solve_camera_position_gauss_newton(
            landmarks=lms, focal_px=info['predicted_focal_px'], image_size=tuple(info['pil_size_wh']), h_fixed=h_fixed)
        gps_est = ref.enu_to_wgs84(cam, ref_gps)
        rows.append({'case': p.stem, 'image': key, 'trees': p.stem.split('__trees_')[1].replace('_', '-'),
                     'camera_enu_m': [float(x) for x in cam], 'camera_gps_est': [float(x) for x in gps_est],
                     'h_fixed_input_m': h_fixed, 'scale_s': s, 'angle_deg_02': ang, 'residual_rmse_m': rmse,
                     'solve_seconds': time.perf_counter() - t, 'depth_seconds_of_image': info['depth_seconds']})
    frozen = out / 'predictions_frozen_before_evaluation.json'
    json.dump({'method': 'reference NLS (google_colab (1).py, unmodified functions)', 'reference_script_sha256': sha(REF),
               'camera_latlon_used': False, 'camera_height_input': 'ground_truth_gps.height (reference design)',
               'rows': rows}, open(frozen, 'w', encoding='utf-8'), indent=1)
    (out / 'frozen_sha256.txt').write_text(sha(frozen) + '  predictions_frozen_before_evaluation.json\n')
    print('FROZEN', len(rows), sha(frozen)[:16])


def evaluate(ref, out):
    frozen = out / 'predictions_frozen_before_evaluation.json'
    h0 = sha(frozen); assert (out / 'frozen_sha256.txt').read_text().split()[0] == h0
    d = json.load(open(frozen, encoding='utf-8')); res = []
    for r in d['rows']:
        orig = json.load(open(INP / 'original_json' / (r['image'] + '.json'), encoding='utf-8'))
        sol = json.load(open(INP / 'solver_inputs' / (r['case'] + '.json'), encoding='utf-8'))
        g0 = sol['landmarks'][0]['gps']; ref_gps = (g0['latitude'], g0['longitude'], g0.get('height', 0.0)) if isinstance(g0, dict) else tuple(g0)
        gt = orig['ground_truth_gps']; gt_enu = ref.wgs84_to_enu((gt['latitude'], gt['longitude'], 0.0), ref_gps)
        e = r['camera_enu_m']
        res.append({**{k: r[k] for k in ('case', 'image', 'trees')}, 'horizontal_m': math.hypot(e[0] - gt_enu[0], e[1] - gt_enu[1]),
                    'abs_up_vs_camera_height_m': abs(e[2] - float(orig['camera_height_m']))})
    h = [x['horizontal_m'] for x in res]
    summ = {'triples': len(h), 'mean_horizontal_m': float(np.mean(h)), 'median_horizontal_m': float(np.median(h)),
            'p25_m': float(np.percentile(h, 25)), 'p75_m': float(np.percentile(h, 75)), 'max_m': float(np.max(h)),
            'le5m': int(sum(v <= 5 for v in h))}
    json.dump({'frozen_sha256_before_reference_read': h0, 'summary': summ, 'rows': res},
              open(out / 'evaluation_after_freeze.json', 'w', encoding='utf-8'), indent=1)
    print(json.dumps(summ))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--evaluate', action='store_true')
    ap.add_argument('--threads', type=int, default=None, help='torch CPU threads (default: PyTorch default)')
    a = ap.parse_args(); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.threads:
        import os, torch
        for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ[k] = str(a.threads)
        torch.set_num_threads(a.threads); print('TORCH_THREADS', torch.get_num_threads(), flush=True)
    ref = load_ref()
    if a.evaluate: evaluate(ref, out)
    else:
        dep = stage_a(ref, out); stage_b(ref, out, dep)

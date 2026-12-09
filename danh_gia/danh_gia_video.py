"""Video t3d6/t4d6 with the checkerboard focal f=1699 px (03/12/2026): Camera-origin (frozen) vs P3P (same inputs:
f only, centre principal point, no undistortion) and P3P with the full calibration (fx, fy, cx, cy, k1, k2) as a
diagnostic of lens distortion. Reference camera position and H are read only here.
Chạy từ thư mục Code: python danh_gia/danh_gia_video.py <predictions_frozen_before_evaluation.json> <ket_qua.json>"""
import json, math, sys, statistics as st
from pathlib import Path
import numpy as np, cv2
P = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(P / 'ma_nguon')); sys.path.insert(0, str(P / 'danh_gia'))
import chay_p3p as p3p
from thu_vien.geodesy import EnuFrame, gps_to_ecef, ecef_to_enu
from thu_vien.camera_geometry import default_principal_point
B = P / 'du_lieu/video_t3d6_t4d6'; PRED = Path(sys.argv[1]); OUT = Path(sys.argv[2])
d = json.loads((B / 'dau_vao_video_t3d6_t4d6_20261203_f1699.json').read_text(encoding='utf-8')); cal = d['hieu_chuan_ban_co']
ref = json.loads((B / 'tham_chieu_chi_de_danh_gia.json').read_text(encoding='utf-8'))
co = {r['case'].split('__trees')[0]: r['result'] for r in json.loads(PRED.read_text(encoding='utf-8'))['rows']}
Kfull = np.array([[cal['fx'], 0, cal['cx']], [0, cal['fy'], cal['cy']], [0, 0, 1.]]); dist = np.array([cal['k1'], cal['k2'], 0, 0, 0.])
rows = []
for path in sorted((B / 'solver_inputs').glob('*.json')):
    cfg = json.loads(path.read_text(encoding='utf-8')); key = path.stem.split('__trees')[0]
    lms = [(tuple(l['pixel']), tuple(l['gps'])) for l in cfg['landmarks']]
    frame = EnuFrame(*lms[0][1]); world = ecef_to_enu(np.array([gps_to_ecef(*g) for _, g in lms]), frame)
    pix = np.array([p for p, _ in lms]); pp = default_principal_point(1920, 1080)
    K = np.array([[1699., 0, pp[0]], [0, 1699., pp[1]], [0, 0, 1.]])
    a, _, _ = p3p.solve(world, pix, K)
    und = cv2.undistortPoints(pix.reshape(-1, 1, 2), Kfull, dist, P=Kfull).reshape(-1, 2)  # remove distortion, keep Kfull
    b, _, _ = p3p.solve(world, und, Kfull)
    g = ref[key]; ge, gn = ecef_to_enu(np.array([gps_to_ecef(g['camera_gps'][0], g['camera_gps'][1], 0.0)]), frame)[0][:2]
    hz = lambda e: None if e is None else math.hypot(e[0] - ge, e[1] - gn)
    c = co[key]['camera_enu_m']
    rows.append({'frame': key, 'H': g['H_m'], 'co_h': hz(c), 'co_up': c[2], 'p3p_h': hz(a['camera_enu_m'] if a else None),
                 'p3p_up': a['camera_enu_m'][2] if a else None, 'p3pcal_h': hz(b['camera_enu_m'] if b else None),
                 'p3pcal_up': b['camera_enu_m'][2] if b else None, 'max_undistort_shift_px': float(np.abs(und - pix).max())})
f = lambda v: '  -  ' if v is None else f'{v:6.2f}'
for r in rows:
    print(f"{r['frame']:15s} H={r['H']:4.1f} | CO {f(r['co_h'])} Up {f(r['co_up'])} | P3P {f(r['p3p_h'])} Up {f(r['p3p_up'])} | P3P hieu chuan day du {f(r['p3pcal_h'])} Up {f(r['p3pcal_up'])} | dich meo {r['max_undistort_shift_px']:.1f}px")
for lab, sel in (('t3d6', 't3d6'), ('t4d6', 't4d6'), ('10 khung', '')):
    R = [r for r in rows if r['frame'].startswith(sel)]
    m = lambda k: st.mean(r[k] for r in R if r[k] is not None)
    print(f"{lab:8s} TB ngang: CO {m('co_h'):.2f} (TV {st.median(r['co_h'] for r in R):.2f}) | P3P {m('p3p_h'):.2f} | P3P hieu chuan {m('p3pcal_h'):.2f} || |dU| CO {st.mean(abs(r['co_up'] - r['H']) for r in R):.2f}")
json.dump(rows, open(OUT, 'w', encoding='utf-8'), indent=1)

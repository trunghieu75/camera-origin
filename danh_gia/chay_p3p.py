"""P3P cổ điển (không dùng depth) trên 120 bộ, đối chứng cho Bảng 4 và Mục 4.4 của bài.

Cùng đầu vào với Camera-origin: pixel 3 mốc, GPS mốc (ENU tại mốc A), focal khóa, tâm ảnh ((W-1)/2, (H-1)/2),
méo ống kính bằng 0. OpenCV solveP3P (cờ SOLVEPNP_P3P, thuật toán Gao 2003). Quy tắc chọn nghiệm cố định:
  1) cả ba mốc ở phía trước camera và sai số chiếu lại <= 0,001 px;
  2) trục lên của ảnh có thành phần Up thế giới dương (-R[1,2] > 0); không phải roll = 0;
  3) trong các nghiệm còn lại, chọn sai số chiếu lại nhỏ nhất.
Không nhập chiều cao camera, không đọc GPS camera. Bộ không còn nghiệm được ghi pose_accepted = False.
Đầu ra cùng định dạng với predictions_frozen_before_evaluation.json, nên đánh giá bằng danh_gia/danh_gia_120_bo.py.

Chạy từ thư mục Code: python danh_gia/chay_p3p.py ket_qua_moi/p3p_predictions.json
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import cv2
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'ma_nguon'))
from thu_vien.geodesy import EnuFrame, gps_to_ecef, ecef_to_enu
from thu_vien.camera_geometry import default_principal_point
try:
    import pillow_heif; pillow_heif.register_heif_opener()
except ImportError:
    pass

GATE_PX = 1e-3


def normalize(config, size):
    out = []
    for item in config['landmarks']:
        u, v = item['pixel'] if isinstance(item['pixel'], (list, tuple)) else (item['pixel']['u'], item['pixel']['v'])
        g = item['gps'] if isinstance(item['gps'], dict) else dict(zip(('latitude', 'longitude', 'height'), item['gps']))
        out.append(((float(u), float(v)), (float(g['latitude']), float(g['longitude']), float(g.get('height', 0.0)))))
    return out


def solve(world, pixels, K):
    count, rvecs, tvecs = cv2.solveP3P(np.ascontiguousarray(world), np.ascontiguousarray(pixels), K, None, flags=cv2.SOLVEPNP_P3P)
    roots = []
    for i, (rv, tv) in enumerate(zip(rvecs, tvecs)):
        R = cv2.Rodrigues(rv)[0]; t = tv.reshape(3); cam = world @ R.T + t; pos = -R.T @ t
        if not np.isfinite(cam).all() or not np.isfinite(pos).all() or cam[:, 2].min() <= 0:
            continue
        uv = (cam @ K.T); uv = uv[:, :2] / uv[:, 2:]
        rms = float(np.sqrt(np.mean(np.sum((uv - pixels) ** 2, axis=1))))
        if rms > GATE_PX:
            continue
        roots.append({'index': i, 'R': R, 'camera_enu_m': pos, 'reprojection_rmse_px': rms})
    upright = [r for r in roots if -r['R'][1, 2] > 0]
    chosen = min(upright, key=lambda r: (r['reprojection_rmse_px'], r['index'])) if upright else None
    return chosen, len(roots), len(upright)


def main():
    out = Path(sys.argv[1]); assert not out.exists(), out
    rows = []
    for path in sorted((ROOT / 'du_lieu/solver_inputs').glob('*.json')):
        cfg = json.loads(path.read_text(encoding='utf-8'))
        with Image.open((path.parent / cfg['image']).resolve()) as im:
            size = ImageOps.exif_transpose(im).size
        ref = cfg.get('camera_focal_source', {}).get('image_size_wh', size)
        focal = float(cfg['camera_focal_px']) * size[0] / ref[0]
        lms = normalize(cfg, size)
        frame = EnuFrame(*lms[0][1])
        world = ecef_to_enu(np.array([gps_to_ecef(*g) for _, g in lms]), frame)
        pixels = np.array([p for p, _ in lms])
        pp = default_principal_point(*size)
        K = np.array([[focal, 0., pp[0]], [0., focal, pp[1]], [0., 0., 1.]])
        chosen, n_front, n_up = solve(world, pixels, K)
        rows.append({'case': path.stem, 'result': {
            'pose_accepted': chosen is not None,
            'camera_enu_m': chosen['camera_enu_m'].tolist() if chosen else [None, None, None],
            'roots_in_front': n_front, 'roots_upright': n_up,
            'camera_reference_used': False, 'camera_height_input_m': None}})
    blob = json.dumps({'method': 'OpenCV solveP3P (SOLVEPNP_P3P), in-front + upright + min reprojection, no height',
                       'opencv': cv2.__version__, 'rows': rows}, ensure_ascii=False, indent=1)
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(blob, encoding='utf-8')
    print('sets', len(rows), 'with solution', sum(r['result']['pose_accepted'] for r in rows),
          'sha256', hashlib.sha256(blob.encode('utf-8')).hexdigest()[:16])


if __name__ == '__main__':
    main()

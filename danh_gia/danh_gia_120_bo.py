"""Đánh giá dự đoán Camera-origin đã cố định so với vị trí camera tham chiếu.

python danh_gia/danh_gia_120_bo.py <predictions_frozen_before_evaluation.json> [ket_qua_danh_gia.json]

Mã băm của file dự đoán được ghi lại trước khi đọc dữ liệu tham chiếu (du_lieu/original_json).
Sai số ngang: khoảng cách E/N trong hệ ENU gốc tại cây thứ nhất của bộ.
Sai số cao: |U dự đoán - camera_height_m|. Bộ bị từ chối không được tính là sai số 0."""
import hashlib, json, math, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A, F = 6378137.0, 1 / 298.257223563
E2 = F * (2 - F)


def ecef(lat, lon, h):
    la, lo = math.radians(lat), math.radians(lon)
    n = A / math.sqrt(1 - E2 * math.sin(la) ** 2)
    return ((n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo), (n * (1 - E2) + h) * math.sin(la))


def enu(point, origin):
    x, y, z = ecef(*point); x0, y0, z0 = ecef(*origin)
    dx, dy, dz = x - x0, y - y0, z - z0
    la, lo = math.radians(origin[0]), math.radians(origin[1])
    e = -math.sin(lo) * dx + math.cos(lo) * dy
    n = -math.sin(la) * math.cos(lo) * dx - math.sin(la) * math.sin(lo) * dy + math.cos(la) * dz
    return e, n


frozen = Path(sys.argv[1])
raw = frozen.read_bytes(); sha = hashlib.sha256(raw).hexdigest()
rows = json.loads(raw)['rows']
out = []
for r in rows:
    case = r['case']; image = case.split('__')[0]
    sol = json.load(open(ROOT / 'du_lieu/solver_inputs' / (case + '.json'), encoding='utf-8'))
    orig = json.load(open(ROOT / 'du_lieu/original_json' / (image + '.json'), encoding='utf-8'))
    g0 = sol['landmarks'][0]['gps']
    origin = (g0['latitude'], g0['longitude'], g0.get('height', 0.0)) if isinstance(g0, dict) else tuple(g0)
    gt = orig['ground_truth_gps']; ge, gn = enu((gt['latitude'], gt['longitude'], 0.0), origin)
    res = r['result']; acc = bool(res.get('pose_accepted'))
    e, n, u = res['camera_enu_m']
    out.append({'case': case, 'image': image, 'accepted': acc,
                'horizontal_m': math.hypot(e - ge, n - gn) if acc else None,
                'abs_height_m': abs(u - float(orig['camera_height_m'])) if acc else None})
h = sorted(x['horizontal_m'] for x in out if x['horizontal_m'] is not None)
dh = [x['abs_height_m'] for x in out if x['abs_height_m'] is not None]
def q(p):  # percentile, Weibull convention (rank p*(n+1)), as in the paper's tables
    k = min(max(p * (len(h) + 1) - 1, 0), len(h) - 1); i = int(k)
    return h[i] + (h[min(i + 1, len(h) - 1)] - h[i]) * (k - i)
summary = {'sets': len(out), 'accepted': len(h), 'mean_horizontal_m': sum(h) / len(h), 'median_horizontal_m': q(.5),
           'p25_m': q(.25), 'p75_m': q(.75), 'max_m': h[-1], 'sets_le_5m': sum(v <= 5 for v in h),
           'mean_abs_height_m': sum(dh) / len(dh)}
print(json.dumps(summary, indent=1))
if len(sys.argv) > 2:
    json.dump({'frozen_sha256_before_reference_read': sha, 'summary': summary, 'rows': out},
              open(sys.argv[2], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)

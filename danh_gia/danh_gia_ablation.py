"""Evaluate frozen ablation predictions (after freezing). Same ENU/GT/percentile rules as danh_gia/danh_gia_120_bo.py.
Chạy từ thư mục Code: python danh_gia/danh_gia_ablation.py <frozen.json> <out.json> [tên bậc ...]"""
import hashlib, json, math, sys
from pathlib import Path

A, F = 6378137.0, 1 / 298.257223563; E2 = F * (2 - F)
INP = Path(__file__).resolve().parents[1] / 'du_lieu'


def ecef(lat, lon, h):
    la, lo = math.radians(lat), math.radians(lon); n = A / math.sqrt(1 - E2 * math.sin(la) ** 2)
    return ((n + h) * math.cos(la) * math.cos(lo), (n + h) * math.cos(la) * math.sin(lo), (n * (1 - E2) + h) * math.sin(la))


def enu(point, origin):
    x, y, z = ecef(*point); x0, y0, z0 = ecef(*origin); dx, dy, dz = x - x0, y - y0, z - z0
    la, lo = math.radians(origin[0]), math.radians(origin[1])
    return (-math.sin(lo) * dx + math.cos(lo) * dy,
            -math.sin(la) * math.cos(lo) * dx - math.sin(la) * math.sin(lo) * dy + math.cos(la) * dz)


def q(h, p):
    k = min(max(p * (len(h) + 1) - 1, 0), len(h) - 1); i = int(k)
    return h[i] + (h[min(i + 1, len(h) - 1)] - h[i]) * (k - i)


frozen = Path(sys.argv[1]); raw = frozen.read_bytes(); data = json.loads(raw)
stages = sys.argv[3:] or list(data['rows'][0]['stages'])
gt = {}
per = {s: [] for s in stages}
for r in data['rows']:
    case = r['case']; image = case.split('__')[0]
    sol = json.loads((INP / 'solver_inputs' / (case + '.json')).read_text(encoding='utf-8'))
    orig = json.loads((INP / 'original_json' / (image + '.json')).read_text(encoding='utf-8'))
    g0 = sol['landmarks'][0]['gps']; origin = tuple(g0) if not isinstance(g0, dict) else (g0['latitude'], g0['longitude'], g0.get('height', 0.))
    g = orig['ground_truth_gps']; ge, gn = enu((g['latitude'], g['longitude'], 0.0), origin)
    for s in stages:
        x = r['stages'][s]; e, n, u = x['camera_enu_m'] if x['camera_enu_m'] else (None, None, None)
        per[s].append({'case': case, 'image': image, 'accepted': x['accepted'],
                       'horizontal_m': math.hypot(e - ge, n - gn) if x['accepted'] else None,
                       'abs_height_m': abs(u - float(orig['camera_height_m'])) if x['accepted'] else None,
                       'branch': x.get('branch'), 'label': x.get('label')})
summary = {}
for s in stages:
    rows = per[s]; h = sorted(v['horizontal_m'] for v in rows if v['horizontal_m'] is not None)
    by = {}
    for v in rows:
        if v['horizontal_m'] is not None: by.setdefault(v['image'], []).append(v['horizontal_m'])
    summary[s] = {'accepted': len(h), 'mean_m': sum(h) / len(h), 'image_mean_m': sum(sum(x) / len(x) for x in by.values()) / len(by),
                  'median_m': q(h, .5), 'p25_m': q(h, .25), 'p75_m': q(h, .75), 'max_m': h[-1],
                  'le5': sum(v <= 5 for v in h), 'gt10': sum(v > 10 for v in h), 'gt20': sum(v > 20 for v in h),
                  'mean_abs_height_m': sum(v['abs_height_m'] for v in rows if v['abs_height_m'] is not None) / len(h)}
    print(f"{s:12s} acc {len(h):3d}  mean {summary[s]['mean_m']:6.2f}  img {summary[s]['image_mean_m']:6.2f}  med {summary[s]['median_m']:5.2f}"
          f"  P25-75 {summary[s]['p25_m']:.2f}-{summary[s]['p75_m']:.2f}  max {summary[s]['max_m']:7.2f}  <=5 {summary[s]['le5']:3d}"
          f"  >10 {summary[s]['gt10']:2d}  |dU| {summary[s]['mean_abs_height_m']:.2f}")
json.dump({'frozen_sha256_before_reference_read': hashlib.sha256(raw).hexdigest(), 'summary': summary, 'rows': per},
          open(sys.argv[2], 'w', encoding='utf-8'), indent=1, ensure_ascii=False)

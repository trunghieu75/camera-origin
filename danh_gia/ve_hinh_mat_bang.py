"""04/12/2026: inset moved to the empty lower-middle area so it does not cover the sight lines to trees 2-3.
Plan view (ENU, origin = tree 1) of D6_moi_1, trees 1-2-3: five trees, reference camera,
Camera-origin (Pi 5, 25/11 frozen run) and the reference method [11] (27/11 frozen run).
Reads frozen predictions only; ground truth is used for plotting/evaluation, never by a solver.
usage: python draw_plan_view_D6_moi_1_20261201.py <package Code dir> <out dir> [width_cm height_cm]
(with a size: drawn at print size for the paper, fonts 7 pt, file *_bai_bao.*)"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

CODE, OUT = Path(sys.argv[1]), Path(sys.argv[2]); OUT.mkdir(parents=True, exist_ok=True)
PAPER = len(sys.argv) > 4
SIZE = (float(sys.argv[3]) / 2.54, float(sys.argv[4]) / 2.54) if PAPER else (6.3, 4.6)
FS = 7 if PAPER else 9
src = (CODE / 'danh_gia/danh_gia_120_bo.py').read_text(encoding='utf-8')  # reuse the evaluator's WGS84->ENU exactly
ev = type('ev', (), {})(); ns = {'math': __import__('math')}
exec(src[src.index('A, F ='):src.index('return e, n') + len('return e, n')], ns)
ev.enu = ns['enu']
CASE = 'IMG20261023121201__trees_1_2_3'
o = json.load(open(CODE / 'du_lieu/original_json/IMG20261023121201.json', encoding='utf-8'))
trees = [l['gps'] for l in o['landmarks']]
org = (trees[0][0], trees[0][1], 0.0)
E = lambda lat, lon, h=0.0: ev.enu((lat, lon, h), org)
T = [E(*g[:2]) for g in trees]
g = o['ground_truth_gps']; gt = E(g['latitude'], g['longitude'], g['height'])
row = next(r for r in json.load(open(CODE / 'ket_qua/camera_origin_pi5_120_bo/predictions_frozen_before_evaluation.json', encoding='utf-8'))['rows'] if r['case'] == CASE)
p = row['result']['camera_gps_wgs84']; co = E(p[0], p[1], p[2] if len(p) > 2 else 0.0)
rr = next(r for r in json.load(open(CODE / 'ket_qua/phuong_phap_tham_khao_120_bo/predictions_frozen_before_evaluation.json', encoding='utf-8'))['rows'] if r['case'] == CASE)
ref = E(*rr['camera_gps_est'][:2])
hz = lambda a: ((a[0] - gt[0]) ** 2 + (a[1] - gt[1]) ** 2) ** 0.5
print('trees', [tuple(round(v, 3) for v in t[:2]) for t in T]); print('gt', gt[:2], 'co', co, 'ref', ref[:2])
print('err co %.3f ref %.3f' % (hz(co), hz(ref)))

BLUE, ORANGE, INK, MUTED, GRID = '#2F6DB5', '#D9822B', '#1F2937', '#6B7280', '#E5E7EB'
plt.rcParams.update({'font.family': 'Arial', 'font.size': FS, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
comma = FuncFormatter(lambda v, _: ('%g' % v).replace('.', ','))
fig, ax = plt.subplots(figsize=SIZE, dpi=600 if PAPER else 300, layout='constrained' if PAPER else None)
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
# triangle of the three input trees and sight lines from the reference camera
ax.fill([t[0] for t in T[:3]], [t[1] for t in T[:3]], color=INK, alpha=0.06, lw=0)
ax.plot([t[0] for t in T[:3]] + [T[0][0]], [t[1] for t in T[:3]] + [T[0][1]], color=INK, lw=0.8)
for t in T[:3]:
    ax.plot([gt[0], t[0]], [gt[1], t[1]], color=MUTED, lw=0.6, ls=(0, (2, 2)), zorder=1)
ax.scatter([t[0] for t in T[:3]], [t[1] for t in T[:3]], s=30 if PAPER else 46, marker='^', color=INK, edgecolor='white', lw=0.8, zorder=4, label='Cây đầu vào (1, 2, 3)')
ax.scatter([t[0] for t in T[3:]], [t[1] for t in T[3:]], s=30 if PAPER else 46, marker='^', facecolor='white', edgecolor=MUTED, lw=1.0, zorder=4, label='Cây không dùng (4, 5)')
for i, t in enumerate(T):
    ax.annotate(str(i + 1), (t[0], t[1]), xytext=(6, 2), textcoords='offset points', color=INK if i < 3 else MUTED, fontsize=FS)
ax.scatter([gt[0]], [gt[1]], s=80 if PAPER else 110, marker='*', color=INK, edgecolor='white', lw=0.6, zorder=6, label='Camera tham chiếu')
for pt, col, name in [(co, BLUE, 'Camera-origin (Pi 5)'), (ref, ORANGE, 'Tham khảo [11]')]:
    ax.plot([gt[0], pt[0]], [gt[1], pt[1]], color=col, lw=1.0, zorder=5)
    ax.scatter([pt[0]], [pt[1]], s=26 if PAPER else 40, marker='o', color=col, edgecolor='white', lw=1.0, zorder=7, label=name + ', %s m' % ('%.2f' % hz(pt)).replace('.', ','))
ax.set_aspect('equal'); ax.xaxis.set_major_formatter(comma); ax.yaxis.set_major_formatter(comma)
ax.set_xlabel('E (m)'); ax.set_ylabel('N (m)')
ax.legend(loc='lower left', frameon=False, fontsize=FS - (0.5 if PAPER else 1), handletextpad=0.4, borderaxespad=0.2)
# inset: zoom around the camera
ins = ax.inset_axes([0.60, 0.08, 0.26, 0.30] if PAPER else [0.58, 0.08, 0.28, 0.32])
for pt, col in [(co, BLUE), (ref, ORANGE)]:
    ins.plot([gt[0], pt[0]], [gt[1], pt[1]], color=col, lw=1.0); ins.scatter([pt[0]], [pt[1]], s=30, color=col, edgecolor='white', lw=0.8, zorder=3)
ins.scatter([gt[0]], [gt[1]], s=90, marker='*', color=INK, edgecolor='white', lw=0.6, zorder=4)
cx, cy = gt[0], gt[1] - 1.6; ins.set_xlim(cx - 2.6, cx + 2.6); ins.set_ylim(cy - 2.6, cy + 2.6); ins.set_aspect('equal')
ins.tick_params(labelsize=FS - 1.5 if PAPER else 7, length=2, pad=1.5); ins.xaxis.set_major_formatter(comma); ins.yaxis.set_major_formatter(comma)
ins.set_xticks([-46, -44]); ins.set_yticks([-22, -24])
ins.grid(color=GRID, lw=0.5); ins.set_axisbelow(True)
for s in ins.spines.values(): s.set_color(MUTED); s.set_visible(True)
ins.set_title('Phóng to quanh camera', fontsize=FS - 1 if PAPER else 7.5, color=MUTED, pad=2)
# no zoom box or connector lines: nothing may cross the sight lines (04/12/2026)
if not PAPER: fig.tight_layout()
for ext in ('png', 'pdf'):
    fig.savefig(OUT / f'hinh_nhin_tu_tren_D6_moi_1{"_bai_bao" if PAPER else ""}.{ext}', bbox_inches=None if PAPER else 'tight')

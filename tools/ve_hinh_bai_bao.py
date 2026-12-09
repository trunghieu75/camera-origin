"""Figures for the paper (15 images / 120 three-tree sets): per-image box plot and CDF,
Camera-origin (Pi 5) vs the reference NLS method. Reads frozen-then-evaluated files only."""
import csv, json, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

OUT = 'ket_qua/hinh'; os.makedirs(OUT, exist_ok=True)
NAME = {'IMG20261023121201': 'D6_moi_1', 'IMG20261023121127': 'D6_moi_2', 'IMG20261023121124': 'D6_moi_3',
        'IMG20261023121119': 'D6_moi_4', 'IMG20261023121116': 'D6_moi_5', 'IMG20261023121109': 'D6_moi_6',
        'IMG20261023121107': 'D6_moi_7', 'IMG20261023121101': 'D6_moi_8', 'IMG20261023121059': 'D6_moi_9',
        'IMG20261021165213': 'D9_moi_1', 'IMG20261021165232': 'D9_moi_2', 'IMG_3645': 'D9_moi_3',
        'IMG_3646': 'D9_moi_4', 'IMG_3924': 'D9_moi_5', 'IMG_3925': 'D9_moi_6'}
ORDER = list(NAME)
BLUE, ORANGE, INK, MUTED, GRID = '#2F6DB5', '#D9822B', '#1F2937', '#6B7280', '#E5E7EB'
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10, 'axes.edgecolor': MUTED, 'axes.labelcolor': INK,
                     'xtick.color': INK, 'ytick.color': INK, 'axes.spines.top': False, 'axes.spines.right': False})
comma = FuncFormatter(lambda v, _: ('%g' % v).replace('.', ','))

pi = {x['case']: (x['image'], float(x['horizontal_error_accepted_m'])) for x in
      csv.DictReader(open('ket_qua/camera_origin_pi5_120_bo/ket_qua_chi_tiet_120_to_hop.csv', encoding='utf-8-sig'))}
ref = {r['case']: (r['image'], r['horizontal_m']) for r in
       json.load(open('ket_qua/phuong_phap_tham_khao_120_bo/evaluation_after_freeze.json', encoding='utf-8'))['rows']}
lap = {x['case']: float(x['horizontal_error_accepted_m']) for x in
       csv.DictReader(open('ket_qua/camera_origin_laptop_120_bo/ket_qua_chi_tiet_120_to_hop.csv', encoding='utf-8-sig'))}
cases = sorted(set(pi) & set(ref)); assert len(cases) == 120

# ---- Figure A: per-image distribution
fig, ax = plt.subplots(figsize=(11, 4.6), dpi=200)
for i, img in enumerate(ORDER):
    for k, (src, col, dx) in enumerate([(ref, ORANGE, -0.18), (pi, BLUE, 0.18)]):
        v = np.array([src[c][1] for c in cases if src[c][0] == img])
        ax.boxplot(v, positions=[i + dx], widths=0.3, patch_artist=True, showfliers=False, whis=(0, 100),
                   medianprops=dict(color='white', lw=1.6), whiskerprops=dict(color=col, lw=1.2),
                   capprops=dict(color=col, lw=1.2), boxprops=dict(facecolor=col, edgecolor=col))
        jit = (np.random.default_rng(i * 2 + k).random(len(v)) - 0.5) * 0.12
        ax.scatter(i + dx + jit, v, s=10, color=col, edgecolor='white', linewidth=0.5, zorder=3)
ax.set_yscale('log'); ax.set_ylim(0.4, 250)
ticks = [0.5, 1, 2, 5, 10, 20, 50, 100, 200]
ax.set_yticks(ticks); ax.yaxis.set_major_formatter(comma); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.axhline(5, color=MUTED, lw=0.8, ls='--'); ax.text(len(ORDER) - 0.45, 5.4, '5 m', color=MUTED, fontsize=8, ha='right')
ax.set_xticks(range(len(ORDER))); ax.set_xticklabels([NAME[i] for i in ORDER], rotation=35, ha='right')
ax.set_ylabel('Sai số ngang (m, thang log)')
ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
ax.scatter([], [], color=ORANGE, label='Phương pháp tham khảo (NLS, được cấp chiều cao)', s=30)
ax.scatter([], [], color=BLUE, label='Camera-origin (Pi 5, tự ước lượng chiều cao)', s=30)
ax.legend(loc='lower left', bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
ax.set_title('Sai số ngang theo từng ảnh, toàn bộ 120 bộ 3 cây (hộp: tứ phân vị; râu: nhỏ nhất–lớn nhất)', fontsize=10.5, loc='left', color=INK, pad=26)
fig.tight_layout(); fig.savefig(OUT + '/hinh_hop_theo_anh.png'); plt.close(fig)

# ---- Figure B: CDF
fig, ax = plt.subplots(figsize=(6.4, 4.4), dpi=200)
for vals, col, lab, ls in [([ref[c][1] for c in cases], ORANGE, 'Phương pháp tham khảo (NLS)', '-'),
                           ([pi[c][1] for c in cases], BLUE, 'Camera-origin, Pi 5', '-'),
                           ([lap[c] for c in cases], BLUE, 'Camera-origin, laptop', ':')]:
    v = np.sort(vals); y = np.arange(1, len(v) + 1) / len(v) * 100
    ax.step(v, y, where='post', color=col, lw=2, ls=ls, label=lab)
ax.axvline(5, color=MUTED, lw=0.8, ls='--')
for vals, col, dy in [([ref[c][1] for c in cases], ORANGE, -8), ([pi[c][1] for c in cases], BLUE, 6)]:
    p = np.mean(np.array(vals) <= 5) * 100
    ax.annotate(('%.0f%% bộ ≤ 5 m' % p), (5, p), xytext=(8, dy), textcoords='offset points', fontsize=8.5, color=INK)
ax.set_xlim(0, 30); ax.set_ylim(0, 100); ax.xaxis.set_major_formatter(comma)
ax.set_xlabel('Sai số ngang (m)'); ax.set_ylabel('Tỷ lệ bộ 3 cây (%)')
ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True); ax.legend(loc='lower right', frameon=False, fontsize=9)
ax.set_title('Phân bố tích lũy sai số ngang, 120 bộ (trục cắt ở 30 m)', fontsize=10.5, loc='left', color=INK)
fig.tight_layout(); fig.savefig(OUT + '/hinh_cdf_sai_so.png'); plt.close(fig)
print('saved', OUT)

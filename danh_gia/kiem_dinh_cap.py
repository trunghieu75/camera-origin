"""Paired tests, Camera-origin (Pi 5, paper) vs reference [11] (27/11 and locked focal) and vs P3P.
Set level: Wilcoxon signed-rank on per-set differences (sets share images, so p-values are optimistic).
Image level: per-image mean difference, Wilcoxon on 15 images, and a cluster bootstrap over images
(resample the 15 images with replacement, 20000 draws, seed fixed) for the mean per-set difference.
All inputs are evaluation files written after freezing; nothing here feeds back into any solver.
Chạy từ thư mục Code: python danh_gia/kiem_dinh_cap.py ket_qua_moi/kiem_dinh_cap.json"""
import json, sys
import numpy as np
from itertools import product
from math import erf, sqrt


def _ranks(a):
    order = np.argsort(a, kind='mergesort'); r = np.empty(len(a)); i = 0; s = a[order]
    while i < len(a):
        j = i
        while j + 1 < len(a) and s[j + 1] == s[i]: j += 1
        r[order[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return r


class _W:
    def __init__(self, p): self.pvalue = p


def wilcoxon(d, alternative='two-sided'):
    """Two-sided Wilcoxon signed-rank (zeros dropped). Exact for n <= 20, else normal approx with tie and continuity correction."""
    d = np.asarray(d, float); d = d[d != 0]; n = len(d); r = _ranks(np.abs(d)); wplus = r[d > 0].sum()
    if n <= 20:
        tot = r.sum(); dist = [sum(x for x, sgn in zip(r, signs) if sgn) for signs in product((0, 1), repeat=n)]
        dist = np.array(dist); mean = tot / 2
        return _W(float(np.mean(np.abs(dist - mean) >= abs(wplus - mean) - 1e-9)))
    mean = n * (n + 1) / 4; _, cnt = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24 - (cnt ** 3 - cnt).sum() / 48
    z = (abs(wplus - mean) - 0.5) / sqrt(var)
    return _W(float(2 * (1 - 0.5 * (1 + erf(z / sqrt(2))))))
from pathlib import Path
P = str(Path(__file__).resolve().parents[1] / 'ket_qua') + '/'
def load(path, key='rows'):
    rows = json.load(open(path, encoding='utf-8'))[key]
    return {r['case']: (r['image'], r['horizontal_m']) for r in rows if r.get('horizontal_m') is not None}
co = json.load(open(P + 'ablation/pi_evaluation_after_freeze.json', encoding='utf-8'))['rows']['e_full']
co = {r['case']: (r['image'], r['horizontal_m']) for r in co}
others = {'ref_27_11': load(P + 'phuong_phap_tham_khao_120_bo/evaluation_after_freeze.json'), 'ref_locked_focal': load(P + 'tham_khao_tieu_cu_khoa/evaluation_after_freeze.json'),
          'p3p': load(P + 'p3p/p3p_evaluation_after_freeze.json')}
rng = np.random.default_rng(20261203); out = {}
for name, other in others.items():
    cases = sorted(set(co) & set(other))
    d = np.array([other[c][1] - co[c][1] for c in cases]); img = np.array([co[c][0] for c in cases])
    w = wilcoxon(d, alternative='two-sided')
    images = sorted(set(img)); per = np.array([d[img == i].mean() for i in images])
    wi = wilcoxon(per, alternative='two-sided')
    groups = [d[img == i] for i in images]; boot = []
    for _ in range(20000):
        pick = rng.integers(0, len(images), len(images)); boot.append(np.concatenate([groups[k] for k in pick]).mean())
    lo, hi = np.percentile(boot, [2.5, 97.5])
    out[name] = {'sets': len(cases), 'mean_diff_other_minus_co_m': float(d.mean()), 'median_diff_m': float(np.median(d)),
                 'co_better_sets': int((d > 0).sum()), 'set_wilcoxon_p': float(w.pvalue),
                 'images': len(images), 'co_better_images': int((per > 0).sum()), 'image_wilcoxon_p': float(wi.pvalue),
                 'cluster_bootstrap_95ci_mean_diff_m': [float(lo), float(hi)]}
    print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[name].items()}))
json.dump(out, open(sys.argv[1], 'w', encoding='utf-8'), indent=1)

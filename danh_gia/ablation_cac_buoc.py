"""Ablation of the Camera-origin selection stages, replayed from the saved 25/11 runs (no new inference).

Every stage below is computed by the project's own, unchanged selection functions on the files the 25/11
run saved for each of the 120 sets (selection_before_evaluation.json, automatic_vertical.json,
original_result.json, candidate_V3_result.json). Stages d and e are asserted to reproduce the saved
results exactly, so the replay is faithful. No camera GPS/height is read here; evaluation is a separate step.

Stages (cumulative, in pipeline order):
  a_raw          Huber scale + original Kabsch on raw network depth (raw_result)
  a2_raw_up      a + image-Up branch (oriented fallback / low-confidence escalation) on raw depth, no refinement
  b_refine       a + bounded relative depth refinement, original objective choice between raw and refined
  c_up           b + image-Up branch (select_low_confidence_origin)
  d_guarded      c + gated depth-refinement candidate (select_guarded_origin) = saved pipeline/result.json
  e_full         d + cosine-law range compensation with quality gate (V3) = saved result.json (paper)
Chạy từ thư mục Code, trên thư mục kết quả của chay_camera_origin.py (cần các file trung gian của từng bộ):
  python danh_gia/ablation_cac_buoc.py ket_qua_moi/120_bo ket_qua_moi/ablation_frozen.json
  python danh_gia/danh_gia_ablation.py ket_qua_moi/ablation_frozen.json ket_qua_moi/ablation_eval.json"""
import hashlib, json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / 'ma_nguon'))
from thu_vien.low_confidence_origin_selection import select_low_confidence_origin
from thu_vien.guarded_origin_selection import select_guarded_origin
from thu_vien.v3_quality_selection import select_v3_by_quality

run, out = Path(sys.argv[1]), Path(sys.argv[2])
assert not out.exists()
rd = lambda p: json.loads(Path(p).read_text(encoding='utf-8-sig'))


def pick(res):
    """Uniform record: accepted flag + camera ENU of the selected pose."""
    if 'selected_result' in res and 'pose_accepted' in res and 'camera_enu_m' in res:
        return {'accepted': bool(res['pose_accepted']), 'camera_enu_m': res['camera_enu_m'],
                'branch': res.get('selected_branch'), 'label': (res.get('selected_result') or {}).get('label')}
    return {'accepted': bool(res['pose_quality']['accepted']),
            'camera_enu_m': res['registration']['translation_enu'], 'branch': None, 'label': res.get('label')}


rows = []; checks = {'d_matches_saved': 0, 'e_matches_saved': 0, 'max_abs_diff_m': 0.0, 'tolerance_m': 1e-6}


def same(rec, saved):
    d = float(np.max(np.abs(np.subtract(rec['camera_enu_m'], saved['camera_enu_m']))))
    checks['max_abs_diff_m'] = max(checks['max_abs_diff_m'], d)
    return d < checks['tolerance_m'] and rec['accepted'] == saved['pose_accepted']

for folder in sorted(p for p in run.iterdir() if p.is_dir()):
    case = folder.name.split('_', 1)[1]
    base_dir = folder/'pipeline/baseline/original_pipeline'
    baseline = rd(base_dir/'selection_before_evaluation.json'); vertical = rd(base_dir/'automatic_vertical.json')
    inp = rd(folder/'solver_input_no_camera_reference.json')
    landmarks = inp['landmarks']; focal = float(inp['camera_focal_px']); size = tuple(inp['pixel_resolution'])
    pixels = np.array([[l['pixel']['u'], l['pixel']['v']] for l in landmarks])
    st = {}
    st['a_raw'] = pick(baseline['raw_result'])
    raw_base = {**baseline, 'selected_label': 'raw_depth_pro', 'selected_result': baseline['raw_result'],
                'pose_quality': baseline['raw_result']['pose_quality'],
                'pose_accepted': bool(baseline['raw_result']['pose_quality']['accepted'])}
    st['a2_raw_up'] = pick(select_low_confidence_origin(raw_base, landmarks, pixels, focal, size, vertical))
    st['b_refine'] = {'accepted': bool(baseline['pose_accepted']),
                      'camera_enu_m': baseline['selected_result']['registration']['translation_enu'],
                      'branch': None, 'label': baseline['selected_label']}
    st['c_up'] = pick(select_low_confidence_origin(baseline, landmarks, pixels, focal, size, vertical))
    guarded = select_guarded_origin(baseline, landmarks, pixels, focal, size, vertical)
    st['d_guarded'] = pick(guarded)
    saved_d = rd(folder/'pipeline/result.json')
    assert same(st['d_guarded'], saved_d), case
    checks['d_matches_saved'] += 1
    final = select_v3_by_quality(rd(folder/'original_result.json'), rd(folder/'candidate_V3_result.json'),
                                 landmarks, pixels, focal, size, vertical)
    st['e_full'] = pick(final)
    saved = rd(folder/'result.json')
    assert same(st['e_full'], saved), case
    st['e_full']['camera_enu_m'] = saved['camera_enu_m']  # report the saved (paper) values exactly
    checks['e_matches_saved'] += 1
    st['e_full']['v3_selected'] = bool(saved.get('v3_quality_candidate_selected'))
    st['d_guarded']['guarded_joint_selected'] = bool(guarded.get('guarded_joint_selected'))
    rows.append({'case': case, 'stages': st})
    print(case, {k: (v['accepted'], v['branch'] or v['label']) for k, v in st.items() if k in ('b_refine', 'c_up')}, flush=True)
blob = json.dumps({'source_run': str(run), 'camera_reference_read': False, 'new_inference': False,
                   'replay_checks': checks, 'rows': rows}, ensure_ascii=False, indent=1)
out.parent.mkdir(parents=True, exist_ok=True); out.write_text(blob, encoding='utf-8')
(out.with_suffix('.sha256')).write_text(hashlib.sha256(blob.encode('utf-8')).hexdigest() + '\n')
print('rows', len(rows), checks)

"""Separate opt-in guarded selection around the unchanged fresh-depth pipeline."""
from pathlib import Path
import time
import numpy as np
from .guarded_origin_selection import select_guarded_origin


def run_guarded_case(pipeline, config, image, out):
    import run_autonomous as app
    from run_camera_origin_oriented import run_oriented_case
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    app.save(out/'guarded_policy_before_inference.json', {
        'policy': 'warning_first_stable_joint_noise_budget_v1',
        'camera_reference_read': False, 'camera_height_input': None,
        'Kabsch_SVD_and_scale_source_changed': False,
        'default_pipeline_changed': False,
        'development_policy_not_independent_validation': True})
    record = run_oriented_case(pipeline, config, image, out/'baseline')
    inputs = app.read(out/'baseline/protocol_before_inference.json')
    original = out/'baseline/original_pipeline'
    baseline = app.read(original/'selection_before_evaluation.json')
    vertical = app.read(original/'automatic_vertical.json')
    landmarks = inputs['landmarks']
    pixels = np.array([[p['pixel']['u'], p['pixel']['v']] for p in landmarks])
    size = tuple(record['result']['input_resolution_wh'])
    started = time.perf_counter()
    result = select_guarded_origin(baseline, landmarks, pixels, inputs['focal_px'], size, vertical)
    extra = time.perf_counter() - started
    # Retain fresh-inference identity fields while preserving the original
    # branch and baseline audit in the separate baseline directory.
    for key in ('neural_inference_performed', 'depth_backend', 'focal_px',
                'input_resolution_wh', 'WNLS_geometry_modules_imported'):
        result[key] = record['result'][key]
    timing = {**record['timing'], 'guarded_selection_seconds': extra,
              'extra_direction_selection_seconds': record['timing']['extra_direction_selection_seconds'] + extra}
    app.save(out/'prediction_before_evaluation.json', result)
    app.save(out/'result.json', result)
    app.save(out/'timing.json', timing)
    return {'result': result, 'timing': timing, 'baseline_record': record['baseline_record']}

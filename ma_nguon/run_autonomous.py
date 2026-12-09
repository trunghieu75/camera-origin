"""One command for any image + ordered pixel/GPS JSON; no per-image code or ROIs."""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
from thu_vien.autonomous_geometry import AutonomousProtocol, localize, geometry
from thu_vien.automatic_image_vertical import AutomaticVerticalProtocol, automatic_vertical
from thu_vien.accuracy_refinement import AccuracyProtocol, solve_geometry
from thu_vien.depth_ensemble import VIEW_NAMES, augment_rgb, restore_depth
from thu_vien.geometry_validation import validate_world_geometry
from thu_vien.pose_acceptance import ground_landmark_side_check, assess_pose, PoseAcceptanceProtocol

SOURCE_FILES = ['thu_vien/rigid_registration.py', 'thu_vien/scale_calibration.py', 'thu_vien/geodesy.py',
                'thu_vien/accuracy_refinement.py', 'thu_vien/joint_depth_refinement.py', 'thu_vien/image_vertical.py',
                'thu_vien/automatic_image_vertical.py', 'thu_vien/autonomous_geometry.py',
                'thu_vien/geometry_acceleration.py', 'thu_vien/depth_pro_cpu.py',
                'thu_vien/depth_pro_landmark_sparse.py','thu_vien/depth_pro_local_decoder.py',
                'thu_vien/depth_pro_multiscale_sparse.py','thu_vien/depth_pro_query_support.py',
                'thu_vien/depth_pro_session.py','thu_vien/depth_pro_token_budget.py',
                'thu_vien/depth_pro_openvino_stages.py', 'thu_vien/depth_pro_openvino_full.py',
                'thu_vien/pose_acceptance.py', 'thu_vien/automatic_vertical_batched.py',
                'thu_vien/automatic_vertical_cached.py','thu_vien/locked_focal_geometry.py',
                'run_autonomous.py', 'run_autonomous_batch.py']


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def normalize_landmarks(config, size):
    """Only landmark measurements are allowed across the solver boundary."""
    items = config.get('landmarks')
    if not isinstance(items, list) or len(items) != 3:
        raise ValueError('JSON must contain exactly three ordered landmarks')
    declared = config.get('pixel_resolution') or config.get('image_size_px')
    if declared is not None and list(declared) != list(size):
        raise ValueError('Declared pixel resolution differs from the image; no silent rescaling')
    result = []
    ids = []
    for i, item in enumerate(items):
        pixel, gps = item['pixel'], item['gps']
        u, v = (pixel['u'], pixel['v']) if isinstance(pixel, dict) else pixel
        lat, lon, height = (gps['latitude'], gps['longitude'], gps.get('height', 0.)) if isinstance(gps, dict) else gps
        values = np.array([u, v, lat, lon, height], dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError('Landmark pixel/GPS must be finite')
        if not (0 <= u < size[0] and 0 <= v < size[1]):
            raise ValueError('Landmark outside the image')
        if not (-90 <= lat <= 90 and -180 <= lon <= 180):
            raise ValueError('Invalid WGS-84 latitude/longitude')
        ids.append(str(item.get('id', i)))
        result.append({'id': 'tree_' + 'ABC'[i], 'source_id': ids[-1],
                       'pixel': {'u': float(u), 'v': float(v)},
                       'gps': {'latitude': float(lat), 'longitude': float(lon), 'height': float(height)}})
    if len(set(ids)) != 3 or len({(x['pixel']['u'], x['pixel']['v']) for x in result}) != 3:
        raise ValueError('Landmark IDs and pixels must be distinct')
    return result


def import_cache(cache, image_hash, checkpoint_hash, size, view_names=VIEW_NAMES):
    """Reuse neural predictions only, never cached focal choices, poses or manual ROIs."""
    cache = Path(cache).resolve()
    if (cache / 'cache_manifest.json').is_file():
        proof = read(cache / 'cache_manifest.json')
        map_dir, metadata_path = cache, cache / 'inference_metadata.json'
        if proof.get('image_sha256') != image_hash or proof.get('checkpoint_sha256') != checkpoint_hash:
            raise ValueError('Depth cache image/checkpoint mismatch')
        for name in view_names:
            filename = name + '.npz'
            expected = proof['map_sha256'].get(filename)
            if expected is None or digest(map_dir / filename) != expected:
                raise ValueError('Depth cache checksum mismatch: ' + filename)
    else:
        # Backward-compatible import of previously validated experiments.
        base = cache.parent if cache.name == 'depth_maps' else cache
        proof = read(base / 'protocol_before_inference.json')
        if proof.get('image_sha256') != image_hash or proof.get('checkpoint_sha256') != checkpoint_hash:
            raise ValueError('Legacy depth cache image/checkpoint mismatch')
        map_dir, metadata_path = base / 'depth_maps', base / 'inference_metadata.json'
    metadata = read(metadata_path)
    maps = []
    for name in view_names:
        info = metadata[name]
        if not np.isfinite(info['focal_predicted_px']) or info['focal_predicted_px'] <= 0:
            raise ValueError('Invalid predicted focal in cache')
        depth = np.load(map_dir / (name + '.npz'), allow_pickle=False)['depth']
        if depth.shape != (size[1], size[0]):
            raise ValueError('Depth cache resolution mismatch')
        if np.any(np.isfinite(depth) & (depth <= 0)):
            raise ValueError('Invalid nonpositive depth')
        if name != 'center_crop_90' and not np.all(np.isfinite(depth)):
            raise ValueError('Unexpected missing depth outside the crop view')
        maps.append(depth.astype(np.float32))
    return maps, metadata, {'source': str(map_dir), 'inference_rerun': False,
                            'manual_annotations_imported': False,
                            'map_sha256': {name + '.npz': digest(map_dir / (name + '.npz')) for name in view_names}}


def infer(rgb, checkpoint, repository, requested_device, out, image_hash, checkpoint_hash, view_names=VIEW_NAMES,
          fast_cpu_load=False, cpu_threads=None, cpu_channels_last=False, write_depth_cache=True,
          cpu_patch_batch_size=None, sparse_landmark_pixels=None, local_landmark_decoder=False,
          multiscale_landmark_patches=False, cpu_stream_load=False, landmark_query_support=False,
          cpu_session=None,late_token_pool=False,openvino_runtime_dir=None,openvino_full_tokens=False):
    from dataclasses import replace
    sys.path.insert(0, str(repository / 'src'))
    import torch
    import depth_pro
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
    device = ('cuda' if torch.cuda.is_available() else 'cpu') if requested_device == 'auto' else requested_device
    if device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA requested but unavailable')
    if cpu_stream_load and (device != 'cpu' or not fast_cpu_load):
        raise ValueError('Stream loading requires the fast CPU loader')
    if sparse_landmark_pixels is not None and (device!='cpu' or tuple(view_names) not in (('original',),('original','horizontal_flip'))
            or write_depth_cache or cpu_channels_last or cpu_patch_batch_size is not None):
        raise ValueError('Sparse landmark mode requires CPU/original or original+flip, no dense cache, default layout and no patch batching')
    if local_landmark_decoder and sparse_landmark_pixels is None:
        raise ValueError('Local decoder requires certified sparse landmark supports')
    if multiscale_landmark_patches and not local_landmark_decoder:
        raise ValueError('Multiscale patch selection requires local decoder support')
    if landmark_query_support and not multiscale_landmark_patches:
        raise ValueError('Query support requires certified multiscale patch selection')
    if late_token_pool and not landmark_query_support:
        raise ValueError('Experimental late token pooling requires certified query-support CPU path')
    if openvino_full_tokens and (late_token_pool or openvino_runtime_dir is None or not landmark_query_support):
        raise ValueError('Full-token OpenVINO requires its runtime and query support, without token pooling')
    if openvino_runtime_dir is not None and (not (late_token_pool or openvino_full_tokens) or cpu_session is None):
        raise ValueError('Grouped CPU backend requires an explicit token variant and a persistent CPU session')
    if cpu_session is not None and (device!='cpu' or not fast_cpu_load or cpu_stream_load
            or cpu_channels_last or cpu_patch_batch_size is not None or not landmark_query_support):
        raise ValueError('Persistent session requires the fixed fast CPU certified query-support path')
    if cpu_threads is not None:
        if cpu_threads < 1:
            raise ValueError('CPU thread count must be positive')
        torch.set_num_threads(cpu_threads)
    load_started = time.monotonic()
    print('DEPTH model loading (' + device + ')', flush=True)
    session_reused=False
    if cpu_session is not None:
        model,transform,session_reused=cpu_session.get(checkpoint,repository,checkpoint_hash,
            {'cpu_threads':torch.get_num_threads(),'sparse':True,'local_decoder':True,
             'multiscale':True,'query_support':True,'precision':'float32','late_token_pool':bool(late_token_pool),
             'openvino_runtime_dir':str(Path(openvino_runtime_dir).resolve()) if openvino_runtime_dir is not None else None,
             'openvino_full_tokens':bool(openvino_full_tokens)})
    elif fast_cpu_load and device == 'cpu':
        from thu_vien.depth_pro_cpu import load_depth_pro_cpu
        model, transform = load_depth_pro_cpu(checkpoint, repository, stream_weights=cpu_stream_load)
    else:
        model, transform = depth_pro.create_model_and_transforms(
            config=replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=str(checkpoint)),
            device=torch.device(device), precision=torch.float16 if device == 'cuda' else torch.float32)
    if cpu_channels_last and device == 'cpu':
        model.to(memory_format=torch.channels_last)
    if cpu_patch_batch_size is not None:
        if device != 'cpu':
            raise ValueError('CPU patch batching requires the CPU device')
        from thu_vien.depth_pro_cpu import configure_patch_batches
        configure_patch_batches(model, cpu_patch_batch_size)
    sparse_selector=None
    if sparse_landmark_pixels is not None:
        from thu_vien.depth_pro_landmark_sparse import configure_sparse_landmark_patches,sparse_patch_plan
        sparse_selector=(model.encoder.patch_encoder if session_reused else
            configure_sparse_landmark_patches(model,allow_middle_selection=multiscale_landmark_patches))
        if multiscale_landmark_patches:
            from thu_vien.depth_pro_multiscale_sparse import multiscale_patch_plan
    if local_landmark_decoder:
        from thu_vien.depth_pro_local_decoder import configure_local_decoder,local_decoder_plan
        if not session_reused:configure_local_decoder(model)
    if late_token_pool:
        from thu_vien.depth_pro_token_budget import configure_fine_token_budget,FineTokenBudget
        if not session_reused:configure_fine_token_budget(model)
        sparse_selector._fine_token_budget=FineTokenBudget('late_pool',12)
    compiled_backend=None
    if openvino_runtime_dir is not None:
        if not session_reused:
            if openvino_full_tokens:
                from thu_vien.depth_pro_openvino_full import configure_openvino_full_tokens as configure_backend
            else:
                from thu_vien.depth_pro_openvino_stages import configure_openvino_grouped_stages as configure_backend
            model._openvino_grouped_runtime=configure_backend(
                model,openvino_runtime_dir,threads=torch.get_num_threads())
        compiled_backend=model._openvino_grouped_runtime
        compiled_backend.enable(True)
    query_support=None
    if landmark_query_support:
        from thu_vien.depth_pro_query_support import required_depth_support,query_patch_plan,query_sampling_protocol
        query_support=required_depth_support(sparse_landmark_pixels,(rgb.shape[1],rgb.shape[0]),
            protocol=query_sampling_protocol(len(view_names)),physical_views=len(view_names))
    model.eval()
    runtime = {'model_load_seconds': time.monotonic() - load_started,
               'torch_version': torch.__version__, 'cpu_threads': torch.get_num_threads(),
               'fast_cpu_load': bool(fast_cpu_load and device == 'cpu'),
               'stream_cpu_load': bool(cpu_stream_load),
               'cpu_channels_last': bool(cpu_channels_last and device == 'cpu'),
               'patch_batch_size': cpu_patch_batch_size,
               'precision': 'float32' if device == 'cpu' else 'float16',
               'landmark_sparse_mode':sparse_selector is not None,
               'local_landmark_decoder':bool(local_landmark_decoder),
               'multiscale_landmark_patches':bool(multiscale_landmark_patches)}
    runtime['landmark_query_support']=bool(landmark_query_support)
    runtime['persistent_cpu_session']=cpu_session is not None
    runtime['model_reused_from_prior_image']=bool(session_reused)
    runtime['model_load_count_in_session']=cpu_session.model_load_count if cpu_session is not None else 1
    runtime['image_request_in_session']=cpu_session.request_count if cpu_session is not None else 1
    runtime['neural_results_reused']=False
    runtime['approximate_neural_inference']=bool(late_token_pool)
    runtime['fine_token_budget']=sparse_selector._fine_token_budget.summary() if late_token_pool else None
    runtime['patch_cpu_backend']=('OpenVINO_full_tokens_grouped_stages_fp32' if openvino_full_tokens
                                  else 'OpenVINO_grouped_stages_fp32') if compiled_backend is not None else 'torch'
    runtime['experimental_openvino_full_tokens']=bool(openvino_full_tokens)
    if compiled_backend is not None:
        if late_token_pool:
            runtime['fine_token_budget'].update(early_hook0_exact=False,early_hook1_exact=False,
                early_hooks_full_resolution=True,early_hooks_same_algorithm_but_not_bitwise_torch=True)
        runtime['compiled_backend']=dict(compiled_backend.metadata)
        runtime['compiled_backend_reused']=bool(session_reused)
        runtime['compiled_backend_setup_seconds_this_request']=(0. if session_reused else
            compiled_backend.metadata['conversion_and_compile_seconds'])
    print('DEPTH model ready: ' + json.dumps(runtime), flush=True)
    cache = out / 'depth_cache'
    if write_depth_cache:
        cache.mkdir()
    maps, metadata = [], {}
    reference_focal = None
    for name in view_names:
        print('DEPTH ' + name + ' start (' + device + ')', flush=True)
        started = time.monotonic()
        view, mapping = augment_rgb(rgb, name)
        sparse_plan,invalid,decoder_plan=None,None,None
        if sparse_selector is not None:
            view_pixels=np.asarray(sparse_landmark_pixels,dtype=float).copy()
            if name=='horizontal_flip':view_pixels[:,0]=rgb.shape[1]-1-view_pixels[:,0]
            planner=multiscale_patch_plan if multiscale_landmark_patches else sparse_patch_plan
            support=(query_support.flipped() if name=='horizontal_flip' else query_support) if query_support is not None else None
            sparse_plan,invalid=(query_patch_plan(view_pixels,(rgb.shape[1],rgb.shape[0]),support)
                                 if support is not None else planner(view_pixels,(rgb.shape[1],rgb.shape[0])))
            sparse_selector._sparse_patch_indices=sparse_plan['selected_patch_indices']
            if local_landmark_decoder:
                decoder_plan=local_decoder_plan(view_pixels,(rgb.shape[1],rgb.shape[0]),invalid,
                    valid_output_override=support.valid if support is not None else None)
                model._local_decoder_plan=decoder_plan
                print('LOCAL decoder output area: '+str(round(decoder_plan.summary()['decoder_output_area_fraction']*100,2))+'%',flush=True)
            print('SPARSE patches: '+str(sparse_plan['selected_patch_count'])+'/35; depth is valid only on certified support',flush=True)
        tensor = transform(view)
        if cpu_channels_last and device == 'cpu':
            tensor = tensor.unsqueeze(0).contiguous(memory_format=torch.channels_last)
        preprocess_seconds = time.monotonic() - started
        neural_started = time.monotonic()
        with torch.inference_mode():
            prediction = model.infer(tensor, f_px=None)
        neural_seconds = time.monotonic() - neural_started
        depth = prediction['depth'].detach().float().cpu().numpy().squeeze()
        if invalid is not None:depth[invalid]=np.nan
        focal = float(prediction['focallength_px'].detach().float().cpu().item())
        if name == 'original': reference_focal = focal
        restored = restore_depth(depth, mapping, reference_focal, focal)
        array_checksum = hashlib.sha256(memoryview(restored).cast('B')).hexdigest()
        cache_started = time.monotonic()
        if write_depth_cache:
            np.savez_compressed(cache / (name + '.npz'), depth=restored)
        cache_write_seconds = time.monotonic() - cache_started
        maps.append(restored)
        metadata[name] = {'focal_predicted_px': focal, 'reference_focal_px': reference_focal,
                           'mapping': mapping, 'device': device, 'elapsed_seconds': time.monotonic() - started,
                           'neural_seconds': neural_seconds, 'preprocess_seconds': preprocess_seconds,
                           'cache_write_seconds': cache_write_seconds, 'runtime': runtime,
                           'depth_array_sha256': array_checksum,
                           'depth_array_shape': list(restored.shape), 'depth_array_dtype': str(restored.dtype)}
        if sparse_plan is not None:
            metadata[name]['sparse_landmark_support']=sparse_plan
            metadata[name]['depth_output_domain']='certified_landmark_support_only_NaN_elsewhere'
        if decoder_plan is not None:
            metadata[name]['local_decoder_support']=decoder_plan.summary()
            metadata[name]['local_decoder_component_seconds']=model._local_decoder_last_stats
            metadata[name]['depth_output_domain']='three_requested_landmark_supports_only_NaN_elsewhere'
        if landmark_query_support:
            metadata[name]['depth_output_domain']='certified_geometry_and_original_quality_query_support_only_NaN_elsewhere'
        if late_token_pool:
            metadata[name]['approximate_neural_inference']=True
            metadata[name]['numeric_equivalence_to_full_tokens']=False
            metadata[name]['support_certificate_scope']='spatial_dependency_only_not_numerical_equivalence'
        if openvino_full_tokens:
            metadata[name]['tokens_per_selected_patch']=577
            metadata[name]['token_pooling']=False
            metadata[name]['numeric_equivalence_to_torch_full_tokens']=False
            metadata[name]['same_full_token_algorithm_but_fp32_rounding_may_differ']=True
        print('DEPTH ' + name + ' done', flush=True)
        del prediction, depth, view, tensor
        gc.collect()
    save(out / 'inference_metadata.json', metadata)
    checksums = {}
    if write_depth_cache:
        save(cache / 'inference_metadata.json', metadata)
        checksums = {name + '.npz': digest(cache / (name + '.npz')) for name in view_names}
        save(cache / 'cache_manifest.json', {'image_sha256': image_hash, 'checkpoint_sha256': checkpoint_hash,
            'views': list(view_names), 'map_sha256': checksums, 'autonomous_version': AutonomousProtocol().version})
    if cpu_session is not None:cpu_session.clear_image_state()
    del model
    gc.collect()
    if device == 'cuda': torch.cuda.empty_cache()
    if device == 'cpu':
        from thu_vien.depth_pro_cpu import peak_process_memory_mb
        runtime['peak_process_memory_mb'] = peak_process_memory_mb()
    return maps, metadata, {'inference_rerun': True, 'device': device, 'runtime': runtime,
                            'depth_cache_saved': bool(write_depth_cache), 'map_sha256': checksums}


def quality(depth, landmarks):
    from thu_vien.depth_diagnostics import patch_statistics, vertical_depth_profile, summarize_vertical_profile
    from thu_vien.landmark_quality import assess_landmark_quality
    values = []
    for item in landmarks:
        u, v = item['pixel']['u'], item['pixel']['v']
        ui, vi = round(u), round(v)
        x0, y0 = max(0, ui - 25), max(0, vi - 70)
        roi = depth[y0:min(depth.shape[0], vi + 71), x0:min(depth.shape[1], ui + 26)]
        left, top = max(0, 25 - (ui - x0)), max(0, 70 - (vi - y0))
        right, bottom = max(0, ui - x0 + 26 - roi.shape[1]), max(0, vi - y0 + 71 - roi.shape[0])
        roi = np.pad(roi, ((top, bottom), (left, right)), mode='edge')
        cu, cv = u - x0 + left, v - y0 + top
        rows = [{'patch_size': size, **asdict(patch_statistics(roi, cu, cv, size))} for size in (3, 5, 7, 11, 15)]
        profile = vertical_depth_profile(roi, cu, cv)
        assessment = assess_landmark_quality(item['id'], (u, v), rows, summarize_vertical_profile(profile))
        assessment['diagnostic_edge_padding_used'] = bool(left or right or top or bottom)
        if assessment['diagnostic_edge_padding_used']:
            assessment['edge_warning'] = 'Profile extends beyond the image; replicated border values do not prove clean depth.'
        values.append(assessment)
    return values


def post_evaluate(config_path, selected, frame):
    """Called only after selection_before_evaluation.json has been persisted."""
    from thu_vien.evaluation import horizontal_error_m
    config = read(config_path)
    reference = config.get('ground_truth_gps') or config.get('evaluation', {}).get('camera_ground_truth_gps')
    if not reference:
        return {'available': False}
    if isinstance(reference, list): reference = dict(zip(('latitude', 'longitude', 'height'), reference))
    camera = np.asarray(selected['registration']['translation_enu'])
    error, reference_enu = horizontal_error_m(camera, reference['latitude'], reference['longitude'], frame)
    height = config.get('camera_height_m', reference.get('height'))
    return {'available': True, 'horizontal_error_m': error, 'reference_enu': reference_enu.tolist(),
            'height_reference_m': height,
            'up_minus_provided_height_m': float(camera[2] - height) if height is not None else None,
            'height_caveat': 'Only comparable if the supplied camera height and landmark h=0 share a ground datum.',
            'reference_used_in_solver': False}


def plots(out, rgb, depth, landmarks, vertical, selected, evaluation):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from thu_vien.visualization import save_input_landmarks, save_depth_map, save_registration_comparison, save_world_frame_3d, save_top_view
    from thu_vien.camera_geometry import reconstruct_landmarks, CameraIntrinsics
    save_input_landmarks(rgb, landmarks, out / 'input_landmarks.png')
    save_depth_map(depth, rgb.shape[:2], landmarks, out / 'depth_map.png')
    world, _ = geometry(landmarks)
    camera = np.asarray(selected['registration']['translation_enu'])
    ids = [x['id'] for x in landmarks]
    pixels = np.array([[x['pixel']['u'], x['pixel']['v']] for x in landmarks])
    f = selected['focal_px']
    pp = ((rgb.shape[1] - 1) / 2, (rgb.shape[0] - 1) / 2)
    raw = reconstruct_landmarks(pixels, np.asarray(selected['axial_depths_m']), CameraIntrinsics(f, f, *pp))
    predicted = selected['scale_calibration']['s_final'] * raw @ np.asarray(selected['registration']['rotation_matrix']).T + camera
    save_registration_comparison(world, predicted, ids, out / 'registration_comparison.png')
    save_world_frame_3d(world, camera, ids, out / 'world_frame_3d.png')
    save_top_view(world, camera, ids, out / 'top_view_enu.png')
    if evaluation.get('available'):
        save_top_view(world, camera, ids, out / 'evaluation_top_view.png', np.asarray(evaluation['reference_enu']))
    working = Image.fromarray(rgb)
    working.thumbnail((2048, 2048))
    fig, ax = plt.subplots(figsize=(12, 9))
    ax.imshow(working)
    for line, good in zip(vertical.get('segments_working_px', []), vertical.get('inlier_mask', [])):
        ax.plot([line[0], line[2]], [line[1], line[3]], color='lime' if good else 'red', linewidth=1)
    ax.set_title('AUTOMATIC full-frame line detection; no manual building regions')
    ax.axis('off')
    fig.tight_layout(); fig.savefig(out / 'automatic_verticals.png', dpi=160); plt.close(fig)


class _ImageSize:
    """Size-only stand-in for the decoded PIL image after `rgb` has been extracted."""
    __slots__ = ('size', 'width', 'height')
    def __init__(self, size): self.size = tuple(size); self.width, self.height = self.size


def run(args,cpu_session=None):
    openvino_runtime_dir=getattr(args,'openvino_runtime_dir',None)
    openvino_full_tokens=bool(getattr(args,'experimental_openvino_full_tokens',False))
    if openvino_full_tokens and (getattr(args,'experimental_late_token_pool',False) or openvino_runtime_dir is None):
        raise ValueError('Full-token OpenVINO cannot pool tokens and requires its runtime')
    if openvino_runtime_dir is not None and (cpu_session is None or not (
            getattr(args,'experimental_late_token_pool',False) or openvino_full_tokens)):
        raise ValueError('Experimental grouped backend requires resident batch mode and an explicit token variant')
    started_run=time.perf_counter()
    timing={}
    depth_mode = getattr(args, 'depth_views', 'all_five')
    view_names = VIEW_NAMES[:1] if depth_mode == 'original' else (VIEW_NAMES[:2] if depth_mode == 'original_flip' else VIEW_NAMES)
    config_path = args.config.resolve()
    config = read(config_path)
    image_path = args.image.resolve() if args.image else config_path.parent / config['image']
    if not image_path.is_file(): raise FileNotFoundError('Input image missing: ' + str(image_path))
    with Image.open(image_path) as original:
        orientation = original.getexif().get(274, 1)
        if orientation not in (None, 1) and config.get('pixel_coordinate_system') != 'exif_oriented':
            raise ValueError('EXIF rotation present: declare pixel_coordinate_system=exif_oriented or supply an unrotated image')
        oriented = ImageOps.exif_transpose(original)
        # 18/11/2026 RAM: convert('RGB') of an RGB image only makes a pixel-identical copy, so it is
        # skipped; afterwards only `rgb` is kept (the PIL copies were used for their size only).
        image = oriented if oriented.mode == 'RGB' else oriented.convert('RGB')
        rgb = np.asarray(image)
        exif = original.getexif()
        focal35 = exif.get_ifd(34665).get(41989) if 34665 in exif else None
        exif_focal = float(focal35 * np.hypot(*image.size) / np.hypot(36, 24)) if focal35 else None
        image = _ImageSize(image.size); del oriented
    del original
    landmarks = normalize_landmarks(config, image.size)
    pixel_uv = np.array([[x['pixel']['u'], x['pixel']['v']] for x in landmarks])
    world, frame = geometry(landmarks)
    valid = validate_world_geometry(world)
    if valid.status == 'DEGENERATE_COLLINEAR': raise ValueError('Collinear GPS landmarks: no observable 3D pose')
    if not args.checkpoint.is_file(): raise FileNotFoundError('Depth Pro checkpoint missing: ' + str(args.checkpoint))
    out = args.outputs.resolve() if args.outputs else ROOT / 'outputs/autonomous' / datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True, exist_ok=False)
    image_hash, checkpoint_hash = digest(image_path), digest(args.checkpoint)
    source_hashes = {name: digest(ROOT / name) for name in SOURCE_FILES}
    protocol = {'version': AutonomousProtocol().version, 'geometry': asdict(AutonomousProtocol()),
        'pose_acceptance':asdict(PoseAcceptanceProtocol()),
        'input_ground_plane_consistency':ground_landmark_side_check(pixel_uv,world),
        'automatic_vertical': asdict(AutomaticVerticalProtocol()), 'focal': asdict(AccuracyProtocol()),
        'image_sha256': image_hash, 'checkpoint_sha256': checkpoint_hash, 'config_sha256': digest(config_path),
        'source_sha256': source_hashes, 'resolution': list(image.size), 'landmarks': landmarks,
        'EXIF_focal_px': exif_focal, 'manual_ROIs_allowed': False, 'reference_in_solver': False,
        'input_image': str(image_path), 'input_config': str(config_path),
        'geometry_acceleration':bool(getattr(args,'accelerate_geometry',False)),
        'depth_views': list(view_names),
        'cpu_runtime_options': {'fast_load': bool(getattr(args, 'cpu_fast_load', False)),
                                'stream_weights': bool(getattr(args, 'cpu_stream_load', False)),
                                'threads': getattr(args, 'cpu_threads', None),
                                'patch_batch_size': getattr(args, 'cpu_patch_batch_size', None),
                                'channels_last': bool(getattr(args, 'cpu_channels_last', False))},
        'save_depth_cache': not bool(getattr(args, 'no_depth_cache', False)),
        'cpu_fast_preset': bool(getattr(args, 'cpu_fast', False)),
        'landmark_sparse_mode':bool(getattr(args,'landmark_sparse',False)),
        'local_landmark_decoder':bool(getattr(args,'landmark_local_decoder',False)),
        'multiscale_landmark_patches':bool(getattr(args,'landmark_multiscale',False)),
        'landmark_query_support':bool(getattr(args,'landmark_query_support',False)),
        'persistent_cpu_session':cpu_session is not None,
        'experimental_late_token_pool':bool(getattr(args,'experimental_late_token_pool',False)),
        'experimental_openvino_grouped_stages':openvino_runtime_dir is not None,
        'experimental_openvino_full_tokens':openvino_full_tokens,
        'openvino_backend_variant':('full_tokens' if openvino_full_tokens else 'late_pool') if openvino_runtime_dir is not None else None,
        'approximate_neural_inference':bool(getattr(args,'experimental_late_token_pool',False)),
        'depth_output_domain':('certified_geometry_and_original_quality_query_support_only' if getattr(args,'landmark_query_support',False)
                               else 'three_requested_landmark_supports_only' if getattr(args,'landmark_local_decoder',False)
                               else 'certified_landmark_support_only' if getattr(args,'landmark_sparse',False) else 'dense_image'),
        'single_view_only': len(view_names) == 1,
        'single_view_uncertainty_rule': 'Existing upper depth prior and at least 5% log-depth simulated noise; not empirically calibrated.' if len(view_names) == 1 else None,
        'same_solver_objective_samples_and_gates':len(view_names) > 1,
        'same_original_scale_and_registration_solvers':True,
        'view_count_changes_uncertainty_sample_pool': len(view_names) != len(VIEW_NAMES)}
    save(out / 'protocol_before_inference.json', protocol)
    # Remove the complete JSON from the geometry scope. Only normalized landmarks remain.
    del config
    print('AUTONOMOUS: image + JSON only; no manual ROIs', flush=True)
    stage=time.perf_counter()
    if args.depth_cache:
        maps, metadata, cache_info = import_cache(args.depth_cache, image_hash, checkpoint_hash, image.size, view_names)
    else:
        maps, metadata, cache_info = infer(rgb, args.checkpoint.resolve(), args.depth_pro_repo.resolve(), args.device, out, image_hash, checkpoint_hash, view_names,
            fast_cpu_load=getattr(args, 'cpu_fast_load', False), cpu_threads=getattr(args, 'cpu_threads', None),
            cpu_channels_last=getattr(args, 'cpu_channels_last', False), write_depth_cache=not getattr(args, 'no_depth_cache', False),
            cpu_patch_batch_size=getattr(args, 'cpu_patch_batch_size', None),
            sparse_landmark_pixels=pixel_uv if getattr(args,'landmark_sparse',False) else None,
            local_landmark_decoder=bool(getattr(args,'landmark_local_decoder',False)),
            multiscale_landmark_patches=bool(getattr(args,'landmark_multiscale',False)),
            cpu_stream_load=bool(getattr(args,'cpu_stream_load',False)),
            landmark_query_support=bool(getattr(args,'landmark_query_support',False)),
            cpu_session=cpu_session,
            late_token_pool=bool(getattr(args,'experimental_late_token_pool',False)),
            openvino_runtime_dir=openvino_runtime_dir,openvino_full_tokens=openvino_full_tokens)
    save(out / 'depth_cache_provenance.json', cache_info)
    timing['depth_inference_or_cache_seconds']=time.perf_counter()-stage
    timing['neural_inference_rerun']=not bool(args.depth_cache)
    focal = metadata['original']['focal_predicted_px']
    stage=time.perf_counter()
    vertical = automatic_vertical(rgb, exif_focal or focal)
    save(out / 'automatic_vertical.json', vertical)
    print('AUTOMATIC VERTICAL:', vertical['accepted'], vertical['rejection_reasons'], flush=True)
    timing['automatic_vertical_seconds']=time.perf_counter()-stage
    backend=None
    if getattr(args,'accelerate_geometry',False):
        from thu_vien.geometry_acceleration import BatchedGeometry
        backend=BatchedGeometry(((image.width-1)/2,(image.height-1)/2),world)
    stage=time.perf_counter()
    geometry_maps=maps
    if getattr(args,'landmark_query_support',False):
        from thu_vien.depth_pro_query_support import required_depth_support,CertifiedQueryDepth,query_sampling_protocol
        query_support=required_depth_support(pixel_uv,image.size,
            protocol=query_sampling_protocol(len(view_names)),physical_views=len(view_names))
        geometry_maps=[CertifiedQueryDepth(d,query_support.valid) for d in maps]
    frozen = localize(geometry_maps, pixel_uv, landmarks, focal, ((image.width - 1) / 2, (image.height - 1) / 2),
                      vertical, exif_focal, progress=lambda message: print(message, flush=True),batch_backend=backend,
                      reuse_equivalent_sources=len(view_names) == 2, allow_single_view=len(view_names) == 1)
    if len(view_names) == 2:
        # The geometry routine retains an all_five alias for backward-compatible
        # two-view callers. Never report that alias as five independent views.
        if frozen['selected_label'] == 'joint_all_five':
            frozen['selected_label'] = 'joint_original_plus_flip'
            frozen['selected_result'] = frozen['candidates']['joint_original_plus_flip']
        frozen['all_five_label_note'] = 'In original_flip mode, all_five is only an internal alias of original_plus_flip.'
        frozen['depth_views_actually_used'] = list(view_names)
    timing['geometry_seconds']=time.perf_counter()-stage
    frozen['protocol_sha256'] = digest(out / 'protocol_before_inference.json')
    frozen['automatic_vertical_sha256'] = digest(out / 'automatic_vertical.json')
    save(out / 'selection_before_evaluation.json', frozen)
    selection_hash = digest(out / 'selection_before_evaluation.json')
    print('SELECTION FROZEN:', frozen['selected_label'], flush=True)
    selected = frozen['selected_result']
    pose_quality=frozen.get('pose_quality') or assess_pose(pixel_uv,world,selected,vertical,selected['focal_px'],
        ((image.width-1)/2,(image.height-1)/2))
    pose_accepted=bool(frozen.get('pose_accepted',pose_quality['accepted']))
    if digest(config_path) != protocol['config_sha256']: raise ValueError('Input JSON changed during run')
    evaluation = {'available': False, 'disabled_by_user': True} if args.skip_evaluation else post_evaluate(config_path, selected, frame)
    _, reproduction = solve_geometry(selected['focal_px'], pixel_uv, np.asarray(selected['axial_depths_m']),
                                    ((image.width - 1) / 2, (image.height - 1) / 2), world)
    verification = {'source_files_unchanged': all(digest(ROOT / name) == value for name, value in source_hashes.items()),
        'input_image_unchanged': digest(image_path) == image_hash,
        'pose_reproduces': bool(np.max(np.abs(reproduction.translation - selected['registration']['translation_enu'])) < 1e-10),
        'manual_regions_used': False, 'reference_used_in_solver': False,
        'selection_digest_matches': digest(out / 'selection_before_evaluation.json') == selection_hash}
    if getattr(args,'landmark_query_support',False):
        verification['certified_query_guard_used']=True
        verification['certified_query_read_calls']=[d.read_calls for d in geometry_maps]
    if not all(verification[x] for x in ('source_files_unchanged', 'input_image_unchanged', 'pose_reproduces', 'selection_digest_matches')):
        raise ValueError('Reproduction verification failed')
    qualities = quality(maps[0], landmarks)
    warnings = [x['id'] + ':' + q['classification'] for x, q in zip(landmarks, qualities) if q['classification'] != 'CLEAN']
    warnings.extend(q['landmark'] + ':EDGE_PADDED_DIAGNOSTIC' for q in qualities if q['diagnostic_edge_padding_used'])
    warnings.extend(pose_quality['rejection_reasons'])
    warnings.extend(pose_quality['warnings'])
    if exif_focal is None: warnings.append('NO_EXIF_FOCAL')
    if not vertical['accepted']: warnings.append('AUTOMATIC_VERTICAL_REJECTED_GEOMETRY_FALLBACK_USED')
    if len(view_names) == 1:
        warnings.append('SINGLE_VIEW_NO_AUGMENTATION_CONSISTENCY_CHECK')
    if getattr(args,'landmark_sparse',False):
        warnings.append('LANDMARK_SUPPORT_ONLY_NOT_A_DENSE_DEPTH_MAP')
    if getattr(args,'landmark_local_decoder',False):
        warnings.append('LOCAL_DECODER_VALID_ONLY_IN_THREE_REQUESTED_LANDMARK_SUPPORTS')
    if getattr(args,'landmark_multiscale',False):
        warnings.append('MULTISCALE_PATCHES_SKIPPED_ONLY_WITH_FORWARD_SUPPORT_CERTIFICATE')
    if getattr(args,'landmark_query_support',False):
        warnings.append('QUERY_SUPPORT_ONLY_UNREQUESTED_DEPTH_IS_NAN; ORIGINAL_QUALITY_PROFILES_RETAINED')
    if getattr(args,'experimental_late_token_pool',False):
        warnings.append('EXPERIMENTAL_APPROXIMATE_DEPTH; NOT_VALIDATED_FOR_PRODUCTION_OR_ABSOLUTE_ACCURACY')
        warnings.append('EXISTING_MONTE_CARLO_SENSITIVITY_DOES_NOT_MODEL_ADDITIONAL_TOKEN_POOLING_BIAS')
        for q in qualities:
            q['approximate_neural_depth']=True
            q['quality_caveat']='Pooling may smooth depth boundaries; a CLEAN label is not independent accuracy evidence.'
    if openvino_runtime_dir is not None:
        warnings.append('EXPERIMENTAL_CPU_BACKEND; EXTRA_COMPILE_AND_RAM_COST; TWO_DISCOVERY_IMAGES_ONLY; NO_EMBEDDED_OR_REALTIME_CLAIM')
    report = {'version': AutonomousProtocol().version, 'selected_label': frozen['selected_label'],
        'pose_accepted':pose_accepted,'pose_quality':pose_quality,
        'camera':selected['camera'] if pose_accepted else None,
        'diagnostic_camera':selected['camera'],
        'depth_views_actually_used':list(view_names),
        'selected_result': selected, 'raw_result': frozen['raw_result'], 'baseline_result': frozen['baseline_result'],
        'evaluation_only': evaluation, 'warnings': warnings, 'landmark_quality': qualities,
        'automatic_vertical_used': vertical['accepted'], 'manual_ROIs_used': False,
        'approximate_neural_inference':bool(getattr(args,'experimental_late_token_pool',False)),
        'verification': verification, 'selection_sha256': selection_hash,
        'status':pose_quality['status'] if pose_accepted else 'REJECTED_POSE',
        'limitations': ['Three fitting landmarks; no absolute accuracy guarantee.',
                       'Input pixel/GPS correspondences must be supplied by the user; no automatic tree-to-GPS matching.',
                       'Automatic line consensus may reject weak scenes or accept nonarchitectural verticals.',
                       'Fixed engineering priors, not independently measured calibration or depth uncertainties.',
                       'Cached runs measure geometry reproducibility, not neural inference speed.']}
    save(out / 'result.json', report)
    save(out / 'verification.json', verification)
    stage=time.perf_counter()
    if not getattr(args,'no_plots',False):
        plots(out, rgb, maps[0], landmarks, vertical, selected, evaluation)
    timing['plots_seconds']=time.perf_counter()-stage
    (out / 'SUMMARY.txt').write_text('\n'.join([
        'AUTONOMOUS CAMERA-ORIGIN v1', 'No human-selected building regions; same program for every image.',
        'Pose accepted: ' + str(pose_accepted), 'Status: '+report['status'],
        'Selected: ' + frozen['selected_label'],
        ('Camera ENU: ' if pose_accepted else 'REJECTED diagnostic ENU only: ') + str(selected['camera']['enu']),
        ('Camera GPS: ' if pose_accepted else 'REJECTED diagnostic GPS only: ') + str(selected['camera']['gps']),
        'Registration RMSE (m): ' + str(selected['registration']['rmse_m']),
        'Post-selection evaluation: ' + str(evaluation), 'Warnings: ' + str(warnings),
        'No guarantee that a new image reaches any target camera-reference error.']), encoding='utf-8')
    timing['total_run_seconds']=time.perf_counter()-started_run
    save(out/'timing.json',timing)
    print(json.dumps({'outputs': str(out),'pose_accepted':pose_accepted,'pose_quality':pose_quality,
        'camera': selected['camera'] if pose_accepted else None, 'RMSE_m': selected['registration']['rmse_m'],
        'timing':timing,
        'evaluation_only': evaluation, 'manual_ROIs_used': False}, indent=2), flush=True)
    return out


def main():
    if hasattr(sys.stdout, 'reconfigure'): sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--image', type=Path, help='Override the image filename in the JSON')
    parser.add_argument('--outputs', type=Path, help='New output directory; existing directories are never overwritten')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--checkpoint', type=Path, default=ROOT.parent / 'checkpoints/depth_pro.pt')
    parser.add_argument('--depth-pro-repo', type=Path, default=ROOT / 'third_party/ml-depth-pro')
    parser.add_argument('--depth-cache', type=Path, help='Optional verified neural cache; never imports previous poses or ROIs')
    parser.add_argument('--depth-views', choices=['all_five', 'original_flip', 'original'], default=None,
                        help='Apple Depth Pro views; original is an experimental single-inference mode with a broader fixed uncertainty prior')
    parser.add_argument('--cpu-fast', action='store_true',
                        help='Apple Depth Pro CPU preset: two views, fast load, up to 12 logical threads, no depth-cache export; explicit view/thread/storage options override preset defaults')
    parser.add_argument('--cpu-fast-load', action='store_true', help='Load exact Apple checkpoint through meta/mmap, preserving FP32 inference')
    parser.add_argument('--cpu-stream-load',action='store_true',help='Opt-in lower-load-peak sequential original-weight reader with FP32 inference and CRC checks; requires --cpu-fast')
    parser.add_argument('--cpu-threads', type=int, help='Explicit PyTorch CPU thread count; default uses the installed runtime setting')
    parser.add_argument('--cpu-patch-batch-size', type=int, help='Experimental lower-memory scheduling of all original encoder patches')
    parser.add_argument('--cpu-channels-last', action='store_true', help='Experimental channels-last memory layout, still the same FP32 network')
    parser.add_argument('--landmark-sparse',action='store_true',help='Opt-in experimental CPU sparse fine-patch inference; depth only valid around the three supplied landmarks, not a full map')
    parser.add_argument('--landmark-local-decoder',action='store_true',help='Opt-in original-weight local decoder/head/upsampling; requires --landmark-sparse, output only in three requested supports')
    parser.add_argument('--landmark-multiscale',action='store_true',help='Opt-in certified middle+fine patch selection; requires --landmark-sparse and --landmark-local-decoder, retaining full coarse/image/FOV context')
    parser.add_argument('--landmark-query-support',action='store_true',help='Opt-in faster depth support for every solver query and original quality profile; requires --landmark-multiscale, actual query reads are guarded')
    parser.add_argument('--experimental-late-token-pool',action='store_true',help='Research-only approximate fine-token pooling after block11; keeps both early feature hooks and original solver; requires --landmark-query-support; not production validated')
    parser.add_argument('--no-depth-cache', action='store_true', default=None, help='Skip compression/writing of reusable depth maps; still save pose, diagnostics and inference metadata')
    parser.add_argument('--keep-depth-cache', action='store_false', dest='no_depth_cache', default=None,
                        help='Retain reusable compressed depth maps, including when using --cpu-fast')
    parser.add_argument('--skip-evaluation', action='store_true', help='Do not access optional reference camera fields after selection')
    parser.add_argument('--accelerate-geometry',action='store_true',default=True,help='Default: batch the same trials; final pose uses original Huber/Kabsch')
    parser.add_argument('--reference-geometry',action='store_false',dest='accelerate_geometry',help='Use the original scalar/full-map geometry implementation for comparison')
    parser.add_argument('--no-plots',action='store_true',help='Skip optional figures, still save JSON and verification')
    args = parser.parse_args()
    if args.cpu_fast:
        if args.device == 'cuda':
            parser.error('--cpu-fast selects CPU; remove --device cuda')
        args.device = 'cpu'
        args.cpu_fast_load = True
        if args.depth_views is None:
            args.depth_views = 'original_flip'
        if args.cpu_threads is None:
            args.cpu_threads = min(os.cpu_count() or 1, 12)
        if args.no_depth_cache is None:
            args.no_depth_cache = True
    if args.depth_views is None:
        args.depth_views = 'all_five'
    if args.no_depth_cache is None:
        args.no_depth_cache = False
    if args.cpu_stream_load and not args.cpu_fast:
        parser.error('--cpu-stream-load requires --cpu-fast')
    if args.landmark_local_decoder and not args.landmark_sparse:
        parser.error('--landmark-local-decoder requires --landmark-sparse')
    if args.landmark_multiscale and not args.landmark_local_decoder:
        parser.error('--landmark-multiscale requires --landmark-local-decoder')
    if args.landmark_query_support and not args.landmark_multiscale:
        parser.error('--landmark-query-support requires --landmark-multiscale')
    if args.experimental_late_token_pool and not args.landmark_query_support:
        parser.error('--experimental-late-token-pool requires --landmark-query-support')
    if args.landmark_sparse:
        if not args.cpu_fast or args.depth_views not in ('original','original_flip') or args.depth_cache or not args.accelerate_geometry or not args.no_depth_cache or args.cpu_channels_last or args.cpu_patch_batch_size is not None:
            parser.error('--landmark-sparse requires --cpu-fast, original/original_flip, accelerated geometry, no imported/exported dense cache, default layout and no patch batching')
        args.no_plots=True
        print('Experimental sparse mode: skip dense depth plots; JSON/landmark diagnostics are still saved.',flush=True)
    try:
        run(args)
    except (ValueError, KeyError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, 'ERROR: ' + str(error) + '\n')


if __name__ == '__main__': main()

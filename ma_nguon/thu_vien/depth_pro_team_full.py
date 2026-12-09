"""Team Depth Pro CPU execution with the complete two-view query domain.

Uses the supplied team's loader, quantized operators, patch batching and exact
decoder dependency graph. Unlike its three scalar queries, this bridge computes
every real pixel needed by our unchanged quality, vertical-profile, fusion and
geometry sampling. No uncomputed pixels are filled with made-up features/depth.
"""
from pathlib import Path
import gc
import math
import time

import numpy as np

from .team_depth_pro_origin import TeamDepthProOriginRuntime
from .depth_pro_query_values import QueryValueMap


def query_box_coordinates(box, size, canonical=1536):
    """Same rounded source-coordinate construction as query_axial_depth."""
    import torch
    width, height = map(int, size)
    y = ((torch.arange(box.y0, box.y1, dtype=torch.float64)+.5)*float(np.float32(canonical/height))-.5).float().clamp(min=0)
    x = ((torch.arange(box.x0, box.x1, dtype=torch.float64)+.5)*float(np.float32(canonical/width))-.5).float().clamp(min=0)
    y0 = y.floor().long().clamp(max=canonical-1)
    x0 = x.floor().long().clamp(max=canonical-1)
    y1, x1 = (y0+1).clamp(max=canonical-1), (x0+1).clamp(max=canonical-1)
    rect = (int(y0.min()), int(y1.max())+1, int(x0.min()), int(x1.max())+1)
    return x, y, x0, x1, y0, y1, rect


def sample_evaluated_box(inverse, coordinates, inverse_scale):
    import torch
    x, y, x0, x1, y0, y1, rect = coordinates
    plane = inverse.squeeze(0).squeeze(0)*inverse_scale
    x0, x1, y0, y1 = x0-rect[2], x1-rect[2], y0-rect[0], y1-rect[0]
    wx, wy = x-x.floor(), y-y.floor()
    top = (1-wx)*plane[y0[:, None], x0[None, :]]+wx*plane[y0[:, None], x1[None, :]]
    bottom = (1-wx)*plane[y1[:, None], x0[None, :]]+wx*plane[y1[:, None], x1[None, :]]
    return torch.reciprocal(((1-wy[:, None])*top+wy[:, None]*bottom).clamp(min=1e-4, max=1e4))


def restore_query_order(evaluated_indices, values, original_indices, width, flipped):
    target = ((original_indices//width)*width+width-1-original_indices % width) if flipped else original_indices
    at = np.searchsorted(evaluated_indices, target)
    if np.any(at >= len(evaluated_indices)) or np.any(evaluated_indices[np.minimum(at, len(evaluated_indices)-1)] != target):
        raise ValueError('Some required original/flip query pixels were not computed')
    return np.asarray(values[at], dtype=np.float32)


def evaluate_team_support(runner, normalized_rgb, support, original_size, focal_px):
    """Extend the team's graph evaluator to our complete three query boxes."""
    import torch
    import torch.nn.functional as F
    import google_colab_v3 as core
    model = runner.model
    if normalized_rgb.device.type != 'cpu' or normalized_rgb.dtype != torch.float32 or torch.is_grad_enabled():
        raise ValueError('CPU FP32 public tensors in inference mode required')
    if int(model.img_size) != 1536 or model.encoder.out_size != 24:
        raise ValueError('Official Depth Pro spatial geometry required')
    root, leaves = core._depth_pro_spatial_graph(model)
    requests = []
    active = {34}
    for box in support.boxes:
        coordinate = query_box_coordinates(box, original_size)
        plan = {}
        root.plan(coordinate[-1], plan)
        requests.append((box, coordinate, plan))
        for name in ('latent0', 'latent1', 'high', 'middle'):
            node = leaves[name]
            if node in plan:
                active.update(core._patches_for_rect(plan[node], 3 if name == 'middle' else 5,
                    6 if name == 'middle' else 3, 25 if name == 'middle' else 0))
    patch_ids = sorted(active)
    encoder = model.encoder
    x = F.interpolate(normalized_rgb.unsqueeze(0), size=(1536, 1536), mode='bilinear', align_corners=False)
    pyramid = encoder._create_pyramid(x)
    selected = core.select_pyramid_patches(pyramid, patch_ids)
    with core._fp32_phase(encoder.patch_encoder, runner.lossless_half_storage):
        encoded = encoder.patch_encoder(selected)
    final = encoder.reshape_feature(encoded, 24, 24)
    latent0 = encoder.reshape_feature(encoder.backbone_highres_hook0, 24, 24)
    latent1 = encoder.reshape_feature(encoder.backbone_highres_hook1, 24, 24)
    positions = {patch_id: i for i, patch_id in enumerate(patch_ids)}
    low = final[positions[34]:positions[34]+1]
    with core._fp32_phase(encoder.image_encoder, runner.lossless_half_storage):
        global_feature = encoder.reshape_feature(encoder.image_encoder(pyramid[2]), 24, 24)
    global_feature = encoder.fuse_lowres(torch.cat((encoder.upsample2(low), encoder.upsample_lowres(global_feature)), dim=1))
    readers = {
        'latent0': lambda r: core._merge_region(latent0, positions, r, 5, 3),
        'latent1': lambda r: core._merge_region(latent1, positions, r, 5, 3),
        'high': lambda r: core._merge_region(final, positions, r, 5, 3),
        'middle': lambda r: core._merge_region(final, positions, r, 3, 6, 25),
        'global': lambda r: core._crop_region(global_feature, (0, 48, 0, 48), r),
    }
    native_width = normalized_rgb.shape[-1]
    native_focal = float(focal_px)*native_width/original_size[0]
    inverse_scale = native_width/torch.tensor(native_focal, dtype=torch.float32)
    indices, values = [], []
    for box, coordinate, plan in requests:
        inverse = root.evaluate(plan, {}, readers)
        sampled = sample_evaluated_box(inverse, coordinate, inverse_scale).numpy()
        rows = np.arange(box.y0, box.y1, dtype=np.int64)[:, None]*original_size[0]
        indices.append((rows+np.arange(box.x0, box.x1, dtype=np.int64)).reshape(-1))
        values.append(sampled.reshape(-1))
    ids, at = np.unique(np.concatenate(indices), return_index=True)
    values = np.concatenate(values)[at].astype(np.float32, copy=False)
    if not np.array_equal(ids, support.valid.indices) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Complete positive real depth evidence required for query domain')
    return ids, values, {'computed_patch_ids': patch_ids, 'patches_computed': len(patch_ids),
        'full_pyramid_patches': 35, 'full_attention_inside_selected_patches': True,
        'requested_query_count': len(ids), 'synthetic_feature_filling': False,
        'query_boxes_yxyx': [b.to_list() for b in support.boxes], 'canonical_shape_hw': [1536, 1536]}


class TeamFullPipelineRuntime:
    def __init__(self, checkpoint, team_package, threads=4, focal_px=6627.008, reference_size=(8192, 6144)):
        if not math.isfinite(focal_px) or focal_px <= 0 or len(reference_size) != 2 or min(reference_size) <= 0:
            raise ValueError('Positive focal and reference dimensions required')
        self.backend = TeamDepthProOriginRuntime(checkpoint, team_package, threads, 'fast_fc2')
        self.model = self.backend.runner.model
        self.checkpoint = Path(checkpoint).resolve()
        self.repository = Path(team_package).resolve()/'third_party/ml-depth-pro'
        self.focal_reference = float(focal_px)
        self.reference_size = tuple(reference_size)
        self.load_seconds = self.backend.metadata['load_seconds']
        self.threads = threads
        self.requests = 0
        self.source = None
        self.last_arrays = None

    def set_image(self, path, image_sha256):
        self.source = (Path(path).resolve(), str(image_sha256))

    def infer(self, rgb, checkpoint, repository, requested_device, out, image_hash, checkpoint_hash,
              view_names=('original', 'horizontal_flip'), **options):
        import torch
        import google_colab_v3 as core
        from run_autonomous import save
        from .depth_pro_compact_planning import compact_depth_support
        if (requested_device != 'cpu' or tuple(view_names) != ('original', 'horizontal_flip')
                or Path(checkpoint).resolve() != self.checkpoint or Path(repository).resolve() != self.repository):
            raise ValueError('Explicit CPU model and original/flip pair required')
        if self.source is None or self.source[1] != image_hash or checkpoint_hash != self.backend.metadata['checkpoint_sha256']:
            raise ValueError('Verified image/checkpoint binding required')
        if options.get('write_depth_cache', True) or not options.get('landmark_query_support'):
            raise ValueError('Query support without dense cache required')
        width, height = rgb.shape[1], rgb.shape[0]
        if not math.isclose(width/height, self.reference_size[0]/self.reference_size[1], rel_tol=1e-9):
            raise ValueError('Supplied focal scaling requires the reference aspect ratio')
        focal = self.focal_reference*width/self.reference_size[0]
        support = compact_depth_support(options['sparse_landmark_pixels'], (width, height), physical_views=2)
        self.requests += 1
        decode_start = time.perf_counter()
        decoded, _ = core._decode_depth_pro(self.source[0])
        decode_seconds = time.perf_counter()-decode_start
        maps, metadata = [], {}
        for name in view_names:
            started = time.perf_counter()
            flipped = name == 'horizontal_flip'
            current = support.flipped() if flipped else support
            image = np.ascontiguousarray(decoded[:, ::-1]) if flipped else decoded
            tensor = torch.from_numpy(image).permute(2, 0, 1).float()/255.
            tensor = (tensor-.5)/.5
            preprocess = time.perf_counter()-started+(decode_seconds if not flipped else 0.)
            neural_start = time.perf_counter()
            with torch.inference_mode():
                ids, values, plan = evaluate_team_support(self.backend.runner, tensor, current, (width, height), focal)
            values = restore_query_order(ids, values, support.valid.indices, width, flipped)
            maps.append(QueryValueMap((height, width), support.valid.indices, values))
            runtime = {'device': 'cpu', 'torch_version': torch.__version__, 'cpu_threads': self.threads,
                'patch_batch_size': 8, 'model_load_seconds': self.load_seconds if self.requests == 1 else 0.,
                'model_load_count': 1, 'image_request_in_session': self.requests, 'neural_results_reused': False,
                'precision': 'mixed_fp32_int8_dynamic_projections', 'approximate_neural_inference': True,
                'query_resampling_fp32_rounding_may_differ': True, 'camera_height_fixed': False,
                'fov_branch_executed': False, 'fov_branch_loaded': False,
                'supplied_focal_is_independent_calibration': False,
                'decoded_input_shape_hw': list(decoded.shape[:2]), 'quantization': self.backend.metadata['quantization'],
                'all_original_quality_queries_retained': True, 'full_two_view_pipeline': True,
                'checkpoint_sha256': checkpoint_hash}
            metadata[name] = {'focal_predicted_px': focal, 'reference_focal_px': focal,
                'focal_px_source': 'temporary_team_supplied_focal_not_independent_calibration',
                'focal_predicted_px_is_legacy_numeric_alias': True,
                'mapping': {'kind': name, 'original_shape': [height, width]},
                'device': 'cpu', 'runtime': runtime, 'preprocess_seconds': preprocess,
                'neural_and_query_seconds': time.perf_counter()-neural_start,
                'elapsed_seconds': time.perf_counter()-started+(decode_seconds if not flipped else 0.),
                'sparse_landmark_support': {'selected_patch_count': plan['patches_computed'],
                    'selected_patch_indices': plan['computed_patch_ids'], 'query_support': support.summary},
                'team_exact_dependency_plan': plan, 'tokens_per_selected_patch': 577, 'token_pooling': False,
                'depth_output_domain': 'complete_geometry_and_original_quality_query_support_only',
                'original_resolution_depth_allocated': False, 'query_values_bytes': values.nbytes}
            print(f'TEAM FULL {name}: {plan["patches_computed"]}/35 patches, {metadata[name]["elapsed_seconds"]:.3f}s', flush=True)
            del tensor, values
            for key in ('backbone_highres_hook0', 'backbone_highres_hook1'):
                if hasattr(self.model.encoder, key):
                    delattr(self.model.encoder, key)
            gc.collect()
        save(Path(out)/'inference_metadata.json', metadata)
        self.last_arrays = {'flat_indices': support.valid.indices.copy(),
            'original': maps[0].values.copy(), 'horizontal_flip': maps[1].values.copy()}
        return maps, metadata, {'inference_rerun': True, 'device': 'cpu', 'runtime': runtime,
                              'depth_cache_saved': False, 'map_sha256': {}}

    def close(self):
        self.last_arrays = None
        self.model = self.backend = None
        gc.collect()

"""Ablation only (03/12/2026): the official Apple Depth Pro (FP32, all 35 patches, all 24 image-encoder blocks)
behind the same query sampling and the same Camera-origin geometry/selection as the reduced INT8 network.

The runtime computes the full canonical inverse-depth map once per image (official forward at 1536 x 1536)
and reads each query box with the project's own sampling (query_box_coordinates + sample_evaluated_box),
i.e. the same resampling evaluate_team_support applies to its exact partial graph. Focal stays the supplied,
locked value; the FOV head is not built. The per-image map is reused for the sets (triples) of the same image
inside one session: this is an accuracy experiment, never a speed measurement.
"""
from pathlib import Path
from types import SimpleNamespace
import gc
import hashlib
import json
import sys
import time

import numpy as np

from .depth_pro_locked_single_view import LockedSingleRuntime, LockedSinglePipeline
from .depth_pro_team_full import query_box_coordinates, sample_evaluated_box


def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''): h.update(block)
    return h.hexdigest()


def load_official_fp32(checkpoint, repository):
    import torch
    sys.path.insert(0, str(Path(repository) / 'src'))
    import depth_pro
    from dataclasses import replace
    from depth_pro.depth_pro import DEFAULT_MONODEPTH_CONFIG_DICT
    config = replace(DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=None, use_fov_head=False)
    model, _ = depth_pro.create_model_and_transforms(config=config, device=torch.device('cpu'), precision=torch.float32)
    state = torch.load(str(checkpoint), map_location='cpu', weights_only=True)
    dropped = sorted(k for k in state if k.startswith('fov.'))
    state = {k: v for k, v in state.items() if not k.startswith('fov.')}
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f'Official checkpoint did not load completely: missing={missing[:5]} unexpected={unexpected[:5]}')
    model = model.to(dtype=torch.float32).eval()
    if int(model.img_size) != 1536 or model.encoder.out_size != 24:
        raise ValueError('Official Depth Pro spatial geometry required')
    return model, {'fov_tensors_not_loaded': len(dropped)}


class FullCanonicalMap:
    """Official full forward -> canonical inverse depth (1, 1, 1536, 1536), cached per image hash."""
    def __init__(self, model):
        self.model = model; self.cache = {}; self.forwards = 0; self.forward_seconds = []

    def get(self, image_hash, normalized_rgb):
        import torch, torch.nn.functional as F
        if image_hash not in self.cache:
            self.cache.clear(); gc.collect()
            started = time.perf_counter()
            with torch.inference_mode():
                x = F.interpolate(normalized_rgb.unsqueeze(0), size=(1536, 1536), mode='bilinear', align_corners=False)
                inverse, _ = self.model(x)
            self.forward_seconds.append(time.perf_counter() - started); self.forwards += 1
            self.cache[image_hash] = inverse.detach().float()
            del x; gc.collect()
        return self.cache[image_hash]


def sample_support(canonical, support, original_size, native_width, focal_px):
    import torch
    native_focal = float(focal_px) * native_width / original_size[0]
    inverse_scale = native_width / torch.tensor(native_focal, dtype=torch.float32)
    indices, values = [], []
    for box in support.boxes:
        coordinate = query_box_coordinates(box, original_size)
        r = coordinate[-1]
        sampled = sample_evaluated_box(canonical[..., r[0]:r[1], r[2]:r[3]], coordinate, inverse_scale).numpy()
        rows = np.arange(box.y0, box.y1, dtype=np.int64)[:, None] * original_size[0]
        indices.append((rows + np.arange(box.x0, box.x1, dtype=np.int64)).reshape(-1)); values.append(sampled.reshape(-1))
    ids, at = np.unique(np.concatenate(indices), return_index=True)
    values = np.concatenate(values)[at].astype(np.float32, copy=False)
    if not np.array_equal(ids, support.valid.indices) or not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError('Complete positive depth evidence required for the query domain')
    return ids, values


class FullFP32Runtime(LockedSingleRuntime):
    def __init__(self, checkpoint, repository, threads, focal_px, reference_size):
        started = time.perf_counter()
        from .depth_pro_fast_cut import load_depth_only_core, COMPACT_BACKEND
        load_depth_only_core(COMPACT_BACKEND)  # same verified core (image decode) as the reduced INT8 runs
        self.checkpoint = Path(checkpoint).resolve(); self.repository = Path(repository).resolve()
        model, info = load_official_fp32(self.checkpoint, self.repository)
        self.model = model; self.map = FullCanonicalMap(model)
        self.backend = SimpleNamespace(runner=SimpleNamespace(model=model, lossless_half_storage=False),
            metadata={'checkpoint_sha256': _sha256(self.checkpoint), 'quantization': None,
                      'load_seconds': time.perf_counter() - started, **info})
        self.load_seconds = self.backend.metadata['load_seconds']
        self.focal_reference = float(focal_px); self.reference_size = tuple(reference_size)
        self.threads = threads; self.requests = 0; self.source = None; self.last_arrays = None


def _evaluate_full(runner, normalized_rgb, support, original_size, focal_px, *, owner):
    ids, values = sample_support(owner.map.get(owner.source[1], normalized_rgb), support, original_size,
                                 normalized_rgb.shape[-1], focal_px)
    return ids, values, {'computed_patch_ids': list(range(35)), 'patches_computed': 35, 'full_pyramid_patches': 35,
                         'full_attention_inside_selected_patches': True, 'official_full_fp32_forward': True,
                         'canonical_map_reused_within_image': owner.map.forwards < owner.requests}


def _infer(self, rgb, checkpoint, repository, requested_device, out, image_hash, checkpoint_hash,
           view_names=('original',), **options):
    """LockedSingleRuntime.infer with the depth evaluator swapped for the official full FP32 map."""
    from . import depth_pro_locked_single_view as single
    original = single.evaluate_team_support
    single.evaluate_team_support = lambda runner, t, s, size, f: _evaluate_full(runner, t, s, size, f, owner=self)
    try:
        result = LockedSingleRuntime.infer(self, rgb, checkpoint, repository, requested_device, out, image_hash,
                                           checkpoint_hash, view_names, **options)
    finally:
        single.evaluate_team_support = original
    path = Path(out) / 'inference_metadata.json'
    meta = json.loads(path.read_text(encoding='utf-8'))
    for row in meta.values():
        row['runtime'].update(precision='fp32_official_full_depth_pro', approximate_neural_inference=False,
                              quantization=None, prequantized_checkpoint=False, ablation_full_depth_pro=True,
                              canonical_map_forwards_so_far=self.map.forwards)
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding='utf-8')
    return result


FullFP32Runtime.infer = _infer


class FullFP32Pipeline(LockedSinglePipeline):
    def __init__(self, checkpoint, repository, threads, focal_px, reference_size):
        import run_autonomous as app
        from .verified_checkpoint_session import VerifiedCheckpointSession
        self.original_digest = app.digest; self.checkpoint = Path(checkpoint).resolve()
        self.guard = VerifiedCheckpointSession(self.checkpoint, self.original_digest)
        self.runtime = FullFP32Runtime(self.checkpoint, repository, threads, focal_px, reference_size)
        self.threads = threads; self.focal_px = float(focal_px); self.reference_size = tuple(reference_size)
        self.closed = False; self.audit = None

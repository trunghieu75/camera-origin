#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Real-checkpoint localization with externally supplied camera intrinsics.

Only trained checkpoints produce depth. No image-name profiles, result replay,
random substitute networks, synthetic feature filling, or ground-truth feedback.
FP32 is the reference; optional INT8 applies only to explicitly selected patch
MLP Linear layers. Ground truth is read only after solving.

Install: numpy pillow torch>=2.2 torchvision transformers>=4.57 safetensors
For Depth Pro also install timm and pillow-heif and the official ml-depth-pro
package, or pass its repository to --depth-pro-repo. All weights load offline.
Use a 64-bit OS on Pi 5. No Pi FPS or global 2 m accuracy guarantee is assumed.
"""
from __future__ import annotations

import os

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "4")

from dataclasses import dataclass, replace
from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
from pathlib import Path
import platform
import sys
import time
import types
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageOps

try:  # HEIC/HEIF phone photos: read_inputs opens the image before depth_pro registers this
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

VERSION = "3.1-fixed-intrinsics"
WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_EP2 = (WGS84_A**2 - WGS84_B**2) / WGS84_B**2
_ANGLES_72 = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
_UNIT_CIRCLE_72 = np.stack([np.cos(_ANGLES_72), np.sin(_ANGLES_72)], axis=1)


@dataclass
class LandmarkData:
    id: str
    description: str
    pixel_uv: Tuple[float, float]
    gps: Tuple[float, float, float]
    enu: Optional[np.ndarray] = None
    depth_m: float = 0.0
    d3d_raw_m: float = 0.0
    d3d_calib_m: float = 0.0
    r_ground_m: float = 0.0
    wnls_weight: float = 1.0


def write_json(path: Union[str, Path], value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def sha256_file(path: Union[str, Path]) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def locate_file(name: Union[str, Path], directories: List[Path]) -> Path:
    target = Path(name).expanduser()
    candidates = [target] if target.is_absolute() else [d / target for d in directories]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    # Existing configurations use spaces while some image files use underscores.
    for directory in directories:
        matches = {(directory / variant).resolve()
                   for variant in (target.name.replace(" ", "_"), target.name.replace("_", " "))
                   if (directory / variant).is_file()}
        if len(matches) == 1:
            return matches.pop()
        if len(matches) > 1:
            raise FileNotFoundError(f"Ambiguous image spelling in {directory}: {name}")
    raise FileNotFoundError(f"Missing or ambiguous file: {name}")


def _orient_pixel(u: float, v: float, size: Tuple[int, int], orientation: int):
    w, h = size
    if orientation == 2: return w - 1.0 - u, v
    if orientation == 3: return w - 1.0 - u, h - 1.0 - v
    if orientation == 4: return u, h - 1.0 - v
    if orientation == 5: return v, u
    if orientation == 6: return h - 1.0 - v, u
    if orientation == 7: return h - 1.0 - v, w - 1.0 - u
    if orientation == 8: return v, w - 1.0 - u
    return u, v


def read_inputs(config_path, image_override=None, height_override=None):
    """Validate physical inputs. Do not inspect or use ground truth here."""
    base = Path(__file__).resolve().parent
    config = locate_file(config_path, [Path.cwd(), base, base / "config_input",
                                       base.parent, base.parent / "config_input",
                                       base.parent / "config", base.parent / "new config",
                                       base.parent.parent / "config", base.parent.parent / "new config"])
    data = json.loads(config.read_text(encoding="utf-8-sig"))
    image_name = image_override or data.get("image") or data.get("image_path")
    if not image_name:
        raise ValueError("Configuration must contain an image path")
    image_path = locate_file(image_name, [config.parent, base / "config_input",
                                         base.parent / "config_input", Path.cwd()])
    height = height_override if height_override is not None else data.get("camera_height_m", data.get("camera_height"))
    if height is None or isinstance(height, bool) or not np.isfinite(float(height)) or float(height) <= 0:
        raise ValueError("Provide measured camera_height_m or --height; ground-truth height is never an input")
    raw = data.get("landmarks", [])
    if len(raw) != 3:
        raise ValueError("Exactly three measured landmarks are required")
    with Image.open(image_path) as im:
        raw_size = im.size
        orientation = int(im.getexif().get(274, 1) or 1)
    size = raw_size[::-1] if orientation in (5, 6, 7, 8) else raw_size
    landmarks = []
    coordinate_space = data.get("pixel_coordinate_space", "oriented")
    if coordinate_space not in ("raw", "oriented"):
        raise ValueError("pixel_coordinate_space must be raw or oriented")
    reference_size = data.get("pixel_reference_size_wh")
    for index, item in enumerate(raw):
        pixel, gps = item.get("pixel"), item.get("gps")
        if pixel is None or gps is None:
            raise ValueError(f"Landmark {item.get('id', index)}: missing 'pixel' or 'gps'")
        try:
            if isinstance(pixel, dict):
                uv = (float(pixel.get("u", pixel.get("x"))), float(pixel.get("v", pixel.get("y"))))
            else:
                uv = tuple(float(v) for v in pixel)
        except (TypeError, ValueError):
            raise ValueError(f"Landmark {item.get('id', index)}: malformed pixel {pixel!r}") from None
        if len(uv) != 2:
            raise ValueError("Each pixel must have two coordinates")
        if reference_size is not None:
            reference = tuple(float(v) for v in reference_size)
            if len(reference) != 2 or min(reference) <= 0:
                raise ValueError("Invalid pixel_reference_size_wh")
            target = raw_size if coordinate_space == "raw" else size
            uv = (uv[0] * target[0] / reference[0], uv[1] * target[1] / reference[1])
        if coordinate_space == "raw":
            uv = _orient_pixel(*uv, raw_size, orientation)
        if isinstance(gps, dict):
            gps = (gps.get("latitude", gps.get("lat")), gps.get("longitude", gps.get("lon")),
                   gps.get("height", gps.get("alt", 0.0)))
        if len(gps) == 2:
            gps = (*gps, 0.0)
        if len(gps) == 3 and gps[2] is None:  # missing landmark altitude is 0 by convention
            gps = (gps[0], gps[1], 0.0)
        try:
            gps = tuple(float(v) for v in gps)
        except (TypeError, ValueError):
            raise ValueError(f"Landmark {item.get('id', index)}: malformed gps {item.get('gps')!r}") from None
        if len(gps) != 3 or not np.isfinite([*uv, *gps]).all():
            raise ValueError("Nonfinite or malformed landmark")
        if not (0 <= uv[0] < size[0] and 0 <= uv[1] < size[1]):
            raise ValueError("Pixel outside oriented image; declare pixel_reference_size_wh explicitly if resized")
        if not (-90 <= gps[0] <= 90 and -180 <= gps[1] <= 180):
            raise ValueError("Invalid landmark GPS")
        landmarks.append(LandmarkData(str(item.get("id", index)), str(item.get("description", "")), uv, gps))
    if len({v.id for v in landmarks}) != 3:
        raise ValueError("Duplicate landmark IDs")
    # Coincident landmarks make the cosine-law scale meaningless (errors of 50-80 m, no warning).
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = landmarks[i], landmarks[j]
            if math.hypot(a.pixel_uv[0] - b.pixel_uv[0], a.pixel_uv[1] - b.pixel_uv[1]) < 5.0:
                raise ValueError(f"Landmarks {a.id} and {b.id} are less than 5 px apart in the image")
            if float(np.linalg.norm(wgs84_to_enu(b.gps, a.gps))) < 0.5:
                raise ValueError(f"Landmarks {a.id} and {b.id} are less than 0.5 m apart in GPS")
    return config, image_path, data, landmarks, size, float(height), orientation


def focal_from_35mm(focal_35mm: float, size: Tuple[int, int]) -> float:
    if not np.isfinite(focal_35mm) or focal_35mm <= 0:
        raise ValueError("Focal length must be finite and positive")
    return float(focal_35mm) * math.hypot(*size) / math.hypot(36.0, 24.0)


def measured_focal(image_path, size, config, focal_px=None, focal_35mm=None):
    """Metadata/calibration only. No learned-focal fallback or assumed lens."""
    value = focal_px if focal_px is not None else config.get("camera_focal_px")
    if value is not None:
        value = float(value)
        if not np.isfinite(value) or value <= 0:
            raise ValueError("Invalid camera_focal_px")
        return value, "explicit_pixel_calibration"
    value = focal_35mm if focal_35mm is not None else config.get("camera_focal_35mm_equiv")
    if value is not None:
        return focal_from_35mm(float(value), size), "explicit_35mm_calibration"
    with Image.open(image_path) as im:
        exif = im.getexif()
        value = exif.get_ifd(0x8769).get(41989, exif.get(41989))
    if value is not None and float(value) > 0:
        return focal_from_35mm(float(value), size), "exif_35mm"
    raise ValueError("No calibrated focal length/EXIF: supply --focal-px or --focal-35mm; no assumed lens is used")


def sample_resized_depth(depth, pixels_uv, image_size, patch_size=7):
    """Sample the exact half-pixel bilinear resize at the requested neighborhoods.

    Matches resize(align_corners=False) followed by median of valid pixels;
    materializes at most 3*patch_size**2 values rather than an 8K depth map.
    The model still sees the full image and runs every encoder token.
    """
    import torch
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("patch_size must be positive and odd")
    depth = depth.detach().float().squeeze()
    if depth.ndim != 2:
        raise ValueError("Expected one two-dimensional depth map")
    h, w = depth.shape
    ow, oh = image_size
    radius = patch_size // 2
    samples = []
    for u, v in pixels_uv:
        cx, cy = int(round(float(u))), int(round(float(v)))
        xs = torch.arange(max(0, cx-radius), min(ow, cx+radius+1), device=depth.device, dtype=torch.float32)
        ys = torch.arange(max(0, cy-radius), min(oh, cy+radius+1), device=depth.device, dtype=torch.float32)
        xx = ((xs + 0.5) * (w / ow) - 0.5).clamp(min=0)
        yy = ((ys + 0.5) * (h / oh) - 0.5).clamp(min=0)
        x0, y0 = xx.long(), yy.long()
        x1, y1 = (x0+1).clamp(max=w-1), (y0+1).clamp(max=h-1)
        wx, wy = xx - x0, yy - y0
        top = depth[y0[:, None], x0[None, :]] * (1-wx) + depth[y0[:, None], x1[None, :]] * wx
        bottom = depth[y1[:, None], x0[None, :]] * (1-wx) + depth[y1[:, None], x1[None, :]] * wx
        patch = ((1-wy[:, None])*top + wy[:, None]*bottom).cpu().numpy()
        valid = patch[np.isfinite(patch) & (patch > 0)]
        if not valid.size:
            raise ValueError("No valid predicted depth at a landmark")
        samples.append(float(np.median(valid)))
    return samples


def sample_native_depth(depth, pixels_uv, image_size, patch_size=7):
    """Preserve V2's Depth Pro native-map sampling footprint."""
    dh, dw = depth.shape
    native_pixels = [(round((u+.5)*dw/image_size[0]-.5), round((v+.5)*dh/image_size[1]-.5)) for u,v in pixels_uv]
    return sample_resized_depth(depth, native_pixels, (dw, dh), patch_size)


def peak_rss_mib():
    if sys.platform == "win32":
        try:
            import psutil
            info = psutil.Process().memory_info()
            return float(getattr(info, "peak_wset", info.rss)) / 2**20
        except ImportError:
            return None
    import resource
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2**20 if sys.platform == "darwin" else 1024)


def memory_metrics():
    result = {"peak_rss_mib": peak_rss_mib()}
    if sys.platform == "win32":
        try:
            import psutil
            info = psutil.Process().memory_info()
            result["private_commit_mib"] = info.private / 2**20
            result["peak_private_commit_mib"] = info.peak_pagefile / 2**20
        except ImportError:
            pass
    elif Path("/proc/self/status").is_file():
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmSwap:"):
                result["current_swap_mib"] = float(line.split()[1]) / 1024
    return result


class DepthRunner:
    """One loaded, strictly validated trained model; reuse across frames/batches."""
    def __init__(self, backbone="depth_anything_v2", checkpoint=None, device="cpu",
                 threads=4, patch_batch=4, depth_pro_repo=None, attention="auto", conv_tile=128,
                 depth_pro_full=False, low_memory_weights=True, skip_fov=True,
                 patch_mlp_precision="fp32", quant_backend="auto", int8_mlp_scope="fc1",
                 patch_execution="reference", extra_int8="none",
                 patch_fc2_int8_blocks=(), int8_fc2_chunk_rows=0,
                 fc2_float_kernel="dense", image_int8_projections=(),
                 token_merge_ratio=0.0, token_merge_start_block=0, token_merge_protect_radius=2,
                 patch_policy=None, image_skip_blocks=(), f_opts=None):
        # Agent F exact speed-ups (round2/F_overhead): same arithmetic, less overhead. Off by default.
        self.f_opts = dict(f_opts or {})
        unknown = set(self.f_opts) - {"lean_io", "chunk_pool", "roi_global"}
        if unknown:
            raise ValueError(f"Unknown F options: {sorted(unknown)}")
        self.patch_policy = patch_policy
        self.image_skip_blocks = tuple(sorted(set(int(i) for i in image_skip_blocks)))
        if any(i < 0 or i > 23 for i in self.image_skip_blocks) or (self.image_skip_blocks and backbone != "depth_pro"):
            raise ValueError("Image-encoder skipped blocks must be Depth Pro block indices 0..23")
        self.research_capture = self.research_replay = None   # offline-experiment hooks, unused in production
        if backbone not in ("depth_anything_v2", "depth_pro"):
            raise ValueError("Unsupported backbone")
        if threads < 1 or patch_batch < 1 or conv_tile < 0 or attention not in ("auto", "sdpa", "eager"):
            raise ValueError("Invalid runtime options")
        # Match each reference implementation: timm uses fused SDPA, while the
        # Transformers Depth Anything reference backbone uses eager attention.
        if attention == "auto":
            attention = "sdpa" if backbone == "depth_pro" else "eager"
        self.backbone, self.device_name = backbone, device
        self.threads, self.patch_batch, self.attention = threads, patch_batch, attention
        self.conv_tile = conv_tile
        self.depth_pro_full = depth_pro_full
        self.low_memory_weights = low_memory_weights
        self.skip_fov = bool(skip_fov)
        if patch_mlp_precision not in ("fp32", "int8"):
            raise ValueError("patch_mlp_precision must be fp32 or int8")
        if quant_backend not in ("auto", "x86", "fbgemm", "onednn", "qnnpack"):
            raise ValueError("Unsupported quantized backend")
        if patch_mlp_precision == "int8" and (backbone != "depth_pro" or device != "cpu"):
            raise ValueError("INT8 patch MLP is implemented for Depth Pro CPU only")
        self.patch_mlp_precision = patch_mlp_precision
        self.quant_backend = quant_backend
        if int8_mlp_scope not in ("both", "fc1", "fc2"):
            raise ValueError("int8_mlp_scope must be both, fc1 or fc2")
        self.int8_mlp_scope = int8_mlp_scope
        if extra_int8 not in ("none", "patch_qkv", "image_fc1", "patch_qkv_image_fc1", "patch_qkv_proj_image_fc1"):
            raise ValueError("Unsupported extra INT8 experiment")
        if extra_int8 != "none" and (backbone != "depth_pro" or device != "cpu" or patch_mlp_precision != "int8"):
            raise ValueError("Extra INT8 experiments require CPU Depth Pro with INT8 patch MLP")
        self.extra_int8 = extra_int8
        image_projections = tuple(image_int8_projections)
        if len(set(image_projections)) != len(image_projections) or any(name not in ("qkv", "proj", "fc2") for name in image_projections):
            raise ValueError("Image INT8 projections must be unique qkv, proj or fc2 names")
        if image_projections and (backbone != "depth_pro" or device != "cpu" or patch_mlp_precision != "int8"):
            raise ValueError("Image projection experiments require CPU Depth Pro INT8")
        self.image_int8_projections = image_projections
        # Architectural block indices are a single caller-supplied policy for
        # all frames. No image metadata or evaluation targets select precision.
        blocks = tuple(patch_fc2_int8_blocks)
        if any(type(index) is not int or index < 0 for index in blocks) or len(set(blocks)) != len(blocks):
            raise ValueError("FC2 block indices must be unique nonnegative integers")
        if type(int8_fc2_chunk_rows) is not int or int8_fc2_chunk_rows < 0:
            raise ValueError("FC2 activation chunk rows must be a nonnegative integer")
        if (blocks or int8_fc2_chunk_rows) and (backbone != "depth_pro" or device != "cpu" or patch_mlp_precision != "int8"):
            raise ValueError("FC2 experiments require CPU Depth Pro INT8")
        if blocks and int8_mlp_scope != "fc1":
            raise ValueError("Explicit FC2 blocks require base MLP scope fc1")
        if int8_fc2_chunk_rows and not (blocks or int8_mlp_scope in ("both", "fc2") or "fc2" in image_projections):
            raise ValueError("Activation chunking requires at least one INT8 FC2")
        if patch_execution == "compile" and (blocks or int8_fc2_chunk_rows):
            raise ValueError("Compiled FP32 tails cannot contain INT8 FC2")
        self.patch_fc2_int8_blocks = tuple(sorted(blocks))
        self.int8_fc2_chunk_rows = int8_fc2_chunk_rows
        if fc2_float_kernel not in ("dense", "mkldnn"):
            raise ValueError("FC2 floating kernel must be dense or mkldnn")
        if fc2_float_kernel != "dense" and (backbone != "depth_pro" or device != "cpu" or patch_execution == "compile"):
            raise ValueError("Packed FP32 FC2 requires noncompiled CPU Depth Pro")
        self.fc2_float_kernel = fc2_float_kernel
        if patch_execution not in ("reference", "selected", "compile"):
            raise ValueError("patch_execution must be reference, selected or compile")
        if patch_execution != "reference" and backbone != "depth_pro":
            raise ValueError("Patch execution scheduling is implemented for Depth Pro only")
        self.patch_execution = patch_execution
        if not (0.0 <= float(token_merge_ratio) < 0.75) or type(token_merge_start_block) is not int or token_merge_start_block < 0:
            raise ValueError("token_merge_ratio must be in [0, 0.75) and start block a nonnegative integer")
        if token_merge_ratio and (backbone != "depth_pro" or patch_execution == "compile"):
            raise ValueError("Token merging is implemented for noncompiled Depth Pro only")
        if type(token_merge_protect_radius) is not int or token_merge_protect_radius < -1:
            raise ValueError("token_merge_protect_radius must be -1 (off) or a nonnegative integer")
        self.token_merge_ratio = float(token_merge_ratio)
        self.token_merge_start_block = token_merge_start_block
        self.token_merge_protect_radius = token_merge_protect_radius
        self.execution_info = {"mode": patch_execution, "ready": patch_execution != "compile",
                               "warmup_seconds": 0.0, "no_weights_or_layers_removed": True,
                               "token_merge": {"ratio": self.token_merge_ratio, "start_block": token_merge_start_block,
                                               "protect_radius_tokens": token_merge_protect_radius if self.token_merge_ratio else None,
                                               "scope": "patch_encoder" if self.token_merge_ratio else None}}
        scope = "fc1/fc2" if int8_mlp_scope == "both" else int8_mlp_scope
        self.quantization_info = {"enabled": False, "scope": "patch_encoder.blocks.*.mlp." + scope}
        self.lossless_half_storage = False
        self.depth_pro_repo = depth_pro_repo
        base = Path(__file__).resolve().parent
        checkpoint_root = next((parent / "checkpoints" for parent in
                                (base, base.parent, base.parent.parent)
                                if (parent / "checkpoints").is_dir()), base / "checkpoints")
        target = Path(checkpoint).expanduser() if checkpoint else checkpoint_root / (
            "depth_pro.pt" if backbone == "depth_pro" else "depth_anything_v2_metric_small")
        if not target.is_absolute() and not target.exists():
            target = base / target
        self.checkpoint = target.resolve()
        if not self.checkpoint.exists():
            raise FileNotFoundError(f"Trained checkpoint is required: {self.checkpoint}")
        self.model = self.processor = None
        self.load_seconds = 0.0
        self.checkpoint_sha256 = None

    def load(self):
        if self.model is not None:
            return False
        import torch
        start = time.perf_counter()
        torch.set_num_threads(self.threads)
        if self.device_name not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda")
        if self.device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; no silent device fallback")
        self.device = torch.device(self.device_name)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        if self.backbone == "depth_anything_v2":
            from transformers import AutoConfig, AutoImageProcessor, AutoModelForDepthEstimation
            config = AutoConfig.from_pretrained(str(self.checkpoint), local_files_only=True)
            if getattr(config, "depth_estimation_type", None) != "metric":
                raise ValueError("This pipeline requires a metric checkpoint; relative disparity is not metric depth")
            config.backbone_config._attn_implementation = self.attention
            self.processor = AutoImageProcessor.from_pretrained(str(self.checkpoint), local_files_only=True, use_fast=False)
            model, loading = AutoModelForDepthEstimation.from_pretrained(
                str(self.checkpoint), config=config, local_files_only=True,
                output_loading_info=True, dtype=torch.float32)
            if any(loading.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
                raise RuntimeError(f"Checkpoint did not load completely: {loading}")
            self.model = model.to(self.device).eval()
            weight_files = sorted(self.checkpoint.glob("*.safetensors"))
            if not weight_files:
                raise ValueError("A local safetensors checkpoint is required")
            self.checkpoint_sha256 = {p.name: sha256_file(p) for p in weight_files}
        else:
            self._load_depth_pro(torch)
            self.checkpoint_sha256 = sha256_file(self.checkpoint)
        if any(p.is_meta for p in (*self.model.parameters(), *self.model.buffers())):
            raise RuntimeError("Checkpoint left uninitialized model tensors")
        self.load_seconds = time.perf_counter() - start
        return True

    def _load_depth_pro(self, torch):
        if self.depth_pro_repo:
            source = Path(self.depth_pro_repo).expanduser().resolve() / "src"
            if not (source / "depth_pro" / "depth_pro.py").is_file():
                raise FileNotFoundError("--depth-pro-repo must point to the official ml-depth-pro repository")
            sys.path.insert(0, str(source))
        try:
            package = importlib.import_module("depth_pro")
            factory = importlib.import_module("depth_pro.depth_pro")
        except ImportError as exc:
            raise RuntimeError("Install official ml-depth-pro, timm and pillow-heif, or supply --depth-pro-repo") from exc
        config = replace(factory.DEFAULT_MONODEPTH_CONFIG_DICT, checkpoint_uri=None,
                         use_fov_head=not self.skip_fov)
        # Meta construction avoids a complete random CPU model and a second copy.
        # strict=True populates every tensor before any prediction can run.
        with torch.device("meta"):
            model, _ = package.create_model_and_transforms(config=config, device=torch.device("meta"), precision=torch.float32)
        from src.depth_pro_compact_checkpoint import validate_compact_payload, apply_compact_image_layout
        payload = torch.load(str(self.checkpoint), map_location="cpu", mmap=True, weights_only=True)
        state, compact_metadata = validate_compact_payload(payload)
        if not self.skip_fov or tuple(self.image_skip_blocks) != tuple(range(2, 22)):
            raise ValueError("Compact checkpoint requires no FOV and exactly the existing image-block cut")
        apply_compact_image_layout(model)
        self.omitted_fov_tensor_elements = compact_metadata["omitted_fov_tensor_elements"]
        self.compact_checkpoint_metadata = compact_metadata
        del payload
        half_checkpoint = all(not value.is_floating_point() or value.dtype == torch.float16
                              for value in state.values())
        model.load_state_dict(state, strict=True, assign=True)
        del state
        self.lossless_half_storage = (self.device.type == "cpu" and not self.depth_pro_full
                                      and self.low_memory_weights and half_checkpoint)
        if self.lossless_half_storage:
            # The official checkpoint is already FP16. Retain those exact values
            # while an encoder is idle; materialize FP32 for every actual op.
            # Never reduce a supplied FP32 checkpoint to FP16.
            self.model = model.eval()
            for name,child in self.model.encoder.named_children():
                if name not in ("patch_encoder","image_encoder"):
                    child.float()
            self.model.decoder.float()
            self.model.head.float()
        else:
            self.model = model.to(device=self.device, dtype=torch.float32).eval()
        if self.device.type == "cpu":
            self.model.to(memory_format=torch.channels_last)
        for module in self.model.modules():
            if hasattr(module, "fused_attn"):
                module.fused_attn = self.attention == "sdpa"
        self._batch_all_depth_pro_patches(torch)
        install_tiled_convolutions(self.model, self.conv_tile)
        self._release_consumed_decoder_features(torch)
        self.original_parameter_count = sum(p.numel() for p in self.model.parameters())
        self.model._f_roi_global = bool(self.f_opts.get("roi_global"))
        if self.patch_mlp_precision == "int8":
            self._quantize_patch_mlp(torch)
        if self.fc2_float_kernel != "dense":
            self._install_fc2_float_kernels(torch)
        if self.patch_execution == "compile":
            self._install_compiled_mlp_tails(torch)
        if self.token_merge_ratio:
            self._install_token_merging(torch)
        self._install_image_block_skipping(torch)

    def f_chunk_pool_executor(self):
        n = int(self.f_opts.get("chunk_pool", 0))
        if n < 2:
            return None
        pool = getattr(self, "_f_pool", None)
        if pool is None:
            from concurrent.futures import ThreadPoolExecutor
            pool = self._f_pool = ThreadPoolExecutor(n, thread_name_prefix="fchunk")
        return pool

    def _install_image_block_skipping(self, torch):
        """Opt-in layer cut (Agent B): selected global image-encoder blocks become identity.

        The image encoder only feeds the low-resolution global feature. One global
        architectural policy; nothing depends on the image or on ground truth.
        """
        for index in self.image_skip_blocks:
            self.model.encoder.image_encoder.blocks[index] = torch.nn.Identity()   # also frees its weights
        self.execution_info["image_blocks_kept"] = 24 - len(self.image_skip_blocks)

    def _install_token_merging(self, torch):
        """Opt-in ToMe for dense prediction (ToMeSD-style) in the patch encoder.

        Inside each selected block, similar tokens are averaged before attention
        and before the MLP and copied back right after, so every block still
        returns all 577 tokens and feature hooks/decoder are unchanged. This is an
        approximation: depth changes and must be validated against the 2 m budget.
        One global policy for every image; nothing is chosen per image or from GT.
        Tokens near the landmark pixels (an input, not GT) can be excluded from
        merging via patch_encoder._tome_part_mask, set per microbatch by the scheduler.
        """
        patch_encoder = self.model.encoder.patch_encoder
        patch_encoder._tome_protect_radius = self.token_merge_protect_radius
        patch_encoder._tome_mask = None
        patch_encoder._tome_part_mask = None
        blocks = patch_encoder.blocks
        tokens = 577
        grid = 24
        prefix = tokens - grid * grid
        if prefix != 1:
            raise ValueError("Token merging expects one class token and a 24x24 grid")
        cell = torch.arange(grid * grid).reshape(grid, grid)
        dst_grid = (cell[::2, ::2].reshape(-1) + prefix)
        # Destination set: class token plus one token per 2x2 cell; the rest may merge.
        dst_idx = torch.cat((torch.zeros(1, dtype=torch.long), dst_grid))
        mask = torch.ones(tokens, dtype=torch.bool)
        mask[dst_idx] = False
        src_idx = torch.arange(tokens)[mask]
        r = int(round(self.token_merge_ratio * tokens))
        r = min(r, src_idx.numel())
        if r < 1:
            return

        def plan(x):
            metric = x / x.norm(dim=-1, keepdim=True)
            scores = metric[:, src_idx] @ metric[:, dst_idx].transpose(1, 2)   # (B, S, D)
            scores[..., 0] = -math.inf                                         # never merge into class token
            protect = patch_encoder._tome_part_mask
            if protect is not None:
                # Protected tokens neither merge away nor absorb other tokens.
                scores.masked_fill_(protect[:, src_idx, None], -math.inf)
                scores.masked_fill_(protect[:, None, dst_idx], -math.inf)
            best, target = scores.max(dim=-1)
            # Never merge a token that has no admissible destination.
            count = min(r, int(torch.isfinite(best).sum(dim=-1).min()))
            order = best.argsort(dim=-1, descending=True)
            merged = order[:, :count]                 # positions within src that merge
            kept = order[:, count:]
            into = target.gather(1, merged)           # positions within dst
            batch = x.shape[0]
            kept_tok = src_idx[kept]                  # absolute token ids
            merged_tok = src_idx[merged]
            dst_tok = dst_idx.expand(batch, -1)

            def merge(t):
                c = t.shape[-1]
                dst = t[:, dst_idx].clone()
                src = t.gather(1, merged_tok[..., None].expand(-1, -1, c))
                dst.scatter_reduce_(1, into[..., None].expand(-1, -1, c), src, reduce="mean", include_self=True)
                return torch.cat((dst, t.gather(1, kept_tok[..., None].expand(-1, -1, c))), dim=1)

            def unmerge(t):
                c = t.shape[-1]
                n_dst = dst_idx.numel()
                dst, kept_values = t[:, :n_dst], t[:, n_dst:]
                out = t.new_empty((batch, tokens, c))
                out.scatter_(1, dst_tok[..., None].expand(-1, -1, c), dst)
                out.scatter_(1, kept_tok[..., None].expand(-1, -1, c), kept_values)
                out.scatter_(1, merged_tok[..., None].expand(-1, -1, c), dst.gather(1, into[..., None].expand(-1, -1, c)))
                return out

            return merge, unmerge

        for index, block in enumerate(blocks):
            if index < self.token_merge_start_block:
                continue

            def forward(this, x, attn_mask=None):
                if attn_mask is not None:
                    raise ValueError("Token merging does not support attention masks")
                merge, unmerge = plan(x)
                x = x + this.drop_path1(this.ls1(unmerge(this.attn(merge(this.norm1(x))))))
                x = x + this.drop_path2(this.ls2(unmerge(this.mlp(merge(this.norm2(x))))))
                return x

            block.forward = types.MethodType(forward, block)
        self.execution_info["token_merge"].update(tokens_merged_per_block=r, tokens_after_merge=tokens - r,
                                                  merged_blocks=len(blocks) - self.token_merge_start_block)

    def _install_fc2_float_kernels(self, torch):
        """Optional exact trained FP32 weight cache; never an ARM fallback.

        Original checkpoint parameters remain registered and unchanged. The
        additional oneDNN buffers are immutable inference caches outside the
        module tree, so idle FP16/FP32 storage casts cannot invalidate them.
        Loading/editing model weights after this preparation is unsupported.
        """
        if not torch.backends.mkldnn.is_available():
            raise RuntimeError("Requested oneDNN FP32 FC2 kernel is unavailable on this build")
        from torch.utils.mkldnn import to_mkldnn
        names = []
        cache_bytes = 0
        for index, block in enumerate(self.model.encoder.patch_encoder.blocks):
            linear = block.mlp.fc2
            if not isinstance(linear, torch.nn.Linear):
                continue  # Explicit INT8 FC2 retains its real quantized kernel.
            linear.float()
            packed = to_mkldnn(linear, dtype=torch.float32)
            cache_bytes += sum(value.numel()*value.element_size() for value in packed.buffers())
            object.__setattr__(linear, "_packed_fp32_fc2", packed)
            def packed_forward(this, x):
                if torch.is_grad_enabled() or x.dtype != torch.float32:
                    raise RuntimeError("Packed FP32 FC2 is CPU FP32 inference-only")
                flat = x.reshape(-1, this.in_features)
                return this._packed_fp32_fc2(flat).reshape(*x.shape[:-1], this.out_features)
            linear.forward = types.MethodType(packed_forward, linear)
            names.append(f"encoder.patch_encoder.blocks.{index}.mlp.fc2")
            if self.lossless_half_storage:
                linear.half()
        if not names:
            raise ValueError("No FP32 patch FC2 remains for the requested packed kernel")
        self.execution_info.update(fc2_float_kernel="mkldnn", packed_fc2_linear_names=names,
                                   extra_immutable_fp32_weight_cache_bytes=cache_bytes,
                                   cache_requires_immutable_model_weights=True)

    def _install_compiled_mlp_tails(self, torch):
        """Compile only the floating MLP tail; real INT8 fc1 stays explicit.

        All modules/parameters are shared with the original trained MLP. The
        callable is kept outside registered children to avoid duplicate state
        keys. No checkpoint weights, blocks, tokens or feature hooks change.
        """
        if self.device.type != "cpu" or self.patch_mlp_precision != "int8" or self.int8_mlp_scope != "fc1":
            raise ValueError("Compiled tails require CPU INT8 fc1, preserving fc2 FP32")
        blocks = self.model.encoder.patch_encoder.blocks
        approximation = blocks[0].mlp.act.approximate
        shape = tuple(blocks[0].mlp.fc2.weight.shape)
        for block in blocks:
            mlp = block.mlp
            if not all(hasattr(mlp, name) for name in ("act", "drop1", "norm", "fc2", "drop2")):
                raise RuntimeError("Unexpected trained MLP structure")
            if (not isinstance(mlp.act, torch.nn.GELU) or mlp.act.approximate != approximation
                    or not isinstance(mlp.norm, torch.nn.Identity)
                    or mlp.drop1.training or mlp.drop2.training
                    or not isinstance(mlp.drop1, (torch.nn.Dropout, torch.nn.Identity))
                    or not isinstance(mlp.drop2, (torch.nn.Dropout, torch.nn.Identity))
                    or not isinstance(mlp.fc2, torch.nn.Linear) or tuple(mlp.fc2.weight.shape) != shape):
                raise RuntimeError("Compiled tail requires the exact original eval GELU/identity/Linear structure")
        # One tensor-input callable is shared by all trained blocks; weights are
        # explicit runtime inputs, never frozen copies. This avoids recompiling
        # a separate graph for every MLP instance or every dtype-storage cycle.
        def floating_tail(x, weight, bias):
            return torch.nn.functional.linear(torch.nn.functional.gelu(x, approximate=approximation), weight, bias)
        compiled = torch.compile(floating_tail, backend="inductor", fullgraph=True, dynamic=False)
        for block in blocks:
            mlp = block.mlp
            object.__setattr__(mlp, "_compiled_float_tail", compiled)
            def forward(this, x):
                return this._compiled_float_tail(this.fc1(x), this.fc2.weight, this.fc2.bias)
            mlp.forward = types.MethodType(forward, mlp)
        self.execution_info.update(compiled_region="GELU/dropout/norm/fc2/dropout only; fc1 remains real INT8",
                                   fullgraph=True, backend="inductor", silent_eager_fallback=False)

    def prepare_execution(self):
        """Measure compile/warm-up separately from real frame latency."""
        if self.execution_info["ready"]:
            return
        import torch
        from torch._dynamo.utils import counters
        from torch._inductor import metrics
        start = time.perf_counter()
        before = counters["stats"]["unique_graphs"]
        print("Preparing compiled floating MLP tails; no image predictions are reused", flush=True)
        encoder = self.model.encoder.patch_encoder
        tokens = (encoder.patch_embed.img_size[0] // encoder.patch_embed.patch_size[0])**2 + encoder.num_prefix_tokens
        with torch.inference_mode(), _fp32_phase(encoder, self.lossless_half_storage):
            # Fixed model geometry, every possible last microbatch. These are
            # operator probes only, never image depths or solver inputs.
            for batch in range(1, self.patch_batch+1):
                block = encoder.blocks[0]
                tensor = torch.zeros((batch, tokens, block.mlp.fc2.in_features), device=self.device, dtype=torch.float32)
                output = block.mlp._compiled_float_tail(tensor, block.mlp.fc2.weight, block.mlp.fc2.bias)
                if not torch.isfinite(output).all():
                    raise RuntimeError("Nonfinite compiled operator warm-up")
        graphs = counters["stats"]["unique_graphs"] - before
        if graphs < 1:
            raise RuntimeError("Compile requested but no graph was compiled")
        self.execution_info.update(ready=True, warmup_seconds=time.perf_counter()-start,
                                   warmup_unique_graphs=graphs, generated_kernel_count=metrics.generated_kernel_count)

    def _quantize_patch_mlp(self, torch):
        """Dynamic INT8 on explicitly selected trained Linear projections.

        Each original checkpoint Linear is expanded losslessly to FP32 before
        quantization. One layer is converted at a time to bound temporary RAM.
        Quantized packed weights survive the existing FP32/FP16 idle scheduler;
        only ordinary floating parameters participate in that scheduler.
        """
        from torch.ao.quantization import quantize_dynamic, per_channel_dynamic_qconfig
        from torch.ao.nn.quantized.dynamic import Linear as QuantizedLinear
        supported = torch.backends.quantized.supported_engines
        backend = self.quant_backend
        if backend == "auto":
            arm = platform.machine().lower() in ("aarch64", "arm64")
            backend = "qnnpack" if arm else "x86"
        if backend not in supported:
            raise RuntimeError(f"Quantized backend {backend!r} unavailable: {supported}; no precision fallback. "
                               "Use the pinned torch from setup_windows_cpu.ps1 / setup_pi5.sh or pass --quant-backend")
        torch.backends.quantized.engine = backend
        start = time.perf_counter()
        names = []
        weights = biases = 0
        probe_shape = None
        selected = ("fc1", "fc2") if self.int8_mlp_scope == "both" else (self.int8_mlp_scope,)
        patch_blocks = self.model.encoder.patch_encoder.blocks
        if any(index >= len(patch_blocks) for index in self.patch_fc2_int8_blocks):
            raise ValueError("FC2 block index is outside the loaded trained encoder")
        targets = [(f"encoder.patch_encoder.blocks.{index}.mlp.{name}", block.mlp, name)
                   for index, block in enumerate(patch_blocks)
                   for name in selected]
        targets.extend((f"encoder.patch_encoder.blocks.{index}.mlp.fc2", patch_blocks[index].mlp, "fc2")
                       for index in self.patch_fc2_int8_blocks)
        for name in self.image_int8_projections:
            group = "mlp" if name == "fc2" else "attn"
            targets.extend((f"encoder.image_encoder.blocks.{index}.{group}.{name}", getattr(block, group), name)
                           for index, block in enumerate(self.model.encoder.image_encoder.blocks)
                           if not isinstance(block, torch.nn.Identity))
        if self.extra_int8 in ("patch_qkv", "patch_qkv_image_fc1", "patch_qkv_proj_image_fc1"):
            targets.extend((f"encoder.patch_encoder.blocks.{index}.attn.qkv", block.attn, "qkv")
                           for index, block in enumerate(self.model.encoder.patch_encoder.blocks))
        if self.extra_int8 in ("image_fc1", "patch_qkv_image_fc1", "patch_qkv_proj_image_fc1"):
            targets.extend((f"encoder.image_encoder.blocks.{index}.mlp.fc1", block.mlp, "fc1")
                           for index, block in enumerate(self.model.encoder.image_encoder.blocks)
                           if not isinstance(block, torch.nn.Identity))
        if self.extra_int8 == "patch_qkv_proj_image_fc1":
            targets.extend((f"encoder.patch_encoder.blocks.{index}.attn.proj", block.attn, "proj")
                           for index, block in enumerate(self.model.encoder.patch_encoder.blocks))
        for path, parent, name in targets:
            linear = getattr(parent, name)
            if not isinstance(linear, torch.nn.Linear):
                raise TypeError(f"Expected trained Linear at {path}")
            weights += linear.weight.numel()
            biases += linear.bias.numel() if linear.bias is not None else 0
            # Original FP16 weights are exact values after this expansion.
            linear.float()
            temporary = torch.nn.Sequential(linear).eval()
            converted = quantize_dynamic(temporary,
                qconfig_spec={torch.nn.Linear: per_channel_dynamic_qconfig},
                dtype=torch.qint8, inplace=True)[0]
            if not isinstance(converted, QuantizedLinear) or converted.weight().dtype != torch.qint8:
                raise RuntimeError("Requested real INT8 Linear conversion did not occur")
            if converted.weight().qscheme() not in (torch.per_channel_affine, torch.per_channel_symmetric):
                raise RuntimeError("Expected per-channel INT8 weights")
            if path.endswith(".mlp.fc2") and self.int8_fc2_chunk_rows:
                # Same trained packed weights, all rows/channels retained.
                # Smaller activation ranges are recomputed from actual inputs
                # in each fixed-size row chunk, never from calibration answers.
                original_forward = type(converted).forward
                chunk_rows = self.int8_fc2_chunk_rows
                runner = self
                def chunked_forward(this, x, original_forward=original_forward, chunk_rows=chunk_rows, runner=runner):
                    flat = x.reshape(-1, x.shape[-1])
                    this._dynamic_kernel_invocations_last_call = max(1, (flat.shape[0]+chunk_rows-1)//chunk_rows)
                    if flat.shape[0] <= chunk_rows:
                        return original_forward(this, x)
                    output = x.new_empty((flat.shape[0], this.out_features))
                    starts = list(range(0, flat.shape[0], chunk_rows))
                    pool = runner.f_chunk_pool_executor()
                    if pool is None:
                        for start_row in starts:
                            output[start_row:start_row+chunk_rows].copy_(original_forward(this, flat[start_row:start_row+chunk_rows]))
                    else:
                        # F (exact): the identical per-chunk dynamic-INT8 calls (same boundaries and scales),
                        # run concurrently with 1 intra-op thread each; a 64-row GEMM cannot use many threads.
                        def work(group):
                            with torch.inference_mode():
                                for start_row in group:
                                    output[start_row:start_row+chunk_rows].copy_(original_forward(this, flat[start_row:start_row+chunk_rows]))
                        n = runner.f_opts["chunk_pool"]
                        groups = [starts[k::n] for k in range(n) if starts[k::n]]
                        threads_before = torch.get_num_threads()
                        torch.set_num_threads(1)
                        try:
                            for future in [pool.submit(work, g) for g in groups[1:]] + [pool.submit(work, groups[0])]:
                                future.result()
                        finally:
                            torch.set_num_threads(threads_before)
                    return output.reshape(*x.shape[:-1], this.out_features)
                converted.forward = types.MethodType(chunked_forward, converted)
            setattr(parent, name, converted)
            names.append(path)
            if probe_shape is None:
                probe_shape = (linear.in_features, converted)
            del temporary, linear, converted
        # Execute a tiny deterministic operator check before full image inference.
        # It is not a substitute depth prediction and never reaches the solver.
        with torch.inference_mode():
            features, operator = probe_shape
            test = torch.linspace(-1, 1, features).reshape(1, 1, features)
            output = operator(test)
            if output.dtype != torch.float32 or not torch.isfinite(output).all():
                raise RuntimeError("INT8 operator probe failed on selected CPU backend")
        floating = sum(p.numel() for p in self.model.parameters())
        if floating + weights + biases != self.original_parameter_count:
            raise RuntimeError("Quantization changed the represented trained parameter count")
        scopes=sorted({name.split(".blocks.",1)[0]+".blocks.*."+
                       name.split(".blocks.",1)[1].split(".",1)[1] for name in names})
        self.quantization_info = {"enabled": True, "backend": backend,
            "scope": "; ".join(scopes), "linear_count": len(names),
            "extra_int8": self.extra_int8,
            "patch_fc2_int8_blocks": [index for index, block in enumerate(patch_blocks)
                                       if isinstance(block.mlp.fc2, QuantizedLinear)],
            "fc2_activation_chunk_rows": self.int8_fc2_chunk_rows,
            "image_int8_projections": list(self.image_int8_projections),
            "patch_qkv_weights_quantized": self.extra_int8 in ("patch_qkv", "patch_qkv_image_fc1", "patch_qkv_proj_image_fc1"),
            "image_mlp_fc1_weights_quantized": self.extra_int8 in ("image_fc1", "patch_qkv_image_fc1", "patch_qkv_proj_image_fc1"),
            "patch_attention_output_projection_quantized": self.extra_int8 == "patch_qkv_proj_image_fc1",
            "patch_linear_count": sum(name.startswith("encoder.patch_encoder.") for name in names),
            "image_linear_count": sum(name.startswith("encoder.image_encoder.") for name in names),
            "linear_names": names, "weight_dtype": "qint8", "weight_scheme": "per_channel",
            "activation_quantization": "dynamic per invocation; float32 public input/output",
            "int8_weight_elements": weights, "packed_float32_bias_elements": biases,
            "original_model_parameter_elements": self.original_parameter_count,
            "floating_parameter_elements_after_conversion": floating,
            "conversion_seconds": time.perf_counter()-start,
            "decoder_weights_unchanged": True,
            "attention_decoder_and_image_encoder_weights_unchanged": self.extra_int8 == "none" and not self.image_int8_projections,
            "attention_score_and_value_aggregation_fp32": True,
            "requires_backend_specific_accuracy_validation": True}

    def _release_consumed_decoder_features(self, torch):
        """Same official decoder arithmetic, releasing consumed encoder maps.

        The official model does not reuse the encoder list after decoding. Its
        high-resolution maps need not stay alive throughout the final head/FOV.
        No encoder value is omitted, replaced, or computed at lower resolution.
        """
        decoder = self.model.decoder

        def forward(this, encodings):
            if torch.is_grad_enabled():
                raise RuntimeError("Feature lifetime scheduling is inference-only")
            if len(encodings) != len(this.convs):
                raise ValueError("Unexpected Depth Pro encoder levels")
            features = this.convs[-1](encodings[-1])
            encodings[-1] = None
            lowres = features
            features = this.fusions[-1](features)
            for i in range(len(encodings)-2, -1, -1):
                features_i = this.convs[i](encodings[i])
                encodings[i] = None
                features = this.fusions[i](features, features_i)
                del features_i
            return features, lowres

        decoder.forward = types.MethodType(forward, decoder)

    def _batch_all_depth_pro_patches(self, torch):
        """Schedule every original patch; preserve feature hooks and patch order."""
        encoder = self.model.encoder
        patch_encoder = encoder.patch_encoder
        original = patch_encoder.forward

        def forward(this, patches):
            if torch.is_grad_enabled():
                raise RuntimeError("Patch scheduling is inference-only")
            batch_size = self.patch_batch
            if not isinstance(batch_size, int) or batch_size < 1:
                raise ValueError("patch_batch must be a positive integer")
            mask = getattr(this, "_tome_mask", None)
            if mask is not None and mask.shape[0] != patches.shape[0]:
                raise ValueError("Token-merge protection mask does not match the selected patches")

            def run(part, start):
                if mask is not None:
                    this._tome_part_mask = mask[start:start+part.shape[0]]
                return original(part)

            if self.patch_execution != "reference":
                # Copy each microbatch into the final ordered feature buffers.
                # Every element is written from an actual trained forward.
                buffers = None
                offset = 0
                for part in patches.split(batch_size, dim=0):
                    values = (run(part, offset), encoder.backbone_highres_hook0, encoder.backbone_highres_hook1)
                    if buffers is None:
                        buffers = [value.new_empty((patches.shape[0], *value.shape[1:])) for value in values]
                    for buffer, value in zip(buffers, values):
                        buffer[offset:offset+part.shape[0]].copy_(value)
                    offset += part.shape[0]
                if buffers is None or offset != patches.shape[0]:
                    raise RuntimeError("Incomplete trained feature buffer")
                encoder.backbone_highres_hook0, encoder.backbone_highres_hook1 = buffers[1:]
                return buffers[0]
            outputs, hook0, hook1 = [], [], []
            offset = 0
            for part in patches.split(batch_size, dim=0):
                outputs.append(run(part, offset))
                offset += part.shape[0]
                hook0.append(encoder.backbone_highres_hook0)
                hook1.append(encoder.backbone_highres_hook1)
            encoder.backbone_highres_hook0 = torch.cat(hook0, dim=0)
            encoder.backbone_highres_hook1 = torch.cat(hook1, dim=0)
            return torch.cat(outputs, dim=0)

        patch_encoder.forward = types.MethodType(forward, patch_encoder)

    def predict(self, image_path, pixels_uv, image_size, config,
                focal_px=None, focal_35mm=None):
        # Validate the camera calibration before loading a large model.
        has_focal = (focal_px is not None or focal_35mm is not None or
                     config.get("camera_focal_px") is not None or
                     config.get("camera_focal_35mm_equiv") is not None)
        supplied_focal = None
        if self.backbone == "depth_anything_v2" or has_focal:
            focal, focal_source = measured_focal(image_path, image_size, config, focal_px, focal_35mm)
            supplied_focal = focal
        if self.backbone == "depth_pro" and self.skip_fov and supplied_focal is None:
            raise ValueError("FOV branch disabled: supply measured focal length explicitly")
        first_load = self.load()
        self.prepare_execution()
        import torch
        self._synchronize(torch)
        start = time.perf_counter()
        if self.backbone == "depth_anything_v2":
            with Image.open(image_path) as source:
                rgb = ImageOps.exif_transpose(source).convert("RGB")
                inputs = self.processor(images=rgb, return_tensors="pt")
            del rgb
            inputs = {key: value.to(self.device) for key, value in inputs.items()}
        else:
            lean = bool(self.f_opts.get("lean_io"))
            rgb, scale = _decode_depth_pro(image_path, lean=lean)
            # Use the actual decoded width, including integer resize rounding.
            native_focal = (supplied_focal * rgb.shape[1] / image_size[0]
                            if supplied_focal is not None else None)
            if lean:
                # F (bitwise exact): same op order (x/255-.5)/.5, in place, no full-size temporaries.
                tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device=self.device, dtype=torch.float32)
                tensor = tensor.div_(255.0).sub_(0.5).div_(0.5)
            else:
                tensor = torch.from_numpy(rgb).permute(2, 0, 1).to(device=self.device, dtype=torch.float32) / 255.0
                tensor = (tensor - 0.5) / 0.5
        self._synchronize(torch)
        prep_end = time.perf_counter()
        with torch.inference_mode():
            roi_info = None
            if self.backbone == "depth_anything_v2":
                depth = self.model(**inputs).predicted_depth.squeeze()
            elif not self.depth_pro_full:
                native_focal, samples, roi_info = depth_pro_landmark_inference(
                    self.model, tensor, pixels_uv, image_size, self.lossless_half_storage,
                    focal_native_px=native_focal, patch_execution=self.patch_execution,
                    patch_policy=self.patch_policy, capture=self.research_capture,
                    replay=self.research_replay)
                if supplied_focal is None:
                    focal = native_focal / scale
                    focal_source = "depth_pro_fov"
                depth = None
            else:
                native_focal_tensor = (torch.as_tensor(native_focal, device=self.device, dtype=torch.float32)
                                       if native_focal is not None else None)
                prediction = self.model.infer(tensor, f_px=native_focal_tensor)
                depth = prediction["depth"].squeeze()
                if supplied_focal is None:
                    focal = float(prediction["focallength_px"].item()) / scale
                    focal_source = "depth_pro_fov"
            self._synchronize(torch)
            infer_end = time.perf_counter()
            if depth is not None:
                samples = (sample_resized_depth if self.backbone == "depth_anything_v2" else sample_native_depth)(depth, pixels_uv, image_size)
        self._synchronize(torch)
        end = time.perf_counter()
        if not np.isfinite([focal, *samples]).all() or min(focal, *samples) <= 0:
            raise ValueError("Model returned invalid focal length or depth")
        info = {"mode": "live_model_inference", "backend": self.backbone,
                "checkpoint": str(self.checkpoint), "checkpoint_sha256": self.checkpoint_sha256,
                "precision": ("mixed_fp32_int8_dynamic_projections" if self.extra_int8 != "none" or self.image_int8_projections else "mixed_fp32_int8_dynamic_patch_mlp") if self.patch_mlp_precision == "int8" else "float32",
                "quantization": self.quantization_info,
                "execution": self.execution_info,
                "device": str(self.device), "threads": self.threads,
                "lossless_original_fp16_storage_between_fp32_encoder_phases": self.lossless_half_storage,
                "packed_int8_weights_excluded_from_idle_float_casts": self.patch_mlp_precision == "int8",
                "attention": self.attention, "focal_source": focal_source,
                "same_focal_for_metric_depth_and_geometry": True,
                "fov_branch_loaded": hasattr(self.model, "fov"),
                "omitted_fov_tensor_elements": getattr(self, "omitted_fov_tensor_elements", 0),
                "depth_shape_hw": list(depth.shape) if depth is not None else roi_info["native_output_shape_hw"],
                "landmark_depths_m": samples,
                "all_model_tokens_computed": roi_info is None,
                "no_synthetic_features": True, "exact_dependency_roi": roi_info,
                "depth_pro_patch_batch": self.patch_batch if self.backbone == "depth_pro" else None,
                "depth_pro_pyramid_patches_computed": (roi_info["patches_computed"] if roi_info else 35) if self.backbone == "depth_pro" else None,
                "depth_pro_conv_tile": self.conv_tile if self.backbone == "depth_pro" else None,
                "F_options": dict(self.f_opts),
                "timings_s": {"model_load_this_call": self.load_seconds if first_load else 0.0,
                              "preprocess": prep_end-start, "inference": infer_end-prep_end,
                              "sampling": end-infer_end, "depth_total": end-start}}
        return focal, samples, info

    def _synchronize(self, torch):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


_EXIF_TRANSPOSE = {2: Image.Transpose.FLIP_LEFT_RIGHT, 3: Image.Transpose.ROTATE_180,
                   4: Image.Transpose.FLIP_TOP_BOTTOM, 5: Image.Transpose.TRANSPOSE,
                   6: Image.Transpose.ROTATE_270, 7: Image.Transpose.TRANSVERSE, 8: Image.Transpose.ROTATE_90}


def _decode_depth_pro(image_path, max_dim=2048, lean=False):
    """Same reduced-JPEG decode and bilinear input resize as the old V2 path.

    EXIF rotation is applied after the reduction, so a rotated file goes through the same
    decoder as an upright one (a full decode + resize shifted depths by 5-7%).
    lean=True (Agent F, exact): skip the no-op resize when the DCT-scaled draft already has the
    target size (always the case for 8K/4K camera JPEGs) and read the pixels with a single copy.
    """
    with Image.open(image_path) as source:
        orientation = int(source.getexif().get(274, 1) or 1)
        if source.mode in ("I", "F") or source.mode.startswith("I;16"):
            raise ValueError(f"Unsupported {source.mode} image; convert it to 8-bit RGB first")
        w, h = source.size
        scale = min(1.0, max_dim / float(max(w, h)))
        if scale < 1:
            size = (round(w*scale), round(h*scale))
            source.draft("RGB", size)
            if lean:
                source.load()
                if source.size != size:
                    source = source.resize(size, Image.Resampling.BILINEAR)
            else:
                source = source.resize(size, Image.Resampling.BILINEAR)
        if source.mode in ("RGBA", "LA") or (source.mode == "P" and "transparency" in source.info):
            rgba = source.convert("RGBA")
            source = Image.alpha_composite(Image.new("RGBA", rgba.size, (255, 255, 255, 255)), rgba)
        if orientation in _EXIF_TRANSPOSE:
            source = source.transpose(_EXIF_TRANSPOSE[orientation])
        if lean:
            return np.array(source if source.mode == "RGB" else source.convert("RGB"), dtype=np.uint8), scale
        return np.array(source.convert("RGB"), dtype=np.uint8, copy=True), scale


def install_tiled_convolutions(model, tile_size=128):
    """Bound temporary Conv2d workspace; exact strides, dilation and edge halos.

    All output pixels use the original trained kernel and full receptive field.
    Only the operator's execution schedule changes. Zero padding is applied
    exclusively outside the real image, as specified by the original Conv2d.
    Set tile_size=0 to use the library's original full-map convolution.
    """
    import torch
    import torch.nn.functional as F
    if tile_size == 0:
        return
    if tile_size < 1:
        raise ValueError("tile_size must be nonnegative")
    for conv in model.modules():
        if isinstance(conv, torch.nn.ConvTranspose2d):
            # Official Depth Pro upsamplers have nonoverlapping k=2, stride=2.
            # Compute each input tile and place its complete upsampled output;
            # unsupported/overlapping transpose kernels retain official forward.
            if (conv.kernel_size != conv.stride or conv.padding != (0,0)
                    or conv.output_padding != (0,0) or conv.dilation != (1,1)):
                continue
            original = conv.forward

            def transpose_forward(this, x, output_size=None, original_forward=original):
                if output_size is not None or x.device.type != "cpu" or max(x.shape[-2:]) <= tile_size:
                    return original_forward(x, output_size)
                if torch.is_grad_enabled():
                    raise RuntimeError("Tiled upsampling is inference-only")
                ih, iw = x.shape[-2:]
                sh, sw = this.stride
                result = torch.empty((x.shape[0], this.out_channels, ih*sh, iw*sw),
                                     dtype=x.dtype, device=x.device, memory_format=torch.channels_last)
                for y in range(0, ih, tile_size):
                    ey = min(y+tile_size, ih)
                    for x0 in range(0, iw, tile_size):
                        ex = min(x0+tile_size, iw)
                        part = F.conv_transpose2d(x[..., y:ey, x0:ex], this.weight,
                                                 this.bias, this.stride, 0, 0, this.groups, this.dilation)
                        result[..., y*sh:ey*sh, x0*sw:ex*sw] = part
                return result

            conv.forward = types.MethodType(transpose_forward, conv)
            continue
        if not isinstance(conv, torch.nn.Conv2d) or conv.padding_mode != "zeros" or isinstance(conv.padding, str):
            continue
        original = conv.forward

        def forward(this, x, original_forward=original):
            if x.device.type != "cpu" or max(x.shape[-2:]) <= 2*tile_size:
                return original_forward(x)
            if torch.is_grad_enabled():
                raise RuntimeError("Tiled convolution is inference-only")
            ih, iw = x.shape[-2:]
            kh, kw = this.kernel_size
            sh, sw = this.stride
            ph, pw = this.padding
            dh, dw = this.dilation
            oh = (ih+2*ph-dh*(kh-1)-1)//sh+1
            ow = (iw+2*pw-dw*(kw-1)-1)//sw+1
            result = torch.empty((x.shape[0], this.out_channels, oh, ow), dtype=x.dtype,
                                 device=x.device, memory_format=torch.channels_last)
            for y in range(0, oh, tile_size):
                ey = min(y+tile_size, oh)
                iy, iy_end = y*sh-ph, (ey-1)*sh-ph+dh*(kh-1)+1
                for x0 in range(0, ow, tile_size):
                    ex = min(x0+tile_size, ow)
                    ix, ix_end = x0*sw-pw, (ex-1)*sw-pw+dw*(kw-1)+1
                    crop = x[..., max(0,iy):min(ih,iy_end), max(0,ix):min(iw,ix_end)]
                    padding = (max(0,-ix), max(0,ix_end-iw), max(0,-iy), max(0,iy_end-ih))
                    if any(padding):
                        crop = F.pad(crop, padding)
                    result[..., y:ey, x0:ex] = F.conv2d(crop, this.weight, this.bias,
                                                      this.stride, 0, this.dilation, this.groups)
            return result

        conv.forward = types.MethodType(forward, conv)


class _SpatialOp:
    """Exact spatial dependency of a local CNN operator, with global coordinates.

    A plan contains only rectangles that actually influence the requested model
    output. All boundaries refer to the original full feature-map dimensions.
    Missing interior data raises; only the network's true exterior padding is 0.
    """
    def __init__(self, kind, shape, parents=(), module=None, name=None):
        self.kind, self.shape, self.parents = kind, tuple(shape), tuple(parents)
        self.module, self.name = module, name

    def dependencies(self, rect):
        y0,y1,x0,x1 = rect
        if self.kind in ("add", "relu"):
            return [rect]*len(self.parents)
        if self.kind == "conv":
            m = self.module
            sy,sx = m.stride; py,px = m.padding; dy,dx = m.dilation; ky,kx = m.kernel_size
            return [(y0*sy-py, (y1-1)*sy-py+dy*(ky-1)+1,
                     x0*sx-px, (x1-1)*sx-px+dx*(kx-1)+1)]
        if self.kind == "up":
            sy,sx = self.module.stride
            return [(y0//sy, (y1+sy-1)//sy, x0//sx, (x1+sx-1)//sx)]
        return []

    def plan(self, rect, requested):
        rect = _clip_rect(rect, self.shape)
        previous = requested.get(self)
        if previous:
            merged = (min(previous[0],rect[0]),max(previous[1],rect[1]),
                      min(previous[2],rect[2]),max(previous[3],rect[3]))
            if merged == previous:
                return
            rect = merged
        requested[self] = rect
        for parent, required in zip(self.parents, self.dependencies(rect)):
            parent.plan(required, requested)

    def evaluate(self, plan, cache, leaves):
        import torch.nn.functional as F
        if self in cache:
            return cache[self]
        rect = plan[self]
        if self.kind == "leaf":
            result = leaves[self.name](rect)
        else:
            crops = []
            required_rects = self.dependencies(rect)
            for parent, required in zip(self.parents, required_rects):
                value = parent.evaluate(plan, cache, leaves)
                clipped = _clip_rect(required,parent.shape)
                crops.append(_crop_region(value,plan[parent],clipped))
            if self.kind == "add":
                result = crops[0]+crops[1]
            elif self.kind == "relu":
                result = F.relu(crops[0],inplace=False)
            elif self.kind == "conv":
                m = self.module
                y0,y1,x0,x1 = required_rects[0]
                h,w = self.parents[0].shape
                padding = (max(0,-x0),max(0,x1-w),max(0,-y0),max(0,y1-h))
                value = F.pad(crops[0],padding) if any(padding) else crops[0]
                result = F.conv2d(value,m.weight,m.bias,m.stride,0,m.dilation,m.groups)
            elif self.kind == "up":
                m = self.module
                value = F.conv_transpose2d(crops[0],m.weight,m.bias,m.stride,0,0,m.groups,m.dilation)
                source = _clip_rect(required_rects[0],self.parents[0].shape)
                sy,sx = m.stride
                result = _crop_region(value,(source[0]*sy,source[1]*sy,source[2]*sx,source[3]*sx),rect)
            else:
                raise RuntimeError(f"Unsupported spatial operation: {self.kind}")
        if tuple(result.shape[-2:]) != (rect[1]-rect[0],rect[3]-rect[2]):
            raise RuntimeError("Spatial evaluation produced an incomplete receptive field")
        cache[self] = result
        return result


def _clip_rect(rect, shape):
    y0,y1,x0,x1 = rect; h,w = shape
    result = (max(0,y0),min(h,y1),max(0,x0),min(w,x1))
    if result[0] >= result[1] or result[2] >= result[3]:
        raise ValueError("Empty spatial dependency")
    return result


def _crop_region(tensor, available, wanted):
    ay0,ay1,ax0,ax1 = available; y0,y1,x0,x1 = wanted
    if not (ay0<=y0<y1<=ay1 and ax0<=x0<x1<=ax1):
        raise RuntimeError("A required interior feature is unavailable; synthetic filling is forbidden")
    return tensor[...,y0-ay0:y1-ay0,x0-ax0:x1-ax0]


def _spatial_module(module, source):
    import torch.nn as nn
    if isinstance(module, nn.Sequential):
        for child in module:
            source = _spatial_module(child,source)
        return source
    if isinstance(module, nn.Identity):
        return source
    if isinstance(module, nn.ReLU):
        return _SpatialOp("relu",source.shape,(source,),module)
    if isinstance(module, nn.Conv2d):
        if module.padding_mode != "zeros" or isinstance(module.padding,str):
            raise RuntimeError("Unsupported convolution padding in official model")
        h,w = source.shape
        k,d,p,s = module.kernel_size,module.dilation,module.padding,module.stride
        shape = ((h+2*p[0]-d[0]*(k[0]-1)-1)//s[0]+1,
                 (w+2*p[1]-d[1]*(k[1]-1)-1)//s[1]+1)
        return _SpatialOp("conv",shape,(source,),module)
    if isinstance(module, nn.ConvTranspose2d):
        if module.kernel_size != module.stride or module.padding != (0,0) or module.output_padding != (0,0) or module.dilation != (1,1):
            raise RuntimeError("Unsupported overlapping transpose convolution")
        return _SpatialOp("up",tuple(v*s for v,s in zip(source.shape,module.stride)),(source,),module)
    if hasattr(module,"residual") and hasattr(module,"shortcut"):
        delta = _spatial_module(module.residual,source)
        shortcut = _spatial_module(module.shortcut,source) if module.shortcut is not None else source
        return _SpatialOp("add",delta.shape,(shortcut,delta))
    raise RuntimeError(f"Unsupported official model layer: {type(module).__name__}")


def _depth_pro_spatial_graph(model):
    encoder = model.encoder
    leaves = {name:_SpatialOp("leaf",shape,name=name) for name,shape in
              (("latent0",(96,96)),("latent1",(96,96)),("high",(96,96)),
               ("middle",(48,48)),("global",(48,48)))}
    inputs = [_spatial_module(encoder.upsample_latent0,leaves["latent0"]),
              _spatial_module(encoder.upsample_latent1,leaves["latent1"]),
              _spatial_module(encoder.upsample0,leaves["high"]),
              _spatial_module(encoder.upsample1,leaves["middle"]), leaves["global"]]
    decoder = model.decoder
    low = _spatial_module(decoder.convs[-1],inputs[-1])
    current = low
    for i in range(len(inputs)-1,-1,-1):
        block = decoder.fusions[i]
        if i != len(inputs)-1:
            skip = _spatial_module(decoder.convs[i],inputs[i])
            skip = _spatial_module(block.resnet1,skip)
            current = _SpatialOp("add",current.shape,(current,skip))
        current = _spatial_module(block.resnet2,current)
        if block.use_deconv:
            current = _spatial_module(block.deconv,current)
        current = _spatial_module(block.out_conv,current)
    return _spatial_module(model.head,current), leaves


def _merge_segments(steps, padding):
    bounds = [0]
    for i in range(steps):
        bounds.append(bounds[-1]+24-(padding if i>0 else 0)-(padding if i<steps-1 else 0))
    return bounds


def _patches_for_rect(rect, steps, padding, offset=0):
    y0,y1,x0,x1 = rect
    bounds = _merge_segments(steps,padding)
    return [offset+j*steps+i for j in range(steps) for i in range(steps)
            if bounds[j]<y1 and bounds[j+1]>y0 and bounds[i]<x1 and bounds[i+1]>x0]


def _merge_region(features, indices, rect, steps, padding, offset=0):
    import torch
    y0,y1,x0,x1 = rect
    bounds = _merge_segments(steps,padding)
    result = features.new_empty((1,features.shape[1],y1-y0,x1-x0))
    coverage = torch.zeros((y1-y0,x1-x0),dtype=torch.bool)
    for patch_id in _patches_for_rect(rect,steps,padding,offset):
        j,i = divmod(patch_id-offset,steps)
        sy,ey = max(y0,bounds[j]),min(y1,bounds[j+1])
        sx,ex = max(x0,bounds[i]),min(x1,bounds[i+1])
        py = sy-bounds[j]+(padding if j>0 else 0)
        px = sx-bounds[i]+(padding if i>0 else 0)
        if patch_id not in indices:
            raise RuntimeError("A trained patch feature required by the CNN is missing")
        result[...,sy-y0:ey-y0,sx-x0:ex-x0] = features[indices[patch_id]:indices[patch_id]+1,:,py:py+ey-sy,px:px+ex-sx]
        coverage[sy-y0:ey-y0,sx-x0:ex-x0] = True
    if not bool(coverage.all()):
        raise RuntimeError("Incomplete merge; no synthetic feature padding is allowed")
    return result


@contextmanager
def _fp32_phase(module, lossless_half_storage):
    """FP32 floating layers; packed INT8 operators retain their own arithmetic.

    Remaining floating weights retain exact original FP16 values while idle.
    This dtype scheduler does not dequantize or requantize packed INT8 weights.
    """
    if lossless_half_storage:
        module.float()
    try:
        yield
    finally:
        if lossless_half_storage:
            module.half()


def select_pyramid_patches(pyramid, patch_ids, patch_size=384):
    """Exact original crop order, materializing only requested trained patches.

    Output layout matches the reference pyramid, including channels-last
    storage. No resize, pixel arithmetic or synthetic padding is used.
    """
    import torch
    if len(pyramid) != 3 or any(x.shape[0] != 1 for x in pyramid):
        raise ValueError("Expected three pyramid levels for one image")
    layout = []
    offset = 0
    for source, overlap in zip(pyramid, (.25, .5, 0.0)):
        stride = int(patch_size*(1-overlap))
        steps = int(math.ceil((source.shape[-1]-patch_size)/stride))+1
        layout.append((offset, offset+steps*steps, source, steps, stride))
        offset += steps*steps
    if not patch_ids or len(set(patch_ids)) != len(patch_ids) or min(patch_ids)<0 or max(patch_ids)>=offset:
        raise ValueError("Invalid required pyramid patches")
    result = torch.empty((len(patch_ids), pyramid[0].shape[1], patch_size, patch_size),
                         dtype=pyramid[0].dtype, device=pyramid[0].device,
                         memory_format=torch.channels_last if all(x.is_contiguous(memory_format=torch.channels_last) for x in pyramid)
                         else torch.contiguous_format)
    for position, patch_id in enumerate(patch_ids):
        start, end, source, steps, stride = next(item for item in layout if item[0] <= patch_id < item[1])
        row, column = divmod(patch_id-start, steps)
        crop = source[..., row*stride:row*stride+patch_size, column*stride:column*stride+patch_size]
        if tuple(crop.shape[-2:]) != (patch_size, patch_size):
            raise RuntimeError("Incomplete original pyramid crop")
        result[position:position+1].copy_(crop)
    return result


def _token_protect_mask(patch_ids, centers, radius, grid=24, token_px=16):
    """Tokens within `radius` (Chebyshev, in tokens) of each landmark, per selected pyramid patch.

    Centers are canonical 1536-px coordinates; levels are 1536/stride 288 (5x5),
    768/stride 192 (3x3) and 384 (1 patch), matching select_pyramid_patches.
    """
    import torch
    mask = torch.zeros((len(patch_ids), 1+grid*grid), dtype=torch.bool)
    for k, patch_id in enumerate(patch_ids):
        if patch_id < 25:
            scale, stride, (row, col) = 1.0, 288, divmod(patch_id, 5)
        elif patch_id < 34:
            scale, stride, (row, col) = 0.5, 192, divmod(patch_id-25, 3)
        else:
            scale, stride, row, col = 0.25, 0, 0, 0
        for x, y in centers:
            tx = int((x*scale-col*stride)//token_px)
            ty = int((y*scale-row*stride)//token_px)
            for r in range(max(0, ty-radius), min(grid, ty+radius+1)):
                for c in range(max(0, tx-radius), min(grid, tx+radius+1)):
                    mask[k, 1+r*grid+c] = True
    return mask


def _window_starts(steps, padding):
    bounds = _merge_segments(steps,padding)
    return bounds,[bounds[j]-(padding if j>0 else 0) for j in range(steps)]


def _cover_patches(points, steps, padding, cap, offset=0):
    """Pick pyramid patches of one level so every landmark has a nearby window centre.

    points are continuous landmark centres in the level's 24-token-patch merge grid
    (units of tokens); cost is the Chebyshev distance to a 24x24 window centre.
    cap=None -> the best window for each landmark (shared when identical);
    cap=K -> the K windows minimising the summed distance (K=0 -> none).
    """
    import itertools
    if cap == 0:
        return []
    _,ws = _window_starts(steps,padding)
    cands = [(j*steps+i,ws[j]+12.0,ws[i]+12.0) for j in range(steps) for i in range(steps)]
    cost = [[max(abs(px-cx),abs(py-cy)) for _,cy,cx in cands] for px,py in points]
    if cap is None or cap >= len(points):
        chosen = {min(range(len(cands)),key=lambda k:row[k]) for row in cost}
    else:
        chosen = min(itertools.combinations(range(len(cands)),cap),
                     key=lambda comb:sum(min(row[k] for k in comb) for row in cost))
    return sorted(offset+cands[k][0] for k in chosen)


def _merge_region_approx(features, indices, rect, steps, padding, offset=0):
    """Like _merge_region, but cells whose owning patch was not computed borrow the
    feature of the nearest computed patch window (clamped to that window's border).

    Every returned vector is a real trained-network patch feature (no zeros, no
    interpolation); only its spatial placement is approximate. Cells whose owner
    was computed are identical to _merge_region.
    """
    import torch
    y0,y1,x0,x1 = rect
    bounds,ws = _window_starts(steps,padding)
    avail = [p for p in indices if offset <= p < offset+steps*steps]
    if not avail:
        raise RuntimeError("No computed patch at this pyramid level")
    ys = np.arange(y0,y1); xs = np.arange(x0,x1)
    owner_j = np.searchsorted(bounds[1:-1],ys,side="right")
    owner_i = np.searchsorted(bounds[1:-1],xs,side="right")
    best = None
    for p in avail:
        aj,ai = divmod(p-offset,steps)
        cy = np.clip(ys,ws[aj],ws[aj]+23); cx = np.clip(xs,ws[ai],ws[ai]+23)
        out = np.abs(ys-cy)[:,None]+np.abs(xs-cx)[None,:]
        centre = np.maximum(np.abs(ys-(ws[aj]+11.5))[:,None],np.abs(xs-(ws[ai]+11.5))[None,:])
        score = out*1000.0+centre
        score = np.where((owner_j[:,None]==aj)&(owner_i[None,:]==ai),-1.0,score)
        py = np.broadcast_to((cy-ws[aj])[:,None],score.shape); px = np.broadcast_to((cx-ws[ai])[None,:],score.shape)
        if best is None:
            best = [score,np.full(score.shape,indices[p]),py.copy(),px.copy()]
        else:
            better = score < best[0]
            best[0] = np.where(better,score,best[0]); best[1] = np.where(better,indices[p],best[1])
            best[2] = np.where(better,py,best[2]); best[3] = np.where(better,px,best[3])
    sel = torch.from_numpy(best[1]); py = torch.from_numpy(best[2]); px = torch.from_numpy(best[3])
    return features[sel,:,py,px].permute(2,0,1).unsqueeze(0).contiguous()


def depth_pro_landmark_inference(model, image_tensor, pixels_uv, image_size, lossless_half_storage=False,
                                focal_native_px=None, patch_execution="reference", patch_policy=None,
                                capture=None, replay=None):
    """Exact dependency evaluation of the official Depth Pro landmark depths.

    Selected ViT patches run every token/layer with trained weights. The CNN
    receives only real features, including every halo needed by its operators.
    Unused spatial outputs never materialize. FOV retains its full global input.

    patch_policy (opt-in, default None = exact): {"mode":"cover","k0":cap|None,"k1":cap|None}
    computes only the nearest window(s) per landmark at level0/level1 (plus patch 34)
    and fills CNN-halo cells owned by uncomputed patches from the nearest computed
    window (see _merge_region_approx). mode "all" computes all 35 patches.
    capture/replay: research hooks to cache/replay encoder outputs of an "all" run.
    """
    import torch
    import torch.nn.functional as F
    native_h,native_w = image_tensor.shape[-2:]
    canonical_size = int(model.img_size)
    if canonical_size != 1536 or model.encoder.out_size != 24:
        raise RuntimeError("Exact dependency evaluator requires official 1536/384 Depth Pro geometry")
    root, leaf_nodes = _depth_pro_spatial_graph(model)
    requests, coordinates = [], []
    for u,v in pixels_uv:
        cx = round((u+.5)*native_w/image_size[0]-.5)
        cy = round((v+.5)*native_h/image_size[1]-.5)
        xs = torch.arange(max(0,cx-3),min(native_w,cx+4),device=image_tensor.device,dtype=torch.float32)
        ys = torch.arange(max(0,cy-3),min(native_h,cy+4),device=image_tensor.device,dtype=torch.float32)
        xx = ((xs+.5)*(canonical_size/native_w)-.5).clamp(min=0)
        yy = ((ys+.5)*(canonical_size/native_h)-.5).clamp(min=0)
        x0,y0 = xx.long(),yy.long()
        x1,y1 = (x0+1).clamp(max=canonical_size-1),(y0+1).clamp(max=canonical_size-1)
        rect = (int(y0.min()),int(y1.max())+1,int(x0.min()),int(x1.max())+1)
        plan = {};root.plan(rect,plan);requests.append(plan)
        coordinates.append((xx,yy,x0,x1,y0,y1,rect))
    active = {34}
    for plan in requests:
        for name in ("latent0","latent1","high","middle"):
            node = leaf_nodes[name]
            if node in plan:
                active.update(_patches_for_rect(plan[node],3 if name=="middle" else 5,
                                               6 if name=="middle" else 3,25 if name=="middle" else 0))
    approximate = False
    policy_mode = (patch_policy or {}).get("mode","exact")
    if policy_mode == "all":
        active = set(range(35))
    elif policy_mode == "cover":
        approximate = True
        centres = [(float(c[0].mean()),float(c[1].mean())) for c in coordinates]
        # canonical 1536-px coordinates -> 24-token-window merge grids (16 px/token at 1536 and 768)
        active = {34}
        active.update(_cover_patches([(x/16,y/16) for x,y in centres],5,3,patch_policy.get("k0")))
        active.update(_cover_patches([(x/32,y/32) for x,y in centres],3,6,patch_policy.get("k1"),25))
    elif policy_mode != "exact":
        raise ValueError(f"Unknown patch policy {policy_mode}")
    patch_ids = sorted(active)
    encoder = model.encoder
    x = image_tensor.unsqueeze(0) if image_tensor.ndim==3 else image_tensor
    x = F.interpolate(x,size=(canonical_size,canonical_size),mode="bilinear",align_corners=False)
    x0,x1,x2 = encoder._create_pyramid(x)
    indices = {patch_id:i for i,patch_id in enumerate(patch_ids)}
    if replay is not None:
        rows = torch.tensor(patch_ids)
        final,latent0,latent1 = (replay[k][rows] for k in ("final","latent0","latent1"))
        global_feature = None
    else:
        if patch_execution == "reference":
            patches = torch.cat((encoder.split(x0,.25),encoder.split(x1,.5),x2),dim=0)
            if patches.shape[0] != 35:
                raise RuntimeError("Unexpected official pyramid patch layout")
            selected = patches[patch_ids]
        else:
            selected = select_pyramid_patches((x0,x1,x2),patch_ids)
        patch_encoder = encoder.patch_encoder
        radius = getattr(patch_encoder,"_tome_protect_radius",-1)
        if hasattr(patch_encoder,"_tome_mask"):
            centers = [(float(c[0].mean()),float(c[1].mean())) for c in coordinates]
            patch_encoder._tome_mask = _token_protect_mask(patch_ids,centers,radius) if radius >= 0 else None
        try:
            with _fp32_phase(patch_encoder,lossless_half_storage):
                encoded = patch_encoder(selected)
        finally:
            if hasattr(patch_encoder,"_tome_mask"):
                patch_encoder._tome_mask = patch_encoder._tome_part_mask = None
        final = encoder.reshape_feature(encoded,24,24)
        latent0 = encoder.reshape_feature(encoder.backbone_highres_hook0,24,24)
        latent1 = encoder.reshape_feature(encoder.backbone_highres_hook1,24,24)
    low_patch = final[indices[34]:indices[34]+1]
    if replay is not None:
        raw_global = replay["global_raw"]
    else:
        with _fp32_phase(encoder.image_encoder,lossless_half_storage):
            raw_global = encoder.reshape_feature(encoder.image_encoder(x2),24,24)
    if capture is not None:
        capture.update(final=final,latent0=latent0,latent1=latent1,global_raw=raw_global,patch_ids=patch_ids)
    gnode = leaf_nodes["global"]
    if getattr(model,"_f_roi_global",False) and focal_native_px is not None and any(gnode in plan for plan in requests):
        # F (exact up to float rounding): upsample2 / upsample_lowres / fuse_lowres are pointwise or
        # k=stride=2 transposed convs, so the 48x48 global feature is needed only where a landmark plan
        # reads it (the plan rect already contains every CNN halo). One small crop per landmark.
        global_parts = []
        for plan in requests:
            if gnode not in plan:
                continue
            r = plan[gnode]
            cy0,cy1,cx0,cx1 = r[0]//2,(r[1]+1)//2,r[2]//2,(r[3]+1)//2
            low_part,raw_part = low_patch[...,cy0:cy1,cx0:cx1],raw_global[...,cy0:cy1,cx0:cx1]
            global_parts.append(((2*cy0,2*cy1,2*cx0,2*cx1),
                                 encoder.fuse_lowres(torch.cat((encoder.upsample2(low_part),
                                                                encoder.upsample_lowres(raw_part)),dim=1))))

        def read_global(rect):
            y0,y1,x0,x1 = rect
            for (ay0,ay1,ax0,ax1),feature in global_parts:
                if ay0 <= y0 and y1 <= ay1 and ax0 <= x0 and x1 <= ax1:
                    return _crop_region(feature,(ay0,ay1,ax0,ax1),rect)
            raise RuntimeError("Global ROI crop does not cover a requested rectangle")
    else:
        global_feature = encoder.fuse_lowres(torch.cat((encoder.upsample2(low_patch),
                                                       encoder.upsample_lowres(raw_global)),dim=1))
        read_global = lambda rect:_crop_region(global_feature,(0,48,0,48),rect)
    # Only the global low-resolution features feed FOV in the official decoder.
    if focal_native_px is None:
        if not hasattr(model, "fov"):
            raise ValueError("No FOV branch and no externally supplied focal length")
        lowres = model.decoder.convs[-1](global_feature)
        with _fp32_phase(model.fov,lossless_half_storage):
            fov = model.fov(x,lowres)
        focal_tensor = (.5*native_w/torch.tan(.5*torch.deg2rad(fov.float()))).squeeze()
    else:
        if not math.isfinite(float(focal_native_px)) or float(focal_native_px) <= 0:
            raise ValueError("Invalid supplied native focal length")
        focal_tensor = torch.as_tensor(focal_native_px,device=x.device,dtype=torch.float32)
    inverse_scale = native_w/focal_tensor
    if approximate:
        grid = {0:(96,5,3,0),1:(48,3,6,25)}
        has_level = {0:any(i<25 for i in indices),1:any(25<=i<34 for i in indices)}

        def level_read(feat,level,rect):
            """Computed windows of this level; else bilinear x2 of the next coarser level
            (level2 = patch 34 feature map, which is always computed)."""
            y0,y1,x0,x1 = rect
            if level == 2:
                return feat[indices[34]:indices[34]+1,:,y0:y1,x0:x1]
            size,steps,padding,offset = grid[level]
            if has_level[level]:
                return _merge_region_approx(feat,indices,rect,steps,padding,offset)
            cy0,cy1 = max(0,y0//2-1),min(size//2,(y1-1)//2+2)
            cx0,cx1 = max(0,x0//2-1),min(size//2,(x1-1)//2+2)
            coarse = level_read(feat,level+1,(cy0,cy1,cx0,cx1))
            up = F.interpolate(coarse,scale_factor=2,mode="bilinear",align_corners=False)
            return up[...,y0-2*cy0:y1-2*cy0,x0-2*cx0:x1-2*cx0]

        readers = {
            "latent0":lambda rect:level_read(latent0,0,rect),
            "latent1":lambda rect:level_read(latent1,0,rect),
            "high":lambda rect:level_read(final,0,rect),
            "middle":lambda rect:level_read(final,1,rect),
            "global":read_global}
    else:
        readers = {
            "latent0":lambda rect:_merge_region(latent0,indices,rect,5,3),
            "latent1":lambda rect:_merge_region(latent1,indices,rect,5,3),
            "high":lambda rect:_merge_region(final,indices,rect,5,3),
            "middle":lambda rect:_merge_region(final,indices,rect,3,6,25),
            "global":read_global}
    samples = []
    for plan,coordinate in zip(requests,coordinates):
        xx,yy,ix0,ix1,iy0,iy1,rect = coordinate
        inverse = root.evaluate(plan,{},readers).squeeze(0).squeeze(0)*inverse_scale
        ix0,ix1,iy0,iy1 = ix0-rect[2],ix1-rect[2],iy0-rect[0],iy1-rect[0]
        wx,wy = xx-xx.long(),yy-yy.long()
        top = inverse[iy0[:,None],ix0[None,:]]*(1-wx)+inverse[iy0[:,None],ix1[None,:]]*wx
        bottom = inverse[iy1[:,None],ix0[None,:]]*(1-wx)+inverse[iy1[:,None],ix1[None,:]]*wx
        depth = 1.0/torch.clamp(top*(1-wy[:,None])+bottom*wy[:,None],min=1e-4,max=1e4)
        values = depth.float().cpu().numpy()
        valid = values[np.isfinite(values)&(values>0)]
        if not valid.size:
            raise ValueError("No valid trained-model depth at landmark")
        samples.append(float(np.median(valid)))
    return float(focal_tensor.item()),samples,{"patches_computed":len(patch_ids),
           "total_pyramid_patches":35,"computed_patch_ids":patch_ids,
           "native_output_shape_hw":[native_h,native_w],
           "full_attention_inside_every_selected_patch":True,
           "full_global_image_encoder":True,"fov_executed":focal_native_px is None,
           "synthetic_feature_filling":False,"approximate_patch_policy":patch_policy if approximate else None}


# The WGS84 transforms and geometric solver below are retained from V2.
# They take only physical inputs and model predictions, never reference positions.


def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    lat = math.radians(float(lat_deg))
    lon = math.radians(float(lon_deg))
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    return np.array([
        (n + alt_m) * cos_lat * math.cos(lon),
        (n + alt_m) * cos_lat * math.sin(lon),
        (n * (1.0 - WGS84_E2) + alt_m) * sin_lat,
    ], dtype=float)


def ecef_to_geodetic(xyz: np.ndarray) -> Tuple[float, float, float]:
    x, y, z = float(xyz[0]), float(xyz[1]), float(xyz[2])
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    if p < 1e-12:
        lat = math.copysign(math.pi / 2.0, z)
        h = abs(z) - WGS84_B
        return math.degrees(lat), math.degrees(lon), h

    theta = math.atan2(z * WGS84_A, p * WGS84_B)
    sin_theta = math.sin(theta)
    cos_theta = math.cos(theta)

    lat = math.atan2(
        z + WGS84_EP2 * WGS84_B * (sin_theta**3),
        p - WGS84_E2 * WGS84_A * (cos_theta**3),
    )
    sin_lat = math.sin(lat)
    cos_lat = math.cos(lat)
    n = WGS84_A / math.sqrt(1.0 - WGS84_E2 * sin_lat * sin_lat)
    h = p / cos_lat - n
    return math.degrees(lat), math.degrees(lon), h


def enu_rotation_matrix(lat_ref_deg: float, lon_ref_deg: float) -> np.ndarray:
    lat = math.radians(float(lat_ref_deg))
    lon = math.radians(float(lon_ref_deg))
    sin_lat, cos_lat = math.sin(lat), math.cos(lat)
    sin_lon, cos_lon = math.sin(lon), math.cos(lon)
    return np.array([
        [-sin_lon, cos_lon, 0.0],
        [-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat],
        [cos_lat * cos_lon, cos_lat * sin_lon, sin_lat],
    ], dtype=float)


def wgs84_to_enu(
    gps_point: Tuple[float, float, float],
    ref_gps: Tuple[float, float, float]
) -> np.ndarray:
    ref_ecef = geodetic_to_ecef(ref_gps[0], ref_gps[1], ref_gps[2])
    r_rot = enu_rotation_matrix(ref_gps[0], ref_gps[1])
    pt_ecef = geodetic_to_ecef(gps_point[0], gps_point[1], gps_point[2])
    return r_rot @ (pt_ecef - ref_ecef)


def enu_to_wgs84(
    enu_point: np.ndarray,
    ref_gps: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    ref_ecef = geodetic_to_ecef(ref_gps[0], ref_gps[1], ref_gps[2])
    r_rot = enu_rotation_matrix(ref_gps[0], ref_gps[1])
    pt_ecef = ref_ecef + r_rot.T @ np.asarray(enu_point, dtype=float)
    return ecef_to_geodetic(pt_ecef)


def solve_camera_position_gauss_newton(
    landmarks: List[LandmarkData],
    focal_px: float,
    image_size: Tuple[int, int],
    h_fixed: float,
    max_iters: int = 50,
    tolerance: float = 1e-6,
) -> Tuple[np.ndarray, float, float, float, float, float, float, float, Dict[str, float], Dict[str, float], Dict[str, Any]]:
    # Index landmarks left-to-right by pixel u so s02 (widest pair), the sin_tri vertex and the
    # half-plane pair do not depend on the JSON order (permuting it changed errors by up to ~30 m).
    input_ids = [lm.id for lm in landmarks]
    landmarks = sorted(landmarks, key=lambda lm: float(lm.pixel_uv[0]))
    solve_ids = [lm.id for lm in landmarks]
    w_img, h_img = image_size
    cx = w_img * 0.5
    cy = h_img * 0.5
    inv_f = 1.0 / float(focal_px)
    inv_half_diag = 1.0 / max(math.hypot(cx, cy), 1e-9)

    uv_arr = np.array([lm.pixel_uv for lm in landmarks], dtype=float)  # (3, 2)
    z_arr = np.array([lm.depth_m for lm in landmarks], dtype=float)     # (3,)
    enu_arr = np.array([lm.enu for lm in landmarks], dtype=float)       # (3, 3)

    du = uv_arr[:, 0] - cx
    dv = uv_arr[:, 1] - cy
    ecc_arr = np.hypot(du, dv) * inv_half_diag

    cam_vecs = np.column_stack((du * inv_f * z_arr, dv * inv_f * z_arr, z_arr))  # (3, 3)
    d3d_raw_arr = np.linalg.norm(cam_vecs, axis=1)                                # (3,)
    unit_rays = cam_vecs / np.maximum(d3d_raw_arr[:, None], 1e-9)                 # (3, 3)

    for i, lm in enumerate(landmarks):
        lm.d3d_raw_m = float(d3d_raw_arr[i])

    cos_mat = np.clip(unit_rays @ unit_rays.T, -1.0, 1.0)
    c01, c02, c12 = float(cos_mat[0, 1]), float(cos_mat[0, 2]), float(cos_mat[1, 2])

    l01 = float(np.linalg.norm(enu_arr[0] - enu_arr[1]))
    l02 = float(np.linalg.norm(enu_arr[0] - enu_arr[2]))
    l12 = float(np.linalg.norm(enu_arr[1] - enu_arr[2]))

    pairwise_angles_deg = {
        "0_1": math.degrees(math.acos(c01)),
        "0_2": math.degrees(math.acos(c02)),
        "1_2": math.degrees(math.acos(c12)),
    }
    pairwise_distances_m = {"0_1": l01, "0_2": l02, "1_2": l12}

    cos_alpha_02 = c02
    angle_deg_02 = pairwise_angles_deg["0_2"]

    denom_sq_02 = (
        d3d_raw_arr[0] ** 2
        + d3d_raw_arr[2] ** 2
        - 2.0 * d3d_raw_arr[0] * d3d_raw_arr[2] * cos_alpha_02
    )
    scale_s02_raw = l02 / math.sqrt(max(1e-9, float(denom_sq_02)))

    v10 = enu_arr[0, :2] - enu_arr[1, :2]
    v12 = enu_arr[2, :2] - enu_arr[1, :2]
    norm_prod = max(float(np.linalg.norm(v10) * np.linalg.norm(v12)), 1e-9)
    sin_tri = abs(float(v10[0] * v12[1] - v10[1] * v12[0])) / norm_prod
    cos_tri = float(np.dot(v10, v12)) / norm_prod

    # Paper's two-branch rule; it is discontinuous at cos_tri=-0.25 / sin_tri=0.90, so the branch is reported.
    near_right_triangle = cos_tri > -0.25 and sin_tri > 0.90
    if near_right_triangle:
        base_lambda = 1e-3
    else:
        base_lambda = 0.35 / max(sin_tri * sin_tri, 0.02)

    d_calib = scale_s02_raw * d3d_raw_arr.copy()
    reg_weights = base_lambda / (1.0 + 4.0 * (ecc_arr ** 2))
    inv_raw_norm_sq = 1.0 / max(float(np.dot(d3d_raw_arr, d3d_raw_arr)), 1e-9)
    eye3 = np.eye(3)

    J_mat = np.zeros((6, 3), dtype=float)
    J_mat[3, 0] = reg_weights[0]
    J_mat[4, 1] = reg_weights[1]
    J_mat[5, 2] = reg_weights[2]
    res_vec = np.zeros(6, dtype=float)

    for _ in range(max_iters):
        d0, d1, d2 = float(d_calib[0]), float(d_calib[1]), float(d_calib[2])
        lc01 = math.sqrt(max(1e-9, d0 * d0 + d1 * d1 - 2.0 * d0 * d1 * c01))
        lc02 = math.sqrt(max(1e-9, d0 * d0 + d2 * d2 - 2.0 * d0 * d2 * c02))
        lc12 = math.sqrt(max(1e-9, d1 * d1 + d2 * d2 - 2.0 * d1 * d2 * c12))

        res_vec[0] = lc01 - l01
        res_vec[1] = lc02 - l02
        res_vec[2] = lc12 - l12

        s_cur = float(np.dot(d_calib, d3d_raw_arr)) * inv_raw_norm_sq
        res_vec[3:] = reg_weights * (d_calib - s_cur * d3d_raw_arr)

        J_mat[0, 0] = (d0 - d1 * c01) / lc01
        J_mat[0, 1] = (d1 - d0 * c01) / lc01
        J_mat[1, 0] = (d0 - d2 * c02) / lc02
        J_mat[1, 2] = (d2 - d0 * c02) / lc02
        J_mat[2, 1] = (d1 - d2 * c12) / lc12
        J_mat[2, 2] = (d2 - d1 * c12) / lc12

        JtJ = J_mat.T @ J_mat
        damping = 1e-6 * max(float(JtJ[0, 0] + JtJ[1, 1] + JtJ[2, 2]), 1e-6) * eye3
        delta_d = np.linalg.solve(JtJ + damping, -(J_mat.T @ res_vec))
        d_calib = np.maximum(0.5, d_calib + delta_d)

        if float(np.dot(delta_d, delta_d)) < tolerance * tolerance:
            break

    scale_s = float(np.mean(d_calib / np.maximum(d3d_raw_arr, 1e-9)))

    delta_h_arr = h_fixed - enu_arr[:, 2]
    range_clamped = bool(np.any(d_calib ** 2 - delta_h_arr ** 2 < 0.01))  # height >= slant range
    r_target = np.maximum(0.1, np.sqrt(np.maximum(0.01, d_calib ** 2 - delta_h_arr ** 2)))

    pts_xy = enu_arr[:, :2]
    r_norm = r_target / max(float(np.mean(r_target)), 1e-9)
    wnls_weights = 1.0 / ((r_norm ** 2) * (1.0 + 2.0 * (ecc_arr ** 2)))
    wnls_weights /= float(np.mean(wnls_weights))

    for i, lm in enumerate(landmarks):
        lm.d3d_calib_m = float(d_calib[i])
        lm.r_ground_m = float(r_target[i])
        lm.wnls_weight = float(wnls_weights[i])

    # Half-plane side from the pixel order (Sec. 3.5): u0 < u2 <=> [(p0-R)x(p2-R)]_z < 0.
    expected_cross_sign = -1.0 if uv_arr[0, 0] < uv_arr[2, 0] else 1.0

    def half_plane_ok(xy):
        vec0 = pts_xy[0, None, :] - xy
        vec2 = pts_xy[2, None, :] - xy
        return (vec0[:, 0] * vec2[:, 1] - vec0[:, 1] * vec2[:, 0]) * expected_cross_sign > 0.0

    # 72 starting points on a circle (radius = mean range) around the landmark
    # centroid; starts violating the half-plane constraint are discarded.
    centroid = np.mean(pts_xy, axis=0)
    mean_r = float(np.mean(r_target))
    cands = centroid[None, :] + mean_r * _UNIT_CIRCLE_72
    valid_mask = half_plane_ok(cands)
    states = (cands[valid_mask] if np.any(valid_mask) else cands).copy()
    n_starts = states.shape[0]

    lm_damping_factor = 1e-6 if sin_tri > 0.35 else 1e-3

    # Multi-start WNLS Gauss-Newton with LM damping, eq. (10), vectorised over starts.
    active = np.ones(n_starts, dtype=bool)
    iterations = np.zeros(n_starts, dtype=int)
    for _ in range(max_iters):
        diff = states[active, None, :] - pts_xy[None, :, :]               # (K, 3, 2)
        r_calc = np.maximum(np.hypot(diff[..., 0], diff[..., 1]), 1e-9)   # (K, 3)
        residuals = r_calc - r_target[None, :]
        J = diff / r_calc[..., None]
        wJ = wnls_weights[None, :, None] * J

        a00 = np.sum(wJ[..., 0] * J[..., 0], axis=1)
        a01 = np.sum(wJ[..., 0] * J[..., 1], axis=1)
        a11 = np.sum(wJ[..., 1] * J[..., 1], axis=1)
        dmp = lm_damping_factor * np.maximum(a00 + a11, 1e-6)
        a00 = a00 + dmp
        a11 = a11 + dmp
        det = np.maximum(a00 * a11 - a01 * a01, 1e-12)

        grad0 = np.sum(wJ[..., 0] * residuals, axis=1)
        grad1 = np.sum(wJ[..., 1] * residuals, axis=1)
        step = np.column_stack((-(a11 * grad0 - a01 * grad1) / det,
                                -(-a01 * grad0 + a00 * grad1) / det))

        current = states[active]
        accepted = half_plane_ok(current + step)
        states[active] = current + np.where(accepted[:, None], 1.0, 0.25) * step
        iterations[active] += 1

        still = np.sum(step * step, axis=1) >= tolerance * tolerance
        active[np.flatnonzero(active)[~still]] = False
        if not np.any(active):
            break

    # Keep the constrained solution with the lowest weighted objective, eq. (9).
    final_all = np.hypot(states[:, None, 0] - pts_xy[None, :, 0], states[:, None, 1] - pts_xy[None, :, 1])
    cost_all = np.sum(wnls_weights[None, :] * (final_all - r_target[None, :]) ** 2, axis=1)
    feasible = half_plane_ok(states)
    best = int(np.argmin(np.where(feasible, cost_all, np.inf))) if np.any(feasible) else int(np.argmin(cost_all))
    state = states[best]
    solver_info = {"starts": int(n_starts), "iterations": int(iterations[best]), "max_iterations": int(max_iters),
                   "objective": float(cost_all[best]), "half_plane_satisfied": bool(feasible[best]),
                   "best_infeasible_objective": float(np.min(cost_all[~feasible])) if np.any(~feasible) else None,
                   "lambda_branch": "near_right_triangle" if near_right_triangle else "regularised",
                   "range_clamped": range_clamped,
                   "solve_order_ids": solve_ids, "input_order_left_to_right": input_ids == solve_ids}

    final_dists = final_all[best]
    rmse = float(np.sqrt(np.mean((final_dists - r_target) ** 2)))
    cam_pos_enu = np.array([state[0], state[1], h_fixed], dtype=float)

    return (
        cam_pos_enu,
        scale_s,
        cos_alpha_02,
        angle_deg_02,
        l02,
        rmse,
        scale_s02_raw,
        sin_tri,
        pairwise_angles_deg,
        pairwise_distances_m,
        solver_info,
    )


def solution_quality(info, range_rmse, sin_tri, landmarks, focal_px, image_size):
    """Self-check from inputs and solver outputs only (never GT). Flags; never alters the position."""
    mean_range = float(np.mean([lm.r_ground_m for lm in landmarks]))
    hfov = math.degrees(2.0 * math.atan(image_size[0] / (2.0 * focal_px)))
    mirror = info["best_infeasible_objective"]
    checks = {"solver_hit_max_iterations": info["iterations"] >= info["max_iterations"],
              "half_plane_not_satisfied": not info["half_plane_satisfied"],
              "mirror_side_fits_much_better": mirror is not None and mirror < 0.5 * info["objective"],
              "range_rmse_above_10pct_of_mean_range": range_rmse > 0.1 * mean_range,
              "camera_height_not_below_slant_range": info["range_clamped"],
              "weak_triangle_sin_below_0_15": sin_tri < 0.15,
              "horizontal_fov_outside_15_120_deg": not 15.0 <= hfov <= 120.0}
    flags = [name for name, hit in checks.items() if hit]
    return {"low_confidence": bool(flags), "flags": flags, "horizontal_fov_deg": hfov}


def evaluate_position(camera_enu, reference_gps, ground_truth):
    """Post-solve assessment only; never supplies inputs to the estimator."""
    if ground_truth is None:
        return {"horizontal_error_m": None, "vertical_error_m": None, "error_3d_m": None}
    if isinstance(ground_truth, dict):
        latitude = float(ground_truth["latitude"])
        longitude = float(ground_truth["longitude"])
        height = ground_truth.get("height")
    else:
        latitude, longitude = float(ground_truth[0]), float(ground_truth[1])
        height = ground_truth[2] if len(ground_truth) > 2 else None
    if not np.isfinite([latitude, longitude]).all() or not (-90 <= latitude <= 90 and -180 <= longitude <= 180):
        raise ValueError("Invalid evaluation-only ground truth")
    # Missing GT altitude does not imply zero vertical error.
    gt = wgs84_to_enu((latitude, longitude, float(height) if height is not None else reference_gps[2]), reference_gps)
    horizontal = float(np.linalg.norm(camera_enu[:2]-gt[:2]))
    return {"horizontal_error_m": horizontal,
            "vertical_error_m": float(abs(camera_enu[2]-gt[2])) if height is not None else None,
            "error_3d_m": float(np.linalg.norm(camera_enu-gt)) if height is not None else None}


def compare_baseline(result, baseline_path, image_sha256, runner):
    """Read historical results AFTER prediction. Report failure, never repair it."""
    path = Path(baseline_path).resolve()
    previous = json.loads(path.read_text(encoding="utf-8-sig"))
    manifest_path = path.with_name("run_manifest.json")
    if not manifest_path.is_file():
        raise ValueError("Baseline needs its run_manifest.json to exclude replay/synthetic runs")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    depth = manifest.get("depth", {})
    metadata = depth.get("inference_metadata", {})
    allowed = {"depth_pro": {"live_depth_pro", "live_depth_pro_edge_roi"},
               "depth_anything_v2": {"live_depth_anything_v2"}}
    expected_backend = "apple_depth_pro" if runner.backbone == "depth_pro" else runner.backbone
    if manifest.get("status") != "complete" or depth.get("mode") not in allowed[runner.backbone] or metadata.get("backend") != expected_backend:
        raise ValueError("Baseline must be a completed real-model run of the same backbone")
    old_image = Path(manifest.get("image_path", ""))
    old_hash = metadata.get("image_sha256", manifest.get("image_sha256"))
    if old_hash is None and old_image.is_file():
        old_hash = sha256_file(old_image)
    if old_hash != image_sha256:
        raise ValueError("Cannot verify that baseline and V3 use identical image bytes")
    old_landmarks = previous.get("landmarks", [])
    if len(old_landmarks) != len(result["landmarks"]):
        raise ValueError("Baseline landmarks are missing")
    for old, new in zip(old_landmarks, result["landmarks"]):
        if old["id"] != new["id"] or not np.allclose(old["pixel_uv"], new["pixel_uv"], atol=1e-5, rtol=0) or not np.allclose(old["gps"], new["gps"], atol=1e-9, rtol=0):
            raise ValueError("Baseline uses different landmark measurements")
    old_gt = previous.get("ground_truth_evaluation_only")
    new_gt = result.get("ground_truth_evaluation_only")
    if not isinstance(old_gt, dict) or not isinstance(new_gt, dict) or any(abs(float(old_gt[k])-float(new_gt[k])) > 1e-10 for k in ("latitude", "longitude")):
        raise ValueError("Baseline evaluation uses different/missing ground-truth latitude or longitude")
    prior_error = previous.get("horizontal_error_m")
    current_error = result.get("horizontal_error_m")
    if prior_error is None or current_error is None or not np.isfinite([prior_error, current_error]).all():
        raise ValueError("Both runs need measured horizontal evaluation errors")
    delta = float(current_error)-float(prior_error)
    previous_latency = previous.get("inflight_drone_latency_sec")
    current_latency = result["inflight_drone_latency_sec"]
    return {"status": "pass" if delta <= 2.0 else "fail",
            "criterion": "each_image_horizontal_error_increase_at_most_2_metres",
            "baseline_file": str(path), "old_horizontal_error_m": prior_error,
            "new_horizontal_error_m": current_error, "increase_m": delta,
            "limit_m": 2.0, "old_height_fixed_m": previous.get("height_fixed_m"),
            "new_height_fixed_m": result["height_fixed_m"],
            "old_inflight_latency_s": previous_latency,
            "new_inflight_latency_s": current_latency,
            "historical_speed_ratio": float(previous_latency)/current_latency if previous_latency else None,
            "timing_caveat": "Historical runs may have different CPU load/thread settings; not a controlled speed benchmark"}


def run_pipeline(config_path, image_path=None, output_dir=None, runner=None,
                 camera_height_override=None, focal_px=None, focal_35mm=None,
                 baseline=None, plots=False):
    """Compute a fresh result. Baseline and GT cannot alter the solved position."""
    start = time.perf_counter()
    output = (None if output_dir is False else
              Path(output_dir) if output_dir else Path(__file__).resolve().parent / "outputs")
    manifest = {"stage": "v3-real-checkpoint-full-network", "status": "running",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "ground_truth_usage": "evaluation_only_after_position_solved",
                "runtime": {"platform": platform.platform(), "machine": platform.machine(),
                            "python": platform.python_version(), "cpu_count": os.cpu_count()},
                "no_fake_depth_or_result_replay": True}
    try:
        config_file, image_file, data, landmarks, size, height, orientation = read_inputs(
            config_path, image_path, camera_height_override)
        manifest.update({"config_path": str(config_file), "image_path": str(image_file),
                         "image_size_wh": list(size), "height_m": height,
                         "exif_orientation_tag": orientation})
        if runner is None:
            runner = DepthRunner(backbone="depth_pro", patch_batch=4,
                                 patch_mlp_precision="int8", int8_mlp_scope="fc1",
                                 patch_execution="selected", extra_int8="patch_qkv_proj_image_fc1")
        input_end = time.perf_counter()
        camera_config = {key:data[key] for key in ("camera_focal_px","camera_focal_35mm_equiv") if key in data}
        focal, depths, inference = runner.predict(image_file, [lm.pixel_uv for lm in landmarks],
                                                  size, camera_config, focal_px, focal_35mm)
        geometry_start = time.perf_counter()
        reference = landmarks[0].gps
        for lm, value in zip(landmarks, depths):
            lm.enu = wgs84_to_enu(lm.gps, reference)
            lm.depth_m = value
        (position, scale, cosine, angle, distance, residual, initial_scale,
         conditioning, angles, distances, wnls_info) = solve_camera_position_gauss_newton(landmarks, focal, size, height)
        gps = enu_to_wgs84(position, reference)
        solver_seconds = time.perf_counter()-geometry_start
        if not wnls_info["input_order_left_to_right"]:
            print(f"NOTE: landmarks reordered left-to-right by pixel u for solving: {wnls_info['solve_order_ids']}")
        quality = solution_quality(wnls_info, residual, conditioning, landmarks, focal, size)
        if quality["low_confidence"]:
            print(f"WARN low-confidence solution: {', '.join(quality['flags'])}")
        # Ground truth and historical outputs first become relevant here.
        ground_truth = data.get("ground_truth_gps")
        try:
            evaluation = evaluate_position(position, reference, ground_truth)
            if isinstance(ground_truth, dict) and ground_truth.get("height") is not None:
                gt_enu = wgs84_to_enu((float(ground_truth["latitude"]),
                                      float(ground_truth["longitude"]),
                                      float(ground_truth["height"])), reference)
                max_range = max(float(np.linalg.norm(lm.enu-gt_enu)) for lm in landmarks)
                evaluation.update({"evaluation_max_true_landmark_range_3d_m": max_range,
                                   "horizontal_error_percent_of_max_true_range": 100*evaluation["horizontal_error_m"]/max_range,
                                   "error_3d_percent_of_max_true_range": 100*evaluation["error_3d_m"]/max_range,
                                   "pass_5_percent_3d": evaluation["error_3d_m"] <= .05*max_range})
        except (TypeError, ValueError, KeyError, IndexError) as exc:
            # A malformed evaluation-only block must not discard the solved position.
            evaluation = {**evaluate_position(position, reference, None),
                          "ground_truth_error": f"{type(exc).__name__}: {exc}"}
        result = {"version": VERSION, "backbone": runner.backbone,
                  "camera_enu_m": position.tolist(), "camera_gps_wgs84": list(gps),
                  "height_fixed_m": height, "height_is_measured_input_not_estimated": True,
                  "focal_px": focal, "scale_s_effective": scale,
                  "scale_s02_initial": initial_scale, "triangle_sin_conditioning": conditioning,
                  "cos_alpha_02": cosine, "alpha_02_deg": angle, "L02_m": distance,
                  "pairwise_angles_deg": angles, "pairwise_distances_m": distances,
                  "range_rmse_m": residual, "wnls_solver": wnls_info, "quality": quality,
                  "geometry_solver_sec": solver_seconds, **evaluation,
                  "ground_truth_evaluation_only": data.get("ground_truth_gps"),
                  "inflight_drone_latency_sec": inference["timings_s"]["depth_total"]+solver_seconds,
                  "preflight_model_load_sec": inference["timings_s"]["model_load_this_call"],
                  "landmarks": [{"id": lm.id, "pixel_uv": list(lm.pixel_uv), "gps": list(lm.gps),
                                 "enu_m": lm.enu.tolist(), "depth_z_m": lm.depth_m,
                                 "range_raw_m": lm.d3d_raw_m, "range_scaled_m": lm.d3d_calib_m,
                                 "ground_range_m": lm.r_ground_m, "wnls_weight": lm.wnls_weight}
                                for lm in landmarks]}
        image_hash = sha256_file(image_file)
        manifest.update({"depth": inference, "image_sha256": image_hash,
                         "config_sha256": sha256_file(config_file),
                         "source_sha256": {p.name: sha256_file(p) for p in
                                           (Path(__file__), Path(__file__).with_name("main_v3.py")) if p.is_file()},
                         "timings_s": {"input_validation": input_end-start, "geometry_solver": solver_seconds},
                         "peak_process_rss_mib": peak_rss_mib(),
                         "process_memory": memory_metrics()})
        if baseline is not None:
            result["baseline_comparison"] = compare_baseline(result, baseline, image_hash, runner)
        if plots and output is not None:
            export_plots(image_file, result, output)
        result["total_pipeline_sec"] = time.perf_counter()-start
        manifest["status"] = "complete"
        manifest["timings_s"]["total_before_report_write"] = result["total_pipeline_sec"]
        manifest["timing_scope"] = "inflight = image preprocessing + real model inference + depth sampling + geometry; excludes boot, hashing, plots, reports and camera capture"
        if output is not None:
            write_json(output/"result_full_precision.json", result)
            write_json(output/"run_manifest.json", manifest)
        else:
            result["run_manifest"] = manifest
        error = result["horizontal_error_m"]
        print(f"{image_file.name} | {runner.backbone} | latency={result['inflight_drone_latency_sec']:.4f}s | horizontal_error={error}m")
        if baseline is not None:
            print("2m criterion:", result["baseline_comparison"]["status"],
                  "increase_m=", result["baseline_comparison"]["increase_m"])
        return result
    except Exception as exc:
        manifest.update({"status": "failed", "error": {"type": type(exc).__name__, "message": str(exc)}})
        if output is not None:
            write_json(output/"run_manifest.json", manifest)
        raise


def export_plots(image_path, result, output):
    """Lazy optional plotting: no plotting imports/cost in flight mode."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")
        original = image.size
        image.thumbnail((1600, 1600))
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.imshow(image)
    for lm in result["landmarks"]:
        u, v = lm["pixel_uv"]
        x, y = u*image.width/original[0], v*image.height/original[1]
        ax.scatter(x, y)
        ax.annotate(lm["id"], (x, y))
    ax.set_title("V3 input landmarks")
    fig.savefig(output/"01_landmarks.png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 7))
    points = np.array([lm["enu_m"] for lm in result["landmarks"]])
    ax.scatter(points[:, 0], points[:, 1], label="Landmarks")
    ax.scatter(*result["camera_enu_m"][:2], marker="x", label="Estimated camera")
    ax.set(xlabel="East (m)", ylabel="North (m)", title="V3 local ENU position")
    ax.axis("equal")
    ax.legend()
    fig.savefig(output/"02_position_enu.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

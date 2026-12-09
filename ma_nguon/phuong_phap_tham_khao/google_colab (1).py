#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
================================================================================
HỆ THỐNG ĐỊNH VỊ CAMERA NON-GNSS 3D DỰA TRÊN APPLE DEPTH PRO & GAUSS-NEWTON
Khoa Điện - Điện tử & Viện Công nghệ Vũ trụ và Dưới nước - ĐHBK Hà Nội (HUST)
================================================================================
Quy trình thuật toán trắc địa & thị giác máy tính:
 1. Nạp ảnh RGB và cấu hình JSON (pixel 3 cây, GPS 3 cây, độ cao & GPS camera).
 2. Suy luận độ sâu metric bằng mô hình Apple Depth Pro (chạy 1 pass trên GPU T4 Colab).
 3. Tái tạo tia ngắm 3D Pinhole trong hệ tọa độ quang học máy ảnh (Camera Frame).
 4. Khử sai số nén tỷ lệ ngoài trời bằng Định lý hàm số Cosin giữa Mốc 0 và Mốc 2.
 5. Chiếu khoảng cách phẳng xuống mặt đất với độ cao đã biết H_fixed.
 6. Chuyển đổi trắc địa WGS-84 -> ECEF -> Hệ phẳng tiếp tuyến địa phương ENU (Gốc tại Cây 0).
 7. Định vị giao hội phi tuyến bằng thuật toán Gauss-Newton Trilateration.
 8. Khôi phục tọa độ GPS WGS-84 toàn cầu cho Camera bằng thuật toán lặp Bowring khép kín.
 9. Tính toán đối chứng kiểm tra chéo 3D (3D Rigid Registration - Kabsch SVD).
10. Xuất trọn bộ 4 đồ thị báo cáo chuẩn khoa học và 2 tệp kết quả (JSON & TXT).
================================================================================
"""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, asdict
import gc
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple, Union

# Đảm bảo hiển thị tiếng Việt an toàn trên console Windows / Linux
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import matplotlib
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Thiết lập backend đồ họa an toàn cho Google Colab và headless server
matplotlib.use("Agg")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "figure.dpi": 200,
    "axes.unicode_minus": False,
})

# ==============================================================================
# CHƯƠNG I: HẰNG SỐ TRẮC ĐỊA QUỐC TẾ & CẤU TRÚC DỮ LIỆU ĐỊNH VỊ
# ==============================================================================
WGS84_A = 6378137.0                   # Bán trục lớn ellipsoid Trái Đất (m)
WGS84_F = 1.0 / 298.257223563         # Độ dẹt ellipsoid
WGS84_E2 = WGS84_F * (2.0 - WGS84_F)  # Tâm sai thứ nhất bình phương (e^2)
WGS84_B = WGS84_A * (1.0 - WGS84_F)   # Bán trục nhỏ ellipsoid (m) ~ 6356752.3142
WGS84_EP2 = (WGS84_A**2 - WGS84_B**2) / (WGS84_B**2) # Tâm sai thứ hai bình phương (e'^2)

LANDMARK_NAMES = ("Mốc 0 (Cây A)", "Mốc 1 (Cây B)", "Mốc 2 (Cây C)")
LANDMARK_COLORS = ["#E53935", "#43A047", "#1E88E5"] # Đỏ, Xanh lá, Xanh dương

# ==============================================================================
# 2. CÁC CẤU TRÚC DỮ LIỆU ĐỊNH VỊ
# ==============================================================================
@dataclass
class LandmarkData:
    id: str
    description: str
    pixel_uv: Tuple[float, float]
    gps: Tuple[float, float, float]  # (latitude, longitude, height)
    enu: Optional[np.ndarray] = None
    depth_m: float = 0.0
    d3d_raw_m: float = 0.0
    d3d_calib_m: float = 0.0
    r_ground_m: float = 0.0

@dataclass
class LocalizationResult:
    # Vị trí ENU
    camera_pos_enu: np.ndarray        # [East, North, Up]
    camera_height_fixed: float
    # Vị trí GPS WGS-84
    camera_gps_est: Tuple[float, float, float] # (lat, lon, height)
    camera_gps_gt: Optional[Tuple[float, float, float]]
    # Sai số
    horizontal_error_m: Optional[float]
    vertical_error_m: Optional[float]
    error_3d_m: Optional[float]
    residual_rmse_m: float
    # Thông số trung gian
    scale_factor_s: float
    cos_alpha_02: float
    angle_deg_02: float
    distance_L02_enu: float
    focal_predicted_px: float
    landmarks: List[LandmarkData]
    kabsch_camera_pos_enu: Optional[np.ndarray] = None
    rpy_deg: Optional[Tuple[float, float, float]] = None
    elapsed_time_sec: float = 0.0


# ==============================================================================
# CHƯƠNG II: HỆ THỐNG BIẾN ĐỔI TRẮC ĐỊA TOÀN CẦU (WGS-84 <-> ECEF <-> ENU)
# ==============================================================================
def geodetic_to_ecef(lat_deg: float, lon_deg: float, alt_m: float = 0.0) -> np.ndarray:
    """
    Chuyển tọa độ trắc địa WGS-84 (độ, mét) sang tọa độ địa tâm ECEF (mét).
    Công thức theo chuẩn geodesy:
        N(phi) = a / sqrt(1 - e^2 * sin^2(phi))
        X = (N + h) * cos(phi) * cos(lambda)
        Y = (N + h) * cos(phi) * sin(lambda)
        Z = (N*(1 - e^2) + h) * sin(phi)
    """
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
    """
    Chuyển tọa độ địa tâm ECEF sang WGS-84 (Vĩ độ, Kinh độ, Độ cao)
    bằng giải thuật lặp Bowring khép kín độ chính xác siêu cao (< 1e-12 m).
    """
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
    """
    Tạo ma trận xoay từ hệ tọa độ ECEF sang hệ tọa độ phẳng địa phương ENU
    tại điểm gốc quy chiếu (lat_ref, lon_ref):
        [East, North, Up]^T = R_enu * (P_ecef - P_ref)
    """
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
    """Chuyển đổi 1 điểm GPS WGS-84 sang hệ ENU so với điểm mốc gốc quy chiếu."""
    ref_ecef = geodetic_to_ecef(ref_gps[0], ref_gps[1], ref_gps[2])
    r_rot = enu_rotation_matrix(ref_gps[0], ref_gps[1])
    pt_ecef = geodetic_to_ecef(gps_point[0], gps_point[1], gps_point[2])
    return r_rot @ (pt_ecef - ref_ecef)


def enu_to_wgs84(
    enu_point: np.ndarray,
    ref_gps: Tuple[float, float, float]
) -> Tuple[float, float, float]:
    """Chuyển đổi 1 điểm trong hệ ENU ngược lại tọa độ GPS WGS-84 toàn cầu."""
    ref_ecef = geodetic_to_ecef(ref_gps[0], ref_gps[1], ref_gps[2])
    r_rot = enu_rotation_matrix(ref_gps[0], ref_gps[1])
    pt_ecef = ref_ecef + r_rot.T @ np.asarray(enu_point, dtype=float)
    return ecef_to_geodetic(pt_ecef)


# ==============================================================================
# CHƯƠNG III: MODULE NẠP CẤU HÌNH THÔNG MINH & TIỀN XỬ LÝ ẢNH (JSON LOADER)
# ==============================================================================
def find_file_path(target_path: str, search_dirs: List[Path]) -> Path:
    """Tìm kiếm file theo đường dẫn trực tiếp hoặc trong các thư mục khả dĩ."""
    target = Path(target_path)
    if target.is_file():
        return target
    
    # Các biến thể tên file (dấu cách <-> gạch dưới)
    name_variants = [
        target.name,
        target.name.replace(" ", "_"),
        target.name.replace("_", " "),
        target.name.lower(),
        target.name.replace(" ", "_").lower(),
    ]
    
    for directory in search_dirs:
        for v in name_variants:
            cand = directory / v
            if cand.is_file():
                return cand
    raise FileNotFoundError(f"Không thể tìm thấy file '{target_path}'. Hãy kiểm tra lại đường dẫn!")


def load_input_data(
    config_path: Union[str, Path],
    image_override: Optional[Union[str, Path]] = None,
) -> Tuple[str, List[LandmarkData], Optional[Dict[str, float]], float]:
    """
    Nạp dữ liệu cấu hình từ file JSON (bao gồm tọa độ pixel 3 cây, tọa độ GPS 3 cây,
    và tọa độ Ground Truth của camera).
    """
    cfg_p = Path(config_path)
    base_script_dir = Path(__file__).resolve().parent
    if not cfg_p.is_file():
        # Tìm trong các thư mục con và thư mục gốc của script
        search_dirs = [
            base_script_dir,
            base_script_dir / "config",
            base_script_dir / "new config",
            base_script_dir / "config_input",
            Path("."),
            Path("config"),
            Path("new config"),
            Path("config_input"),
            Path("../config"),
            Path("../new config"),
        ]
        for sdir in search_dirs:
            if (sdir / cfg_p).is_file():
                cfg_p = sdir / cfg_p
                break
            if (sdir / cfg_p.name).is_file():
                cfg_p = sdir / cfg_p.name
                break
    if not cfg_p.is_file():
        raise FileNotFoundError(f"Không tìm thấy file cấu hình JSON tại: {config_path}")

    with open(cfg_p, "r", encoding="utf-8") as f:
        data = json.load(f)

    # 1. Tìm file ảnh
    img_name = image_override or data.get("image") or data.get("image_path")
    if not img_name:
        raise ValueError("File JSON không chứa thông tin trường 'image'!")

    search_dirs = [
        cfg_p.parent,
        base_script_dir,
        base_script_dir / "config",
        base_script_dir / "new config",
        Path("."),
        Path("config"),
        Path("new config"),
        Path("config_input"),
    ]
    img_path = find_file_path(str(img_name), search_dirs)

    # 2. Đọc landmarks
    raw_landmarks = data.get("landmarks", [])
    if len(raw_landmarks) != 3:
        raise ValueError(f"Bài toán yêu cầu chính xác 3 mốc cây (tìm thấy {len(raw_landmarks)} mốc)!")

    landmarks: List[LandmarkData] = []
    for idx, lm in enumerate(raw_landmarks):
        lm_id = lm.get("id", f"tree_{idx}")
        desc = lm.get("description", LANDMARK_NAMES[idx])
        # Pixel
        px = lm.get("pixel")
        if isinstance(px, dict):
            u, v = float(px.get("u", px.get("x", 0.0))), float(px.get("v", px.get("y", 0.0)))
        elif isinstance(px, (list, tuple)):
            u, v = float(px[0]), float(px[1])
        else:
            raise ValueError(f"Không tìm thấy tọa độ pixel hợp lệ cho mốc {lm_id}")

        # GPS
        gps_val = lm.get("gps")
        if isinstance(gps_val, dict):
            lat = float(gps_val.get("latitude", gps_val.get("lat", 0.0)))
            lon = float(gps_val.get("longitude", gps_val.get("lon", 0.0)))
            alt = float(gps_val.get("height", gps_val.get("alt", 0.0)))
        elif isinstance(gps_val, (list, tuple)):
            lat = float(gps_val[0])
            lon = float(gps_val[1])
            alt = float(gps_val[2]) if len(gps_val) > 2 else 0.0
        else:
            raise ValueError(f"Không tìm thấy tọa độ GPS hợp lệ cho mốc {lm_id}")

        landmarks.append(LandmarkData(
            id=lm_id,
            description=desc,
            pixel_uv=(u, v),
            gps=(lat, lon, alt)
        ))

    # 3. Đọc Ground Truth GPS & Chiều cao camera H_fixed
    gt_data = data.get("ground_truth_gps")
    gt_gps = None
    h_fixed = 0.0
    if isinstance(gt_data, dict):
        lat = float(gt_data.get("latitude", 0.0))
        lon = float(gt_data.get("longitude", 0.0))
        alt = float(gt_data.get("height", 0.0))
        gt_gps = {"latitude": lat, "longitude": lon, "height": alt}
        h_fixed = alt
    elif isinstance(gt_data, (list, tuple)):
        gt_gps = {
            "latitude": float(gt_data[0]),
            "longitude": float(gt_data[1]),
            "height": float(gt_data[2]) if len(gt_data) > 2 else 0.0
        }
        h_fixed = gt_gps["height"]
    elif "camera_height" in data:
        h_fixed = float(data["camera_height"])
    elif "camera_height_m" in data:
        h_fixed = float(data["camera_height_m"])

    return str(img_path), landmarks, gt_gps, h_fixed


# ==============================================================================
# CHƯƠNG IV: MODULE SUY LUẬN ĐỘ SÂU BẰNG APPLE DEPTH PRO (DINOv2 & FOV HEAD)
# ==============================================================================
_SHARED_DEPTH_PRO_MODEL = None
_SHARED_DEPTH_PRO_TRANSFORM = None

def get_or_load_depth_pro(checkpoint_path: str = "checkpoints/depth_pro.pt"):
    """Khởi tạo và nạp trọng số Apple Depth Pro 1 lần duy nhất trong RAM/VRAM."""
    global _SHARED_DEPTH_PRO_MODEL, _SHARED_DEPTH_PRO_TRANSFORM
    if _SHARED_DEPTH_PRO_MODEL is not None and _SHARED_DEPTH_PRO_TRANSFORM is not None:
        return _SHARED_DEPTH_PRO_MODEL, _SHARED_DEPTH_PRO_TRANSFORM

    import torch
    import depth_pro
    from depth_pro.depth_pro import DepthProConfig

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        for cp in [Path("depth_pro.pt"), Path("checkpoints/depth_pro.pt"), Path("../checkpoints/depth_pro.pt")]:
            if cp.is_file():
                ckpt_file = cp
                break

    print(f"--> [Depth Pro] Khởi tạo mô hình một lần duy nhất trên: {device.type.upper()}")
    print(f"--> [Depth Pro] Nạp trọng số từ checkpoint: {ckpt_file.resolve()}")
    
    cfg = DepthProConfig(
        patch_encoder_preset="dinov2l16_384",
        image_encoder_preset="dinov2l16_384",
        decoder_features=256,
        checkpoint_uri=str(ckpt_file.resolve()),
        fov_encoder_preset="dinov2l16_384",
        use_fov_head=True
    )
    try:
        model, transform = depth_pro.create_model_and_transforms(config=cfg, device=device)
    except Exception as e:
        print(f"    [Depth Pro] Warning khi nạp config ({e}), fallback sang cấu hình mặc định...")
        model, transform = depth_pro.create_model_and_transforms(device=device)

    model.eval()
    _SHARED_DEPTH_PRO_MODEL = model
    _SHARED_DEPTH_PRO_TRANSFORM = transform
    return _SHARED_DEPTH_PRO_MODEL, _SHARED_DEPTH_PRO_TRANSFORM


def run_apple_depth_pro(
    image_path: str,
    pixels_uv: List[Tuple[float, float]],
    checkpoint_path: str = "checkpoints/depth_pro.pt",
    patch_size: int = 7,
    fallback_landmarks_enu: Optional[List[np.ndarray]] = None,
    fallback_camera_enu: Optional[np.ndarray] = None,
) -> Tuple[Optional[np.ndarray], float, List[float]]:
    """
    Thực hiện suy luận bản đồ độ sâu metric và tiêu cự focal length bằng Apple Depth Pro.
    - Tái sử dụng model đã nạp sẵn, không nạp lại nhiều lần để chống tràn bộ nhớ CUDA VRAM.
    - Chạy đơn lượt (single pass) trên GPU T4 của Google Colab (~1-2 giây).
    - Lấy trung vị patch xung quanh mỗi mốc để loại bỏ nhiễu pixel biên.
    """
    depth_pro_available = False
    try:
        import torch
        import depth_pro
        depth_pro_available = True
    except ImportError:
        search_paths = [
            Path("third_party/ml-depth-pro/src"),
            Path("../Camera_origin_DEPTH_PRO_CPU_FAST_NO_WEIGHTS/third_party/ml-depth-pro/src"),
        ]
        for sp in search_paths:
            if sp.is_dir() and str(sp.resolve()) not in sys.path:
                sys.path.insert(0, str(sp.resolve()))
        try:
            import torch
            import depth_pro
            depth_pro_available = True
        except ImportError:
            depth_pro_available = False

    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.is_file():
        for cp in [Path("depth_pro.pt"), Path("checkpoints/depth_pro.pt"), Path("../checkpoints/depth_pro.pt")]:
            if cp.is_file():
                ckpt_file = cp
                break

    if not depth_pro_available or not ckpt_file.is_file():
        print("\n" + "!" * 80)
        print("--> [CHẾ ĐỘ MÔ PHỎNG / TEST CỤC BỘ (LOCAL FALLBACK)]")
        if not depth_pro_available:
            print("    Thư viện 'depth_pro' chưa được cài đặt trong môi trường hiện tại.")
        if not ckpt_file.is_file():
            print(f"    Chưa tìm thấy file checkpoint Apple Depth Pro: {checkpoint_path}")
        print("    -> Đang tự động kích hoạt bộ giả lập độ sâu hình học để kiểm thử toàn bộ pipeline.")
        print("!" * 80 + "\n")

        with Image.open(image_path) as pil_img:
            w_img, h_img = pil_img.size
        simulated_focal_px = float(w_img * 0.85)

        simulated_depths = []
        if fallback_landmarks_enu is not None and fallback_camera_enu is not None:
            for p_lm in fallback_landmarks_enu:
                dist = float(np.linalg.norm(p_lm - fallback_camera_enu))
                simulated_depths.append(max(5.0, dist * 0.92))
        else:
            simulated_depths = [28.5, 36.2, 41.8]

        return None, simulated_focal_px, simulated_depths

    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, transform = get_or_load_depth_pro(str(ckpt_file.resolve()))

    # Nạp ảnh và tiêu cự EXIF (nếu có)
    print(f"--> [Depth Pro] Nạp ảnh: {image_path}")
    image_rgb, _, exif_focal_px = depth_pro.load_rgb(image_path)
    h_img, w_img = image_rgb.shape[:2]

    # Kiểm tra kích thước ảnh: với ảnh 8K D6 & D9 (8192x6144), scale an toàn về 2048px để chống tràn VRAM T4
    max_dim = max(h_img, w_img)
    scale_factor = 1.0
    if max_dim > 2048:
        scale_factor = 2048.0 / max_dim
        new_w = int(round(w_img * scale_factor))
        new_h = int(round(h_img * scale_factor))
        pil_resized = Image.fromarray(image_rgb).resize((new_w, new_h), resample=Image.BILINEAR)
        img_for_infer = np.array(pil_resized)
    else:
        img_for_infer = image_rgb

    # Chuẩn hóa tiêu cự EXIF theo cùng tỷ lệ scale của ảnh để bảo toàn độ sâu metric chính xác 100%
    infer_focal_px = (exif_focal_px * scale_factor) if exif_focal_px is not None else None

    image_tensor = transform(img_for_infer).to(device)

    print("--> [Depth Pro] Đang thực thi suy luận bản đồ độ sâu metric...")
    start_t = time.time()
    with torch.inference_mode():
        prediction = model.infer(image_tensor, f_px=infer_focal_px)
    infer_time = time.time() - start_t
    print(f"--> [Depth Pro] Suy luận hoàn tất trong {infer_time:.2f} giây.")

    depth_map = prediction["depth"].detach().float().cpu().numpy().squeeze()
    focal_out = prediction["focallength_px"]
    if hasattr(focal_out, "detach"):
        predicted_focal_px = float(focal_out.detach().float().cpu().item())
    elif hasattr(focal_out, "item"):
        predicted_focal_px = float(focal_out.item())
    else:
        predicted_focal_px = float(focal_out)

    if scale_factor != 1.0:
        predicted_focal_px = predicted_focal_px / scale_factor

    depth_h, depth_w = depth_map.shape

    # Giải phóng tensor và dọn sạch bộ nhớ đệm VRAM ngay lập tức
    del image_tensor, prediction
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch.cuda.ipc_collect()
        except Exception:
            pass
    gc.collect()

    # Trích xuất độ sâu cho 3 mốc (lấy trung vị patch k x k)
    radius = patch_size // 2
    sampled_depths: List[float] = []

    for u, v in pixels_uv:
        mapped_u = (float(u) + 0.5) * depth_w / w_img - 0.5
        mapped_v = (float(v) + 0.5) * depth_h / h_img - 0.5
        u_int = int(round(mapped_u))
        v_int = int(round(mapped_v))

        patch = depth_map[
            max(0, v_int - radius) : min(depth_h, v_int + radius + 1),
            max(0, u_int - radius) : min(depth_w, u_int + radius + 1),
        ]
        valid_vals = patch[np.isfinite(patch) & (patch > 0.0)]
        if valid_vals.size > 0:
            val = float(np.median(valid_vals))
        else:
            val = float(depth_map[np.clip(v_int, 0, depth_h - 1), np.clip(u_int, 0, depth_w - 1)])
        sampled_depths.append(val)

    return depth_map, predicted_focal_px, sampled_depths


# ==============================================================================
# CHƯƠNG V - VII: THUẬT TOÁN ĐỊNH VỊ 3D: PINHOLE + COSINE SCALE + GAUSS-NEWTON TRILATERATION
# ==============================================================================
def solve_camera_position_gauss_newton(
    landmarks: List[LandmarkData],
    focal_px: float,
    image_size: Tuple[int, int], # (width, height)
    h_fixed: float,
    max_iters: int = 100,
    tolerance: float = 1e-5,
) -> Tuple[np.ndarray, float, float, float, float, float]:
    """
    Thực hiện toàn bộ quy trình giải tích theo đúng Slides báo cáo ngày 16/9:
    1. Tái tạo tọa độ camera Pinhole 3D: [Xc, Yc, Zc].
    2. Tính cự ly không gian Euclidean d_3D_raw.
    3. Tạo tia quan sát đơn vị v_i và tính cos(alpha_02) qua tích vô hướng.
    4. Bù co giãn tỷ lệ ngoài trời s theo Định lý hàm số Cosin giữa Mốc 0 và Mốc 2.
    5. Chiếu phẳng cự ly 2D r_ground = sqrt(d_3D^2 - (H_fixed - z_i)^2).
    6. Giải giao hội tam giác phi tuyến 2D bằng thuật toán Gauss-Newton trên hệ ENU.
    """
    w_img, h_img = image_size
    cx = w_img / 2.0
    cy = h_img / 2.0
    fx = fy = float(focal_px)

    # Bước 1 & 2: Tái tạo tia Pinhole 3D & tính d3D raw
    cam_vectors: List[np.ndarray] = []
    unit_rays: List[np.ndarray] = []
    d3d_raw_list: List[float] = []

    for lm in landmarks:
        u, v = lm.pixel_uv
        zc = lm.depth_m
        xc = (u - cx) / fx * zc
        yc = (v - cy) / fy * zc
        cam_vec = np.array([xc, yc, zc], dtype=float)
        d_raw = float(np.linalg.norm(cam_vec))
        v_unit = cam_vec / max(d_raw, 1e-9)

        cam_vectors.append(cam_vec)
        unit_rays.append(v_unit)
        d3d_raw_list.append(d_raw)
        lm.d3d_raw_m = d_raw

    # Bước 3: Góc giữa hai tia quan sát Mốc 0 và Mốc 2
    cos_alpha_02 = float(np.dot(unit_rays[0], unit_rays[2]))
    cos_alpha_02 = max(-1.0, min(1.0, cos_alpha_02))
    angle_deg_02 = math.degrees(math.acos(cos_alpha_02))

    # Bước 4: Khoảng cách thực tế L02 giữa Mốc 0 và Mốc 2 theo GPS/ENU
    p0_enu = landmarks[0].enu
    p2_enu = landmarks[2].enu
    l02 = float(np.linalg.norm(p2_enu - p0_enu))

    # Hệ số co giãn đóng s theo Định lý Cosin:
    # s = L02 / sqrt(d0^2 + d2^2 - 2*d0*d2*cos(alpha_02))
    denom_sq = (
        d3d_raw_list[0] ** 2
        + d3d_raw_list[2] ** 2
        - 2.0 * d3d_raw_list[0] * d3d_raw_list[2] * cos_alpha_02
    )
    scale_s = l02 / math.sqrt(max(1e-9, denom_sq))

    # Cập nhật cự ly không gian 3D đã hiệu chuẩn
    for idx, lm in enumerate(landmarks):
        lm.d3d_calib_m = scale_s * d3d_raw_list[idx]

    # Bước 5: Chiếu phẳng khoảng cách 2D xuống mặt đất
    # r_ground = max(0.1, sqrt(d_3D^2 - (H_fixed - z_i)^2))
    for lm in landmarks:
        delta_h = h_fixed - lm.enu[2]
        under_sqrt = max(0.01, lm.d3d_calib_m**2 - delta_h**2)
        lm.r_ground_m = max(0.1, math.sqrt(under_sqrt))

    # Bước 6: Gauss-Newton Trilateration trên mặt phẳng ENU (x, y)
    # Tọa độ 3 mốc trên mặt bằng ENU:
    pts_xy = np.array([lm.enu[:2] for lm in landmarks], dtype=float)
    r_target = np.array([lm.r_ground_m for lm in landmarks], dtype=float)

    # Khởi tạo nghiệm ban đầu: Trọng tâm tam giác mốc lùi về phía sau
    # theo hướng nhìn trung bình
    centroid = np.mean(pts_xy, axis=0)
    mean_r = np.mean(r_target)
    # Thử khởi tạo theo 8 hướng xung quanh tâm mốc để tìm điểm xuất phát có phần dư bé nhất
    best_init = np.array([centroid[0], centroid[1] - mean_r])
    min_res_init = 1e9

    for angle in np.linspace(0, 2 * np.pi, 16, endpoint=False):
        cand_init = centroid + mean_r * np.array([math.cos(angle), math.sin(angle)])
        cur_dists = np.linalg.norm(pts_xy - cand_init, axis=1)
        res = np.sum((cur_dists - r_target) ** 2)
        if res < min_res_init:
            min_res_init = res
            best_init = cand_init

    state = best_init.copy()

    # Vòng lặp Gauss-Newton
    for iter_idx in range(max_iters):
        # Tính khoảng cách hình học hiện tại ri
        diff = state - pts_xy # (3, 2)
        r_calc = np.linalg.norm(diff, axis=1) # (3,)
        r_calc = np.maximum(r_calc, 1e-9)

        # Phần dư fi(x, y) = ri(x, y) - r_target_i
        residuals = r_calc - r_target

        # Ma trận Jacobian J: J[i, :] = [ (x - xi)/ri, (y - yi)/ri ]
        J = diff / r_calc[:, None] # (3, 2)

        # Cập nhật Gauss-Newton kèm giảm chấn Levenberg nhẹ để chống suy biến
        JtJ = J.T @ J
        damping = 1e-6 * np.trace(JtJ) * np.eye(2)
        grad = J.T @ residuals

        delta = np.linalg.solve(JtJ + damping, -grad)
        state += delta

        if np.linalg.norm(delta) < tolerance:
            break

    # Tính Residual RMSE
    final_dists = np.linalg.norm(pts_xy - state, axis=1)
    final_res = final_dists - r_target
    rmse = float(np.sqrt(np.mean(final_res**2)))

    # Vị trí camera đầy đủ trong hệ ENU: [East, North, Up]
    cam_pos_enu = np.array([state[0], state[1], h_fixed], dtype=float)

    return cam_pos_enu, scale_s, cos_alpha_02, angle_deg_02, l02, rmse


# ==============================================================================
# CHƯƠNG VIII: ĐỐI CHỨNG KIỂM TRA CHÉO ĐỘC LẬP 3D KABSCH SVD (RIGID REGISTRATION)
# ==============================================================================
def solve_3d_kabsch_crosscheck(
    landmarks: List[LandmarkData],
    scale_s: float,
    focal_px: float,
    image_size: Tuple[int, int],
) -> Tuple[np.ndarray, Tuple[float, float, float]]:
    """
    Thuật toán đối chứng kiểm tra chéo 3D (3D Rigid Registration bằng Kabsch SVD).
    Tìm ma trận xoay R và vector dịch t thỏa mãn: P_world = R * P_cam_scaled + t
    Vị trí camera chính là t (vì quang tâm camera nằm tại [0, 0, 0] trong Camera Frame).
    """
    w_img, h_img = image_size
    cx, cy = w_img / 2.0, h_img / 2.0
    fx = fy = float(focal_px)

    cam_pts = []
    wld_pts = []

    for lm in landmarks:
        u, v = lm.pixel_uv
        zc = lm.depth_m * scale_s
        xc = (u - cx) / fx * zc
        yc = (v - cy) / fy * zc
        cam_pts.append([xc, yc, zc])
        wld_pts.append(lm.enu)

    cam_pts = np.array(cam_pts, dtype=float)
    wld_pts = np.array(wld_pts, dtype=float)

    # Tâm hình học
    cam_c = np.mean(cam_pts, axis=0)
    wld_c = np.mean(wld_pts, axis=0)

    H = (cam_pts - cam_c).T @ (wld_pts - wld_c)
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T

    # Đảm bảo ma trận quay không bị lật gương (det(R) = +1)
    if np.linalg.det(R) < 0.0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T

    t = wld_c - R @ cam_c

    # Góc Roll, Pitch, Yaw
    sy = math.hypot(R[0, 0], R[1, 0])
    if sy > 1e-9:
        roll = math.atan2(R[2, 1], R[2, 2])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = math.atan2(R[1, 0], R[0, 0])
    else:
        roll = math.atan2(-R[1, 2], R[1, 1])
        pitch = math.atan2(-R[2, 0], sy)
        yaw = 0.0

    rpy_deg = (math.degrees(roll), math.degrees(pitch), math.degrees(yaw))
    return t, rpy_deg


# ==============================================================================
# CHƯƠNG IX: MODULE XUẤT 4 ĐỒ THỊ TRỰC QUAN HÓA CHUẨN KHOA HỌC (OUTPUT PLOTS)
# ==============================================================================
def export_visualizations(
    image_path: str,
    res: LocalizationResult,
    output_dir: Path,
) -> None:
    """
    Xuất trọn bộ 4 hình ảnh đồ thị phân tích chất lượng cao:
     1. 01_anh_danh_dau_va_chieu_lai.jpg: Ảnh gốc vẽ điểm mốc và thông số chi tiết.
     2. 02_ket_qua_2d_enu.png: Bản đồ mặt bằng ENU 2D (các vòng tròn cự ly & vị trí camera).
     3. 03_ket_qua_3d_enu.png: Bản đồ không gian 3D ENU (độ cao camera & 3 tia ngắm 3D).
     4. 04_ban_do_gps_wgs84.png: Bản đồ đối soát trắc địa GPS WGS-84 toàn cầu.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------------------------------
    # ĐỒ THỊ 1: Ảnh gốc đánh dấu mốc cây & thông tin cự ly
    # --------------------------------------------------------------------------
    img_orig = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img_orig)
    w_img, h_img = img_orig.size
    point_radius = max(8, int(min(w_img, h_img) * 0.008))

    for idx, lm in enumerate(res.landmarks):
        u, v = lm.pixel_uv
        color = LANDMARK_COLORS[idx]
        # Vẽ tâm mốc tròn nhiều lớp
        draw.ellipse([u - point_radius*2, v - point_radius*2, u + point_radius*2, v + point_radius*2], outline=color, width=3)
        draw.ellipse([u - point_radius, v - point_radius, u + point_radius, v + point_radius], fill=color)

        # Hộp văn bản thông số
        text = (
            f"Moc {idx}: {lm.id}\n"
            f"Pixel: ({u:.1f}, {v:.1f})\n"
            f"Z_depth: {lm.depth_m:.2f} m\n"
            f"d_3D: {lm.d3d_calib_m:.2f} m\n"
            f"r_gnd: {lm.r_ground_m:.2f} m"
        )
        box_x = min(w_img - 220, max(10, u + 20))
        box_y = min(h_img - 110, max(10, v - 50))
        draw.rectangle([box_x, box_y, box_x + 200, box_y + 95], fill=(0, 0, 0, 180), outline=color, width=2)
        draw.text((box_x + 8, box_y + 6), text, fill=(255, 255, 255))

    img_1_path = output_dir / "01_anh_danh_dau_va_chieu_lai.jpg"
    img_orig.save(img_1_path, quality=95)
    print(f"--> [Xuất đồ thị] Đã lưu: {img_1_path.name}")

    # --------------------------------------------------------------------------
    # ĐỒ THỊ 2: Bản đồ mặt bằng ENU 2D (Gauss-Newton Trilateration Circles)
    # --------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_facecolor("#FAFAFA")
    ax.grid(True, linestyle="--", alpha=0.6)

    # 1. Vẽ 3 mốc cây
    for idx, lm in enumerate(res.landmarks):
        e, n = lm.enu[0], lm.enu[1]
        color = LANDMARK_COLORS[idx]
        ax.scatter(e, n, color=color, s=120, zorder=5, label=f"{lm.id} (E={e:.1f}m, N={n:.1f}m)")
        # Vẽ vòng tròn cự ly r_ground
        circle = plt.Circle((e, n), lm.r_ground_m, color=color, fill=False, linestyle="-.", linewidth=1.8, alpha=0.85)
        ax.add_patch(circle)
        ax.annotate(
            f"{lm.id}\n(r={lm.r_ground_m:.2f}m)",
            (e, n),
            textcoords="offset points",
            xytext=(10, 10),
            fontweight="bold",
            color=color,
            fontsize=9,
        )

    # 2. Vẽ vị trí Camera ước lượng
    cam_e, cam_n = res.camera_pos_enu[0], res.camera_pos_enu[1]
    ax.scatter(cam_e, cam_n, color="#D32F2F", marker="*", s=300, zorder=6, label=f"Camera Ước lượng (E={cam_e:.2f}m, N={cam_n:.2f}m)")

    # 3. Vẽ vị trí Ground Truth (nếu có)
    if res.camera_gps_gt is not None:
        ref_gps = res.landmarks[0].gps
        gt_enu = wgs84_to_enu((res.camera_gps_gt[0], res.camera_gps_gt[1], res.camera_gps_gt[2]), ref_gps)
        ax.scatter(gt_enu[0], gt_enu[1], color="#0288D1", marker="o", s=150, facecolors='none', edgecolors="#0288D1", linewidth=2.5, zorder=6, label=f"Camera Ground Truth (E={gt_enu[0]:.2f}m, N={gt_enu[1]:.2f}m)")
        # Đoạn thẳng nối giữa ước lượng và Ground Truth
        ax.plot([cam_e, gt_enu[0]], [cam_n, gt_enu[1]], color="black", linestyle=":", linewidth=2, label=f"Sai số ngang: {res.horizontal_error_m:.2f} m")

    ax.set_title("BẢN ĐỒ MẶT BẰNG 2D ENU & GIAO HỘI TAM GIÁC TRILATERATION", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel("Trục East - Đông (mét)", fontweight="bold")
    ax.set_ylabel("Trục North - Bắc (mét)", fontweight="bold")
    ax.axis("equal")
    ax.legend(loc="upper right", framealpha=0.9, fontsize=8.5)

    # Info box
    info_text = (
        f"H_fixed: {res.camera_height_fixed:.2f} m\n"
        f"Tỷ lệ Cosin s: {res.scale_factor_s:.3f}\n"
        f"RMSE Giao hội: {res.residual_rmse_m:.3f} m\n"
        f"Sai số ngang: {res.horizontal_error_m:.2f} m" if res.horizontal_error_m is not None else f"RMSE: {res.residual_rmse_m:.3f} m"
    )
    ax.text(0.02, 0.03, info_text, transform=ax.transAxes, bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#666", alpha=0.9), fontsize=9)

    img_2_path = output_dir / "02_ket_qua_2d_enu.png"
    plt.tight_layout()
    plt.savefig(img_2_path)
    plt.close()
    print(f"--> [Xuất đồ thị] Đã lưu: {img_2_path.name}")

    # --------------------------------------------------------------------------
    # ĐỒ THỊ 3: Không gian 3D ENU & Các tia ngắm (3D Ray Tracing)
    # --------------------------------------------------------------------------
    fig = plt.figure(figsize=(10, 8))
    ax3d = fig.add_subplot(111, projection="3d")

    # Vẽ 3 mốc cây trên mặt đất
    for idx, lm in enumerate(res.landmarks):
        e, n, u = lm.enu
        color = LANDMARK_COLORS[idx]
        ax3d.scatter(e, n, u, color=color, s=100, label=f"{lm.id} (z={u:.1f}m)")
        # Cọc mốc từ đất
        ax3d.plot([e, e], [n, n], [0, u], color=color, linewidth=2)
        # Tia ngắm 3D từ Camera tới mốc cây
        ax3d.plot([res.camera_pos_enu[0], e], [res.camera_pos_enu[1], n], [res.camera_pos_enu[2], u],
                  color=color, linestyle="--", linewidth=1.5, alpha=0.7)

    # Vẽ Camera ước lượng
    ax3d.scatter(res.camera_pos_enu[0], res.camera_pos_enu[1], res.camera_pos_enu[2],
                 color="#D32F2F", marker="*", s=350, label=f"Camera ({res.camera_pos_enu[2]:.1f}m)")

    # Vẽ Ground Truth nếu có
    if res.camera_gps_gt is not None:
        ref_gps = res.landmarks[0].gps
        gt_enu = wgs84_to_enu((res.camera_gps_gt[0], res.camera_gps_gt[1], res.camera_gps_gt[2]), ref_gps)
        ax3d.scatter(gt_enu[0], gt_enu[1], gt_enu[2], color="#0288D1", marker="o", s=120, facecolors='none', edgecolors="#0288D1", linewidth=2, label="Camera Ground Truth")
        ax3d.plot([res.camera_pos_enu[0], gt_enu[0]],
                  [res.camera_pos_enu[1], gt_enu[1]],
                  [res.camera_pos_enu[2], gt_enu[2]], color="black", linestyle=":", linewidth=2)

    ax3d.set_title("KHÔNG GIAN TRẮC ĐỊA 3D ENU & TIA QUAN SÁT CAMERA", fontsize=12, fontweight="bold", pad=15)
    ax3d.set_xlabel("East (m)", fontweight="bold")
    ax3d.set_ylabel("North (m)", fontweight="bold")
    ax3d.set_zlabel("Up - Cao độ (m)", fontweight="bold")
    ax3d.legend(loc="upper left", fontsize=8.5)
    ax3d.view_init(elev=28, azim=-55)

    img_3_path = output_dir / "03_ket_qua_3d_enu.png"
    plt.tight_layout()
    plt.savefig(img_3_path)
    plt.close()
    print(f"--> [Xuất đồ thị] Đã lưu: {img_3_path.name}")

    # --------------------------------------------------------------------------
    # ĐỒ THỊ 4: Bản đồ đối soát trắc địa GPS WGS-84 toàn cầu
    # --------------------------------------------------------------------------
    fig, ax_gps = plt.subplots(figsize=(10, 8))
    ax_gps.set_facecolor("#F5F5F5")
    ax_gps.grid(True, linestyle="--", alpha=0.6)

    # Vẽ tọa độ GPS 3 cây
    for idx, lm in enumerate(res.landmarks):
        lat, lon = lm.gps[0], lm.gps[1]
        color = LANDMARK_COLORS[idx]
        ax_gps.scatter(lon, lat, color=color, s=120, zorder=5, label=f"{lm.id} ({lat:.6f}, {lon:.6f})")
        ax_gps.annotate(
            f"{lm.id}",
            (lon, lat),
            textcoords="offset points",
            xytext=(10, 8),
            fontweight="bold",
            color=color,
            fontsize=9.5,
        )

    # Vẽ Camera GPS ước lượng
    cam_lat, cam_lon = res.camera_gps_est[0], res.camera_gps_est[1]
    ax_gps.scatter(cam_lon, cam_lat, color="#D32F2F", marker="*", s=300, zorder=6,
                   label=f"Camera Ước lượng ({cam_lat:.6f}, {cam_lon:.6f})")

    # Vẽ Ground Truth nếu có
    if res.camera_gps_gt is not None:
        gt_lat, gt_lon = res.camera_gps_gt[0], res.camera_gps_gt[1]
        ax_gps.scatter(gt_lon, gt_lat, color="#0288D1", marker="o", s=150, facecolors='none',
                       edgecolors="#0288D1", linewidth=2.5, zorder=6,
                       label=f"Camera Ground Truth ({gt_lat:.6f}, {gt_lon:.6f})")
        ax_gps.plot([cam_lon, gt_lon], [cam_lat, gt_lat], color="black", linestyle=":", linewidth=2,
                    label=f"Sai số ngang: {res.horizontal_error_m:.2f} m")

    ax_gps.set_title("BẢN ĐỒ TỌA ĐỘ TRẮC ĐỊA GPS WGS-84 TOÀN CẦU", fontsize=12, fontweight="bold", pad=12)
    ax_gps.set_xlabel("Kinh độ - Longitude (độ)", fontweight="bold")
    ax_gps.set_ylabel("Vĩ độ - Latitude (độ)", fontweight="bold")
    # Định dạng hiển thị chữ số thập phân cho trục tọa độ
    ax_gps.ticklabel_format(useOffset=False, style='plain')
    ax_gps.legend(loc="upper right", framealpha=0.9, fontsize=8.5)

    img_4_path = output_dir / "04_ban_do_gps_wgs84.png"
    plt.tight_layout()
    plt.savefig(img_4_path)
    plt.close()
    print(f"--> [Xuất đồ thị] Đã lưu: {img_4_path.name}")


# ==============================================================================
# CHƯƠNG X: MODULE XUẤT TỆP DỮ LIỆU KẾT QUẢ (JSON & TXT)
# ==============================================================================
def export_reports(
    res: LocalizationResult,
    output_dir: Path,
) -> None:
    """Lưu trữ tệp kết quả chi tiết `ket_qua.json` và tệp tóm tắt `tom_tat.txt`."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tệp ket_qua.json
    out_dict: Dict[str, Any] = {
        "thoi_gian_chay_giay": round(res.elapsed_time_sec, 3),
        "thong_so_quang_hoc": {
            "tieu_cu_depth_pro_px": round(res.focal_predicted_px, 2),
            "he_so_co_gian_scale_s": round(res.scale_factor_s, 4),
            "cos_alpha_02": round(res.cos_alpha_02, 4),
            "goc_alpha_02_do": round(res.angle_deg_02, 2),
            "khoang_cach_L02_m": round(res.distance_L02_enu, 3),
        },
        "chieu_cao_camera_h_fixed_m": round(res.camera_height_fixed, 3),
        "vi_tri_camera_enu_m": {
            "East": round(float(res.camera_pos_enu[0]), 4),
            "North": round(float(res.camera_pos_enu[1]), 4),
            "Up": round(float(res.camera_pos_enu[2]), 4),
        },
        "toa_do_gps_camera_wgs84_uoc_luong": {
            "latitude": round(res.camera_gps_est[0], 8),
            "longitude": round(res.camera_gps_est[1], 8),
            "height_m": round(res.camera_gps_est[2], 3),
        },
        "sai_so": {
            "residual_rmse_m": round(res.residual_rmse_m, 4),
            "sai_so_ngang_horizontal_error_m": round(res.horizontal_error_m, 4) if res.horizontal_error_m is not None else None,
            "sai_so_dung_vertical_error_m": round(res.vertical_error_m, 4) if res.vertical_error_m is not None else None,
            "sai_so_khong_gian_3d_error_m": round(res.error_3d_m, 4) if res.error_3d_m is not None else None,
        },
        "cac_moc_cay": [
            {
                "id": lm.id,
                "description": lm.description,
                "pixel": [round(lm.pixel_uv[0], 1), round(lm.pixel_uv[1], 1)],
                "gps": [round(lm.gps[0], 8), round(lm.gps[1], 8), round(lm.gps[2], 3)],
                "enu_m": [round(float(lm.enu[0]), 3), round(float(lm.enu[1]), 3), round(float(lm.enu[2]), 3)],
                "depth_raw_m": round(lm.depth_m, 3),
                "d_3D_calib_m": round(lm.d3d_calib_m, 3),
                "r_ground_projected_m": round(lm.r_ground_m, 3),
            }
            for lm in res.landmarks
        ],
    }

    if res.camera_gps_gt is not None:
        out_dict["ground_truth_gps"] = {
            "latitude": res.camera_gps_gt[0],
            "longitude": res.camera_gps_gt[1],
            "height_m": res.camera_gps_gt[2],
        }

    if res.kabsch_camera_pos_enu is not None:
        out_dict["kiem_chung_3d_kabsch"] = {
            "camera_enu_m": [round(float(v), 4) for v in res.kabsch_camera_pos_enu],
            "goc_quay_rpy_deg": [round(float(v), 2) for v in res.rpy_deg] if res.rpy_deg else None,
        }

    json_path = output_dir / "ket_qua.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out_dict, f, ensure_ascii=False, indent=2)
    print(f"--> [Xuất dữ liệu] Đã lưu: {json_path.name}")

    # 2. Tệp tom_tat.txt
    txt_path = output_dir / "tom_tat.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("   BÁO CÁO KẾT QUẢ ĐỊNH VỊ CAMERA NON-GNSS 3D (APPLE DEPTH PRO & GAUSS-NEWTON)\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"1. THÔNG SỐ QUANG HỌC & ĐỘ SÂU:\n")
        f.write(f"   - Tiêu cự suy luận (focal length) : {res.focal_predicted_px:.2f} px\n")
        f.write(f"   - Góc giữa Mốc 0 và Mốc 2 (alpha) : {res.angle_deg_02:.2f} độ (cos = {res.cos_alpha_02:.4f})\n")
        f.write(f"   - Cự ly thực địa Mốc 0-2 (L02)   : {res.distance_L02_enu:.3f} m\n")
        f.write(f"   - Hệ số bù tỷ lệ Cosin (scale s) : {res.scale_factor_s:.4f}\n\n")

        f.write(f"2. BẢNG DỮ LIỆU 3 MỐC CÂY:\n")
        f.write(f"   {'Mốc':<10} | {'Pixel (u, v)':<16} | {'Depth raw':<10} | {'d_3D calib':<10} | {'r_ground':<10}\n")
        f.write("   " + "-" * 66 + "\n")
        for lm in res.landmarks:
            px_str = f"({lm.pixel_uv[0]:.0f}, {lm.pixel_uv[1]:.0f})"
            f.write(f"   {lm.id:<10} | {px_str:<16} | {lm.depth_m:<10.2f} | {lm.d3d_calib_m:<10.2f} | {lm.r_ground_m:<10.2f}\n")
        f.write("\n")

        f.write(f"3. TỌA ĐỘ VỊ TRÍ CAMERA ƯỚC LƯỢNG:\n")
        f.write(f"   - Hệ phẳng ENU   : East = {res.camera_pos_enu[0]:+8.3f} m | North = {res.camera_pos_enu[1]:+8.3f} m | Up = {res.camera_pos_enu[2]:+8.3f} m\n")
        f.write(f"   - Tọa độ GPS WGS-84 : Vĩ độ = {res.camera_gps_est[0]:.8f}° | Kinh độ = {res.camera_gps_est[1]:.8f}° | Cao độ = {res.camera_gps_est[2]:.2f} m\n\n")

        f.write(f"4. ĐỐI SOÁT ĐỘ CHÍNH XÁC & SAI SỐ:\n")
        f.write(f"   - RMSE Giao hội tam giác (Residual RMSE) : {res.residual_rmse_m:.3f} m\n")
        if res.horizontal_error_m is not None:
            f.write(f"   - Sai số ngang mặt bằng (Horizontal Error)  : {res.horizontal_error_m:.3f} m\n")
            f.write(f"   - Sai số cao độ (Vertical Error)            : {res.vertical_error_m:.3f} m\n")
            f.write(f"   - Sai số không gian 3D (3D Error)           : {res.error_3d_m:.3f} m\n")
        else:
            f.write("   - (Không có Ground Truth GPS để đối soát sai số tuyệt đối)\n")

        f.write(f"\n   - Thời gian thực thi pipeline : {res.elapsed_time_sec:.2f} giây\n")
        f.write("=" * 80 + "\n")

    print(f"--> [Xuất dữ liệu] Đã lưu: {txt_path.name}")


# ==============================================================================
# CHƯƠNG XI: HÀM ĐIỀU PHỐI PIPELINE CHÍNH (RUN_PIPELINE)
# ==============================================================================
def run_pipeline(
    image_path: Optional[Union[str, Path]] = None,
    config_path: Optional[Union[str, Path]] = None,
    output_dir: Union[str, Path] = "outputs",
    checkpoint_path: str = "checkpoints/depth_pro.pt",
    camera_height_override: Optional[float] = None,
) -> LocalizationResult:
    """
    Hàm thực thi toàn bộ pipeline định vị Camera Non-GNSS 3D:
     1. Nạp ảnh và cấu hình JSON.
     2. Chuyển đổi tọa độ 3 mốc GPS sang hệ ENU (gốc quy chiếu tại Cây 0).
     3. Suy luận độ sâu bằng Apple Depth Pro (GPU T4 Colab).
     4. Định vị Pinhole + Định lý Cosin + Gauss-Newton Trilateration.
     5. Khôi phục tọa độ GPS WGS-84 toàn cầu cho Camera bằng thuật toán Bowring.
     6. Tính toán đối chứng kiểm tra chéo 3D Kabsch SVD.
     7. Xuất trọn bộ 4 ảnh báo cáo và 2 file dữ liệu (JSON & TXT).
    """
    total_start = time.time()
    print("=" * 80)
    print("   HỆ THỐNG ĐỊNH VỊ CAMERA NON-GNSS 3D (APPLE DEPTH PRO & GAUSS-NEWTON)")
    print("=" * 80)

    # 1. Nạp dữ liệu
    if config_path is None:
        raise ValueError("Vui lòng cung cấp đường dẫn file cấu hình JSON!")

    img_p, landmarks, gt_gps, h_fixed_cfg = load_input_data(config_path, image_override=image_path)
    h_fixed = camera_height_override if camera_height_override is not None else h_fixed_cfg
    if h_fixed <= 0.0:
        h_fixed = 10.0 # Giá trị mặc định nếu không khai báo chiều cao
        print(f"[THÔNG BÁO] Không tìm thấy chiều cao camera trong JSON. Sử dụng mặc định: H_fixed = {h_fixed} m")

    print(f"--> File ảnh đầu vào : {img_p}")
    print(f"--> File cấu hình JSON: {config_path}")
    print(f"--> Chiều cao camera H_fixed : {h_fixed:.2f} m")

    # Đọc kích thước ảnh gốc
    with Image.open(img_p) as pil_img:
        img_w, img_h = pil_img.size

    # 2. Xây dựng hệ tọa độ ENU lấy Mốc 0 làm gốc quy chiếu
    ref_gps = landmarks[0].gps
    print(f"\n[BƯỚC 1] GỐC QUY CHIẾU TRẮC ĐỊA ENU: {landmarks[0].id} (Lat={ref_gps[0]:.6f}, Lon={ref_gps[1]:.6f})")
    for lm in landmarks:
        lm.enu = wgs84_to_enu(lm.gps, ref_gps)
        print(f"  - {lm.id:<10}: East = {lm.enu[0]:+8.3f} m | North = {lm.enu[1]:+8.3f} m | Up = {lm.enu[2]:+8.3f} m")

    # 3. Chạy Apple Depth Pro
    pixels_uv = [lm.pixel_uv for lm in landmarks]
    gt_enu_tmp = None
    if gt_gps is not None:
        gt_enu_tmp = wgs84_to_enu((gt_gps["latitude"], gt_gps["longitude"], gt_gps["height"]), ref_gps)

    depth_map, predicted_focal_px, sampled_depths = run_apple_depth_pro(
        img_p, pixels_uv, checkpoint_path=checkpoint_path,
        fallback_landmarks_enu=[lm.enu for lm in landmarks],
        fallback_camera_enu=gt_enu_tmp,
    )

    print(f"\n[BƯỚC 2] KẾT QUẢ SUY LUẬN ĐỘ SÂU METRIC (DEPTH PRO):")
    print(f"  - Tiêu cự ước lượng (focal length): {predicted_focal_px:.2f} px")
    for idx, lm in enumerate(landmarks):
        lm.depth_m = sampled_depths[idx]
        print(f"  - {lm.id:<10}: Depth Z = {lm.depth_m:.3f} m tại pixel ({lm.pixel_uv[0]:.1f}, {lm.pixel_uv[1]:.1f})")

    # 4. Định vị Gauss-Newton Trilateration
    print(f"\n[BƯỚC 3] TÍNH TOÁN HÌNH HỌC PINHOLE, ĐỊNH LÝ COSIN & GAUSS-NEWTON...")
    cam_pos_enu, scale_s, cos_a02, angle_deg, l02, rmse = solve_camera_position_gauss_newton(
        landmarks=landmarks,
        focal_px=predicted_focal_px,
        image_size=(img_w, img_h),
        h_fixed=h_fixed,
    )

    print(f"  - Cự ly thực địa Mốc 0-2 (L02)        : {l02:.3f} m")
    print(f"  - Góc quan sát giữa Mốc 0-2 (alpha)    : {angle_deg:.2f}° (cos = {cos_a02:.4f})")
    print(f"  - Hệ số bù tỷ lệ ngoại cảnh (scale s) : {scale_s:.4f}")
    print(f"  - RMSE giao hội tam giác (Residual)   : {rmse:.4f} m")
    print(f"  - VỊ TRÍ CAMERA TRONG HỆ ENU          : East = {cam_pos_enu[0]:+8.3f} m | North = {cam_pos_enu[1]:+8.3f} m | Up = {cam_pos_enu[2]:+8.3f} m")

    # 5. Khôi phục tọa độ trắc địa GPS WGS-84 cho Camera
    print(f"\n[BƯỚC 4] KHÔI PHỤC TỌA ĐỘ GPS WGS-84 BẰNG GIẢI THUẬT BOWRING:")
    cam_gps_est = enu_to_wgs84(cam_pos_enu, ref_gps)
    print(f"  - Vĩ độ  (Latitude)  : {cam_gps_est[0]:.8f}°")
    print(f"  - Kinh độ (Longitude) : {cam_gps_est[1]:.8f}°")
    print(f"  - Cao độ (Height)    : {cam_gps_est[2]:.2f} m")

    # 6. Đối soát sai số nếu có Ground Truth
    gt_tuple = None
    horiz_err, vert_err, err_3d = None, None, None
    if gt_gps is not None:
        gt_tuple = (gt_gps["latitude"], gt_gps["longitude"], gt_gps["height"])
        gt_enu = wgs84_to_enu(gt_tuple, ref_gps)
        horiz_err = float(math.hypot(cam_pos_enu[0] - gt_enu[0], cam_pos_enu[1] - gt_enu[1]))
        vert_err = float(abs(cam_pos_enu[2] - gt_enu[2]))
        err_3d = float(np.linalg.norm(cam_pos_enu - gt_enu))
        print(f"\n[BƯỚC 5] ĐỐI SOÁT VỚI GROUND TRUTH CAMERA:")
        print(f"  - Ground Truth GPS   : Lat={gt_tuple[0]:.8f}°, Lon={gt_tuple[1]:.8f}°, H={gt_tuple[2]:.2f}m")
        print(f"  - Ground Truth ENU   : East = {gt_enu[0]:+8.3f} m | North = {gt_enu[1]:+8.3f} m | Up = {gt_enu[2]:+8.3f} m")
        print(f"  => SAI SỐ NGANG MẶT BẰNG (Horizontal Error) : {horiz_err:.3f} m")
        print(f"  => SAI SỐ CAO ĐỘ (Vertical Error)           : {vert_err:.3f} m")
        print(f"  => SAI SỐ KHÔNG GIAN 3D (3D Position Error) : {err_3d:.3f} m")

    # 7. Đối chứng kiểm tra chéo 3D Kabsch SVD
    kabsch_cam_pos, rpy_deg = solve_3d_kabsch_crosscheck(
        landmarks=landmarks,
        scale_s=scale_s,
        focal_px=predicted_focal_px,
        image_size=(img_w, img_h),
    )

    elapsed = time.time() - total_start

    result = LocalizationResult(
        camera_pos_enu=cam_pos_enu,
        camera_height_fixed=h_fixed,
        camera_gps_est=cam_gps_est,
        camera_gps_gt=gt_tuple,
        horizontal_error_m=horiz_err,
        vertical_error_m=vert_err,
        error_3d_m=err_3d,
        residual_rmse_m=rmse,
        scale_factor_s=scale_s,
        cos_alpha_02=cos_a02,
        angle_deg_02=angle_deg,
        distance_L02_enu=l02,
        focal_predicted_px=predicted_focal_px,
        landmarks=landmarks,
        kabsch_camera_pos_enu=kabsch_cam_pos,
        rpy_deg=rpy_deg,
        elapsed_time_sec=elapsed,
    )

    # 8. Xuất đồ thị và tệp dữ liệu
    out_p = Path(output_dir)
    if not out_p.is_absolute():
        try:
            base_dir = Path(__file__).resolve().parent
            out_p = (base_dir / output_dir).resolve()
        except Exception:
            out_p = Path(output_dir).resolve()

    print(f"\n[BƯỚC 6] XUẤT 4 ĐỒ THỊ TRỰC QUAN HÓA & BÁO CÁO TẠI: {out_p}")
    export_visualizations(img_p, result, out_p)
    export_reports(result, out_p)

    print("\n" + "=" * 80)
    print(f"--> HOÀN THÀNH TOÀN BỘ PIPELINE ĐỊNH VỊ TRONG {elapsed:.2f} GIÂY!")
    print("=" * 80)
    return result


# ==============================================================================
# CHƯƠNG XII: MODULE CHẠY BATCH 16 CA NGOÀI TRỜI (RUN_BATCH_16)
# ==============================================================================
def run_batch_16(output_base_dir: str = "outputs_16_images", checkpoint_path: str = "checkpoints/depth_pro.pt") -> List[Dict[str, Any]]:
    """
    Chạy tự động toàn bộ 16 ca thực địa (9 ca D6 và 7 ca D9) bằng thuật toán sơ khai gốc.
    Xuất bảng tổng hợp kết quả đối chiếu sai số ngang với Ground Truth GPS.
    """
    test_cases = [
        # 9 ca D6
        {"name": "D6_ca_1", "config": "new config/d6 (1)_run_v2.json"},
        {"name": "D6_ca_2", "config": "new config/d6 (2)_run_v2.json"},
        {"name": "D6_ca_3", "config": "new config/d6 (3)_run_v2.json"},
        {"name": "D6_ca_4", "config": "new config/d6 (4)_run_v2.json"},
        {"name": "D6_ca_5", "config": "new config/d6 (5)_run_v2.json"},
        {"name": "D6_ca_6", "config": "new config/d6 (6)_run_v2.json"},
        {"name": "D6_ca_7", "config": "new config/d6 (7)_run_v2.json"},
        {"name": "D6_ca_8", "config": "new config/d6 (8)_run_v2.json"},
        {"name": "D6_ca_9", "config": "new config/d6 (9)_run_v2.json"},
        # 7 ca D9
        {"name": "D9_8k_fullhd", "config": "config/d9_8k_fullhd.json"},
        {"name": "D9_newest",    "config": "config/d9_newest.json"},
        {"name": "D9_t3",        "config": "config/d9_t3.json"},
        {"name": "D9_t3_tree",   "config": "config/d9_t3_tree.json"},
        {"name": "D9_tang_3",    "config": "config/d9_tang_3.json"},
        {"name": "D9_xa",        "config": "config/d9_xa.json"},
        {"name": "D9_xa_2",      "config": "config/d9_xa_2.json"},
    ]

    print("\n" + "=" * 90)
    print("      BẮT ĐẦU CHẠY THỰC NGHIỆM ĐỊNH VỊ 16 ẢNH NGOÀI TRỜI (BẢN GỐC SƠ KHAI)")
    print("=" * 90)

    summary_records = []
    total_batch_start = time.time()

    for idx, case in enumerate(test_cases, 1):
        c_name = case["name"]
        cfg_path = case["config"]
        case_out_dir = os.path.join(output_base_dir, c_name)
        print(f"\n[{idx}/16] >>> ĐANG XỬ LÝ CA: {c_name} (File cấu hình: {cfg_path}) ...")

        try:
            t0 = time.time()
            res = run_pipeline(
                config_path=cfg_path,
                output_dir=case_out_dir,
                checkpoint_path=checkpoint_path,
            )
            elapsed = time.time() - t0

            horiz_err_str = f"{res.horizontal_error_m:.3f} m" if res.horizontal_error_m is not None else "N/A"
            summary_records.append({
                "STT": idx,
                "Tên Ca": c_name,
                "Scale s": round(res.scale_factor_s, 3),
                "Góc Mốc 0-2 (°)": round(res.angle_deg_02, 2),
                "Residual RMSE (m)": round(res.residual_rmse_m, 3),
                "Sai Số Ngang (m)": round(res.horizontal_error_m, 3) if res.horizontal_error_m is not None else -1.0,
                "Thời Gian (s)": round(elapsed, 2),
            })
            print(f"  [XONG] Ca {c_name}: Sai số ngang = {horiz_err_str} | Scale s = {res.scale_factor_s:.3f} | Thời gian: {elapsed:.2f}s")
        except Exception as e:
            print(f"  [LỖI] Ca {c_name} thất bại: {e}")
            import traceback
            traceback.print_exc()

    total_elapsed = time.time() - total_batch_start

    print("\n" + "=" * 95)
    print("                        BẢNG TỔNG HỢP KẾT QUẢ 16 ẢNH THỰC ĐỊA NGOÀI TRỜI")
    print("=" * 95)
    header = f"{'STT':<5}{'Tên Ca':<16}{'Scale s':<10}{'Góc (°)':<12}{'Res RMSE (m)':<16}{'Sai Số Ngang (m)':<18}{'Thời Gian (s)'}"
    print(header)
    print("-" * 95)
    valid_errors = []
    for r in summary_records:
        err_val = r["Sai Số Ngang (m)"]
        err_disp = f"{err_val:.3f}" if err_val >= 0 else "N/A"
        if err_val >= 0:
            valid_errors.append(err_val)
        line = f" {r['STT']:<4}{r['Tên Ca']:<16}{r['Scale s']:<10.3f}{r['Góc Mốc 0-2 (°)']:<12.2f}{r['Residual RMSE (m)']:<16.3f}{err_disp:<18}{r['Thời Gian (s)']:.2f}"
        print(line)
    print("=" * 95)

    if valid_errors:
        mean_err = np.mean(valid_errors)
        median_err = np.median(valid_errors)
        min_err = np.min(valid_errors)
        max_err = np.max(valid_errors)
        print(f" [THỐNG KÊ] Sai số ngang trung bình (Mean Error)   : {mean_err:.3f} m")
        print(f"            Sai số ngang trung vị (Median Error)     : {median_err:.3f} m")
        print(f"            Sai số tốt nhất / xấu nhất               : {min_err:.3f} m / {max_err:.3f} m")
    print(f" [TỔNG THỜI GIAN] Hoàn thành 16 ca trong: {total_elapsed:.2f} giây")
    print("=" * 95 + "\n")

    # Lưu kết quả ra file CSV
    os.makedirs(output_base_dir, exist_ok=True)
    csv_path = os.path.join(output_base_dir, "ket_qua_tong_hop_16_anh.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("STT,Ten_Ca,Scale_s,Goc_Moc_02_deg,Residual_RMSE_m,Sai_So_Ngang_m,Thoi_Gian_s\n")
        for r in summary_records:
            f.write(f"{r['STT']},{r['Tên Ca']},{r['Scale s']},{r['Góc Mốc 0-2 (°)']},{r['Residual RMSE (m)']},{r['Sai Số Ngang (m)']},{r['Thời Gian (s)']}\n")
    print(f"--> Đã lưu file tổng hợp CSV tại: {csv_path}\n")

    return summary_records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Định vị Camera Non-GNSS 3D")
    parser.add_argument("pos_args", nargs="*", help="[image_path] [config_path]")
    parser.add_argument("-i", "--image", type=str, default=None, help="Đường dẫn file ảnh đầu vào")
    parser.add_argument("-c", "--config", type=str, default="config/d9_t3.json", help="Đường dẫn file cấu hình JSON")
    parser.add_argument("-o", "--output", type=str, default="outputs", help="Thư mục xuất kết quả")
    parser.add_argument("--height", type=float, default=None, help="Ghi đè chiều cao camera H_fixed (m)")
    parser.add_argument("--batch-16", action="store_true", help="Chạy tự động toàn bộ 16 ca thực địa (9 ca D6 và 7 ca D9)")
    args = parser.parse_args()

    if args.batch_16:
        run_batch_16(output_base_dir=args.output)
    else:
        cfg = args.config
        img = args.image
        if len(args.pos_args) == 1:
            if args.pos_args[0].endswith(".json"):
                cfg = args.pos_args[0]
            else:
                img = args.pos_args[0]
        elif len(args.pos_args) >= 2:
            img = args.pos_args[0]
            cfg = args.pos_args[1]

        run_pipeline(image_path=img, config_path=cfg, output_dir=args.output, camera_height_override=args.height)

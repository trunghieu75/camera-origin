"""Diagnostic plots. Plotting never changes landmark coordinates."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

COLORS = {"tree_A": "#e53935", "tree_B": "#16a765", "tree_C": "#1976d2"}


def _finish(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _equal_3d(ax, points: np.ndarray) -> None:
    points = np.asarray(points, dtype=float)
    minima = points.min(axis=0)
    maxima = points.max(axis=0)
    centre = (minima + maxima) / 2.0
    radius = max(float(np.max(maxima - minima)) / 2.0, 1.0)
    ax.set_xlim(centre[0] - radius, centre[0] + radius)
    ax.set_ylim(centre[1] - radius, centre[1] + radius)
    ax.set_zlim(centre[2] - radius, centre[2] + radius)


def manual_select_pixels(image_rgb: np.ndarray, landmark_ids: list[str]) -> list[tuple[float, float]]:
    """Collect A, B and C in fixed order and require explicit console confirmation."""

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image_rgb)
    ax.set_title("Click tree_A, then tree_B, then tree_C")
    selected = plt.ginput(len(landmark_ids), timeout=-1, show_clicks=True)
    for landmark_id, (u, v) in zip(landmark_ids, selected):
        ax.annotate(landmark_id, (u, v), xytext=(8, -10), textcoords="offset points")
    fig.canvas.draw_idle()
    answer = input("Confirm A/B/C pixels in this order? [y/N]: ").strip().lower()
    plt.close(fig)
    if answer not in {"y", "yes"}:
        raise RuntimeError("Manual landmark selection was not confirmed")
    return [(float(u), float(v)) for u, v in selected]


def save_input_landmarks(
    image_rgb: np.ndarray,
    landmarks: list[dict[str, Any]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 8))
    ax.imshow(image_rgb)
    for landmark in landmarks:
        landmark_id = landmark["id"]
        u = float(landmark["pixel"]["u"])
        v = float(landmark["pixel"]["v"])
        ax.scatter(u, v, s=90, c=COLORS[landmark_id], edgecolors="white", linewidths=1.5)
        ax.annotate(
            f"{landmark_id} ({u:.0f}, {v:.0f})",
            (u, v),
            xytext=(10, -12),
            textcoords="offset points",
            color="white",
            weight="bold",
            bbox={"facecolor": COLORS[landmark_id], "alpha": 0.85, "pad": 3},
        )
    ax.set_title("Input landmark pixels in fixed A/B/C correspondence order")
    ax.axis("off")
    _finish(fig, output_path)


def save_depth_map(
    depth_map: np.ndarray,
    image_shape: tuple[int, int],
    landmarks: list[dict[str, Any]],
    output_path: Path,
) -> None:
    image_height, image_width = image_shape
    finite = depth_map[np.isfinite(depth_map) & (depth_map > 0.0)]
    upper = float(np.percentile(finite, 98))
    fig, ax = plt.subplots(figsize=(12, 8))
    shown = ax.imshow(
        depth_map,
        cmap="turbo",
        vmin=float(np.percentile(finite, 2)),
        vmax=upper,
        extent=(-0.5, image_width - 0.5, image_height - 0.5, -0.5),
        interpolation="nearest",
    )
    for landmark in landmarks:
        landmark_id = landmark["id"]
        u, v = landmark["pixel"]["u"], landmark["pixel"]["v"]
        ax.scatter(u, v, s=70, facecolors="none", edgecolors=COLORS[landmark_id], linewidths=2)
        ax.text(u + 8, v - 8, landmark_id, color="white", weight="bold")
    ax.set_xlim(-0.5, image_width - 0.5)
    ax.set_ylim(image_height - 0.5, -0.5)
    ax.set_title("Apple Depth Pro axial depth map")
    ax.set_xlabel("u (pixel)")
    ax.set_ylabel("v (pixel)")
    fig.colorbar(shown, ax=ax, label="Axial depth Z (m)")
    _finish(fig, output_path)


def save_depth_debug(
    image_rgb: np.ndarray,
    landmarks: list[dict[str, Any]],
    depth_stats: dict[str, dict[str, Any]],
    output_path: Path,
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(13, 15))
    image_height, image_width = image_rgb.shape[:2]
    for row, landmark in enumerate(landmarks):
        landmark_id = landmark["id"]
        u = int(round(float(landmark["pixel"]["u"])))
        v = int(round(float(landmark["pixel"]["v"])))
        radius = 30
        x0, x1 = max(0, u - radius), min(image_width, u + radius + 1)
        y0, y1 = max(0, v - radius), min(image_height, v + radius + 1)
        axes[row, 0].imshow(image_rgb[y0:y1, x0:x1])
        axes[row, 0].scatter(u - x0, v - y0, c=COLORS[landmark_id], marker="+", s=100)
        axes[row, 0].set_title(f"{landmark_id} RGB crop at ({u}, {v})")
        axes[row, 0].axis("off")

        stats = depth_stats[landmark_id]
        patch = np.asarray(stats["patch_values_m"], dtype=float)
        axes[row, 1].imshow(patch, cmap="turbo")
        threshold = float(np.nanmedian(patch))
        for patch_v in range(patch.shape[0]):
            for patch_u in range(patch.shape[1]):
                value = patch[patch_v, patch_u]
                axes[row, 1].text(
                    patch_u,
                    patch_v,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=7.5,
                    color="white" if value < threshold else "black",
                )
        axes[row, 1].set_title(
            f"{landmark_id} 7x7 depth (m)\nmedian={stats['patch_median_m']:.3f}, "
            f"std={stats['patch_std_m']:.3f}"
        )
        axes[row, 1].set_xticks(range(7))
        axes[row, 1].set_yticks(range(7))
    fig.suptitle("Landmark depth sampling diagnostics", fontsize=16)
    fig.tight_layout()
    _finish(fig, output_path)


def save_camera_frame_3d(
    points_camera: np.ndarray,
    landmark_ids: list[str],
    output_path: Path,
) -> None:
    points = np.asarray(points_camera, dtype=float)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(0.0, 0.0, 0.0, marker="^", s=130, c="black", label="Camera (0,0,0)")
    for landmark_id, point in zip(landmark_ids, points):
        color = COLORS[landmark_id]
        ax.scatter(*point, s=80, c=color, label=landmark_id)
        ax.plot([0, point[0]], [0, point[1]], [0, point[2]], color=color, linewidth=1.8)
        ax.text(*point, landmark_id)
    ax.set_xlabel("Xc right (m)")
    ax.set_ylabel("Yc down (m)")
    ax.set_zlabel("Zc forward (m)")
    ax.set_title("Scaled metric landmarks in the camera frame")
    ax.legend()
    _equal_3d(ax, np.vstack([np.zeros(3), points]))
    _finish(fig, output_path)


def save_world_frame_3d(
    world_points: np.ndarray,
    camera_enu: np.ndarray,
    landmark_ids: list[str],
    output_path: Path,
) -> None:
    world = np.asarray(world_points, dtype=float)
    camera = np.asarray(camera_enu, dtype=float)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    for landmark_id, point in zip(landmark_ids, world):
        ax.scatter(*point, s=80, c=COLORS[landmark_id], label=landmark_id)
        ax.text(*point, landmark_id)
    ax.scatter(*camera, marker="^", s=140, c="black", label="Estimated camera")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Up (m)")
    ax.set_title("World ENU frame with measured landmarks unchanged")
    ax.legend()
    _equal_3d(ax, np.vstack([world, camera]))
    _finish(fig, output_path)


def save_registration_comparison(
    world_points: np.ndarray,
    predicted_points: np.ndarray,
    landmark_ids: list[str],
    output_path: Path,
) -> None:
    world = np.asarray(world_points, dtype=float)
    predicted = np.asarray(predicted_points, dtype=float)
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    for landmark_id, measured, estimate in zip(landmark_ids, world, predicted):
        color = COLORS[landmark_id]
        ax.scatter(*measured, s=90, c=color, marker="o", label=f"{landmark_id} world")
        ax.scatter(*estimate, s=80, c=color, marker="x", label=f"{landmark_id} transformed")
        ax.plot(
            [measured[0], estimate[0]],
            [measured[1], estimate[1]],
            [measured[2], estimate[2]],
            color=color,
            linestyle=":",
        )
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Up (m)")
    ax.set_title("Measured world landmarks vs rigidly transformed camera landmarks")
    ax.legend(fontsize=8)
    _equal_3d(ax, np.vstack([world, predicted]))
    _finish(fig, output_path)


def save_top_view(
    world_points: np.ndarray,
    camera_enu: np.ndarray,
    landmark_ids: list[str],
    output_path: Path,
    ground_truth_enu: np.ndarray | None = None,
) -> None:
    world = np.asarray(world_points, dtype=float)
    camera = np.asarray(camera_enu, dtype=float)
    fig, ax = plt.subplots(figsize=(9, 8))
    for landmark_id, point in zip(landmark_ids, world):
        ax.scatter(point[0], point[1], s=90, c=COLORS[landmark_id], label=landmark_id)
        ax.annotate(landmark_id, point[:2], xytext=(6, 7), textcoords="offset points")
    ax.scatter(camera[0], camera[1], marker="^", s=150, c="black", label="Estimated camera")
    if ground_truth_enu is not None:
        gt = np.asarray(ground_truth_enu, dtype=float)
        ax.scatter(gt[0], gt[1], marker="*", s=190, c="#ff9800", label="Ground truth (evaluation only)")
        ax.plot([camera[0], gt[0]], [camera[1], gt[1]], color="#ff9800", linestyle="--")
        ax.set_title("Evaluation overlay in ENU (ground truth not used by solver)")
    else:
        ax.set_title("Top view in ENU (no ground-truth overlay)")
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()
    _finish(fig, output_path)


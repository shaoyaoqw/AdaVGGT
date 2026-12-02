#!/usr/bin/env python3
"""Render a cinematic KITTI Raw-vs-AdaVGGT trajectory comparison.

The renderer consumes already aligned poses from an experiment directory and
the original KITTI RGB frames. It writes video only; intermediate frames stay
in memory so the site does not accumulate PNG assets.
"""
from __future__ import annotations

import argparse
import colorsys
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--kitti-root", type=Path, required=True)
    parser.add_argument("--sequence", default="02")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--frames", type=int, default=360)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    return parser.parse_args()


def pose_centers(path: Path, *, columns: int) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.float64)
    values = values.reshape(-1, columns)
    if columns == 16:
        matrices = values.reshape(-1, 4, 4)
        return matrices[:, [0, 1, 2], 3]
    matrices = values.reshape(-1, 3, 4)
    return matrices[:, :, 3]


def hsv_color(index: int, total: int) -> tuple[int, int, int]:
    # A full hue sweep keeps temporal order visible without assigning a
    # misleading semantic meaning to any single color.
    hue = 0.72 - 0.72 * (index / max(total - 1, 1))
    red, green, blue = colorsys.hsv_to_rgb(hue % 1.0, 0.9, 1.0)
    return int(blue * 255), int(green * 255), int(red * 255)


def fit_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if image is None:
        return canvas
    scale = min(width / image.shape[1], height / image.shape[0])
    size = (max(1, int(image.shape[1] * scale)), max(1, int(image.shape[0] * scale)))
    resized = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    x = (width - resized.shape[1]) // 2
    y = (height - resized.shape[0]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def put_text(image: np.ndarray, text: str, origin: tuple[int, int], scale: float,
             color: tuple[int, int, int], *, weight: int = 1) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                weight, cv2.LINE_AA)


def rounded_panel(image: np.ndarray, x: int, y: int, width: int, height: int,
                  color: tuple[int, int, int], radius: int = 20) -> None:
    overlay = image.copy()
    cv2.rectangle(overlay, (x + radius, y), (x + width - radius, y + height), color, -1)
    cv2.rectangle(overlay, (x, y + radius), (x + width, y + height - radius), color, -1)
    for cx, cy in ((x + radius, y + radius), (x + width - radius, y + radius),
                   (x + radius, y + height - radius), (x + width - radius, y + height - radius)):
        cv2.circle(overlay, (cx, cy), radius, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.95, image, 0.05, 0, image)


def draw_grid(image: np.ndarray, x: int, y: int, width: int, height: int,
              bounds: tuple[float, float, float, float]) -> None:
    x_min, x_max, z_min, z_max = bounds
    for value in np.arange(np.floor(x_min / 100) * 100, x_max + 1, 100):
        px = int(x + (value - x_min) / (x_max - x_min) * width)
        cv2.line(image, (px, y), (px, y + height), (30, 38, 48), 1, cv2.LINE_AA)
        put_text(image, f"{int(value)}", (px + 5, y + height - 12), 0.42, (86, 99, 112))
    for value in np.arange(np.floor(z_min / 100) * 100, z_max + 1, 100):
        py = int(y + height - (value - z_min) / (z_max - z_min) * height)
        cv2.line(image, (x, py), (x + width, py), (30, 38, 48), 1, cv2.LINE_AA)
        put_text(image, f"{int(value)}", (x + 8, py - 7), 0.42, (86, 99, 112))


def transform(points: np.ndarray, x: int, y: int, width: int, height: int,
              bounds: tuple[float, float, float, float]) -> np.ndarray:
    x_min, x_max, z_min, z_max = bounds
    out = np.empty((len(points), 2), dtype=np.int32)
    out[:, 0] = x + ((points[:, 0] - x_min) / (x_max - x_min) * width).astype(np.int32)
    out[:, 1] = y + height - ((points[:, 2] - z_min) / (z_max - z_min) * height).astype(np.int32)
    return out


def draw_path(image: np.ndarray, points: np.ndarray, limit: int,
              color_mode: str, panel: tuple[int, int, int, int],
              bounds: tuple[float, float, float, float]) -> None:
    x, y, width, height = panel
    projected = transform(points[: limit + 1], x, y, width, height, bounds)
    if len(projected) < 2:
        return
    glow = np.zeros_like(image)
    for index in range(1, len(projected)):
        if color_mode == "rainbow":
            color = hsv_color(index, len(points))
            thickness = 5
        else:
            color = (226, 235, 243)
            thickness = 2
        cv2.line(glow, tuple(projected[index - 1]), tuple(projected[index]), color, thickness + 8,
                 cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 8)
    cv2.addWeighted(image, 1.0, glow, 0.28 if color_mode == "rainbow" else 0.12, 0, image)
    for index in range(1, len(projected)):
        color = hsv_color(index, len(points)) if color_mode == "rainbow" else (226, 235, 243)
        thickness = 4 if color_mode == "rainbow" else 2
        cv2.line(image, tuple(projected[index - 1]), tuple(projected[index]), color, thickness,
                 cv2.LINE_AA)
    cv2.circle(image, tuple(projected[-1]), 9, (244, 247, 249), -1, cv2.LINE_AA)
    cv2.circle(image, tuple(projected[-1]), 5, hsv_color(limit, len(points)), -1, cv2.LINE_AA)


def draw_source_card(canvas: np.ndarray, frame: np.ndarray, frame_id: int) -> None:
    x, y, width, height = 54, 116, 510, 164
    rounded_panel(canvas, x, y, width, height, (15, 21, 28), 16)
    fitted = fit_image(frame, width - 10, height - 10)
    canvas[y + 5 : y + 5 + fitted.shape[0], x + 5 : x + 5 + fitted.shape[1]] = fitted
    cv2.rectangle(canvas, (x, y), (x + width, y + height), (76, 91, 105), 1, cv2.LINE_AA)
    put_text(canvas, f"SOURCE FRAME  {frame_id:06d}", (x + 16, y + height + 29), 0.58, (194, 206, 216), weight=1)


def render_frame(index: int, raw: np.ndarray, tta: np.ndarray, gt: np.ndarray,
                 frame: np.ndarray, total: int, bounds: tuple[float, float, float, float],
                 width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), (7, 10, 14), dtype=np.uint8)
    put_text(canvas, "ADAVGGT", (54, 58), 1.2, (198, 255, 74), weight=2)
    put_text(canvas, "KITTI ODOMETRY  /  SEQ 02", (246, 57), 0.78, (221, 229, 236), weight=1)
    put_text(canvas, "ONLINE GEOMETRY  |  SAME FRAMES  |  SAME GT REFERENCE", (246, 82), 0.43,
             (104, 121, 135))
    draw_source_card(canvas, frame, index)

    panel_y, panel_h, panel_gap = 336, 606, 24
    panel_w = (width - 54 * 2 - panel_gap) // 2
    left = (54, panel_y, panel_w, panel_h)
    right = (54 + panel_w + panel_gap, panel_y, panel_w, panel_h)
    for panel, title, accent in ((left, "RAW VGGT", (93, 166, 255)), (right, "ADAVGGT  /  TTA", (198, 255, 74))):
        x, y, w, h = panel
        rounded_panel(canvas, x, y, w, h, (12, 17, 23), 22)
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (35, 47, 58), 1, cv2.LINE_AA)
        put_text(canvas, title, (x + 24, y + 42), 0.72, accent, weight=2)
        put_text(canvas, "GT / prediction in the same metric frame", (x + 24, y + 68), 0.42, (116, 132, 146))
        draw_grid(canvas, x + 22, y + 91, w - 44, h - 122, bounds)
        draw_path(canvas, gt, index, "gt", (x + 22, y + 91, w - 44, h - 122), bounds)
    draw_path(canvas, raw, index, "rainbow", (left[0] + 22, left[1] + 91, left[2] - 44, left[3] - 122), bounds)
    draw_path(canvas, tta, index, "rainbow", (right[0] + 22, right[1] + 91, right[2] - 44, right[3] - 122), bounds)

    raw_error = float(np.linalg.norm(raw[index] - gt[index]))
    tta_error = float(np.linalg.norm(tta[index] - gt[index]))
    put_text(canvas, f"current GT distance   {raw_error:6.1f} m", (left[0] + 24, left[1] + left[3] - 20), 0.52, (160, 177, 191))
    put_text(canvas, f"current GT distance   {tta_error:6.1f} m", (right[0] + 24, right[1] + right[3] - 20), 0.52, (160, 177, 191))

    progress_x, progress_y, progress_w = 54, 1003, width - 108
    cv2.line(canvas, (progress_x, progress_y), (progress_x + progress_w, progress_y), (34, 47, 59), 2, cv2.LINE_AA)
    cv2.line(canvas, (progress_x, progress_y), (progress_x + int(progress_w * index / max(total - 1, 1)), progress_y), (198, 255, 74), 3, cv2.LINE_AA)
    put_text(canvas, f"FRAME {index:04d} / {total - 1:04d}", (progress_x, 1044), 0.45, (113, 130, 144))
    put_text(canvas, "RAINBOW = temporal order", (width - 324, 1044), 0.45, (113, 130, 144))
    return canvas


def main() -> int:
    args = parse_args()
    seq = args.sequence
    seq_root = args.experiment_root / "native_ransac" / f"seq{seq}"
    raw = pose_centers(seq_root / "raw" / "poses_aligned.txt", columns=16)
    tta = pose_centers(seq_root / "ttt" / "poses_aligned.txt", columns=16)
    gt = pose_centers(args.kitti_root / "dataset" / "poses" / f"{seq}.txt", columns=12)
    total = min(len(raw), len(tta), len(gt))
    raw, tta, gt = raw[:total], tta[:total], gt[:total]
    coords = np.concatenate([raw[:, [0, 2]], tta[:, [0, 2]], gt[:, [0, 2]]], axis=0)
    low, high = np.percentile(coords, [0.5, 99.5], axis=0)
    span = np.maximum(high - low, 1.0)
    bounds = (float(low[0] - span[0] * 0.08), float(high[0] + span[0] * 0.08),
              float(low[1] - span[1] * 0.08), float(high[1] + span[1] * 0.08))

    image_root = args.kitti_root / "dataset" / "sequences" / seq / "image_2"
    indices = np.linspace(0, total - 1, args.frames, dtype=np.int32)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    webm = args.output.with_suffix(".webm")
    mp4 = args.output.with_suffix(".mp4")
    webm_writer = cv2.VideoWriter(str(webm), cv2.VideoWriter_fourcc(*"VP80"), args.fps, (args.width, args.height))
    mp4_writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (args.width, args.height))
    if not webm_writer.isOpened() or not mp4_writer.isOpened():
        raise RuntimeError("OpenCV could not open VP8/WebM and MP4V writers")
    try:
        for step, index in enumerate(indices):
            frame_path = image_root / f"{int(index):06d}.png"
            source = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if source is None:
                raise FileNotFoundError(frame_path)
            rendered = render_frame(int(index), raw, tta, gt, source, total, bounds, args.width, args.height)
            webm_writer.write(rendered)
            mp4_writer.write(rendered)
            if step % 30 == 0:
                print(f"[trajectory-video] {step + 1}/{len(indices)}", flush=True)
    finally:
        webm_writer.release()
        mp4_writer.release()
    print(f"wrote {webm} ({webm.stat().st_size / 1024 / 1024:.1f} MiB)")
    print(f"wrote {mp4} ({mp4.stat().st_size / 1024 / 1024:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Render a cumulative Raw/TTA RGB point-cloud map for one KITTI chunk.

Each method is aligned to KITTI with a camera-pose-only Sim(3). Every source
frame is back-projected from depth + calibrated K, filtered with strict shared
Raw/TTA pixel support, transformed into one fixed center-frame GT gauge, and
appended to the map. Target t contains every accepted point from the chunk's
first frame through t; historical points are never discarded. The full video
uses one virtual camera and projection bounds computed from the final map.

Only WebM/MP4 and a JSON provenance record are written to the site. No
intermediate PNG is copied into the public assets directory.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np


SITE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = SITE_ROOT.parent
# The six hand-selected cases are the four scenes visible in pointcloud.pdf
# plus the two screened cases that were cropped from the final PDF.
CASES = {
    "040": {"sequence": "02", "chunk": 151, "center_frame": 4545},
    "006": {"sequence": "09", "chunk": 25, "center_frame": 765},
    "027": {"sequence": "06", "chunk": 22, "center_frame": 675},
    "003": {"sequence": "03", "chunk": 21, "center_frame": 645},
    "038": {"sequence": "02", "chunk": 55, "center_frame": 1665},
    "030": {"sequence": "01", "chunk": 33, "center_frame": 1005},
}

BG = (8, 12, 18)  # BGR
PANEL_BG = (13, 20, 28)
GRID = (35, 48, 59)
TEXT = (225, 233, 239)
MUTED = (133, 151, 164)
RAW_ACCENT = (62, 174, 255)  # BGR, warm orange in RGB
TTA_ACCENT = (219, 74, 190)  # BGR, pink in RGB
LIME = (103, 246, 198)


def load_geometry_helpers():
    """Use the same camera-centre Sim(3) alignment as trajectory evaluation."""
    sys.path.insert(0, str(REPO_ROOT.parent))
    from AdaVGGT.post.evaluate import load_poses, umeyama

    def apply_sim3(points, transform):
        scale, rotation, translation = transform
        return scale * np.asarray(points) @ rotation.T + translation

    def fit_pose_sim3(predicted, reference):
        transform = umeyama(predicted[:, :3, 3], reference[:, :3, 3])
        aligned = apply_sim3(predicted[:, :3, 3], transform)
        rmse = np.sqrt(np.square(aligned - reference[:, :3, 3]).sum(axis=1).mean())
        return transform, float(rmse)

    return apply_sim3, fit_pose_sim3, load_poses


def load_prediction(experiment_root: Path, sequence: str, chunk: int, mode: str) -> dict:
    path = experiment_root / f"seq{sequence}" / "runs" / f"chunk_{chunk:04d}" / f"postloop_{mode}.npy"
    if not path.is_file():
        raise FileNotFoundError(path)
    full = np.load(path, allow_pickle=True).item()
    conf_key = "depth_conf" if mode == "raw" else "ttt_depth_conf"
    required = ("frame_ids", "images", "depth", "intrinsic", "extrinsic", "mask", conf_key)
    missing = [key for key in required if key not in full]
    if missing:
        raise KeyError(f"{path}: missing {missing}")
    data = {key: np.asarray(full[key]) for key in required}
    data["conf"] = data.pop(conf_key)
    data["frame_ids"] = data["frame_ids"].astype(np.int64, copy=False)
    data["lookup"] = {int(fid): idx for idx, fid in enumerate(data["frame_ids"])}
    return data


def camera_projection(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Project GT-gauge points through the fixed cinematic virtual camera."""
    eye = np.array([-14.0, 9.0, -7.0], dtype=np.float64)
    target = np.array([0.0, -0.3, 14.0], dtype=np.float64)
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(np.array([0.0, 1.0, 0.0]), forward)
    right /= np.linalg.norm(right)
    up = np.cross(forward, right)
    delta = points.astype(np.float64, copy=False) - eye
    return np.stack((delta @ right, delta @ up), axis=-1), delta @ forward


def shared_bounds(projected: list[np.ndarray], width: int, height: int) -> tuple[float, ...]:
    """Choose one robust orthographic window for every target and method."""
    xy = np.concatenate(projected, axis=0)
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) < 10:
        raise ValueError("not enough finite projected points for shared bounds")
    lo = np.percentile(xy, 0.45, axis=0)
    hi = np.percentile(xy, 99.55, axis=0)
    center = (lo + hi) / 2.0
    spans = np.maximum((hi - lo) * 1.08, 1e-3)
    # Preserve the output aspect ratio without changing the center gauge.
    spans[0] = max(spans[0], spans[1] * width / height)
    spans[1] = max(spans[1], spans[0] * height / width)
    return (
        float(center[0] - spans[0] / 2),
        float(center[0] + spans[0] / 2),
        float(center[1] - spans[1] / 2),
        float(center[1] + spans[1] / 2),
    )


def _grid(canvas: np.ndarray, bounds: tuple[float, ...]) -> None:
    """Draw a very quiet world-space grid beneath the RGB splats."""
    xlo, xhi, ylo, yhi = bounds
    h, w = canvas.shape[:2]
    for frac in (0.2, 0.4, 0.6, 0.8):
        x = int(round(frac * (w - 1)))
        y = int(round(frac * (h - 1)))
        cv2.line(canvas, (x, 0), (x, h - 1), GRID, 1, cv2.LINE_AA)
        cv2.line(canvas, (0, y), (w - 1, y), GRID, 1, cv2.LINE_AA)
    # A small center cross gives a stable visual reference while preserving
    # the metric geometry of the points.
    cx = int(round((-xlo) / (xhi - xlo) * (w - 1)))
    cy = int(round((yhi) / (yhi - ylo) * (h - 1)))
    if 0 <= cx < w and 0 <= cy < h:
        cv2.drawMarker(canvas, (cx, cy), (53, 70, 83), cv2.MARKER_CROSS, 18, 1, cv2.LINE_AA)


def render_rgb_splat(
    points: np.ndarray,
    colors: np.ndarray,
    bounds: tuple[float, ...],
    width: int,
    height: int,
    radius: int = 1,
) -> np.ndarray:
    """Render RGB points with a nearest-point z-buffer into a BGR image."""
    uv, depth = camera_projection(points)
    finite = np.isfinite(uv).all(axis=1) & np.isfinite(depth)
    uv, depth, colors = uv[finite], depth[finite], colors[finite]
    xlo, xhi, ylo, yhi = bounds
    canvas = np.full((height, width, 3), PANEL_BG, dtype=np.uint8)
    _grid(canvas, bounds)
    # A complete chunk can contain target frames whose strict metric ROI has
    # no surviving pixels after the camera moves away from the reference. Keep
    # that frame in the timeline and show the fixed empty coordinate window.
    if len(uv) == 0:
        return canvas
    px = np.rint((uv[:, 0] - xlo) / (xhi - xlo) * (width - 1)).astype(np.int64)
    py = np.rint((yhi - uv[:, 1]) / (yhi - ylo) * (height - 1)).astype(np.int64)
    sample_indices: list[np.ndarray] = []
    locations: list[np.ndarray] = []
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius + 1:
                continue
            x, y = px + dx, py + dy
            good = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            sample_indices.append(np.flatnonzero(good))
            locations.append((y[good] * width + x[good]).astype(np.int64, copy=False))
    if not sample_indices or len(uv) == 0:
        return canvas
    source = np.concatenate(sample_indices)
    addresses = np.concatenate(locations)
    if len(source) == 0:
        return canvas
    order = np.lexsort((depth[source], addresses))
    sorted_addresses = addresses[order]
    first = np.r_[True, sorted_addresses[1:] != sorted_addresses[:-1]]
    winners = order[first]
    # Colors are stored as RGB floats in the cache; OpenCV uses BGR.
    rgb = np.clip(np.rint(colors[source[winners]] * 255.0), 0, 255).astype(np.uint8)
    canvas.reshape(-1, 3)[addresses[winners]] = rgb[:, ::-1]
    # A low-alpha blur makes sparse splats legible without inventing geometry.
    glow = cv2.GaussianBlur(canvas, (0, 0), 3.2)
    cv2.addWeighted(canvas, 0.88, glow, 0.12, 0, canvas)
    return canvas


def fit_image(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """Letterbox a cached KITTI RGB image for the header inset."""
    if image.shape[0] == 3:
        image = np.moveaxis(image, 0, -1)
    image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
    image = image[:, :, ::-1]  # RGB -> BGR
    scale = min(width / image.shape[1], height / image.shape[0])
    nw, nh = max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    out = np.full((height, width, 3), (18, 25, 31), dtype=np.uint8)
    x, y = (width - nw) // 2, (height - nh) // 2
    out[y:y + nh, x:x + nw] = resized
    return out


def text(img: np.ndarray, value: str, origin: tuple[int, int], scale: float,
         color: tuple[int, int, int] = TEXT, weight: int = 1) -> None:
    cv2.putText(img, value, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                weight, cv2.LINE_AA)


def glow_rule(img: np.ndarray, x1: int, x2: int, y: int,
              color: tuple[int, int, int]) -> None:
    glow = np.zeros_like(img)
    cv2.line(glow, (x1, y), (x2, y), color, 5, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 10)
    cv2.addWeighted(img, 1.0, glow, 0.32, 0, img)
    cv2.line(img, (x1, y), (x2, y), color, 2, cv2.LINE_AA)


def draw_panel_border(canvas: np.ndarray, box: tuple[int, int, int, int],
                      color: tuple[int, int, int]) -> None:
    x, y, w, h = box
    glow = np.zeros_like(canvas)
    cv2.rectangle(glow, (x, y), (x + w, y + h), color, 3, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 9)
    cv2.addWeighted(canvas, 1.0, glow, 0.26, 0, canvas)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)


def draw_timeline(canvas: np.ndarray, target_index: int, targets: list[int],
                  x0: int, x1: int, y: int) -> None:
    cv2.line(canvas, (x0, y), (x1, y), (46, 61, 73), 2, cv2.LINE_AA)
    for idx, frame_id in enumerate(targets):
        x = int(round(x0 + (x1 - x0) * idx / max(len(targets) - 1, 1)))
        active = idx == target_index
        cv2.circle(canvas, (x, y), 7 if active else 3, LIME if active else MUTED, -1, cv2.LINE_AA)
        if idx in (0, len(targets) // 2, len(targets) - 1):
            text(canvas, str(frame_id), (x - 25, y + 25), 0.38, TEXT if active else MUTED, 1)


def compose_frame(case: dict, target_index: int, bounds: tuple[float, ...],
                  panel_size: tuple[int, int], canvas_size: tuple[int, int]) -> np.ndarray:
    width, height = canvas_size
    panel_w, panel_h = panel_size
    canvas = np.full((height, width, 3), BG, dtype=np.uint8)
    target = case["targets"][target_index]
    accumulated_frames = target_index + 1

    text(canvas, "ADAVGGT", (42, 48), 1.0, LIME, 2)
    text(canvas, "CUMULATIVE POINT-CLOUD MAP", (198, 47), 0.72, TEXT, 2)
    text(canvas, "fixed center-frame KITTI GT gauge  /  append-only map  /  HISTORY RETAINED",
         (200, 72), 0.40, MUTED, 1)
    text(canvas, f"CASE {case['case_id']}   KITTI {case['sequence']}   CHUNK {case['chunk']:04d}",
         (42, 98), 0.46, TEXT, 1)
    text(canvas, f"ACCUMULATED FRAMES {accumulated_frames:02d} / {len(case['targets']):02d}",
         (width - 500, 98), 0.46, LIME, 2)
    inset = fit_image(target["rgb"], 286, 82)
    ix, iy = width - 326, 18
    canvas[iy:iy + inset.shape[0], ix:ix + inset.shape[1]] = inset
    cv2.rectangle(canvas, (ix, iy), (ix + inset.shape[1], iy + inset.shape[0]), MUTED, 1, cv2.LINE_AA)
    text(canvas, f"FRAME {target['frame']}", (ix + 8, iy + 20), 0.36, TEXT, 1)

    top, left, gap = 120, 42, 26
    boxes = ((left, top, panel_w, panel_h),
             (left + panel_w + gap, top, panel_w, panel_h))
    end_offset = target["cumulative_points"]
    for mode, box, accent in (("raw", boxes[0], RAW_ACCENT), ("ttt", boxes[1], TTA_ACCENT)):
        x, y, w, h = box
        all_points, all_colors = case["clouds"][mode]
        panel = render_rgb_splat(all_points[:end_offset], all_colors[:end_offset],
                                 bounds, w, h, radius=1)
        canvas[y:y + h, x:x + w] = panel
        draw_panel_border(canvas, box, accent)
        text(canvas, "RAW" if mode == "raw" else "TTA", (x + 18, y + 34), 0.80, accent, 2)
        text(canvas, f"{end_offset:,} accumulated points  /  HISTORY RETAINED", (x + 18, y + 59), 0.39, TEXT, 1)
        text(canvas, "camera-pose Sim(3)  //  cumulative RGB splat z-buffer",
             (x + 18, y + h - 18), 0.34, MUTED, 1)
    glow_rule(canvas, left, left + panel_w, top + panel_h + 16, RAW_ACCENT)
    glow_rule(canvas, left + panel_w + gap, left + 2 * panel_w + gap,
              top + panel_h + 16, TTA_ACCENT)
    text(canvas, f"NEW FRAME {target['frame']}   +{target['new_points']:,} strict-common points   //   q20 confidence",
         (42, 788), 0.40, MUTED, 1)
    text(canvas, f"CUMULATIVE {end_offset:,} points   |   FIXED ROI x +/-30 m  z -20..80 m  y -15..15 m",
         (42, 812), 0.40, TEXT, 1)
    draw_timeline(canvas, target_index, case["target_frames"], 42, width - 42, 850)
    return canvas

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--kitti-root", type=Path, required=True)
    parser.add_argument("--case", choices=sorted(CASES), required=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="output basename, without .webm/.mp4")
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--hold-frames", type=int, default=3,
                        help="encoded frames per cumulative target")
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    parser.add_argument("--target-half-span", type=int, default=15,
                        help="debug excerpt half-span when --target-all-chunk is absent")
    parser.add_argument("--target-all-chunk", action="store_true",
                        help="accumulate every common frame in the 60-frame chunk")
    parser.add_argument("--pixel-stride", type=int, default=3)
    parser.add_argument("--confidence-percentile", type=float, default=20.0)
    return parser.parse_args()

def prepare_case(spec: dict, case_id: str, args: argparse.Namespace) -> dict:
    apply_sim3, fit_pose_sim3, load_gt = load_geometry_helpers()
    sequence, chunk, center = spec["sequence"], spec["chunk"], spec["center_frame"]
    gt = load_gt(args.kitti_root / "dataset/poses" / f"{sequence}.txt")
    if args.target_half_span < 0:
        raise ValueError("target-half-span must be non-negative")
    data = {mode: load_prediction(args.experiment_root, sequence, chunk, mode) for mode in ("raw", "ttt")}
    if not np.array_equal(data["raw"]["frame_ids"], data["ttt"]["frame_ids"]):
        raise ValueError(f"case {case_id}: Raw/TTA frame IDs differ")
    if not np.allclose(data["raw"]["images"], data["ttt"]["images"], atol=1e-6, rtol=0):
        raise ValueError(f"case {case_id}: Raw/TTA RGB inputs differ")
    if not np.allclose(data["raw"]["intrinsic"], data["ttt"]["intrinsic"], atol=2e-5, rtol=0):
        raise ValueError(f"case {case_id}: Raw/TTA calibrated intrinsics differ")

    transforms, pose_rmse = {}, {}
    for mode in ("raw", "ttt"):
        pred = data[mode]
        transforms[mode], pose_rmse[mode] = fit_pose_sim3(
            pred["extrinsic"], gt[pred["frame_ids"]])
    common_ids = set(data["raw"]["lookup"]) & set(data["ttt"]["lookup"])
    common_frame_ids = sorted(common_ids)
    if not common_frame_ids:
        raise ValueError(f"case {case_id}: Raw/TTA have no common frame IDs")
    if args.target_all_chunk:
        target_frames = common_frame_ids
        target_frame_rule = "all common Raw/TTA frame IDs in this chunk"
    else:
        target_frames = [fid for fid in common_frame_ids
                         if center - args.target_half_span <= fid <= center + args.target_half_span]
        target_frame_rule = f"common frames in center-{args.target_half_span}..center+{args.target_half_span}"
    if not target_frames:
        raise ValueError(f"case {case_id}: no requested target frames")
    if min(target_frames) < 0 or max(target_frames) >= len(gt):
        raise ValueError(f"case {case_id}: target frames fall outside GT sequence {sequence}")

    h, w = data["raw"]["depth"].shape[-2:]
    y_idx = np.arange(max(0, round(h * 0.15)), min(h, round(h * 0.98)), args.pixel_stride)
    x_idx = np.arange(max(0, round(w * 0.025)), min(w, round(w * 0.975)), args.pixel_stride)
    yy, xx = np.meshgrid(y_idx, x_idx, indexing="ij")
    yy, xx = yy.ravel(), xx.ravel()
    reference = gt[center]
    rays_cache: dict[tuple[float, ...], np.ndarray] = {}
    point_parts: dict[str, list[np.ndarray]] = {"raw": [], "ttt": []}
    color_parts: dict[str, list[np.ndarray]] = {"raw": [], "ttt": []}
    targets: list[dict] = []
    cumulative_points = 0

    for frame in target_frames:
        support = np.ones(len(xx), dtype=bool)
        indices = {}
        thresholds = {}
        for mode in ("raw", "ttt"):
            pred = data[mode]
            idx = pred["lookup"][frame]
            indices[mode] = idx
            depth = pred["depth"][idx, yy, xx]
            conf = pred["conf"][idx]
            finite_conf = conf[np.isfinite(conf) & pred["mask"][idx]]
            if finite_conf.size == 0:
                raise ValueError(f"case {case_id} frame {frame} {mode}: empty confidence map")
            threshold = float(np.percentile(finite_conf, args.confidence_percentile))
            thresholds[mode] = threshold
            valid = pred["mask"][idx, yy, xx]
            valid &= np.isfinite(depth) & np.isfinite(conf[yy, xx])
            valid &= conf[yy, xx] >= threshold
            valid &= depth * transforms[mode][0] >= 0.5
            valid &= depth * transforms[mode][0] <= 80.0
            support &= valid

        projected = {}
        for mode in ("raw", "ttt"):
            pred, idx = data[mode], indices[mode]
            K = pred["intrinsic"][idx].astype(np.float64)
            key = tuple(K.ravel().tolist())
            if key not in rays_cache:
                pix = np.stack((xx, yy, np.ones_like(xx)), axis=1).astype(np.float64)
                rays_cache[key] = pix @ np.linalg.inv(K).T
            camera = rays_cache[key][support] * pred["depth"][idx, yy[support], xx[support], None]
            c2w = pred["extrinsic"][idx]
            local_world = camera @ c2w[:3, :3].T + c2w[:3, 3]
            metric_world = apply_sim3(local_world, transforms[mode])
            relative = (metric_world - reference[:3, 3]) @ reference[:3, :3]
            relative[:, 1] *= -1.0
            projected[mode] = relative.astype(np.float32)

        # The wide, fixed center-frame ROI covers the whole 60-frame map. The
        # intersection is evaluated across both methods, so every appended RGB
        # observation has exactly the same frame/pixel identity in both maps.
        inside = np.ones(int(support.sum()), dtype=bool)
        for points in projected.values():
            inside &= (points[:, 0] >= -30.0) & (points[:, 0] <= 30.0)
            inside &= (points[:, 1] >= -15.0) & (points[:, 1] <= 15.0)
            inside &= (points[:, 2] >= -20.0) & (points[:, 2] <= 80.0)
        rgb = np.moveaxis(data["raw"]["images"][indices["raw"]], 0, -1)
        selected_colors = np.clip(rgb[yy[support][inside], xx[support][inside]], 0.0, 1.0)
        new_points = int(inside.sum())
        for mode in ("raw", "ttt"):
            point_parts[mode].append(projected[mode][inside])
            color_parts[mode].append(selected_colors)
        cumulative_points += new_points
        targets.append({
            "frame": frame,
            "reference_frame": center,
            "rgb": data["raw"]["images"][indices["raw"]],
            "candidate_pixels": int(len(xx)),
            "common_pixels": int(support.sum()),
            "new_points": new_points,
            "cumulative_points": cumulative_points,
            "confidence_threshold": thresholds,
        })
        print(f"[pointcloud-scene] case {case_id} frame {frame}: "
              f"+{new_points:,}, cumulative {cumulative_points:,}", flush=True)

    clouds = {}
    for mode in ("raw", "ttt"):
        clouds[mode] = (np.concatenate(point_parts[mode]),
                        np.concatenate(color_parts[mode]))
    if len(clouds["raw"][0]) != len(clouds["ttt"][0]):
        raise AssertionError("Raw/TTA cumulative point counts diverged")
    counts = [target["cumulative_points"] for target in targets]
    if any(after < before for before, after in zip(counts, counts[1:])):
        raise AssertionError("cumulative point count decreased")
    projected_final = [camera_projection(clouds[mode][0])[0]
                       for mode in ("raw", "ttt")]
    bounds = shared_bounds(projected_final, args.width // 2 - 34,
                           args.height - 250)
    return {
        "case_id": case_id,
        "sequence": sequence,
        "chunk": chunk,
        "center_frame": center,
        "target_frames": target_frames,
        "target_frame_rule": target_frame_rule,
        "target_all_chunk": bool(args.target_all_chunk),
        "common_frame_ids": common_frame_ids,
        "targets": targets,
        "clouds": clouds,
        "bounds": bounds,
        "pose_fit_rmse_m": {mode: float(pose_rmse[mode]) for mode in ("raw", "ttt")},
        "sim3_scale": {mode: float(transforms[mode][0]) for mode in ("raw", "ttt")},
        "source_root": str(args.experiment_root.resolve()),
    }

def write_manifest(case: dict, args: argparse.Namespace, output: Path) -> None:
    counts = [target["cumulative_points"] for target in case["targets"]]
    target_audit = []
    retained = []
    for target in case["targets"]:
        retained.append(target["frame"])
        item = {key: value for key, value in target.items() if key != "rgb"}
        item["retained_frame_ids"] = list(retained)
        item["accumulated_raw_points"] = target["cumulative_points"]
        item["accumulated_tta_points"] = target["cumulative_points"]
        target_audit.append(item)
    manifest = {
        "schema": "adavggt_cumulative_pointcloud_video_v2",
        "case_id": case["case_id"],
        "sequence": case["sequence"],
        "chunk": case["chunk"],
        "center_frame": case["center_frame"],
        "mode": "cumulative",
        "cumulative": True,
        "accumulation_rule": "target t contains every accepted point from the first target frame through t; historical points are never discarded",
        "historical_points_discarded": False,
        "target_frames": case["target_frames"],
        "target_all_chunk": case["target_all_chunk"],
        "common_frame_ids": case["common_frame_ids"],
        "chunk_frame_range": [min(case["common_frame_ids"]), max(case["common_frame_ids"])],
        "chunk_frame_count": len(case["common_frame_ids"]),
        "target_frame_rule": case["target_frame_rule"],
        "reference_mode": "center",
        "coordinate_reference": "all source-frame points are expressed in the selected center frame's KITTI GT camera basis",
        "support_rule": "each newly appended frame uses identical sampled pixel IDs in Raw and TTA after mask, per-method q20 confidence, metric depth 0.5-80m, and joint fixed ROI filtering",
        "pixel_stride": args.pixel_stride,
        "roi_m": {"lateral": [-30, 30], "up": [-15, 15], "forward": [-20, 80]},
        "point_count_monotonic_non_decreasing": all(
            after >= before for before, after in zip(counts, counts[1:])),
        "first_mid_last_points": {
            "first": counts[0],
            "middle": counts[len(counts) // 2],
            "last": counts[-1],
        },
        "final_points": {"raw": len(case["clouds"]["raw"][0]),
                         "tta": len(case["clouds"]["ttt"][0])},
        "sim3": {
            "alignment": "camera poses only, fitted independently per method to KITTI GT",
            "scale_m_per_depth_unit": case["sim3_scale"],
            "pose_fit_rmse_m": case["pose_fit_rmse_m"],
        },
        "virtual_camera": {"eye": [-14, 9, -7], "target": [0, -0.3, 14]},
        "shared_projection_bounds": list(case["bounds"]),
        "shared_projection_bounds_source": "final accumulated Raw and TTA maps; reused for every encoded frame",
        "video": {
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "hold_frames_per_target": args.hold_frames,
            "encoded_frames": len(case["target_frames"]) * args.hold_frames,
            "webm": str(output.with_suffix(".webm")),
            "mp4": str(output.with_suffix(".mp4")),
        },
        "source_root": case["source_root"],
        "paper_pdf": "assets/pointcloud.pdf",
        "targets": target_audit,
    }
    output.with_suffix(".provenance.json").write_text(
        json.dumps(manifest, indent=2) + "\n")

def main() -> int:
    args = parse_args()
    if args.width < 800 or args.height < 450:
        raise ValueError("video canvas is too small")
    if args.hold_frames < 1 or args.fps < 1:
        raise ValueError("fps and hold-frames must be positive")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    case = prepare_case(CASES[args.case], args.case, args)
    panel_size = (args.width // 2 - 34, args.height - 250)
    webm = output.with_suffix(".webm")
    mp4 = output.with_suffix(".mp4")
    webm_writer = cv2.VideoWriter(str(webm), cv2.VideoWriter_fourcc(*"VP80"),
                                  args.fps, (args.width, args.height))
    mp4_writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"),
                                 args.fps, (args.width, args.height))
    if not webm_writer.isOpened() or not mp4_writer.isOpened():
        webm_writer.release(); mp4_writer.release()
        raise RuntimeError("OpenCV could not open VP8/WebM and MP4V writers")
    try:
        for index in range(len(case["targets"])):
            frame = compose_frame(case, index, case["bounds"], panel_size,
                                  (args.width, args.height))
            for _ in range(args.hold_frames):
                webm_writer.write(frame)
                mp4_writer.write(frame)
            print(f"[pointcloud-scene] encoded target {index + 1}/{len(case['targets'])}", flush=True)
    finally:
        webm_writer.release(); mp4_writer.release()
    write_manifest(case, args, output)
    print(f"wrote {webm} ({webm.stat().st_size / 1024 / 1024:.1f} MiB)")
    print(f"wrote {mp4} ({mp4.stat().st_size / 1024 / 1024:.1f} MiB)")
    print(f"wrote {output.with_suffix('.provenance.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

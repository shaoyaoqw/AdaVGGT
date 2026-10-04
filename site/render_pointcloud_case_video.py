#!/usr/bin/env python3
"""Render a cinematic Raw/TTA point-cloud case reel.

The six case images are the hand-screened RGB point-cloud comparisons used in
the paper's Visio source.  They are read from the experiment gallery and kept
in memory; no PNG is copied into the public site.  The output is a video plus
an explicit provenance manifest so the page can remain PDF/video-only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


DEFAULT_SOURCE = Path(
    "/high_perf_store3/l3_data/shaoyao/models/vggt/.tmp/"
    "kitti_geometry_case_gallery_depthhead/closeup_white_oblique_expanded"
)
DEFAULT_CASES = ("027", "003", "040", "006", "038", "030")
PAPER_VISIBLE = ("027", "003", "040", "006")

BG = (7, 10, 15)
PANEL = (14, 19, 27)
EDGE = (44, 57, 70)
TEXT = (225, 232, 238)
MUTED = (121, 139, 154)
RAW = (255, 174, 62)
TTA = (225, 74, 190)
LIME = (197, 255, 75)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, required=True,
                        help="Output basename, without .webm/.mp4")
    parser.add_argument("--cases", nargs="+", default=list(DEFAULT_CASES))
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--seconds-per-case", type=float, default=2.8)
    parser.add_argument("--width", type=int, default=1600)
    parser.add_argument("--height", type=int, default=900)
    return parser.parse_args()


def ease(value: float) -> float:
    value = float(np.clip(value, 0.0, 1.0))
    return value * value * (3.0 - 2.0 * value)


def put_text(image: np.ndarray, text: str, origin: tuple[int, int], scale: float,
             color: tuple[int, int, int], weight: int = 1) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color,
                weight, cv2.LINE_AA)


def rounded_rect(image: np.ndarray, box: tuple[int, int, int, int],
                 color: tuple[int, int, int], radius: int = 16,
                 alpha: float = 1.0, outline: tuple[int, int, int] | None = None) -> None:
    x, y, w, h = box
    overlay = image.copy()
    cv2.rectangle(overlay, (x + radius, y), (x + w - radius, y + h), color, -1)
    cv2.rectangle(overlay, (x, y + radius), (x + w, y + h - radius), color, -1)
    for cx, cy in ((x + radius, y + radius), (x + w - radius, y + radius),
                   (x + radius, y + h - radius), (x + w - radius, y + h - radius)):
        cv2.circle(overlay, (cx, cy), radius, color, -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, alpha, image, 1.0 - alpha, 0, image)
    if outline is not None:
        cv2.rectangle(image, (x, y), (x + w, y + h), outline, 1, cv2.LINE_AA)


def fit_motion(image: np.ndarray, box: tuple[int, int, int, int], progress: float) -> np.ndarray:
    """Fit a source image to a box while applying a small, stable camera move."""
    x, y, w, h = box
    scale = 1.0 + 0.065 * ease(progress)
    target_ratio = w / h
    source_ratio = image.shape[1] / image.shape[0]
    if source_ratio > target_ratio:
        resized_h = max(h, int(round(h * scale)))
        resized_w = max(w, int(round(resized_h * source_ratio)))
    else:
        resized_w = max(w, int(round(w * scale)))
        resized_h = max(h, int(round(resized_w / source_ratio)))
    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LANCZOS4)
    max_x = max(0, resized_w - w)
    max_y = max(0, resized_h - h)
    # A gentle left-to-right drift makes the two reconstructions inspectable
    # without changing their relative geometry.
    crop_x = int(round(max_x * (0.18 + 0.64 * ease(progress))))
    crop_y = int(round(max_y * (0.55 - 0.18 * ease(progress))))
    crop_x = min(max_x, max(0, crop_x))
    crop_y = min(max_y, max(0, crop_y))
    return resized[crop_y:crop_y + h, crop_x:crop_x + w]


def glow_line(image: np.ndarray, x: int, y1: int, y2: int,
              color: tuple[int, int, int]) -> None:
    glow = np.zeros_like(image)
    cv2.line(glow, (x, y1), (x, y2), color, 5, cv2.LINE_AA)
    glow = cv2.GaussianBlur(glow, (0, 0), 12)
    cv2.addWeighted(image, 1.0, glow, 0.32, 0, image)
    cv2.line(image, (x, y1), (x, y2), color, 2, cv2.LINE_AA)


def draw_chip(image: np.ndarray, text: str, x: int, y: int,
              color: tuple[int, int, int]) -> int:
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
    width = tw + 30
    rounded_rect(image, (x, y, width, 32), tuple(int(v * 0.22) for v in color),
                 radius=10, alpha=0.92, outline=color)
    put_text(image, text, (x + 15, y + 22), 0.55, color, 2)
    return width


def timeline(image: np.ndarray, cases: list[dict], active: int,
             x: int, y: int, width: int) -> None:
    if len(cases) == 1:
        return
    cv2.line(image, (x, y), (x + width, y), EDGE, 2, cv2.LINE_AA)
    for idx, case in enumerate(cases):
        px = x + round(width * idx / (len(cases) - 1))
        color = LIME if idx == active else MUTED
        radius = 7 if idx == active else 4
        cv2.circle(image, (px, y), radius, color, -1, cv2.LINE_AA)
        label = f"{case['case']}"
        (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        put_text(image, label, (px - tw // 2, y + 25), 0.38, color, 1)


def render_case(case: dict, cases: list[dict], active: int, local_frame: int,
                frames_per_case: int, width: int, height: int) -> np.ndarray:
    canvas = np.full((height, width, 3), BG, dtype=np.uint8)
    local = local_frame / max(frames_per_case - 1, 1)
    # Header
    put_text(canvas, "ADAVGGT", (58, 58), 1.15, LIME, 2)
    put_text(canvas, "POINT-CLOUD CASE REEL", (233, 57), 0.72, TEXT, 2)
    put_text(canvas, "same RGB splats  /  same viewpoint  /  Raw versus TTA", (233, 83),
             0.43, MUTED, 1)
    put_text(canvas, f"CASE {case['case']}", (width - 285, 54), 0.78, TEXT, 2)
    put_text(canvas, case["source_key"], (width - 285, 80), 0.44, MUTED, 1)

    image_box = (58, 126, width - 116, 624)
    rounded_rect(canvas, image_box, PANEL, radius=22, alpha=1.0, outline=EDGE)
    rendered = fit_motion(case["image"], image_box, local)
    x, y, w, h = image_box
    canvas[y:y + h, x:x + w] = rendered
    # A small scan beam points at the Raw/TTA split while leaving the source
    # labels visible. Its position eases across the full comparison.
    split_x = x + int(w * (0.47 + 0.06 * np.sin(local * np.pi)))
    glow_line(canvas, split_x, y + 12, y + h - 12, TTA)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), EDGE, 1, cv2.LINE_AA)

    chip_x = 78
    chip_x += draw_chip(canvas, "RAW", chip_x, 778, RAW) + 12
    chip_x += draw_chip(canvas, "TTA", chip_x, 778, TTA) + 12
    put_text(canvas, "RGB depth-head splat comparison", (chip_x, 800), 0.47, MUTED, 1)
    put_text(canvas, f"SEQ {case['sequence']}  /  CHUNK {case['chunk']}  /  FRAME {case['frame']}",
             (width - 525, 800), 0.47, TEXT, 1)
    timeline(canvas, cases, active, 58, 847, width - 116)

    # Fade the edges of each case in/out to make transitions readable on a
    # dark page and to avoid a hard flash between unrelated scenes.
    fade = min(1.0, local / 0.12, (1.0 - local) / 0.12)
    fade = float(np.clip(fade, 0.0, 1.0))
    if fade < 1.0:
        overlay = np.full_like(canvas, BG)
        cv2.addWeighted(canvas, fade, overlay, 1.0 - fade, 0, canvas)
    return canvas


def read_cases(source: Path, names: list[str]) -> list[dict]:
    mapping = {}
    map_path = source / "case_map.csv"
    if map_path.is_file():
        with map_path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                mapping[row["image"].split("_")[-1].split(".")[0].zfill(3)] = row
    result = []
    for raw_name in names:
        case_id = raw_name.replace("case_", "").replace(".png", "").zfill(3)
        path = source / f"case_{case_id}.png"
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(path)
        row = mapping.get(case_id, {})
        source_key = row.get("source_key", "unknown")
        parts = source_key.split(":")
        sequence = parts[0] if parts else "--"
        chunk = parts[1] if len(parts) > 1 else "--"
        frame = parts[-1] if len(parts) > 2 else "--"
        result.append({
            "case": case_id,
            "image": image,
            "image_path": str(path),
            "source_key": source_key,
            "sequence": sequence,
            "chunk": chunk,
            "frame": frame,
            "paper_visible": case_id in PAPER_VISIBLE,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        })
    return result


def manifest_for(cases: list[dict], source: Path, output: Path, args: argparse.Namespace) -> dict:
    serializable = []
    for case in cases:
        serializable.append({k: v for k, v in case.items() if k != "image"})
    return {
        "schema": "adavggt_pointcloud_case_reel_v1",
        "source_gallery": str(source),
        "paper_pdf": "/high_perf_store3/l3_data/shaoyao/models/vggt/.paper/pdfs/pointcloud.pdf",
        "paper_visible_cases": list(PAPER_VISIBLE),
        "selection_note": "Six case IDs are visible in the embedded Visio JPEG; the page crop shows four of them.",
        "render": {
            "width": args.width,
            "height": args.height,
            "fps": args.fps,
            "seconds_per_case": args.seconds_per_case,
            "intermediate_pngs_copied_to_site": False,
        },
        "cases": serializable,
        "outputs": {
            "webm": str(output.with_suffix(".webm")),
            "mp4": str(output.with_suffix(".mp4")),
        },
    }


def main() -> int:
    args = parse_args()
    if args.width < 640 or args.height < 360:
        raise ValueError("video canvas is too small")
    source = args.source.resolve()
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    cases = read_cases(source, args.cases)
    frames_per_case = max(2, round(args.fps * args.seconds_per_case))
    webm = output.with_suffix(".webm")
    mp4 = output.with_suffix(".mp4")
    webm_writer = cv2.VideoWriter(str(webm), cv2.VideoWriter_fourcc(*"VP80"),
                                  args.fps, (args.width, args.height))
    mp4_writer = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"),
                                 args.fps, (args.width, args.height))
    if not webm_writer.isOpened() or not mp4_writer.isOpened():
        webm_writer.release()
        mp4_writer.release()
        raise RuntimeError("OpenCV could not open VP8/WebM and MP4V writers")
    try:
        total = len(cases) * frames_per_case
        for index in range(total):
            active = min(len(cases) - 1, index // frames_per_case)
            local = index % frames_per_case
            frame = render_case(cases[active], cases, active, local,
                                frames_per_case, args.width, args.height)
            webm_writer.write(frame)
            mp4_writer.write(frame)
            if index % max(1, args.fps) == 0:
                print(f"[pointcloud-video] {index + 1}/{total}", flush=True)
    finally:
        webm_writer.release()
        mp4_writer.release()
    manifest = manifest_for(cases, source, output, args)
    manifest_path = output.with_suffix(".provenance.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {webm} ({webm.stat().st_size / 1024 / 1024:.1f} MiB)")
    print(f"wrote {mp4} ({mp4.stat().st_size / 1024 / 1024:.1f} MiB)")
    print(f"wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

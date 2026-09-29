#!/usr/bin/env python3
"""Build the exact consecutive KITTI window manifests consumed by AdaVGGT."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence


KITTI_SEQUENCES = tuple(f"{index:02d}" for index in range(11))


def _normalise_sequences(values: Sequence[str]) -> tuple[str, ...]:
    sequences = tuple(dict.fromkeys(str(value).strip().zfill(2) for value in values
                                    if str(value).strip()))
    invalid = sorted(set(sequences).difference(KITTI_SEQUENCES))
    if not sequences or invalid:
        raise ValueError(
            f"KITTI sequences must be 00..10, got {invalid or sequences}")
    return sequences


def window_ranges(frame_count: int, window: int = 60,
                  overlap: int = 30) -> tuple[tuple[int, int], ...]:
    """Return the historical consecutive-window ranges, including a short tail."""
    frame_count = int(frame_count)
    window = int(window)
    overlap = int(overlap)
    if frame_count < 1:
        raise ValueError("frame_count must be positive")
    if window < 1:
        raise ValueError("window must be positive")
    if overlap < 0 or overlap >= window:
        raise ValueError("overlap must satisfy 0 <= overlap < window")
    step = window - overlap
    chunk_count = (1 if frame_count <= window else
                   (frame_count - overlap + step - 1) // step)
    return tuple(
        (index * step, min(index * step + window, frame_count))
        for index in range(chunk_count)
    )


def build_sequence(
    kitti_root: str | Path,
    output_root: str | Path,
    sequence: str,
    *,
    window: int = 60,
    overlap: int = 30,
) -> dict:
    """Write one sequence using the exact historical frames/metadata schema."""
    sequence = _normalise_sequences((sequence,))[0]
    kitti_root = Path(kitti_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    dataset_root = kitti_root / "dataset"
    image_dir = dataset_root / "sequences" / sequence / "image_2"
    pose_path = dataset_root / "poses" / f"{sequence}.txt"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"missing KITTI image directory: {image_dir}")
    if not pose_path.is_file():
        raise FileNotFoundError(f"missing KITTI pose file: {pose_path}")

    image_paths = sorted(image_dir.glob("*.png"))
    if not image_paths:
        raise FileNotFoundError(f"no KITTI PNG frames under {image_dir}")
    pose_count = sum(
        1 for line in pose_path.read_text().splitlines() if line.strip())
    if len(image_paths) != pose_count:
        raise RuntimeError(
            f"image/pose count mismatch for seq {sequence}: "
            f"images={len(image_paths)} poses={pose_count}")

    ranges = window_ranges(len(image_paths), window, overlap)
    output_root.mkdir(parents=True, exist_ok=True)
    for chunk_index, (start, stop) in enumerate(ranges):
        selected = list(range(start, stop))
        scene_dir = output_root / f"kitti_odometry_{sequence}_{chunk_index}"
        scene_dir.mkdir(parents=True, exist_ok=True)
        (scene_dir / "frames.txt").write_text(
            "".join(f"{image_paths[index]}\n" for index in selected))
        zeros = [0.0] * len(selected)
        metadata = {
            "dataset": "kitti_odometry",
            "scene": sequence,
            "scene_id": f"kitti_odometry_{sequence}",
            "chunk_index": chunk_index,
            "num_selected": len(selected),
            "selected_indices": selected,
            "mean_sharpness": 0.0,
            "min_sharpness": 0.0,
            "interval_motions": zeros,
            "mean_interval_motion": 0.0,
            "motion_step_used": 0.0,
            "chunk_overlap": overlap,
            "motion_mode": "none",
            "frame_sharpness": zeros,
        }
        (scene_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2) + "\n")

    return {
        "sequence": sequence,
        "frames": len(image_paths),
        "chunks": len(ranges),
        "window": int(window),
        "overlap": int(overlap),
        "step": int(window - overlap),
    }


def build_manifests(
    kitti_root: str | Path,
    output_root: str | Path,
    sequences: Sequence[str] = KITTI_SEQUENCES,
    *,
    window: int = 60,
    overlap: int = 30,
) -> dict:
    """Build one deterministic manifest tree for one or more KITTI sequences."""
    sequences = _normalise_sequences(sequences)
    rows = [
        build_sequence(
            kitti_root, output_root, sequence, window=window, overlap=overlap)
        for sequence in sequences
    ]
    return {
        "schema": "adavgtt_kitti_windows_v1",
        "complete": True,
        "kitti_root": str(Path(kitti_root).expanduser().resolve()),
        "output_root": str(Path(output_root).expanduser().resolve()),
        "window": int(window),
        "overlap": int(overlap),
        "rows": rows,
    }


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kitti-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--sequence", action="append")
    parser.add_argument("--sequences")
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--overlap", type=int, default=30)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    values = list(args.sequence or [])
    if args.sequences:
        values.extend(item.strip() for item in args.sequences.split(","))
    result = build_manifests(
        args.kitti_root,
        args.output_root,
        values or KITTI_SEQUENCES,
        window=args.window,
        overlap=args.overlap,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "KITTI_SEQUENCES", "build_manifests", "build_sequence", "main",
    "parse_args", "window_ranges",
]

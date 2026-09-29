"""Trajectory alignment, metrics, and KITTI result aggregation."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


KITTI_SEQUENCES = tuple(f"{index:02d}" for index in range(11))
REFERENCE_RAW = 18.093690268539
REFERENCE_TTT = 6.154025842340


def load_poses(path: Path) -> np.ndarray:
    values = np.loadtxt(path, dtype=np.float64)
    if values.ndim == 1:
        values = values[None]
    if values.shape[1] == 12:
        result = np.tile(np.eye(4), (len(values), 1, 1))
        result[:, :3] = values.reshape(-1, 3, 4)
        return result
    if values.shape[1] == 16:
        return values.reshape(-1, 4, 4)
    raise ValueError(f"unsupported pose shape {values.shape}")


def umeyama(src: np.ndarray, dst: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    src_mean, dst_mean = src.mean(0), dst.mean(0)
    x, y = src - src_mean, dst - dst_mean
    covariance = y.T @ x / len(src)
    u, singular, vt = np.linalg.svd(covariance)
    sign = np.ones(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        sign[-1] = -1
    rotation = u @ np.diag(sign) @ vt
    variance = np.mean(np.sum(x * x, axis=1))
    scale = float(np.sum(singular * sign) / variance)
    return scale, rotation, dst_mean - scale * rotation @ src_mean


def evaluate(poses: np.ndarray, gt: np.ndarray) -> tuple[dict, np.ndarray]:
    pred, target = poses[:, :3, 3], gt[:, :3, 3]
    scale, rotation, translation = umeyama(pred, target)
    aligned = poses.copy()
    aligned[:, :3, :3] = np.einsum("ij,njk->nik", rotation, poses[:, :3, :3])
    aligned[:, :3, 3] = scale * np.einsum("ij,nj->ni", rotation, pred) + translation
    errors = np.linalg.norm(aligned[:, :3, 3] - target, axis=1)
    metrics = {"ate_rmse_m": float(np.sqrt(np.mean(errors ** 2))),
               "translation_mean_m": float(errors.mean()),
               "translation_median_m": float(np.median(errors)),
               "translation_max_m": float(errors.max())}
    return metrics, aligned


def aggregate_kitti(output_root: Path) -> dict:
    """Validate and aggregate all eleven KITTI sequence summaries."""

    rows = []
    for sequence in KITTI_SEQUENCES:
        path = output_root / f"seq{sequence}" / "summary.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing seq{sequence} result: {path}")
        value = json.loads(path.read_text())
        if value.get("complete") is not True or value.get("sequence") != sequence:
            raise ValueError(f"incomplete or mismatched result: {path}")
        rows.append(value)
    mean_raw = sum(x["raw_post_loop_ate_m"] for x in rows) / len(rows)
    mean_ttt = sum(x["ttt_post_loop_ate_m"] for x in rows) / len(rows)
    payload = {
        "schema": "adavgtt_kitti_11seq_v1", "complete": True,
        "sequences": list(KITTI_SEQUENCES), "n_sequences": len(rows),
        "mean_raw_post_loop_ate_m": mean_raw,
        "mean_ttt_post_loop_ate_m": mean_ttt,
        "reference_raw_post_loop_ate_m": REFERENCE_RAW,
        "reference_ttt_post_loop_ate_m": REFERENCE_TTT,
        "raw_delta_from_reference_m": mean_raw - REFERENCE_RAW,
        "ttt_delta_from_reference_m": mean_ttt - REFERENCE_TTT,
        "rows": rows,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = output_root / "aggregate.json.tmp"
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(output_root / "aggregate.json")
    fields = [key for key in rows[0] if key != "schema"]
    with (output_root / "aggregate.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return payload


__all__ = [
    "KITTI_SEQUENCES", "aggregate_kitti", "evaluate", "load_poses", "umeyama",
]

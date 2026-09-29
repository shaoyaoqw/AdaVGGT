"""Cache stitching adapter backed by the vendored VGGT-Align runtime."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from .evaluate import evaluate, load_poses
from .loop import build_loop_constraints, optimize_with_loops
from . import upstream


def load_dense(path: Path, frame_ids: np.ndarray | None = None) -> dict[str, Any]:
    """Load and validate one window cache before any alignment math."""
    try:
        payload = np.load(path, allow_pickle=True).item()
    except Exception as error:
        raise ValueError(f"could not read dense cache {path}: {error}") from error
    if not isinstance(payload, dict):
        raise ValueError(f"dense cache must contain a mapping: {path}")
    required = {"world_points", "world_points_conf", "extrinsic"}
    missing = sorted(required.difference(payload))
    if missing:
        raise KeyError(f"{path} missing {missing}")
    points = np.asarray(payload["world_points"], dtype=np.float32)
    conf = np.asarray(payload["world_points_conf"], dtype=np.float32)
    c2w = np.asarray(payload["extrinsic"], dtype=np.float64)
    if points.ndim != 4 or points.shape[-1] != 3:
        raise ValueError(f"invalid point shape {points.shape}: {path}")
    frame_count = int(points.shape[0])
    if conf.shape != points.shape[:-1]:
        raise ValueError(f"inconsistent confidence shape {conf.shape}: {path}")
    if c2w.shape != (frame_count, 4, 4):
        raise ValueError(f"inconsistent extrinsic shape {c2w.shape}: {path}")
    if not np.isfinite(c2w).all():
        raise ValueError(f"extrinsic contains non-finite values: {path}")
    stored_ids = payload.get("frame_ids")
    if stored_ids is not None:
        stored_ids = np.asarray(stored_ids, dtype=np.int64).reshape(-1)
        if len(stored_ids) != frame_count:
            raise ValueError(f"frame_ids length mismatch: {path}")
        if frame_ids is not None and not np.array_equal(
                stored_ids, np.asarray(frame_ids, dtype=np.int64).reshape(-1)):
            raise ValueError(f"frame_ids disagree with caller: {path}")
    if frame_ids is None:
        frame_ids = stored_ids
    else:
        frame_ids = np.asarray(frame_ids, dtype=np.int64).reshape(-1)
        if len(frame_ids) != frame_count:
            raise ValueError(f"caller frame_ids length mismatch: {path}")
    mask = payload.get("mask")
    if mask is not None:
        mask = np.asarray(mask, dtype=bool).squeeze()
        if mask.shape != conf.shape:
            raise ValueError(f"mask shape mismatch: {path}")
    return {"points": points, "conf": conf, "c2w": c2w,
            "frame_ids": frame_ids, "mask": mask}


def prepare_mode(runs_seq: Path, cache_dir: Path, mode: str) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    chunks = []
    for chunk_dir in runs_seq.glob("chunk_*"):
        match = re.fullmatch(r"chunk_(\d+)", chunk_dir.name)
        if match is not None:
            chunks.append((int(match.group(1)), chunk_dir))
    chunks.sort()
    if [index for index, _ in chunks] != list(range(len(chunks))):
        raise ValueError(f"run chunk indices are not consecutive: {chunks[:20]}")
    rows = []
    for chunk, chunk_dir in chunks:
        source = chunk_dir / ("postloop_raw.npy" if mode == "raw" else "postloop_ttt.npy")
        if not source.is_file():
            raise FileNotFoundError(source)
        payload = np.load(source, allow_pickle=True).item()
        missing = sorted({"world_points", "world_points_conf", "extrinsic",
                          "mask", "frame_ids"}.difference(payload))
        if missing:
            raise KeyError(f"{source} missing {missing}")
        target = cache_dir / f"chunk_{chunk}.npy"
        temporary = target.with_suffix(".npy.tmp")
        with temporary.open("wb") as handle:
            np.save(handle, payload, allow_pickle=True)
        temporary.replace(target)
        rows.append({"chunk": chunk, "source": str(source)})
    if not rows:
        raise FileNotFoundError(f"no chunk caches under {runs_seq}")
    (cache_dir.parent / f"{mode}_prepare.json").write_text(json.dumps(rows, indent=2) + "\n")
    return {"mode": mode, "chunks": len(rows), "cache_dir": str(cache_dir)}


def discover(cache_dir: Path, overlap: int) -> list[dict[str, Any]]:
    if int(overlap) < 1:
        raise ValueError("stitch overlap must be positive")
    paths = []
    for path in cache_dir.glob("chunk_*.npy"):
        match = re.fullmatch(r"chunk_(\d+)\.npy", path.name)
        if match:
            paths.append((int(match.group(1)), path))
    paths.sort()
    if not paths or [x[0] for x in paths] != list(range(len(paths))):
        raise ValueError(f"chunk cache indices are not consecutive: {paths}")
    records = []
    for index, path in paths:
        dense = load_dense(path)
        ids = dense["frame_ids"]
        if ids is None:
            start = 0 if not records else int(records[-1]["frame_ids"][-1]) - overlap + 1
            ids = np.arange(start, start + len(dense["points"]), dtype=np.int64)
        if ids is None:
            raise ValueError(f"cache has no frame_ids and could not infer them: {path}")
        if len(ids) != len(dense["points"]):
            raise ValueError(f"frame_ids length mismatch: {path}")
        if len(ids) == 0 or np.any(np.diff(ids) <= 0):
            raise ValueError(f"frame_ids must be strictly increasing: {path}")
        records.append({"chunk": index, "path": path, "frame_ids": ids,
                        "c2w": dense["c2w"]})
    for left, right in zip(records, records[1:]):
        if len(left["frame_ids"]) < overlap or len(right["frame_ids"]) < overlap:
            raise ValueError("overlap exceeds a chunk length")
        if not np.array_equal(left["frame_ids"][-overlap:], right["frame_ids"][:overlap]):
            raise ValueError(f"overlap mismatch {left['chunk']}->{right['chunk']}")
    return records


def _config() -> dict:
    return {"Model": {"using_sim3": True, "align_method": "numba",
                       "IRLS": {"delta": 0.1, "max_iters": 5, "tol": "1e-9"}}}


def accumulate(edges: list[tuple[float, np.ndarray, np.ndarray]]) -> list[tuple]:
    """Use VGGT-Align's canonical adjacent Sim(3) composition."""
    return upstream.load_backend()["accumulate_sim3_transforms"](edges)


def apply_to_c2w(poses: np.ndarray, transform: tuple) -> np.ndarray:
    scale, rotation, translation = transform
    result = poses.copy()
    result[:, :3, :3] = np.einsum("ij,njk->nik", rotation, poses[:, :3, :3])
    result[:, :3, 3] = scale * np.einsum("ij,nj->ni", rotation, poses[:, :3, 3]) + translation
    return result


def build_trajectory(records: list[dict], cumulative: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    start, end = int(records[0]["frame_ids"][0]), int(records[-1]["frame_ids"][-1])
    poses: list[np.ndarray | None] = [None] * (end - start + 1)
    owners = np.full(len(poses), -1, dtype=np.int32)
    for ordinal, record in enumerate(records):
        local = record["c2w"] if ordinal == 0 else apply_to_c2w(record["c2w"], cumulative[ordinal - 1])
        for i, frame_id in enumerate(record["frame_ids"]):
            index = int(frame_id) - start
            poses[index] = local[i]
            owners[index] = int(record["chunk"])
    if any(x is None for x in poses):
        raise ValueError("stitched trajectory has missing frames")
    return np.stack(poses), owners


def stitch(cache_dir: Path, output: Path, sequence: str, gt_path: Path,
           overlap: int = 30, loop_root: Path | None = None,
           loop_pred_root: Path | None = None) -> dict:
    backend = upstream.load_backend()
    ScalePriorConfig = backend["ScalePriorConfig"]
    ScalePriorEstimator = backend["ScalePriorEstimator"]
    weighted_align_point_maps = backend["weighted_align_point_maps"]
    np.random.seed(0)
    records = discover(cache_dir, overlap)
    cfg = _config()
    prior = ScalePriorEstimator(ScalePriorConfig(
        ground_prior=True, road_width_prior=False, camera_height=1.65,
        ransac_iters=500, blend_alpha=1.0, adaptive_blend=False,
        diagnostics=False))
    for record in records:
        dense = load_dense(record["path"], record["frame_ids"])
        ransac_confidence = dense["conf"]
        if dense["mask"] is not None:
            ransac_confidence = np.where(dense["mask"], ransac_confidence, 0.0)
        prior.estimate_chunk(
            record["chunk"], dense["points"], ransac_confidence, dense["c2w"])

    edges, diagnostics = [], []
    previous = load_dense(records[0]["path"], records[0]["frame_ids"])
    for left, right in zip(records, records[1:]):
        current = load_dense(right["path"], right["frame_ids"])
        p1, p2 = previous["points"][-overlap:], current["points"][:overlap]
        c1, c2 = previous["conf"][-overlap:], current["conf"][:overlap]
        mask = None
        if previous["mask"] is not None or current["mask"] is not None:
            if previous["mask"] is None or current["mask"] is None:
                raise ValueError("adjacent masks must both be present")
            mask = previous["mask"][-overlap:] & current["mask"][:overlap]
        threshold = float(min(np.median(c1), np.median(c2)) * 0.1)
        valid = (c1 > threshold) & (c2 > threshold)
        if mask is not None:
            valid &= mask
        with np.errstate(all="ignore"):
            s_irls, rotation, translation = weighted_align_point_maps(
                p1, c1, p2, c2, mask, conf_threshold=threshold, config=cfg)
        # Keep the native cache dtype and reduction order. The reference
        # stitcher receives float32 point maps; promoting before ``mean``
        # changes the translation correction at the 1e-5 level.
        centroid_points = np.asarray(p2[valid])
        centroid_points = centroid_points[np.isfinite(centroid_points).all(axis=1)]
        if len(centroid_points) == 0:
            raise RuntimeError(
                f"no valid overlap points for edge {left['chunk']}->{right['chunk']}")
        s_final, t_final, info = prior.get_corrected_scale(
            left["chunk"], float(s_irls), np.asarray(rotation),
            np.asarray(translation), centroid_points)
        edge = (float(s_final), np.asarray(rotation), np.asarray(t_final))
        edges.append(edge)
        diagnostics.append({"chunk_a": left["chunk"], "chunk_b": right["chunk"],
                            "overlap_frames": overlap, "valid_points": int(valid.sum()),
                            "s_irls": float(s_irls), "s_final": float(s_final),
                            "prior_source": info.get("source"), "s_ground": info.get("s_ground")})
        previous = current

    pre_loop, _ = build_trajectory(records, accumulate(edges))
    optimized_edges = edges
    constraints, loop_rows, missing, loop_input = [], [], [], 0
    if loop_root is not None and loop_pred_root is not None:
        closure = loop_root / f"seq{str(sequence).zfill(2)}" / "loop_closures.txt"
        pred_dir = loop_pred_root / f"seq{str(sequence).zfill(2)}"
        if closure.is_file() and pred_dir.is_dir():
            optimized_edges_data = build_loop_constraints(
                records, load_dense, closure, pred_dir, cfg, half_window=10)
            constraints, loop_rows, missing, loop_input = optimized_edges_data
            if missing:
                raise FileNotFoundError(f"missing loop predictions: {missing[:2]}")
            if constraints:
                optimized_edges = optimize_with_loops(edges, constraints)
    trajectory, owners = build_trajectory(records, accumulate(optimized_edges))
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(output / "poses_pre_loop.txt", pre_loop.reshape(len(pre_loop), 16), fmt="%.10g")
    np.savetxt(output / "poses_stitched.txt", trajectory.reshape(len(trajectory), 16), fmt="%.10g")
    np.save(output / "chunk_owners.npy", owners)
    (output / "edges.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    (output / "loop_edges.json").write_text(json.dumps(loop_rows, indent=2) + "\n")
    gt_all = load_poses(gt_path)
    start = int(records[0]["frame_ids"][0])
    gt = gt_all[start:start + len(trajectory)]
    if len(gt) != len(trajectory):
        raise ValueError(
            f"GT has {len(gt_all)} frames but prediction needs "
            f"[{start}, {start + len(trajectory)})")
    pre_metrics, pre_aligned = evaluate(pre_loop, gt)
    post_metrics, aligned = evaluate(trajectory, gt)
    np.savetxt(output / "poses_pre_loop_aligned.txt", pre_aligned.reshape(len(pre_aligned), 16), fmt="%.10g")
    np.savetxt(output / "poses_aligned.txt", aligned.reshape(len(aligned), 16), fmt="%.10g")
    summary = {
        "schema": "adavgtt_vggt_align_v1", "complete": True,
        "sequence": str(sequence).zfill(2), "chunks": len(records),
        "frames": len(trajectory), "overlap": overlap,
        "estimator": {"prior_method": "ransac", "ransac_iters": 500,
                       "ransac_seed": 0, "blend_alpha": 1.0},
        "prior_success_chunks": int(sum(
            value is not None for value in prior.chunk_heights.values())),
        "prior_success_edges": int(sum(x["prior_source"] == "ground" for x in diagnostics)),
        "prior_fallback_edges": int(sum(x["prior_source"] == "irls_fallback" for x in diagnostics)),
        "loop_pairs_input": int(loop_input),
        "loop_constraints": len(constraints),
        "missing_loop_predictions": missing,
        "pre_loop_metrics": pre_metrics, "post_loop_metrics": post_metrics,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


__all__ = [
    "accumulate", "apply_to_c2w", "build_trajectory", "discover", "load_dense",
    "prepare_mode", "stitch",
]

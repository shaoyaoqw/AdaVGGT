"""Loop-closure cache mapping and graph optimization for AdaVGGT."""
from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import numpy as np

from . import upstream


def parse_loop_pairs(path: Path) -> list[tuple[int, int]]:
    pairs = []
    for line in path.read_text().splitlines():
        fields = [field for field in re.split(r"[,\s]+", line.strip()) if field]
        if len(fields) < 2 or fields[0].startswith("#"):
            continue
        try:
            pairs.append((int(fields[0]), int(fields[1])))
        except ValueError:
            continue
    return pairs


def _align(target_points, target_conf, source_points, source_conf,
           target_mask, source_mask, config):
    mask = None
    if target_mask is not None and source_mask is not None:
        mask = target_mask & source_mask
    threshold = float(min(np.median(target_conf), np.median(source_conf)) * 0.1)
    with contextlib.redirect_stdout(io.StringIO()):
        return upstream.load_backend()["weighted_align_point_maps"](
            target_points, target_conf, source_points, source_conf, mask,
            conf_threshold=threshold, config=config)


def build_loop_constraints(
    records: list[dict], load_dense, loop_pairs_path: Path, loop_dir: Path,
    config: dict, half_window: int = 10,
):
    pairs = parse_loop_pairs(loop_pairs_path)
    ranges = [
        (int(record["frame_ids"][0]), int(record["frame_ids"][-1]) + 1)
        for record in records
    ]
    items, seen = [], set()
    process_loop_list = upstream.load_backend()["process_loop_list"]
    for item in process_loop_list(ranges, pairs, half_window=half_window):
        chunk_a, _, chunk_b, _ = item
        if chunk_a != chunk_b and (chunk_a, chunk_b) not in seen:
            seen.add((chunk_a, chunk_b))
            items.append(item)

    constraints, rows, missing = [], [], []
    for chunk_a, range_a, chunk_b, range_b in items:
        path = Path(loop_dir) / (
            f"loop_{range_a[0]}_{range_a[1]}_{range_b[0]}_{range_b[1]}.npy")
        if not path.is_file():
            missing.append(str(path))
            continue
        prediction = np.load(path, allow_pickle=True).item()
        for key in ("world_points", "world_points_conf"):
            if key not in prediction:
                raise KeyError(f"{path} missing {key}")
        loop_points = np.asarray(prediction["world_points"])
        loop_conf = np.asarray(prediction["world_points_conf"])
        loop_mask = prediction.get("mask")
        loop_mask = None if loop_mask is None else np.asarray(loop_mask, dtype=bool).squeeze()
        dense_a = load_dense(records[chunk_a]["path"], records[chunk_a]["frame_ids"])
        dense_b = load_dense(records[chunk_b]["path"], records[chunk_b]["frame_ids"])
        length_a = range_a[1] - range_a[0]
        length_b = range_b[1] - range_b[0]
        offset_a = range_a[0] - int(records[chunk_a]["frame_ids"][0])
        offset_b = range_b[0] - int(records[chunk_b]["frame_ids"][0])
        align_a = _align(
            dense_a["points"][offset_a:offset_a + length_a],
            dense_a["conf"][offset_a:offset_a + length_a],
            loop_points[:length_a], loop_conf[:length_a],
            None if dense_a["mask"] is None else dense_a["mask"][offset_a:offset_a + length_a],
            None if loop_mask is None else loop_mask[:length_a], config)
        align_b = _align(
            dense_b["points"][offset_b:offset_b + length_b],
            dense_b["conf"][offset_b:offset_b + length_b],
            loop_points[-length_b:], loop_conf[-length_b:],
            None if dense_b["mask"] is None else dense_b["mask"][offset_b:offset_b + length_b],
            None if loop_mask is None else loop_mask[-length_b:], config)
        edge = upstream.load_backend()["compute_sim3_ab"](align_a, align_b)
        constraints.append((chunk_a, chunk_b, edge))
        rows.append({
            "chunk_a": chunk_a, "chunk_b": chunk_b,
            "range_a": list(range_a), "range_b": list(range_b),
            "scale": float(edge[0]), "rotation": np.asarray(edge[1]).tolist(),
            "translation": np.asarray(edge[2]).tolist(), "prediction": str(path),
        })
    return constraints, rows, missing, len(pairs)


def optimize_with_loops(edges, constraints):
    config = {"Loop": {"SIM3_Optimizer": {
        "max_iterations": 30, "lambda_init": "1e-6", "lang_version": "python",
    }}}
    optimizer = upstream.load_backend()["Sim3LoopOptimizer"](config)
    return optimizer.optimize(edges, constraints)


__all__ = ["build_loop_constraints", "optimize_with_loops", "parse_loop_pairs"]

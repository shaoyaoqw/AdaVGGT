#!/usr/bin/env python3
"""Run the published KITTI recipe or aggregate its eleven sequence results."""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from ..inputs.kitti import discover_windows
from ..online.runner import run_windows
from ..post.evaluate import aggregate_kitti
from ..post.stitch import prepare_mode, stitch
from ..post import upstream as align_upstream
from ..pre.loop_cache import validate_loop_cache
from ..pre.sam3_cache import validate_kitti_cache
from ..logging_utils import configure_logging

logger = logging.getLogger(__name__)


LOOP_SEQUENCES = {"00", "02", "05", "06", "07", "09"}
_RUN_REQUIRED = (
    "sequence", "data_root", "kitti_root", "sky_cache", "checkpoint",
    "loop_root", "loop_pred_root",
)


def _complete(path: Path) -> bool:
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return value.get("complete") is True


def _require_sky_cache(sequence: str, kitti_root: Path, sky_cache: Path) -> dict:
    report = validate_kitti_cache(
        kitti_root, sky_cache, (str(sequence).zfill(2),))
    if not report["complete"]:
        details = report["missing"][:2] + report["malformed"][:2]
        raise FileNotFoundError(
            f"incomplete SAM3 sky cache for seq{sequence}: "
            f"valid={report['valid']}/{report['expected']}; examples={details}")
    return report


def _require_loop_inputs(
    sequence: str,
    kitti_root: Path,
    loop_root: Path,
    loop_pred_root: Path,
) -> dict:
    report = validate_loop_cache(
        kitti_root / "dataset" / "sequences",
        loop_root, loop_pred_root, (str(sequence).zfill(2),),
        window=60, overlap=30, half_window=10)
    if not report["complete"]:
        raise FileNotFoundError(
            f"incomplete loop cache for seq{sequence}: "
            f"missing={report['missing'][:3]}")
    return report


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--aggregate", action="store_true",
        help="aggregate completed seq00..seq10 summaries and exit")
    parser.add_argument("--sequence")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--kitti-root", type=Path)
    parser.add_argument("--sky-cache", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--loop-root", type=Path)
    parser.add_argument("--loop-pred-root", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--verbose", action="store_true", help="show backend debug logs")
    parser.add_argument("--diagnostics", action="store_true",
                        help="save per-update losses and alignment details")
    parser.add_argument(
        "--preflight-only", action="store_true",
        help="validate all input/cache files for one sequence and exit")
    args = parser.parse_args(argv)
    if not args.aggregate:
        missing = [
            f"--{name.replace('_', '-')}"
            for name in _RUN_REQUIRED
            if getattr(args, name) is None
        ]
        if missing:
            parser.error(
                "running a sequence requires " + ", ".join(missing))
    return args


def _aggregate(output_root: Path) -> int:
    payload = aggregate_kitti(output_root)
    keys = (
        "n_sequences", "mean_raw_post_loop_ate_m",
        "mean_ttt_post_loop_ate_m", "ttt_delta_from_reference_m",
    )
    print(json.dumps({key: payload[key] for key in keys}, indent=2))
    return 0


def _run_sequence(args: argparse.Namespace) -> int:
    sequence = str(args.sequence).zfill(2)
    if sequence not in {f"{index:02d}" for index in range(11)}:
        raise ValueError(
            f"KITTI odometry sequence must be 00..10, got {sequence}")
    if args.steps < 0 or args.rank < 1:
        raise ValueError("steps must be non-negative and rank must be positive")
    for path, description in (
        (args.checkpoint, "checkpoint"),
        (args.data_root, "chunk manifests"),
        (args.sky_cache, "SAM3 sky cache"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"missing {description}: {path}")
    gt = args.kitti_root / "dataset" / "poses" / f"{sequence}.txt"
    if not gt.is_file():
        raise FileNotFoundError(f"missing KITTI poses: {gt}")
    sky_report = _require_sky_cache(sequence, args.kitti_root, args.sky_cache)
    loop_report = None
    if sequence in LOOP_SEQUENCES:
        loop_report = _require_loop_inputs(
            sequence, args.kitti_root, args.loop_root, args.loop_pred_root)
    sources = discover_windows(
        args.data_root,
        sequence,
        kitti_root=args.kitti_root,
        sky_cache=args.sky_cache,
    )
    if args.preflight_only:
        align_backend = align_upstream.load_backend()
        print(json.dumps({
            "sequence": sequence,
            "windows": len(sources),
            "sky_masks": sky_report["valid"],
            "loop_predictions": sum(row["present"] for row in loop_report["rows"]) if loop_report else 0,
            "vggt_align_backend": str(align_backend["root"]),
        }, indent=2))
        return 0

    sequence_root = args.output_root / f"seq{sequence}"
    runs = sequence_root / "runs"
    cache = sequence_root / "cache"
    native = sequence_root / "vggt_align"
    final_summary = sequence_root / "summary.json"
    if args.resume and _complete(final_summary):
        logger.info("seq%s already complete: %s", sequence, final_summary)
        return 0

    logger.info("seq%s: %d windows, %d updates/window", sequence, len(sources), args.steps)
    run_windows(
        sources,
        args.checkpoint,
        runs,
        sequence_name=sequence,
        device=args.device,
        steps=args.steps,
        rank=args.rank,
        resume=args.resume,
        save_trace=args.diagnostics,
    )

    loop_kwargs = {}
    if sequence in LOOP_SEQUENCES:
        loop_kwargs = {
            "loop_root": args.loop_root,
            "loop_pred_root": args.loop_pred_root,
        }
    summaries = {}
    for mode in ("raw", "ttt"):
        mode_cache = cache / mode
        mode_output = native / mode
        prepare_mode(runs, mode_cache, mode)
        logger.info("Stitching seq%s (%s)", sequence, mode)
        summaries[mode] = stitch(
            mode_cache,
            mode_output,
            sequence,
            gt,
            overlap=30,
            diagnostics=args.diagnostics,
            **loop_kwargs,
        )

    raw = summaries["raw"]
    ttt = summaries["ttt"]
    payload = {
        "schema": "adavgtt_kitti_sequence_v1",
        "complete": True,
        "sequence": sequence,
        "chunks": len(sources),
        "steps": args.steps,
        "rank": args.rank,
        "raw_pre_loop_ate_m": raw["pre_loop_metrics"]["ate_rmse_m"],
        "raw_post_loop_ate_m": raw["post_loop_metrics"]["ate_rmse_m"],
        "ttt_pre_loop_ate_m": ttt["pre_loop_metrics"]["ate_rmse_m"],
        "ttt_post_loop_ate_m": ttt["post_loop_metrics"]["ate_rmse_m"],
        "ttt_minus_raw_post_ate_m": (
            ttt["post_loop_metrics"]["ate_rmse_m"]
            - raw["post_loop_metrics"]["ate_rmse_m"]
        ),
        "loop_constraints": ttt["loop_constraints"],
        "estimator": "vggt_align",
    }
    sequence_root.mkdir(parents=True, exist_ok=True)
    temporary = final_summary.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(final_summary)
    print(json.dumps({key: payload[key] for key in
        ("sequence", "raw_post_loop_ate_m", "ttt_post_loop_ate_m")}, indent=2))
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    if args.aggregate:
        return _aggregate(args.output_root)
    return _run_sequence(args)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["LOOP_SEQUENCES", "main", "parse_args"]

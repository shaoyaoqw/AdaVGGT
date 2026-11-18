#!/usr/bin/env python3
"""Run online AdaVGGT adaptation on a generic sequence manifest."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..inputs.generic import build_windows
from ..online.runner import run_windows
from ..logging_utils import configure_logging


def _complete(path: Path) -> bool:
    try:
        return json.loads(path.read_text()).get("complete") is True
    except (OSError, json.JSONDecodeError):
        return False


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="generic JSON/frames manifest")
    parser.add_argument("--sequence", default=None,
                        help="override the manifest scene name")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--overlap", type=int, default=0)
    parser.add_argument("--mode", choices=("crop", "pad"), default="crop")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--steps", type=int, default=70)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--depth-lr", type=float, default=3.0e-4)
    parser.add_argument("--pose-lr", type=float, default=3.0e-4)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--diagnostics", action="store_true", help="save per-update losses")
    parser.add_argument(
        "--resume", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    if args.steps < 0:
        raise ValueError("--steps must be non-negative")
    if args.rank < 1:
        raise ValueError("--rank must be positive")
    if args.depth_lr <= 0 or args.pose_lr <= 0:
        raise ValueError("--depth-lr and --pose-lr must be positive")
    if args.overlap < 0:
        raise ValueError("--overlap must be non-negative")
    if not args.checkpoint.is_file():
        raise FileNotFoundError(
            f"checkpoint does not exist: {args.checkpoint}")

    sources = build_windows(
        args.manifest,
        window=args.window,
        overlap=args.overlap,
        mode=args.mode,
    )
    sequence = str(args.sequence or sources[0].scene)
    summary_path = args.output_root / "sequence_summary.json"
    if args.resume and _complete(summary_path):
        print(json.dumps({
            "resume": str(summary_path),
            "dataset": "manifest",
            "sequence": sequence,
        }, indent=2))
        return 0

    result = run_windows(
        sources,
        args.checkpoint,
        args.output_root,
        sequence_name=sequence,
        device=args.device,
        steps=args.steps,
        rank=args.rank,
        resume=args.resume,
        depth_lr=args.depth_lr,
        pose_lr=args.pose_lr,
        save_trace=args.diagnostics,
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "parse_args"]

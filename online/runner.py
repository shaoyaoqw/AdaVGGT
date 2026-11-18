"""Sequence orchestration for stateful online window adaptation."""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from pathlib import Path

import torch

from ..inputs import WindowSource
from .lora import restore
from .window import WindowAdapter

logger = logging.getLogger(__name__)


def _complete(path: Path) -> bool:
    required = (path / "summary.json", path / "state.pt",
                path / "postloop_raw.npy", path / "postloop_ttt.npy")
    if not all(item.is_file() and item.stat().st_size > 0 for item in required):
        return False
    try:
        return json.loads((path / "summary.json").read_text()).get("complete") is True
    except (OSError, json.JSONDecodeError):
        return False


def run_windows(sources: Iterable[WindowSource], checkpoint: Path,
                output_root: Path, *, sequence_name: str,
                device: str = "cuda", steps: int = 70, rank: int = 8,
                resume: bool = True, depth_lr: float = 3.0e-4,
                pose_lr: float = 3.0e-4, save_trace: bool = False) -> dict:
    """Adapt ordered window sources while carrying LoRA and Adam state.

    A source stays lightweight until its output is known to need work. This is
    important for resume: completed windows restore state without loading image
    tensors or masks.
    """
    sources = tuple(sources)
    if not sources:
        raise ValueError("run_windows needs at least one window source")
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    device_obj = torch.device(device)
    adapter = WindowAdapter(checkpoint, device_obj, rank=rank, seed=0)
    depth_state = pose_state = None
    used_indices = set()
    for source in sources:
        window_index = int(source.index)
        if window_index in used_indices:
            raise ValueError(f"duplicate window index: {window_index}")
        used_indices.add(window_index)
        output = output_root / f"chunk_{window_index:04d}"
        if resume and _complete(output):
            payload = torch.load(output / "state.pt", map_location=device_obj,
                                 weights_only=True)
            depth_state, pose_state = restore(
                payload, adapter.depth_layout, adapter.pose_layout, device_obj)
            continue
        output.mkdir(parents=True, exist_ok=True)
        window = source.load(device_obj)
        logger.info("%s: window %d/%d", sequence_name, window_index + 1, len(sources))
        depth_state, pose_state, _ = adapter.adapt(
            window, depth_state, pose_state, steps, depth_lr, pose_lr, output,
            save_trace=save_trace)
    result = {
        "schema": "adavgtt_sequence_v1",
        "complete": True,
        "sequence": str(sequence_name),
        "chunks": len(sources),
        "steps": steps,
    }
    summary_tmp = output_root / "sequence_summary.json.tmp"
    summary_tmp.write_text(json.dumps(result, indent=2) + "\n")
    summary_tmp.replace(output_root / "sequence_summary.json")
    return result


__all__ = ["run_windows"]

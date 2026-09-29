"""KITTI Odometry input adapter producing lazy frame windows."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import torch
from PIL import Image

from . import FrameWindow, WindowSource


@dataclass(frozen=True)
class KittiWindow:
    """On-disk KITTI chunk metadata before image loading."""

    index: int
    path: Path
    sequence: str
    frame_ids: tuple[int, ...]
    image_paths: tuple[Path, ...]


def _discover_chunks(data_root: Path, sequence: str) -> tuple[KittiWindow, ...]:
    sequence = str(sequence).zfill(2)
    pattern = re.compile(rf"kitti_odometry_{re.escape(sequence)}_(\d+)$")
    result = []
    for path in Path(data_root).iterdir():
        if not path.is_dir():
            continue
        match = pattern.fullmatch(path.name)
        if match is None:
            continue
        metadata = json.loads((path / "metadata.json").read_text())
        chunk_sequence = str(metadata.get("scene", sequence)).zfill(2)
        frame_ids = tuple(
            int(value) for value in metadata.get("selected_indices", []))
        image_paths = tuple(
            Path(value.strip())
            for value in (path / "frames.txt").read_text().splitlines()
            if value.strip()
        )
        if len(frame_ids) != len(image_paths) or len(frame_ids) < 2:
            raise ValueError(f"invalid chunk manifest: {path}")
        result.append(KittiWindow(
            int(match.group(1)), path, chunk_sequence, frame_ids, image_paths))
    result.sort(key=lambda item: item.index)
    if not result:
        raise FileNotFoundError(
            f"no chunks for sequence {sequence} under {data_root}")
    indices = [item.index for item in result]
    if indices != list(range(len(result))):
        raise ValueError(f"chunk indices are not consecutive: {indices[:20]}")
    for left, right in zip(result, result[1:]):
        if left.frame_ids[-30:] != right.frame_ids[:30]:
            raise ValueError(
                f"chunk overlap mismatch {left.index}->{right.index}")
    return tuple(result)


def _read_p2(path: Path) -> np.ndarray:
    for line in path.read_text().splitlines():
        if line.startswith("P2:"):
            values = np.asarray(
                [float(value) for value in line.split()[1:]], dtype=np.float64)
            return values.reshape(3, 4)[:, :3]
    raise ValueError(f"P2 not found in {path}")


def calibrated_intrinsics(
    image_paths: Sequence[Path],
    calibration_path: Path,
    model_hw: tuple[int, int],
) -> torch.Tensor:
    """Scale KITTI P2 from source pixels into the model pixel grid."""
    with Image.open(image_paths[0]) as image:
        original_w, original_h = image.size
    model_h, model_w = model_hw
    intrinsic = _read_p2(calibration_path)
    scaled = intrinsic.copy()
    scaled[0] *= float(model_w) / float(original_w)
    scaled[1] *= float(model_h) / float(original_h)
    repeated = np.repeat(scaled[None], len(image_paths), axis=0)
    return torch.from_numpy(repeated).float()


def _load_sky_masks(
    cache_dir: Path,
    sequence: str,
    frame_ids: Sequence[int],
    image_hw: tuple[int, int],
) -> torch.Tensor:
    height, width = map(int, image_hw)
    prefix = f"kitti_{str(sequence).zfill(2)}"
    masks = []
    for frame_id in frame_ids:
        path = cache_dir / (
            f"{prefix}_f{int(frame_id):06d}_{height}x{width}_sky.npy")
        if not path.is_file():
            raise FileNotFoundError(path)
        value = np.load(path, allow_pickle=False)
        if value.shape != (height, width):
            raise ValueError(
                f"sky mask shape {value.shape} != {(height, width)}")
        masks.append(torch.from_numpy(value.astype(np.bool_, copy=False)))
    return torch.stack(masks)


def _default_preprocess(paths: Sequence[str]) -> torch.Tensor:
    from ..online.vggt import load_and_preprocess_images
    return load_and_preprocess_images(list(paths))


def load_window(
    window: KittiWindow,
    device: torch.device | str,
    *,
    kitti_root: Path,
    sky_cache: Path,
    preprocess_fn: Callable[[Sequence[str]], torch.Tensor] | None = None,
) -> FrameWindow:
    """Load a discovered KITTI chunk without changing its numerical path."""
    preprocess = preprocess_fn or _default_preprocess
    images = preprocess([str(path) for path in window.image_paths])
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(
            f"preprocess_fn must return [F,3,H,W], got "
            f"{getattr(images, 'shape', None)}")
    if images.shape[0] != len(window.frame_ids):
        raise ValueError(
            f"preprocess_fn returned {images.shape[0]} frames, "
            f"expected {len(window.frame_ids)}")
    image_hw = (int(images.shape[-2]), int(images.shape[-1]))
    calibration_path = (
        Path(kitti_root) / "dataset" / "sequences" / window.sequence / "calib.txt")
    intrinsics = calibrated_intrinsics(
        window.image_paths, calibration_path, image_hw)
    sky = _load_sky_masks(
        Path(sky_cache), window.sequence, window.frame_ids, image_hw)
    device = torch.device(device)
    return FrameWindow(
        index=window.index,
        scene=window.sequence,
        frame_ids=window.frame_ids,
        images=images.to(device),
        intrinsics=intrinsics.to(device),
        exclude_mask=sky.to(device),
        path=window.path,
        metadata={"image_paths": window.image_paths},
    )


def discover_windows(
    data_root: str | Path,
    sequence: str,
    *,
    kitti_root: str | Path,
    sky_cache: str | Path,
    preprocess_fn: Callable[[Sequence[str]], torch.Tensor] | None = None,
) -> tuple[WindowSource, ...]:
    """Discover KITTI chunks and return descriptors that load on demand."""
    chunks = _discover_chunks(Path(data_root), sequence)
    return tuple(
        WindowSource(
            index=chunk.index,
            scene=chunk.sequence,
            frame_ids=chunk.frame_ids,
            path=chunk.path,
            load_fn=partial(
                load_window,
                chunk,
                kitti_root=Path(kitti_root),
                sky_cache=Path(sky_cache),
                preprocess_fn=preprocess_fn,
            ),
            metadata={"image_paths": chunk.image_paths},
        )
        for chunk in chunks
    )


__all__ = [
    "KittiWindow",
    "calibrated_intrinsics",
    "discover_windows",
    "load_window",
]

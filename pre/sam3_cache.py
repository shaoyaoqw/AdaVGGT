#!/usr/bin/env python3
"""Generate reproducible SAM3 sky-mask caches for generic or KITTI inputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
from PIL import Image

from ..inputs.generic import GenericSequence, load_sequence, write_derived_manifest
from .sam3_runtime import source_root as sam3_source_root
from ..logging_utils import configure_logging

logger = logging.getLogger(__name__)


MaskPredictor = Callable[..., object]
KITTI_SEQUENCES = tuple(f"{index:02d}" for index in range(11))


def _sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _safe_name(value: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", str(value)).strip("._")
    return name or "sequence"


def _image_hw(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        width, height = image.size
    return int(height), int(width)


def _model_hw(path: Path) -> tuple[int, int]:
    """Return the exact default VGGT crop-mode output shape."""
    height, width = _image_hw(path)
    target_width = 518
    target_height = round(height * (target_width / width) / 14) * 14
    return min(int(target_height), 518), target_width


def _open_rgb(path: Path) -> Image.Image:
    with Image.open(path) as image:
        if image.mode == "RGBA":
            background = Image.new("RGBA", image.size, (255, 255, 255, 255))
            image = Image.alpha_composite(background, image)
        return image.convert("RGB").copy()


def cache_path(
    cache_dir: str | Path,
    ordinal: int,
    frame_id: int,
    image_hw: tuple[int, int],
) -> Path:
    """Return one generic original-space cache path."""
    height, width = map(int, image_hw)
    return Path(cache_dir) / "masks" / (
        f"{int(ordinal):06d}_f{int(frame_id):06d}_{height}x{width}_sky.npy"
    )


def kitti_cache_path(
    cache_dir: str | Path,
    sequence: str,
    frame_id: int,
    model_hw: tuple[int, int],
) -> Path:
    """Return the published KITTI model-space cache path."""
    height, width = map(int, model_hw)
    return Path(cache_dir) / (
        f"kitti_{str(sequence).zfill(2)}_f{int(frame_id):06d}_"
        f"{height}x{width}_sky.npy"
    )


def valid_cache(path: str | Path, shape: tuple[int, int]) -> bool:
    """Accept only readable boolean masks in the expected pixel space."""
    try:
        value = np.load(Path(path), mmap_mode="r", allow_pickle=False)
        return value.dtype == np.bool_ and tuple(value.shape) == tuple(shape)
    except (OSError, ValueError):
        return False


def atomic_save(path: str | Path, mask: np.ndarray) -> None:
    path = Path(path)
    value = np.asarray(mask)
    if value.ndim != 2:
        raise ValueError(f"SAM3 mask must be 2D, got {value.shape}")
    if value.dtype != np.bool_:
        raise TypeError(f"SAM3 mask must be boolean, got {value.dtype}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    with temporary.open("wb") as handle:
        np.save(handle, value, allow_pickle=False)
    os.replace(temporary, path)


def _default_predictor(
    images: Sequence[Image.Image],
    *,
    target_hw: tuple[int, int],
    device: str,
    text_prompt: str,
    checkpoint_path: Path,
    original_size_order: str = "wh",
):
    from .sam3_runtime import compute_sky_masks
    return compute_sky_masks(
        images,
        target_hw=target_hw,
        device=device,
        text_prompt=text_prompt,
        checkpoint_path=checkpoint_path,
        original_size_order=original_size_order,
    )


def _as_numpy_masks(value: object, expected: tuple[int, int, int]) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    masks = np.asarray(value)
    if tuple(masks.shape) != expected:
        raise ValueError(f"SAM3 returned masks {masks.shape}, expected {expected}")
    if masks.dtype != np.bool_:
        raise TypeError(f"SAM3 returned {masks.dtype} masks, expected bool")
    return masks


def _resolve_predictor(
    predictor: MaskPredictor | None,
    checkpoint_path: str | Path | None,
) -> tuple[MaskPredictor, Path]:
    if predictor is not None:
        checkpoint = (Path(checkpoint_path).expanduser().resolve()
                      if checkpoint_path is not None else Path("<injected-predictor>"))
        return predictor, checkpoint
    if checkpoint_path is None:
        raise ValueError("--sam3-checkpoint or SAM3_CHECKPOINT is required")
    checkpoint = Path(checkpoint_path).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM3 checkpoint does not exist: {checkpoint}")
    return _default_predictor, checkpoint


def _checkpoint_record(checkpoint: Path | None) -> dict:
    if checkpoint is None:
        return {"path": None, "bytes": None, "sha256": None}
    return {
        "path": str(checkpoint),
        "bytes": checkpoint.stat().st_size if checkpoint.is_file() else None,
        "sha256": _sha256(checkpoint),
    }


def _predict_batches(
    records: Sequence[tuple[Path, Path]],
    target_hw: tuple[int, int],
    *,
    predictor: MaskPredictor,
    checkpoint: Path,
    batch_size: int,
    device: str,
    text_prompt: str,
    original_size_order: str,
    label: str,
) -> tuple[int, int]:
    generated = 0
    sky_pixels = 0
    for offset in range(0, len(records), batch_size):
        batch = records[offset:offset + batch_size]
        images = [_open_rgb(image_path) for image_path, _ in batch]
        masks = predictor(
            images,
            target_hw=target_hw,
            device=device,
            text_prompt=text_prompt,
            checkpoint_path=checkpoint,
            original_size_order=original_size_order,
        )
        masks = _as_numpy_masks(
            masks, (len(batch), target_hw[0], target_hw[1]))
        for (_, output_path), mask in zip(batch, masks):
            atomic_save(output_path, mask)
            generated += 1
            sky_pixels += int(mask.sum())
        logger.debug("%s: generated %d/%d masks (%dx%d)",
                     label, generated, len(records), *target_hw)
    return generated, sky_pixels


def generate_cache(
    sequence: GenericSequence,
    cache_dir: str | Path,
    *,
    output_manifest: str | Path | None = None,
    checkpoint_path: str | Path | None = None,
    batch_size: int = 8,
    rank: int = 0,
    world_size: int = 1,
    device: str = "cuda",
    text_prompt: str = "sky",
    original_size_order: str = "wh",
    replace_sky: bool = False,
    predictor: MaskPredictor | None = None,
    dry_run: bool = False,
) -> dict:
    """Generate original-space masks for one generic sequence."""
    _validate_shard(batch_size, rank, world_size, text_prompt, original_size_order)
    if not replace_sky and any(frame.sky_mask_path is not None for frame in sequence.frames):
        raise ValueError("source already has sky masks; pass --replace-sky to replace them")
    scene_dir = Path(cache_dir).expanduser().resolve() / _safe_name(sequence.scene)
    manifest_path = (Path(output_manifest).expanduser().resolve()
                     if output_manifest is not None else scene_dir / "manifest.json")
    shapes = [_image_hw(frame.image_path) for frame in sequence.frames]
    paths = [cache_path(scene_dir, index, frame.frame_id, shape)
             for index, (frame, shape) in enumerate(zip(sequence.frames, shapes))]
    missing = [index for index, (path, shape) in enumerate(zip(paths, shapes))
               if not valid_cache(path, shape)]
    assigned = [index for index in missing if index % world_size == rank]
    result = {
        "schema": "adavgtt_sam3_cache_v2", "layout": "generic_original",
        "scene": sequence.scene, "frames": len(sequence.frames),
        "missing": len(missing), "assigned": len(assigned),
        "rank": rank, "world_size": world_size, "manifest": None,
    }
    if dry_run:
        return result
    checkpoint = None
    if assigned:
        predictor, checkpoint = _resolve_predictor(predictor, checkpoint_path)
    elif checkpoint_path is not None:
        checkpoint = Path(checkpoint_path).expanduser().resolve()
    grouped: dict[tuple[int, int], list[tuple[Path, Path]]] = defaultdict(list)
    for index in assigned:
        grouped[shapes[index]].append((sequence.frames[index].image_path, paths[index]))
    generated = sky_pixels = 0
    for shape, records in grouped.items():
        count, pixels = _predict_batches(
            records, shape, predictor=predictor, checkpoint=checkpoint,
            batch_size=batch_size, device=device, text_prompt=text_prompt,
            original_size_order=original_size_order,
            label=f"rank={rank}/{world_size} scene={sequence.scene}")
        generated += count
        sky_pixels += pixels
    result.update(generated=generated, generated_sky_pixels=sky_pixels)
    pending = [index for index, (path, shape) in enumerate(zip(paths, shapes))
               if not valid_cache(path, shape)]
    result["pending"] = len(pending)
    if pending:
        return result
    published = write_derived_manifest(
        sequence, manifest_path, sky_masks=paths, sky_mask_space="original",
        provenance={
            "schema": "adavgtt_sam3_cache_v2", "generator": __name__,
            "source": str(sequence.manifest_path),
            "checkpoint": _checkpoint_record(checkpoint)["path"],
            "checkpoint_bytes": _checkpoint_record(checkpoint)["bytes"],
            "checkpoint_sha256": _checkpoint_record(checkpoint)["sha256"],
            "text_prompt": text_prompt, "original_size_order": original_size_order,
            "sam3_source": str(sam3_source_root()),
        })
    result["manifest"] = str(published)
    return result


def _validate_shard(
    batch_size: int, rank: int, world_size: int,
    text_prompt: str, original_size_order: str,
) -> None:
    if batch_size < 1 or world_size < 1 or not 0 <= rank < world_size:
        raise ValueError("batch_size/world_size must be positive and rank in range")
    if not text_prompt.strip():
        raise ValueError("text_prompt cannot be empty")
    if original_size_order not in {"wh", "hw"}:
        raise ValueError("original_size_order must be wh or hw")


def _parse_sequences(value: str) -> tuple[str, ...]:
    sequences = tuple(dict.fromkeys(item.strip().zfill(2)
                                    for item in value.split(",") if item.strip()))
    invalid = sorted(set(sequences).difference(KITTI_SEQUENCES))
    if not sequences or invalid:
        raise ValueError(f"KITTI sequences must be 00..10, got {invalid or sequences}")
    return sequences


def _kitti_records(
    kitti_root: str | Path,
    cache_dir: str | Path,
    sequences: Sequence[str],
) -> list[tuple[str, int, Path, tuple[int, int], Path]]:
    image_root = Path(kitti_root).expanduser().resolve() / "dataset" / "sequences"
    records = []
    for raw_sequence in sequences:
        sequence = str(raw_sequence).zfill(2)
        images = sorted((image_root / sequence / "image_2").glob("*.png"))
        if not images:
            raise FileNotFoundError(f"no KITTI frames: {image_root / sequence / 'image_2'}")
        for ordinal, image_path in enumerate(images):
            try:
                frame_id = int(image_path.stem)
            except ValueError as error:
                raise ValueError(f"KITTI image name is not a frame id: {image_path}") from error
            if frame_id != ordinal:
                raise ValueError(
                    f"seq{sequence} frame ids must be contiguous from zero: "
                    f"ordinal={ordinal}, path={image_path.name}")
            shape = _model_hw(image_path)
            records.append((sequence, frame_id, image_path, shape,
                            kitti_cache_path(cache_dir, sequence, frame_id, shape)))
    return records


def _read_optional_provenance(path: Path) -> tuple[dict | None, list[str], list[str]]:
    """Read optional cache metadata."""
    if not path.is_file():
        return None, [], []
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return None, [], [f"invalid provenance {path}: {error}"]
    if not isinstance(value, dict):
        return None, [], [f"invalid provenance {path}: expected object"]
    return value, [], []


def validate_kitti_cache(
    kitti_root: str | Path,
    cache_dir: str | Path,
    sequences: Sequence[str] = KITTI_SEQUENCES,
) -> dict:
    records = _kitti_records(kitti_root, cache_dir, sequences)
    missing = []
    malformed = []
    counts = Counter()
    for sequence, _, _, shape, output in records:
        if not output.is_file():
            missing.append(str(output))
        elif not valid_cache(output, shape):
            malformed.append(str(output))
        else:
            counts[sequence] += 1
    root = Path(cache_dir).expanduser().resolve()
    provenance, warnings, provenance_errors = _read_optional_provenance(
        root / "provenance.json")
    malformed.extend(provenance_errors)
    if provenance is not None:
        expected = {
            "schema": "adavgtt_kitti_sam3_cache_v1",
            "text_prompt": "sky",
            "original_size_order": "wh",
            "target_space": "VGGT crop-mode model pixels",
        }
        for key, value in expected.items():
            if key in provenance and provenance[key] != value:
                malformed.append(
                    f"{root / 'provenance.json'}: {key}={provenance[key]!r} "
                    f"!= expected {value!r}")
    return {
        "schema": "adavgtt_kitti_sam3_coverage_v2",
        "complete": not missing and not malformed,
        "cache_dir": str(root),
        "sequences": list(sequences),
        "expected": len(records),
        "valid": sum(counts.values()),
        "valid_by_sequence": dict(sorted(counts.items())),
        "missing_count": len(missing),
        "malformed_count": len(malformed),
        "missing": missing,
        "malformed": malformed,
        "warnings": warnings,
        "provenance": provenance,
    }


def generate_kitti_cache(
    kitti_root: str | Path,
    cache_dir: str | Path,
    *,
    sequences: Sequence[str] = KITTI_SEQUENCES,
    checkpoint_path: str | Path | None = None,
    batch_size: int = 8,
    rank: int = 0,
    world_size: int = 1,
    device: str = "cuda",
    text_prompt: str = "sky",
    original_size_order: str = "wh",
    predictor: MaskPredictor | None = None,
    dry_run: bool = False,
) -> dict:
    """Generate the exact model-space cache consumed by ``inputs.kitti``."""
    _validate_shard(batch_size, rank, world_size, text_prompt, original_size_order)
    sequences = tuple(str(value).zfill(2) for value in sequences)
    records = _kitti_records(kitti_root, cache_dir, sequences)
    missing = [index for index, record in enumerate(records)
               if not valid_cache(record[4], record[3])]
    assigned = [index for index in missing if index % world_size == rank]
    result = {
        "schema": "adavgtt_kitti_sam3_cache_v1", "layout": "kitti_model_flat",
        "sequences": list(sequences), "frames": len(records),
        "missing": len(missing), "assigned": len(assigned),
        "rank": rank, "world_size": world_size,
    }
    if dry_run:
        return result
    checkpoint = None
    if assigned:
        predictor, checkpoint = _resolve_predictor(predictor, checkpoint_path)
    elif checkpoint_path is not None:
        checkpoint = Path(checkpoint_path).expanduser().resolve()
    grouped: dict[tuple[int, int], list[tuple[Path, Path]]] = defaultdict(list)
    for index in assigned:
        _, _, image_path, shape, output = records[index]
        grouped[shape].append((image_path, output))
    generated = sky_pixels = 0
    for shape, batch_records in grouped.items():
        count, pixels = _predict_batches(
            batch_records, shape, predictor=predictor, checkpoint=checkpoint,
            batch_size=batch_size, device=device, text_prompt=text_prompt,
            original_size_order=original_size_order,
            label=f"rank={rank}/{world_size} KITTI")
        generated += count
        sky_pixels += pixels
    coverage = validate_kitti_cache(kitti_root, cache_dir, sequences)
    result.update(generated=generated, generated_sky_pixels=sky_pixels,
                  pending=coverage["missing_count"] + coverage["malformed_count"])
    if coverage["complete"]:
        provenance = {
            **coverage,
            "schema": "adavgtt_kitti_sam3_cache_v1",
            "checkpoint": _checkpoint_record(checkpoint)["path"],
            "checkpoint_bytes": _checkpoint_record(checkpoint)["bytes"],
            "checkpoint_sha256": _checkpoint_record(checkpoint)["sha256"],
            "text_prompt": text_prompt,
            "original_size_order": original_size_order,
            "target_space": "VGGT crop-mode model pixels",
            "sam3_source": str(sam3_source_root()),
        }
        root = Path(cache_dir).expanduser().resolve()
        root.mkdir(parents=True, exist_ok=True)
        temporary = root / f"provenance.json.tmp.{os.getpid()}"
        temporary.write_text(json.dumps(provenance, indent=2) + "\n")
        os.replace(temporary, root / "provenance.json")
    return result


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--source", "--manifest", dest="source", type=Path,
        help="generic JSON, frames.txt, or image directory accepted by inputs.generic")
    source.add_argument(
        "--kitti-root", type=Path,
        help="KITTI odometry root containing dataset/sequences")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path)
    parser.add_argument("--sequences", default=",".join(KITTI_SEQUENCES))
    parser.add_argument("--sam3-checkpoint", type=Path)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--world-size", type=int, default=1)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--text-prompt", default="sky")
    parser.add_argument(
        "--original-size-order", choices=("wh", "hw"), default="wh",
        help="wh preserves the published cache; hw opts into official metadata order")
    parser.add_argument("--replace-sky", action="store_true")
    parser.add_argument("--coverage-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging(args.verbose)
    checkpoint = args.sam3_checkpoint
    if checkpoint is None and os.environ.get("SAM3_CHECKPOINT"):
        checkpoint = Path(os.environ["SAM3_CHECKPOINT"])
    if args.kitti_root is not None:
        sequences = _parse_sequences(args.sequences)
        if args.coverage_only:
            result = validate_kitti_cache(
                args.kitti_root, args.cache_dir, sequences)
            print(json.dumps(result, indent=2))
            return 0 if result["complete"] else 2
        result = generate_kitti_cache(
            args.kitti_root, args.cache_dir, sequences=sequences,
            checkpoint_path=checkpoint, batch_size=args.batch_size,
            rank=args.rank, world_size=args.world_size, device=args.device,
            text_prompt=args.text_prompt,
            original_size_order=args.original_size_order,
            dry_run=args.dry_run)
    else:
        if args.coverage_only:
            raise ValueError("--coverage-only is only available with --kitti-root")
        sequence = load_sequence(args.source)
        result = generate_cache(
            sequence, args.cache_dir, output_manifest=args.output_manifest,
            checkpoint_path=checkpoint, batch_size=args.batch_size,
            rank=args.rank, world_size=args.world_size, device=args.device,
            text_prompt=args.text_prompt,
            original_size_order=args.original_size_order,
            replace_sky=args.replace_sky, dry_run=args.dry_run)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "atomic_save", "cache_path", "generate_cache", "generate_kitti_cache",
    "kitti_cache_path", "main", "parse_args", "valid_cache",
    "validate_kitti_cache",
]

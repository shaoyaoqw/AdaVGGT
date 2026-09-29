"""Reproducible KITTI loop caches backed by the external VGGT-Long tree.

This module owns only cache orchestration and the historical file contract.
Loop retrieval, VGGT inference, and pose decoding are imported from
``AdaVGGT/third_party/vggt_long`` at runtime.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import pickletools
import re
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
from numpy.lib import format as np_format
import torch


SEQUENCES = tuple(f"{index:02d}" for index in range(11))


def source_root() -> Path:
    value = os.environ.get("ADAVGGT_VGGT_LONG_ROOT")
    if value:
        return Path(value).expanduser().resolve()
    return (Path(__file__).resolve().parents[1] / "third_party" / "vggt_long").resolve()


def _belongs_to(module: object, root: Path) -> bool:
    candidates = []
    source = getattr(module, "__file__", None)
    if source is not None:
        candidates.append(Path(source).resolve())
    candidates.extend(Path(value).resolve()
                      for value in getattr(module, "__path__", ()))
    return any(candidate == root or root in candidate.parents
               for candidate in candidates)


def _purge_foreign_package(name: str, root: Path) -> None:
    existing = sys.modules.get(name)
    if existing is None or _belongs_to(existing, root):
        return
    for key in list(sys.modules):
        if key == name or key.startswith(name + "."):
            del sys.modules[key]


def _setup_imports() -> Path:
    root = source_root()
    required = (
        root / "loop_utils" / "sim3utils.py",
        root / "loop_utils" / "config_utils.py",
        root / "base_models" / "base_model.py",
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ImportError(
            "AdaVGGT requires the vendored VGGT-Long runtime at "
            f"{root}; missing {', '.join(missing)}. "
            "Run the third-party verifier or set ADAVGGT_VGGT_LONG_ROOT."
        )
    for name, package_root in (
        ("loop_utils", root / "loop_utils"),
        ("LoopModels", root / "LoopModels"),
        ("base_models", root / "base_models"),
        # VGGT-Long's nested ``base_models.vggt`` uses absolute imports such
        # as ``from vggt.models...``. Remove a host-VGGT package first, or
        # those imports can silently bind to the wrong checkout in a process
        # that has already run the online bridge.
        ("vggt", root / "base_models" / "vggt"),
    ):
        _purge_foreign_package(name, package_root)
    prefixes = [str(root), str(root / "base_models")]
    sys.path[:] = prefixes + [value for value in sys.path
                              if value not in prefixes]
    return root


def _artifact(path: Path | None) -> dict | None:
    if path is None:
        return None
    path = path.expanduser().resolve()
    result = {"path": str(path), "bytes": None, "sha256": None}
    if not path.is_file():
        return result
    result["bytes"] = path.stat().st_size
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    result["sha256"] = digest.hexdigest()
    return result


def _source_revision(root: Path) -> str | None:
    try:
        import subprocess
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return None


def parse_pairs(path: Path) -> list[tuple[int, int]]:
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


def image_paths(image_root: Path, sequence: str) -> list[Path]:
    paths = sorted((image_root / str(sequence).zfill(2) / "image_2").glob("*.png"))
    if not paths:
        raise FileNotFoundError(
            f"no KITTI images under {image_root / str(sequence).zfill(2) / 'image_2'}")
    for ordinal, path in enumerate(paths):
        try:
            frame_id = int(path.stem)
        except ValueError as error:
            raise ValueError(
                f"KITTI image name is not a frame id: {path}") from error
        if frame_id != ordinal:
            raise ValueError(
                f"seq{str(sequence).zfill(2)} frame ids must be contiguous from zero: "
                f"ordinal={ordinal}, path={path.name}")
    return paths


def chunk_ranges(frame_count: int, window: int, overlap: int) -> list[tuple[int, int]]:
    frame_count = int(frame_count)
    window = int(window)
    overlap = int(overlap)
    if frame_count < 0:
        raise ValueError("frame_count must be non-negative")
    if window < 2 or overlap < 0 or overlap >= window:
        raise ValueError("window must be > overlap >= 0")
    if frame_count == 0:
        return []
    if frame_count <= window:
        return [(0, frame_count)]
    step = window - overlap
    return [
        (index * step, min(index * step + window, frame_count))
        for index in range((frame_count - overlap + step - 1) // step)
    ]


def actionable_windows(
    frame_count: int,
    pairs: Sequence[tuple[int, int]],
    *,
    window: int = 60,
    overlap: int = 30,
    half_window: int = 10,
) -> list[tuple[int, tuple[int, int], int, tuple[int, int]]]:
    _setup_imports()
    from loop_utils.sim3utils import process_loop_list

    ranges = chunk_ranges(frame_count, window, overlap)
    seen: set[tuple[int, int]] = set()
    result = []
    for item in process_loop_list(ranges, list(pairs), half_window=half_window):
        chunk_a, _, chunk_b, _ = item
        key = (int(chunk_a), int(chunk_b))
        if chunk_a == chunk_b or key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def expected_prediction_names(
    frame_count: int,
    pairs: Sequence[tuple[int, int]],
    *,
    window: int = 60,
    overlap: int = 30,
    half_window: int = 10,
) -> list[str]:
    return [item[0] for item in _prediction_specs(
        frame_count, pairs, window=window, overlap=overlap,
        half_window=half_window)]


def _prediction_specs(
    frame_count: int,
    pairs: Sequence[tuple[int, int]],
    *,
    window: int,
    overlap: int,
    half_window: int,
) -> list[tuple[str, tuple[int, int], tuple[int, int]]]:
    """Return cache names together with the exact frame ranges they encode."""
    return [
        (
            f"loop_{range_a[0]}_{range_a[1]}_{range_b[0]}_{range_b[1]}.npy",
            (int(range_a[0]), int(range_a[1])),
            (int(range_b[0]), int(range_b[1])),
        )
        for _, range_a, _, range_b in actionable_windows(
            frame_count, pairs, window=window, overlap=overlap,
            half_window=half_window)
    ]


def _config(root: Path, checkpoint: Path | None, salad: Path | None,
            dinov2: Path | None, window: int, overlap: int) -> dict:
    from loop_utils.config_utils import load_config

    config_path = root / "configs" / "kitti.yaml"
    config = load_config(str(config_path))
    config.setdefault("Model", {})["chunk_size"] = int(window)
    config["Model"]["overlap"] = int(overlap)
    config["Model"]["loop_chunk_size"] = 20
    config["Model"]["reference_frame_mid"] = False
    weights = config.setdefault("Weights", {})
    if checkpoint is not None:
        weights["VGGT"] = str(checkpoint.resolve())
    if salad is not None:
        weights["SALAD"] = str(salad.resolve())
    else:
        weights["SALAD"] = str((root / "weights" / "dino_salad.ckpt").resolve())
    if dinov2 is not None:
        weights["DNIO"] = str(dinov2.resolve())
    else:
        weights["DNIO"] = str((root / "weights" / "dinov2_vitb14_pretrain.pth").resolve())
    return config


def detect_loops(
    image_root: str | Path,
    loop_root: str | Path,
    sequences: Sequence[str],
    *,
    checkpoint: str | Path | None = None,
    salad_checkpoint: str | Path | None = None,
    dinov2_checkpoint: str | Path | None = None,
    batch_size: int = 64,
    force: bool = False,
) -> dict:
    """Run the upstream SALAD detector and write loop_closures.txt files."""
    root = _setup_imports()
    image_root = Path(image_root).expanduser().resolve()
    loop_root = Path(loop_root).expanduser().resolve()
    # SALAD detection does not instantiate VGGT. Keep VGGT optional here so
    # detector-only cache generation needs only retrieval checkpoints.
    checkpoint_path = (
        Path(checkpoint).expanduser().resolve() if checkpoint is not None else None
    )
    salad_path = (
        Path(salad_checkpoint).expanduser().resolve()
        if salad_checkpoint is not None else None
    )
    dinov2_path = (
        Path(dinov2_checkpoint).expanduser().resolve()
        if dinov2_checkpoint is not None else None
    )
    # Build and validate the detector lazily. Existing closure files can be
    # reused without requiring model weights on the current machine.
    config = None
    rows = []
    old_cwd = Path.cwd()
    try:
        os.chdir(root)
        for raw in sequences:
            sequence = str(raw).zfill(2)
            images = image_paths(image_root, sequence)
            output_dir = loop_root / f"seq{sequence}"
            output = output_dir / "loop_closures.txt"
            output_dir.mkdir(parents=True, exist_ok=True)
            if output.is_file() and not force:
                pairs = parse_pairs(output)
                rows.append({"sequence": sequence, "pairs": len(pairs),
                             "output": str(output), "reused": True})
                continue
            if config is None:
                config = _config(root, checkpoint_path, salad_path, dinov2_path, 60, 30)
                weights = config.get("Weights", {})
                for key in ("SALAD", "DNIO"):
                    value = weights.get(key)
                    if value is None or not Path(value).expanduser().is_file():
                        option = "dinov2-checkpoint" if key == "DNIO" else "salad-checkpoint"
                        raise FileNotFoundError(
                            f"missing VGGT-Long {key} checkpoint {value!r}; pass --{option}"
                        )
                config["Loop"]["SALAD"]["batch_size"] = int(batch_size)
            from LoopModels.LoopModel import LoopDetector
            detector = LoopDetector(image_dir=str(images[0].parent),
                                    output=str(output), config=config)
            detector.run()
            pairs = detector.get_loop_list()
            rows.append({"sequence": sequence, "pairs": len(pairs),
                         "output": str(output), "reused": False})
    finally:
        os.chdir(old_cwd)
    payload = {
        "schema": "adavgtt_vggt_long_loop_closures_v1",
        "backend": str(root), "backend_revision": _source_revision(root),
        "weights": {
            "salad": _artifact(salad_path or root / "weights" / "dino_salad.ckpt"),
            "dinov2": _artifact(
                dinov2_path or root / "weights" / "dinov2_vitb14_pretrain.pth"),
        },
        "rows": rows,
    }
    loop_root.mkdir(parents=True, exist_ok=True)
    (loop_root / "provenance.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def _reproject(depth: np.ndarray, intrinsic: np.ndarray,
               c2w: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    intrinsic = np.asarray(intrinsic, dtype=np.float32)
    c2w = np.asarray(c2w, dtype=np.float32)
    height, width = depth.shape[-2:]
    v, u = np.meshgrid(
        np.arange(height, dtype=np.float32), np.arange(width, dtype=np.float32),
        indexing="ij")
    pixels = np.stack((u, v, np.ones_like(u)), axis=-1)
    rays = np.einsum("sij,hwj->shwi", np.linalg.inv(intrinsic), pixels)
    return (
        np.einsum("sij,shwj->shwi", c2w[:, :3, :3], rays * depth[..., None])
        + c2w[:, None, None, :3, 3]
    )


def _infer_loop(adapter: Any, paths: Sequence[str]) -> dict:
    from base_models.vggt.utils.load_fn import load_and_preprocess_images
    from base_models.vggt.utils.pose_enc import pose_encoding_to_extri_intri

    device = torch.device(adapter.device)
    images = load_and_preprocess_images(list(paths)).to(device)
    if device.type == "cuda":
        autocast = torch.amp.autocast("cuda", dtype=adapter.dtype)
    else:
        autocast = contextlib.nullcontext()
    with torch.no_grad(), autocast:
        prediction = adapter.model(images)
    ext, intrinsic = pose_encoding_to_extri_intri(
        prediction["pose_enc"], images.shape[-2:])
    bottom = torch.tensor([0, 0, 0, 1], dtype=ext.dtype, device=ext.device)
    bottom = bottom.view(1, 1, 1, 4).repeat(ext.shape[0], ext.shape[1], 1, 1)
    c2w = torch.inverse(torch.cat([ext, bottom], dim=2))
    depth = prediction["depth"].detach().float().cpu().numpy().squeeze(0).squeeze(-1)
    confidence = prediction["depth_conf"].detach().float().cpu().numpy().squeeze(0)
    intrinsic = intrinsic.detach().float().cpu().numpy().squeeze(0)
    c2w = c2w.detach().float().cpu().numpy().squeeze(0)
    points = _reproject(depth, intrinsic, c2w)
    mask = np.isfinite(points).all(-1) & np.isfinite(confidence) & (depth > 0)
    return {
        "world_points": points.astype(np.float32),
        "world_points_conf": confidence.astype(np.float32),
        "mask": mask,
        "depth": depth.astype(np.float32),
        "depth_conf": confidence.astype(np.float32),
        "intrinsic": intrinsic.astype(np.float32),
        "extrinsic": c2w.astype(np.float32),
    }


def generate_predictions(
    image_root: str | Path,
    loop_root: str | Path,
    output_root: str | Path,
    sequences: Sequence[str],
    *,
    checkpoint: str | Path,
    window: int = 60,
    overlap: int = 30,
    half_window: int = 10,
    salad_checkpoint: str | Path | None = None,
    dinov2_checkpoint: str | Path | None = None,
    smoke: int = 0,
    force: bool = False,
) -> dict:
    """Generate the historical loop_*.npy payloads with upstream VGGT-Long."""
    root = _setup_imports()
    from base_models.base_model import VGGTAdapter

    image_root = Path(image_root).expanduser().resolve()
    loop_root = Path(loop_root).expanduser().resolve()
    output_root = Path(output_root).expanduser().resolve()
    checkpoint = Path(checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    rows = []
    old_cwd = Path.cwd()
    try:
        os.chdir(root)
        for raw in sequences:
            sequence = str(raw).zfill(2)
            images = image_paths(image_root, sequence)
            closure = loop_root / f"seq{sequence}" / "loop_closures.txt"
            if not closure.is_file():
                raise FileNotFoundError(closure)
            pairs = parse_pairs(closure)
            items = actionable_windows(
                len(images), pairs, window=window, overlap=overlap,
                half_window=half_window)
            if smoke > 0:
                items = items[:smoke]
            config = _config(
                root, checkpoint,
                Path(salad_checkpoint).expanduser().resolve() if salad_checkpoint else None,
                Path(dinov2_checkpoint).expanduser().resolve() if dinov2_checkpoint else None,
                window, overlap)
            adapter = VGGTAdapter(config)
            adapter.load()
            adapter.model.point_head = None
            output_dir = output_root / f"seq{sequence}"
            output_dir.mkdir(parents=True, exist_ok=True)
            generated = 0
            for _, range_a, _, range_b in items:
                target = output_dir / (
                    f"loop_{range_a[0]}_{range_a[1]}_"
                    f"{range_b[0]}_{range_b[1]}.npy")
                if target.is_file() and not force:
                    continue
                paths = [str(images[index]) for index in range(*range_a)]
                paths += [str(images[index]) for index in range(*range_b)]
                payload = _infer_loop(adapter, paths)
                payload["frame_ranges"] = [list(range_a), list(range_b)]
                temporary = target.with_suffix(target.suffix + f".tmp.{os.getpid()}")
                with temporary.open("wb") as handle:
                    np.save(handle, payload, allow_pickle=True)
                os.replace(temporary, target)
                generated += 1
            del adapter
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            rows.append({"sequence": sequence, "expected": len(items),
                         "generated": generated, "output": str(output_dir)})
    finally:
        os.chdir(old_cwd)
    payload = {
        "schema": "adavgtt_vggt_long_loop_predictions_v1",
        "backend": str(root), "backend_revision": _source_revision(root),
        "checkpoint": _artifact(checkpoint),
        "window": window, "overlap": overlap, "half_window": half_window,
        "rows": rows,
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "provenance.json").write_text(json.dumps(payload, indent=2) + "\n")
    return payload


def _inspect_cache_payload(path: Path) -> tuple[set[str], dict[str, list[tuple[int, ...]]], list[int]]:
    """Statically inspect an object-array pickle without executing it."""
    with path.open("rb") as handle:
        version = np_format.read_magic(handle)
        if version == (1, 0):
            _, _, dtype = np_format.read_array_header_1_0(handle)
        elif version == (2, 0):
            _, _, dtype = np_format.read_array_header_2_0(handle)
        elif version == (3, 0):
            _, _, dtype = np_format._read_array_header(handle, version)
        else:
            raise ValueError(f"unsupported NPY version {version}")
        if not dtype.hasobject:
            raise ValueError("loop cache must be a numpy object payload")
        data = handle.read()

    keys: set[str] = set()
    shapes: dict[str, list[tuple[int, ...]]] = {}
    frame_numbers: list[int] = []
    current_key: str | None = None
    segments: list[list[int]] = []
    integer_ops = {
        "BININT", "BININT1", "BININT2", "BININT3", "LONG1", "LONG4",
    }
    tuple_ops = {"TUPLE", "TUPLE1", "TUPLE2", "TUPLE3"}
    for opcode, argument, _ in pickletools.genops(data):
        name = opcode.name
        if name in {"SHORT_BINUNICODE", "BINUNICODE", "UNICODE"}:
            if argument in {
                "world_points", "world_points_conf", "mask", "depth",
                "depth_conf", "intrinsic", "extrinsic", "frame_ranges",
            }:
                current_key = str(argument)
                keys.add(current_key)
                segments = []
            continue
        if current_key is None:
            continue
        if name == "MARK":
            segments.append([])
            continue
        if name in integer_ops and isinstance(argument, int):
            if segments:
                segments[-1].append(int(argument))
            if current_key == "frame_ranges":
                frame_numbers.append(int(argument))
            continue
        if name in tuple_ops and segments:
            values = tuple(segments.pop())
            if values and all(isinstance(value, int) for value in values):
                shapes.setdefault(current_key, []).append(values)
    return keys, shapes, frame_numbers


def _validate_loop_prediction(
    path: Path,
    ranges: tuple[tuple[int, int], tuple[int, int]],
) -> str | None:
    """Validate one generated loop payload through static pickle inspection."""
    try:
        keys, shapes, frame_numbers = _inspect_cache_payload(path)
    except Exception as error:
        return f"{path}: cannot inspect payload ({type(error).__name__}: {error})"

    expected_ranges = tuple((int(item[0]), int(item[1])) for item in ranges)
    expected_frames = sum(end - start for start, end in expected_ranges)
    required = {"world_points", "world_points_conf", "frame_ranges"}
    missing = sorted(required.difference(keys))
    if missing:
        return f"{path}: missing payload fields {missing}"
    if frame_numbers[-4:] != [value for item in expected_ranges for value in item]:
        return f"{path}: frame_ranges do not match expected {expected_ranges}"

    expected_shapes = {
        "world_points": ((expected_frames, -1, -1, 3),),
        # Historical VGGT-Long writers emitted a leading batch dimension for
        # confidence/depth fields; accept both layouts and let consumers
        # normalize it at the API boundary.
        "world_points_conf": ((expected_frames, -1, -1), (1, expected_frames, -1, -1)),
        "mask": ((expected_frames, -1, -1), (1, expected_frames, -1, -1)),
        "depth": ((expected_frames, -1, -1), (1, expected_frames, -1, -1)),
        "depth_conf": ((expected_frames, -1, -1), (1, expected_frames, -1, -1)),
        "intrinsic": ((expected_frames, 3, 3), (1, expected_frames, 3, 3)),
        "extrinsic": ((expected_frames, 4, 4), (1, expected_frames, 4, 4)),
    }
    for key, expected_options in expected_shapes.items():
        if key not in keys:
            continue
        candidates = shapes.get(key, [])
        valid = any(
            len(candidate) == len(expected)
            and all(wildcard == -1 or value == wildcard
                    for value, wildcard in zip(candidate, expected))
            for candidate in candidates
            for expected in expected_options
        )
        if not valid:
            return (
                f"{path}: {key} has no expected shape {expected_options}; "
                f"candidates={candidates[:4]}"
            )
    return None


def _read_optional_provenance(path: Path) -> tuple[dict | None, list[str], list[str]]:
    """Read provenance without making legacy cache absence fatal."""
    if not path.is_file():
        return None, [f"missing provenance: {path}"], []
    try:
        value = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        return None, [], [f"invalid provenance {path}: {error}"]
    if not isinstance(value, dict):
        return None, [], [f"invalid provenance {path}: expected object"]
    return value, [], []


def validate_loop_cache(
    image_root: str | Path,
    loop_root: str | Path,
    prediction_root: str | Path,
    sequences: Sequence[str],
    *,
    window: int = 60,
    overlap: int = 30,
    half_window: int = 10,
) -> dict:
    image_root = Path(image_root).expanduser().resolve()
    loop_root = Path(loop_root).expanduser().resolve()
    prediction_root = Path(prediction_root).expanduser().resolve()
    rows = []
    missing = []
    malformed = []
    warnings = []
    for raw in sequences:
        sequence = str(raw).zfill(2)
        images = image_paths(image_root, sequence)
        closure = loop_root / f"seq{sequence}" / "loop_closures.txt"
        if not closure.is_file():
            missing.append(str(closure))
            rows.append({"sequence": sequence, "expected": 0, "present": 0,
                         "missing": 1, "malformed": 0, "closure": str(closure)})
            continue
        specs = _prediction_specs(
            len(images), parse_pairs(closure), window=window,
            overlap=overlap, half_window=half_window)
        present = 0
        sequence_malformed = 0
        sequence_missing = 0
        for name, range_a, range_b in specs:
            path = prediction_root / f"seq{sequence}" / name
            if not path.is_file():
                missing.append(str(path))
                sequence_missing += 1
                continue
            error = _validate_loop_prediction(path, (range_a, range_b))
            if error is not None:
                malformed.append(error)
                sequence_malformed += 1
                continue
            present += 1
        rows.append({
            "sequence": sequence,
            "expected": len(specs),
            "present": present,
            "missing": sequence_missing,
            "malformed": sequence_malformed,
            "closure": str(closure),
        })

    provenance, provenance_warnings, provenance_errors = _read_optional_provenance(
        prediction_root / "provenance.json")
    warnings.extend(provenance_warnings)
    malformed.extend(provenance_errors)
    if provenance is not None:
        expected_config = {
            "window": int(window), "overlap": int(overlap),
            "half_window": int(half_window),
        }
        for key, expected in expected_config.items():
            if key in provenance:
                try:
                    actual = int(provenance[key])
                except (TypeError, ValueError):
                    malformed.append(
                        f"{prediction_root / 'provenance.json'}: {key} is not an integer"
                    )
                    continue
                if actual != expected:
                    malformed.append(
                        f"{prediction_root / 'provenance.json'}: {key}={actual} != expected {expected}"
                    )

    return {
        "schema": "adavgtt_vggt_long_loop_coverage_v2",
        "complete": not missing and not malformed,
        "rows": rows,
        "missing": missing,
        "malformed": malformed,
        "warnings": warnings,
        "provenance": provenance,
    }


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("detect", "predict", "validate"),
                        required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--loop-root", type=Path, required=True)
    parser.add_argument("--loop-pred-root", type=Path)
    parser.add_argument("--sequence", action="append", dest="sequence")
    parser.add_argument("--sequences", default=None)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--salad-checkpoint", type=Path)
    parser.add_argument("--dinov2-checkpoint", type=Path)
    parser.add_argument("--window", type=int, default=60)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--half-window", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--smoke", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--output", type=Path)
    return parser.parse_args(argv)


def _sequences(args: argparse.Namespace) -> tuple[str, ...]:
    values = list(args.sequence or [])
    if args.sequences:
        values.extend(item for item in args.sequences.split(",") if item.strip())
    return tuple(dict.fromkeys(str(value).zfill(2) for value in (values or SEQUENCES)))


def main(argv=None) -> int:
    args = parse_args(argv)
    sequences = _sequences(args)
    if args.mode == "detect":
        result = detect_loops(
            args.image_root, args.loop_root, sequences,
            checkpoint=args.checkpoint, salad_checkpoint=args.salad_checkpoint,
            dinov2_checkpoint=args.dinov2_checkpoint,
            batch_size=args.batch_size, force=args.force)
    elif args.mode == "predict":
        if args.checkpoint is None or args.loop_pred_root is None:
            raise ValueError("predict requires --checkpoint and --loop-pred-root")
        result = generate_predictions(
            args.image_root, args.loop_root, args.loop_pred_root, sequences,
            checkpoint=args.checkpoint, window=args.window, overlap=args.overlap,
            half_window=args.half_window, salad_checkpoint=args.salad_checkpoint,
            dinov2_checkpoint=args.dinov2_checkpoint, smoke=args.smoke,
            force=args.force)
    else:
        if args.loop_pred_root is None:
            raise ValueError("validate requires --loop-pred-root")
        result = validate_loop_cache(
            args.image_root, args.loop_root, args.loop_pred_root, sequences,
            window=args.window, overlap=args.overlap,
            half_window=args.half_window)
    print(json.dumps(result, indent=2))
    return 0 if result.get("complete", True) else 2


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "SEQUENCES", "actionable_windows", "detect_loops", "expected_prediction_names",
    "generate_predictions", "main", "parse_pairs", "validate_loop_cache",
]

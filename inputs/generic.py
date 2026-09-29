"""Dataset-agnostic manifests converted into lazy :class:`FrameWindow`s."""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from . import FrameWindow, WindowSource


_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
_VALID_SPACES = {"original", "model"}


def _as_path(value: Any, base: Path, *, description: str) -> Path:
    if not isinstance(value, (str, Path)):
        raise TypeError(
            f"{description} must be a path string, got {type(value).__name__}")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base / path
    return path.resolve()


def _optional_path(value: Any, base: Path, *, description: str) -> Path | None:
    if value is None or value is False:
        return None
    return _as_path(value, base, description=description)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON manifest: {path}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"manifest root must be an object: {path}")
    return value


def _is_matrix(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.ndim >= 2 and np.issubdtype(value.dtype, np.number)
    if not isinstance(value, (list, tuple)) or not value:
        return False
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        return False
    return array.ndim >= 2 and np.issubdtype(array.dtype, np.number)


def _load_array_file(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.load(path, allow_pickle=False)
    if suffix == ".npz":
        values = np.load(path, allow_pickle=False)
        try:
            for key in ("K", "intrinsics", "mask"):
                if key in values:
                    return values[key]
            keys = list(values.files)
            if len(keys) != 1:
                raise ValueError(
                    f"expected one array (or K/intrinsics/mask key) in {path}, got {keys}")
            return values[keys[0]]
        finally:
            values.close()
    if suffix in {".json", ".jsn"}:
        return json.loads(path.read_text())
    if suffix in {".txt", ".csv"}:
        return np.loadtxt(path, delimiter="," if suffix == ".csv" else None)
    raise ValueError(f"unsupported array file suffix {path.suffix!r}: {path}")


def _coerce_k(value: Any, base: Path, *, description: str) -> np.ndarray:
    if isinstance(value, (str, Path)):
        path = _as_path(value, base, description=description)
        if not path.is_file():
            raise FileNotFoundError(f"{description} file does not exist: {path}")
        value = _load_array_file(path)
    if isinstance(value, Mapping):
        value = value.get("K", value.get("intrinsics", value.get("camera_matrix")))
        if value is None:
            raise ValueError(f"{description} JSON object has no K/intrinsics matrix")
    array = np.asarray(value, dtype=np.float64)
    if array.shape == (3, 4):
        array = array[:, :3]
    if array.shape != (3, 3):
        raise ValueError(
            f"{description} must have shape (3,3) or (3,4), got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{description} contains NaN or infinite values")
    if abs(float(array[2, 2])) < 1e-12:
        raise ValueError(f"{description}[2,2] is zero")
    return np.ascontiguousarray(array)


def _coerce_k_list(
    value: Any,
    base: Path,
    count: int,
    *,
    description: str,
) -> list[np.ndarray]:
    if isinstance(value, (str, Path)):
        path = _as_path(value, base, description=description)
        if not path.is_file():
            raise FileNotFoundError(f"{description} file does not exist: {path}")
        loaded = _load_array_file(path)
        array = np.asarray(loaded)
        if array.shape in {(count, 3, 3), (count, 3, 4)}:
            return [
                _coerce_k(item, base, description=f"{description}[{i}]")
                for i, item in enumerate(array)
            ]
        value = loaded
    if isinstance(value, Mapping):
        value = value.get("K", value.get("intrinsics", value.get("camera_matrix")))
        if value is None:
            raise ValueError(f"{description} JSON object has no K/intrinsics matrix")
    if _is_matrix(value):
        array = np.asarray(value)
        if array.ndim == 3:
            if array.shape[0] != count:
                raise ValueError(
                    f"{description} stack has {array.shape[0]} entries, expected {count}")
            return [
                _coerce_k(item, base, description=f"{description}[{i}]")
                for i, item in enumerate(array)
            ]
        one = _coerce_k(value, base, description=description)
        return [one.copy() for _ in range(count)]
    raise ValueError(
        f"missing or invalid {description}; expected a 3x3 matrix or path")


def _sequence_values(value: Any, count: int, *, name: str) -> list[Any]:
    if value is None:
        return [None] * count
    if isinstance(value, (str, Path)):
        return [value] * count
    if isinstance(value, np.ndarray) and value.ndim == 0:
        return [value.item()] * count
    if not isinstance(value, (list, tuple, np.ndarray)):
        return [value] * count
    values = list(value)
    if len(values) != count:
        raise ValueError(f"{name} has {len(values)} entries, expected {count}")
    return values


def _resolve_mask_value(value: Any, base: Path, *, description: str) -> Path | None:
    if value is None or value is False:
        return None
    if isinstance(value, Mapping):
        value = value.get("path", value.get("file"))
    return _optional_path(value, base, description=description)


@dataclass(frozen=True)
class FrameRecord:
    """One source frame before VGGT preprocessing."""

    frame_id: int
    image_path: Path
    intrinsic: np.ndarray
    sky_mask_path: Path | None = None
    valid_mask_path: Path | None = None
    intrinsic_space: str = "original"
    sky_mask_space: str = "original"
    valid_mask_space: str = "original"

    def __post_init__(self) -> None:
        if self.intrinsic_space not in _VALID_SPACES:
            raise ValueError(
                f"intrinsic_space must be one of {_VALID_SPACES}, got "
                f"{self.intrinsic_space!r}")
        if self.sky_mask_space not in _VALID_SPACES:
            raise ValueError(
                f"sky_mask_space must be one of {_VALID_SPACES}, got "
                f"{self.sky_mask_space!r}")
        if self.valid_mask_space not in _VALID_SPACES:
            raise ValueError(
                f"valid_mask_space must be one of {_VALID_SPACES}, got "
                f"{self.valid_mask_space!r}")
        if not self.image_path.is_file():
            raise FileNotFoundError(f"image does not exist: {self.image_path}")
        for path, label in (
            (self.sky_mask_path, "sky mask"),
            (self.valid_mask_path, "valid mask"),
        ):
            if path is not None and not path.is_file():
                raise FileNotFoundError(f"{label} does not exist: {path}")


@dataclass(frozen=True)
class GenericSequence:
    """Ordered source frames without dataset-specific naming assumptions."""

    scene: str
    frames: tuple[FrameRecord, ...]
    manifest_path: Path
    root: Path
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.frames:
            raise ValueError(f"sequence {self.scene!r} has no frames")
        ids = self.frame_ids
        if len(set(ids)) != len(ids):
            raise ValueError(
                f"sequence {self.scene!r} contains duplicate frame ids: {ids}")

    @property
    def frame_ids(self) -> tuple[int, ...]:
        return tuple(int(frame.frame_id) for frame in self.frames)

    @property
    def image_paths(self) -> tuple[Path, ...]:
        return tuple(frame.image_path for frame in self.frames)

    def window(self, start: int, stop: int) -> "GenericSequence":
        subset = self.frames[start:stop]
        if not subset:
            raise ValueError(f"empty sequence window [{start}:{stop}]")
        return GenericSequence(
            self.scene, tuple(subset), self.manifest_path, self.root, self.metadata)

    def iter_windows(
        self,
        window: int | None = None,
        overlap: int = 0,
    ) -> Iterator["GenericSequence"]:
        if window is None:
            yield self
            return
        window = int(window)
        overlap = int(overlap)
        if window < 1:
            raise ValueError(f"window must be positive, got {window}")
        if overlap < 0 or overlap >= window:
            raise ValueError(
                f"overlap must satisfy 0 <= overlap < window, got {overlap}")
        if len(self.frames) <= window:
            yield self
            return
        step = window - overlap
        start = 0
        while start < len(self.frames):
            stop = min(start + window, len(self.frames))
            yield self.window(start, stop)
            if stop == len(self.frames):
                break
            start += step


@dataclass(frozen=True)
class ImageTransform:
    """Pixel transform from an original image to its model tensor."""

    original_hw: tuple[int, int]
    resized_hw: tuple[int, int]
    crop_xy: tuple[int, int]
    pad_xy: tuple[int, int]
    scale_xy: tuple[float, float]
    output_hw: tuple[int, int]

    @property
    def offset_xy(self) -> tuple[float, float]:
        return (
            float(self.pad_xy[0] - self.crop_xy[0]),
            float(self.pad_xy[1] - self.crop_xy[1]),
        )

    def matrix(self) -> np.ndarray:
        sx, sy = self.scale_xy
        ox, oy = self.offset_xy
        return np.asarray(
            [[sx, 0.0, ox], [0.0, sy, oy], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )


def _manifest_payload(path: Path) -> tuple[dict[str, Any], Path]:
    path = Path(path).expanduser().resolve()
    if path.is_file():
        return _read_json(path), path.parent
    if not path.is_dir():
        raise FileNotFoundError(path)

    for name in ("manifest.json", "sequence.json"):
        candidate = path / name
        if candidate.is_file():
            return _read_json(candidate), candidate.parent

    frames_file = path / "frames.txt"
    metadata_file = path / "metadata.json"
    if frames_file.is_file():
        metadata = _read_json(metadata_file) if metadata_file.is_file() else {}
        lines = [
            line.strip() for line in frames_file.read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        if not lines:
            raise ValueError(f"empty frames.txt: {frames_file}")
        payload = dict(metadata)
        payload.setdefault("images", lines)
        return payload, path

    image_dir = path / "images" if (path / "images").is_dir() else path
    image_names = sorted(
        item.name for item in image_dir.iterdir()
        if item.is_file() and item.suffix.lower() in _IMAGE_SUFFIXES
    )
    image_prefix = "images/" if image_dir != path else ""
    images = [image_prefix + name for name in image_names]
    if not images:
        raise FileNotFoundError(f"no image files or manifest.json under {path}")
    payload: dict[str, Any] = {"images": images}
    for name in ("K.npy", "K.txt", "intrinsics.npy", "intrinsics.txt", "camera.json"):
        if (path / name).is_file():
            payload["K"] = name
            break
    for key, names in (
        ("sky_masks", ("sky_masks", "sky")),
        ("valid_masks", ("valid_masks", "valid")),
    ):
        directory = next(
            (path / name for name in names if (path / name).is_dir()), None)
        if directory is None:
            continue
        found = []
        for image_name in image_names:
            stem = Path(image_name).stem
            candidates = (
                directory / image_name,
                directory / f"{stem}.npy",
                directory / f"{stem}.npz",
            )
            candidate = next((item for item in candidates if item.is_file()), None)
            if candidate is None:
                found = []
                break
            found.append(str(candidate))
        if found:
            payload[key] = found
    return payload, path


def _parse_payload(
    payload: Mapping[str, Any],
    base: Path,
    manifest_path: Path,
) -> GenericSequence:
    root = _as_path(payload.get("root", "."), base, description="root")
    scene = str(payload.get("scene", payload.get("sequence", manifest_path.stem)))
    global_intrinsics = payload.get(
        "K",
        payload.get(
            "intrinsics",
            payload.get("camera_matrix", payload.get("intrinsics_file")),
        ),
    )
    global_intrinsic_space = str(
        payload.get("intrinsics_space", payload.get("K_space", "original")))
    legacy_mask_space = str(payload.get("mask_space", "original"))
    global_sky_mask_space = str(
        payload.get("sky_mask_space", legacy_mask_space))
    global_valid_mask_space = str(
        payload.get("valid_mask_space", legacy_mask_space))

    raw_frames = payload.get("frames")
    if raw_frames is not None:
        if not isinstance(raw_frames, list):
            raise ValueError("frames must be a list")
        count = len(raw_frames)
        images_value = None
    else:
        images_value = payload.get("images", payload.get("image_paths"))
        if images_value is None:
            raise ValueError("manifest needs either 'frames' or 'images'")
        if isinstance(images_value, (str, Path)):
            image_file = _as_path(images_value, root, description="images")
            if image_file.suffix.lower() == ".txt":
                images_value = [
                    line.strip() for line in image_file.read_text().splitlines()
                    if line.strip() and not line.lstrip().startswith("#")
                ]
            elif image_file.is_dir():
                images_value = sorted(
                    str(item) for item in image_file.iterdir()
                    if item.is_file() and item.suffix.lower() in _IMAGE_SUFFIXES
                )
            else:
                images_value = [images_value]
        if not isinstance(images_value, (list, tuple)):
            raise ValueError("images must be a list, a directory, or a .txt file")
        count = len(images_value)
        raw_frames = [None] * count

    if count == 0:
        raise ValueError(f"manifest has no frames: {manifest_path}")
    frame_ids_value = payload.get("frame_ids", payload.get("selected_indices"))
    frame_ids = _sequence_values(frame_ids_value, count, name="frame_ids")
    if frame_ids_value is None:
        frame_ids = list(range(count))
    try:
        frame_ids = [int(value) for value in frame_ids]
    except (TypeError, ValueError) as exc:
        raise ValueError("frame_ids must contain integers") from exc

    sky_values = _sequence_values(
        payload.get("sky_masks", payload.get("sky_mask")),
        count,
        name="sky_masks",
    )
    valid_values = _sequence_values(
        payload.get("valid_masks", payload.get("valid_mask")),
        count,
        name="valid_masks",
    )
    if global_intrinsics is None and raw_frames and isinstance(raw_frames[0], Mapping):
        global_intrinsics = raw_frames[0].get(
            "K", raw_frames[0].get("intrinsics"))
    if global_intrinsics is None:
        intrinsic_values: list[Any] = [None] * count
    elif _is_matrix(global_intrinsics) or isinstance(global_intrinsics, (str, Path)):
        intrinsic_values = _coerce_k_list(
            global_intrinsics, root, count, description="K")
    else:
        intrinsic_values = _sequence_values(global_intrinsics, count, name="K")

    records: list[FrameRecord] = []
    for i, raw in enumerate(raw_frames):
        if raw is None:
            image_value = images_value[i]
            frame_data: Mapping[str, Any] = {}
        elif isinstance(raw, (str, Path)):
            image_value = raw
            frame_data = {}
        elif isinstance(raw, Mapping):
            image_value = raw.get("image", raw.get("image_path", raw.get("path")))
            frame_data = raw
            if image_value is None:
                raise ValueError(f"frames[{i}] has no image/path")
        else:
            raise ValueError(f"frames[{i}] must be an object or path")
        image_path = _as_path(
            image_value, root, description=f"frames[{i}].image")
        if not image_path.is_file():
            raise FileNotFoundError(f"image does not exist: {image_path}")

        k_value = frame_data.get("K", frame_data.get("intrinsics", intrinsic_values[i]))
        if k_value is None:
            raise ValueError(
                f"missing K for frame {i}; add top-level 'K' or frames[{i}]['K']")
        if isinstance(k_value, (str, Path)):
            k = _coerce_k_list(
                k_value, root, count, description=f"K[{i}]")[i]
        elif _is_matrix(k_value) and np.asarray(k_value).ndim == 3:
            stack = np.asarray(k_value)
            if stack.shape[0] != count:
                raise ValueError(
                    f"K[{i}] stack has {stack.shape[0]} entries, expected {count}")
            k = _coerce_k(stack[i], root, description=f"K[{i}]")
        else:
            k = _coerce_k(k_value, root, description=f"K[{i}]")
        intrinsic_space = str(frame_data.get(
            "intrinsics_space",
            frame_data.get("K_space", global_intrinsic_space),
        ))
        sky_value = frame_data.get(
            "sky_mask", frame_data.get("sky", sky_values[i]))
        valid_value = frame_data.get(
            "valid_mask", frame_data.get("valid", valid_values[i]))
        sky_path = _resolve_mask_value(
            sky_value, root, description=f"sky_masks[{i}]")
        valid_path = _resolve_mask_value(
            valid_value, root, description=f"valid_masks[{i}]")
        frame_mask_space = str(frame_data.get("mask_space", legacy_mask_space))
        sky_mask_space = str(frame_data.get(
            "sky_mask_space", global_sky_mask_space
            if "mask_space" not in frame_data else frame_mask_space))
        valid_mask_space = str(frame_data.get(
            "valid_mask_space", global_valid_mask_space
            if "mask_space" not in frame_data else frame_mask_space))
        frame_id = int(frame_data.get(
            "id", frame_data.get("frame_id", frame_ids[i])))
        records.append(FrameRecord(
            frame_id,
            image_path,
            k,
            sky_path,
            valid_path,
            intrinsic_space,
            sky_mask_space,
            valid_mask_space,
        ))
    return GenericSequence(
        scene, tuple(records), manifest_path.resolve(), root, dict(payload))


def load_sequence(path: str | Path) -> GenericSequence:
    """Read a JSON manifest, a frames directory, or a plain image directory."""
    source = Path(path).expanduser()
    payload, base = _manifest_payload(source)
    if source.is_file():
        manifest_path = source
    else:
        candidates = (
            source / "manifest.json",
            source / "sequence.json",
            source / "frames.txt",
        )
        manifest_path = next(
            (candidate for candidate in candidates if candidate.is_file()), source)
    return _parse_payload(payload, base, manifest_path.resolve())


def _image_geometry(
    paths: Sequence[Path],
    output_hw: tuple[int, int],
    mode: str,
) -> list[ImageTransform]:
    if mode not in {"crop", "pad"}:
        raise ValueError(f"mode must be 'crop' or 'pad', got {mode!r}")
    target = 518
    original: list[tuple[int, int]] = []
    resized: list[tuple[int, int]] = []
    crops: list[tuple[int, int]] = []
    for path in paths:
        with Image.open(path) as image:
            width, height = image.size
        original.append((height, width))
        if mode == "crop":
            new_width = target
            new_height = round(height * (new_width / width) / 14) * 14
            crop_y = max((new_height - target) // 2, 0)
            resized.append((new_height, new_width))
            crops.append((0, crop_y))
        else:
            if width >= height:
                new_width = target
                new_height = round(height * (new_width / width) / 14) * 14
            else:
                new_height = target
                new_width = round(width * (new_height / height) / 14) * 14
            resized.append((new_height, new_width))
            crops.append((0, 0))
    out_h, out_w = output_hw
    transforms = []
    for (orig_h, orig_w), (res_h, res_w), crop in zip(original, resized, crops):
        visible_h = target if mode == "crop" and crop[1] else res_h
        visible_w = target if mode == "pad" and res_w > target else res_w
        pad_x = max((out_w - visible_w) // 2, 0)
        pad_y = max((out_h - visible_h) // 2, 0)
        if visible_h > out_h or visible_w > out_w:
            raise ValueError(
                f"preprocessor output {output_hw} is smaller than image geometry "
                f"{(visible_h, visible_w)}")
        transforms.append(ImageTransform(
            (orig_h, orig_w),
            (res_h, res_w),
            crop,
            (pad_x, pad_y),
            (res_w / orig_w, res_h / orig_h),
            output_hw,
        ))
    return transforms


def _read_mask(path: Path) -> np.ndarray:
    if path.suffix.lower() in {".npy", ".npz"}:
        value = _load_array_file(path)
    elif path.suffix.lower() in _IMAGE_SUFFIXES:
        with Image.open(path) as image:
            value = np.asarray(image.convert("L"))
    else:
        raise ValueError(f"unsupported mask suffix {path.suffix!r}: {path}")
    array = np.asarray(value)
    while array.ndim > 2 and (array.shape[0] == 1 or array.shape[-1] == 1):
        array = array[0] if array.shape[0] == 1 else array[..., 0]
    if array.ndim != 2:
        raise ValueError(f"mask must be 2D, got {array.shape}: {path}")
    if array.dtype == np.bool_:
        return np.ascontiguousarray(array)
    return np.ascontiguousarray(array != 0)


def _warp_mask(
    mask: np.ndarray,
    transform: ImageTransform,
    *,
    fill: bool,
) -> torch.Tensor:
    if tuple(mask.shape) != transform.original_hw:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} does not match image shape "
            f"{transform.original_hw}")
    source = torch.from_numpy(mask.astype(np.float32, copy=False))[None, None]
    resized = F.interpolate(
        source, size=transform.resized_hw, mode="nearest")[0, 0] > 0.5
    crop_x, crop_y = transform.crop_xy
    visible_h = (
        transform.output_hw[0] if crop_y > 0 else transform.resized_hw[0])
    visible_w = (
        transform.output_hw[1] if crop_x > 0 else transform.resized_hw[1])
    out = resized[crop_y:crop_y + visible_h, crop_x:crop_x + visible_w]
    if out.shape[0] > transform.output_hw[0] or out.shape[1] > transform.output_hw[1]:
        out = out[:transform.output_hw[0], :transform.output_hw[1]]
    canvas = torch.full(transform.output_hw, bool(fill), dtype=torch.bool)
    pad_x, pad_y = transform.pad_xy
    height, width = out.shape
    canvas[pad_y:pad_y + height, pad_x:pad_x + width] = out
    return canvas


def _default_preprocess(paths: Sequence[str], *, mode: str) -> torch.Tensor:
    from ..online.vggt import load_and_preprocess_images
    return load_and_preprocess_images(list(paths), mode=mode)


def load_window(
    sequence: GenericSequence,
    device: torch.device | str,
    *,
    index: int = 0,
    mode: str = "crop",
    preprocess_fn: Callable[..., torch.Tensor] | None = None,
) -> FrameWindow:
    """Load one sequence slice into the common online input contract."""
    preprocess = preprocess_fn or _default_preprocess
    paths = [str(path) for path in sequence.image_paths]
    try:
        images = preprocess(paths, mode=mode)
    except TypeError:
        images = preprocess(paths)
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(
            f"preprocess_fn must return [F,3,H,W], got "
            f"{getattr(images, 'shape', None)}")
    if images.shape[0] != len(sequence.frames):
        raise ValueError(
            f"preprocess_fn returned {images.shape[0]} frames, "
            f"expected {len(sequence.frames)}")
    output_hw = (int(images.shape[-2]), int(images.shape[-1]))
    transforms = _image_geometry(sequence.image_paths, output_hw, mode)

    intrinsics = []
    skies = []
    valids = []
    for frame, transform in zip(sequence.frames, transforms):
        if frame.intrinsic_space == "original":
            intrinsic = transform.matrix() @ frame.intrinsic
        else:
            intrinsic = frame.intrinsic.copy()
        intrinsics.append(intrinsic)

        if frame.sky_mask_path is None:
            sky = torch.zeros(output_hw, dtype=torch.bool)
        elif frame.sky_mask_space == "model":
            value = _read_mask(frame.sky_mask_path)
            if tuple(value.shape) != output_hw:
                raise ValueError(
                    f"model-space sky mask shape {value.shape} != {output_hw}")
            sky = torch.from_numpy(value)
        else:
            sky = _warp_mask(
                _read_mask(frame.sky_mask_path), transform, fill=False)

        if frame.valid_mask_path is None:
            valid = _warp_mask(
                np.ones(transform.original_hw, dtype=np.bool_),
                transform,
                fill=False,
            )
        elif frame.valid_mask_space == "model":
            value = _read_mask(frame.valid_mask_path)
            if tuple(value.shape) != output_hw:
                raise ValueError(
                    f"model-space valid mask shape {value.shape} != {output_hw}")
            valid = torch.from_numpy(value)
        else:
            valid = _warp_mask(
                _read_mask(frame.valid_mask_path), transform, fill=False)
        skies.append(sky)
        valids.append(valid)

    sky_mask = torch.stack(skies)
    valid_mask = torch.stack(valids)
    device = torch.device(device)
    return FrameWindow(
        index=index,
        scene=sequence.scene,
        frame_ids=sequence.frame_ids,
        images=images.to(device),
        intrinsics=torch.from_numpy(np.stack(intrinsics)).float().to(device),
        exclude_mask=(sky_mask | ~valid_mask).to(device),
        path=sequence.manifest_path,
        metadata={
            "image_paths": sequence.image_paths,
            "transforms": tuple(transforms),
            "mode": mode,
        },
    )


def build_windows(
    sequence: GenericSequence | str | Path,
    *,
    window: int | None = None,
    overlap: int = 0,
    mode: str = "crop",
    preprocess_fn: Callable[..., torch.Tensor] | None = None,
) -> tuple[WindowSource, ...]:
    """Create lazy, ordered window descriptors for a generic sequence."""
    if not isinstance(sequence, GenericSequence):
        sequence = load_sequence(sequence)
    windows = tuple(sequence.iter_windows(window, overlap))
    return tuple(
        WindowSource(
            index=index,
            scene=item.scene,
            frame_ids=item.frame_ids,
            path=item.manifest_path,
            load_fn=partial(
                load_window,
                item,
                index=index,
                mode=mode,
                preprocess_fn=preprocess_fn,
            ),
            metadata={
                "image_paths": item.image_paths,
                "mode": mode,
                "manifest": str(item.manifest_path),
            },
        )
        for index, item in enumerate(windows)
    )


def write_derived_manifest(
    sequence: GenericSequence,
    output: str | Path,
    *,
    sky_masks: Sequence[str | Path],
    sky_mask_space: str = "original",
    provenance: Mapping[str, Any] | None = None,
) -> Path:
    """Publish a manifest that preserves ``sequence`` and binds new sky masks.

    The output may live outside the source directory. Its root and all generated
    mask paths are therefore materialized as absolute paths before the manifest
    is atomically replaced.
    """
    if sky_mask_space not in _VALID_SPACES:
        raise ValueError(
            f"sky_mask_space must be one of {_VALID_SPACES}, got "
            f"{sky_mask_space!r}")
    if len(sky_masks) != len(sequence.frames):
        raise ValueError(
            f"sky_masks has {len(sky_masks)} entries, expected "
            f"{len(sequence.frames)}")

    resolved_masks = []
    for index, value in enumerate(sky_masks):
        mask_path = Path(value).expanduser().resolve()
        if not mask_path.is_file():
            raise FileNotFoundError(
                f"sky mask for frame {index} does not exist: {mask_path}")
        resolved_masks.append(str(mask_path))

    payload = copy.deepcopy(dict(sequence.metadata))
    payload["root"] = str(sequence.root.resolve())
    payload["scene"] = sequence.scene
    payload["frame_ids"] = list(sequence.frame_ids)

    raw_frames = payload.get("frames")
    if raw_frames is not None:
        if not isinstance(raw_frames, list) or len(raw_frames) != len(sequence.frames):
            raise ValueError("source frames no longer match the loaded sequence")
        derived_frames = []
        for frame, raw, mask_path in zip(
            sequence.frames, raw_frames, resolved_masks
        ):
            if isinstance(raw, Mapping):
                item = copy.deepcopy(dict(raw))
            elif isinstance(raw, (str, Path)):
                item = {"image": str(raw)}
            else:
                raise ValueError("source frame must be an object or path")
            if "id" not in item and "frame_id" not in item:
                item["frame_id"] = int(frame.frame_id)
            item["sky_mask"] = mask_path
            item["sky_mask_space"] = sky_mask_space
            derived_frames.append(item)
        payload["frames"] = derived_frames
        payload.pop("sky_masks", None)
        payload.pop("sky_mask", None)
    else:
        payload["sky_masks"] = resolved_masks
        payload.pop("sky_mask", None)
        payload["sky_mask_space"] = sky_mask_space

    if provenance is not None:
        payload["sam3_cache"] = copy.deepcopy(dict(provenance))

    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(
        output_path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(temporary, output_path)
    return output_path


__all__ = [
    "FrameRecord",
    "GenericSequence",
    "ImageTransform",
    "build_windows",
    "load_sequence",
    "load_window",
    "write_derived_manifest",
]

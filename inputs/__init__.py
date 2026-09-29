"""Dataset-independent input contract for AdaVGGT.

Dataset adapters expose lightweight :class:`WindowSource` objects.  Loading a
source produces a validated :class:`FrameWindow`, so the online runner can
decide whether to resume a window before decoding images or allocating GPU
memory.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import torch


def _normalize_frame_ids(values: Sequence[int]) -> tuple[int, ...]:
    frame_ids = tuple(int(value) for value in values)
    if not frame_ids:
        raise ValueError("a frame window must contain at least one frame")
    return frame_ids


@dataclass(frozen=True)
class FrameWindow:
    """One loaded temporal window consumed by online adaptation."""

    index: int
    scene: str
    frame_ids: tuple[int, ...]
    images: torch.Tensor
    intrinsics: torch.Tensor
    exclude_mask: torch.Tensor
    path: Path | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        index = int(self.index)
        if index < 0:
            raise ValueError(f"window index must be non-negative, got {index}")
        scene = str(self.scene)
        if not scene:
            raise ValueError("window scene cannot be empty")
        frame_ids = _normalize_frame_ids(self.frame_ids)
        frame_count = len(frame_ids)

        if not isinstance(self.images, torch.Tensor) or self.images.ndim != 4:
            raise ValueError(
                f"images must be a tensor with shape [F,3,H,W], got "
                f"{getattr(self.images, 'shape', None)}"
            )
        if self.images.shape[0] != frame_count or self.images.shape[1] != 3:
            raise ValueError(
                f"images shape {tuple(self.images.shape)} does not match "
                f"{frame_count} RGB frames"
            )
        expected_k = (frame_count, 3, 3)
        if (not isinstance(self.intrinsics, torch.Tensor)
                or tuple(self.intrinsics.shape) != expected_k):
            raise ValueError(
                f"intrinsics must have shape {expected_k}, got "
                f"{getattr(self.intrinsics, 'shape', None)}"
            )
        expected_mask = (
            frame_count, int(self.images.shape[-2]), int(self.images.shape[-1]))
        if (not isinstance(self.exclude_mask, torch.Tensor)
                or tuple(self.exclude_mask.shape) != expected_mask):
            raise ValueError(
                f"exclude_mask must have shape {expected_mask}, got "
                f"{getattr(self.exclude_mask, 'shape', None)}"
            )
        if self.exclude_mask.dtype != torch.bool:
            raise TypeError(
                f"exclude_mask must be bool, got {self.exclude_mask.dtype}")
        devices = {
            self.images.device, self.intrinsics.device, self.exclude_mask.device}
        if len(devices) != 1:
            raise ValueError(
                "images, intrinsics, and exclude_mask must be on one device")

        object.__setattr__(self, "index", index)
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "frame_ids", frame_ids)
        if self.path is not None:
            object.__setattr__(self, "path", Path(self.path))

    @property
    def image_hw(self) -> tuple[int, int]:
        return int(self.images.shape[-2]), int(self.images.shape[-1])

    def to(self, device: torch.device | str) -> "FrameWindow":
        """Move the model inputs while preserving source metadata."""
        device = torch.device(device)
        return FrameWindow(
            index=self.index,
            scene=self.scene,
            frame_ids=self.frame_ids,
            images=self.images.to(device),
            intrinsics=self.intrinsics.to(device),
            exclude_mask=self.exclude_mask.to(device),
            path=self.path,
            metadata=self.metadata,
        )


WindowLoader = Callable[[torch.device], FrameWindow]


@dataclass(frozen=True)
class WindowSource:
    """Lightweight descriptor whose tensors are loaded only on demand."""

    index: int
    scene: str
    frame_ids: tuple[int, ...]
    path: Path | None
    load_fn: WindowLoader = field(repr=False, compare=False)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        index = int(self.index)
        if index < 0:
            raise ValueError(f"window index must be non-negative, got {index}")
        scene = str(self.scene)
        if not scene:
            raise ValueError("window scene cannot be empty")
        if not callable(self.load_fn):
            raise TypeError("load_fn must be callable")
        object.__setattr__(self, "index", index)
        object.__setattr__(self, "scene", scene)
        object.__setattr__(self, "frame_ids", _normalize_frame_ids(self.frame_ids))
        if self.path is not None:
            object.__setattr__(self, "path", Path(self.path))

    def load(self, device: torch.device | str) -> FrameWindow:
        """Load and verify that the result still describes this source."""
        result = self.load_fn(torch.device(device))
        if not isinstance(result, FrameWindow):
            raise TypeError(
                f"window loader returned {type(result).__name__}, expected FrameWindow")
        identity = (result.index, result.scene, result.frame_ids)
        expected = (self.index, self.scene, self.frame_ids)
        if identity != expected:
            raise ValueError(
                f"window loader changed source identity: {identity!r} != {expected!r}")
        return result


__all__ = ["FrameWindow", "WindowLoader", "WindowSource"]

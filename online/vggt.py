"""Thin online-model bridge to the host VGGT package.

AdaVGGT owns adaptation logic, but not a private VGGT source copy. The model,
image preprocessing, and pose decoder come from the host VGGT repository.
VGGT-Long remains an independent backend used only for loop caches.
"""
from __future__ import annotations

import importlib
import os
import sys
from functools import lru_cache
from pathlib import Path
from importlib.machinery import ModuleSpec
from types import ModuleType
from typing import Any


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ROOT = _PACKAGE_ROOT.parent
_REQUIRED = (
    "vggt/models/vggt.py",
    "vggt/utils/load_fn.py",
    "vggt/utils/pose_enc.py",
)


def source_root() -> Path:
    configured = os.environ.get("ADAVGGT_VGGT_ROOT")
    root = Path(configured).expanduser() if configured else _DEFAULT_ROOT
    root = root.resolve()
    missing = [name for name in _REQUIRED if not (root / name).is_file()]
    if missing:
        raise ImportError(
            "AdaVGGT requires the host VGGT package under "
            f"{_DEFAULT_ROOT}; missing {', '.join(missing)}. Set "
            "ADAVGGT_VGGT_ROOT to the repository root if it lives elsewhere."
        )
    return root


def _module_file(module: ModuleType | None) -> Path | None:
    value = getattr(module, "__file__", None)
    return None if value is None else Path(value).resolve()


def _prepare_vggt_namespace(package_root: Path) -> None:
    loaded = _module_file(sys.modules.get("vggt.models.vggt"))
    if loaded is not None:
        try:
            loaded.relative_to(package_root)
            return
        except ValueError:
            pass
    for name in list(sys.modules):
        if name == "vggt" or name.startswith("vggt."):
            del sys.modules[name]

    # Install an explicit namespace rooted at the selected checkout so an
    # already-imported VGGT-Long snapshot cannot silently win resolution.
    package = ModuleType("vggt")
    package.__path__ = [str(package_root)]
    package.__package__ = "vggt"
    spec = ModuleSpec("vggt", loader=None, is_package=True)
    spec.submodule_search_locations = [str(package_root)]
    package.__spec__ = spec
    sys.modules["vggt"] = package


def _import(name: str, package_root: Path) -> ModuleType:
    module = importlib.import_module(name)
    loaded = _module_file(module)
    if loaded is None:
        raise ImportError(f"VGGT module {name!r} has no source file")
    try:
        loaded.relative_to(package_root)
    except ValueError as error:
        raise ImportError(
            f"VGGT module {name!r} resolved outside {package_root}: {loaded}"
        ) from error
    return module


@lru_cache(maxsize=1)
def load_backend() -> dict[str, Any]:
    root = source_root()
    package_root = root / "vggt"
    _prepare_vggt_namespace(package_root)
    import_root = str(root)
    saved_path = list(sys.path)
    sys.path[:] = [import_root] + [entry for entry in sys.path if entry != import_root]
    importlib.invalidate_caches()
    try:
        model = _import("vggt.models.vggt", package_root)
        loading = _import("vggt.utils.load_fn", package_root)
        pose = _import("vggt.utils.pose_enc", package_root)
    except Exception as error:
        raise ImportError(
            f"failed to import host VGGT from {root}: {type(error).__name__}: {error}"
        ) from error
    finally:
        sys.path[:] = saved_path
    return {
        "root": root,
        "VGGT": getattr(model, "VGGT"),
        "load_and_preprocess_images": getattr(
            loading, "load_and_preprocess_images"),
        "pose_encoding_to_extri_intri": getattr(
            pose, "pose_encoding_to_extri_intri"),
    }


def create_vggt(*, enable_point: bool = False, enable_track: bool = False):
    """Construct upstream VGGT and discard heads unused by online adaptation."""
    model = load_backend()["VGGT"]()
    if not enable_point:
        model.point_head = None
    if not enable_track:
        model.track_head = None
    return model


def load_and_preprocess_images(*args, **kwargs):
    return load_backend()["load_and_preprocess_images"](*args, **kwargs)


def pose_encoding_to_extri_intri(*args, **kwargs):
    return load_backend()["pose_encoding_to_extri_intri"](*args, **kwargs)


__all__ = [
    "create_vggt", "load_and_preprocess_images", "load_backend",
    "pose_encoding_to_extri_intri", "source_root",
]

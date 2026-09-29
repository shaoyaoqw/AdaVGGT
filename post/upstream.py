"""Thin import bridge for the vendored VGGT-Align runtime."""
from __future__ import annotations

import importlib
import os
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType


_PACKAGE_ROOT = Path(__file__).resolve().parents[1]
_DEFAULT_ROOT = _PACKAGE_ROOT / "third_party" / "vggt_align"
_REQUIRED = (
    "scale_prior.py",
    "loop_utils/sim3utils.py",
    "loop_utils/sim3loop.py",
    "fastloop/solve_python.py",
)


def _backend_root() -> Path:
    """Return and validate the pinned VGGT-Align checkout."""
    configured = os.environ.get("ADAVGGT_VGGT_ALIGN_ROOT")
    root = Path(configured).expanduser() if configured else _DEFAULT_ROOT
    root = root.resolve()
    missing = [name for name in _REQUIRED if not (root / name).is_file()]
    if missing:
        raise ImportError(
            "AdaVGGT requires the vendored VGGT-Align runtime at "
            f"{_DEFAULT_ROOT}. Missing: {', '.join(missing)}. "
            "Run `python AdaVGGT/third_party/verify.py`, "
            "or set ADAVGGT_VGGT_ALIGN_ROOT to a checkout containing "
            "scale_prior.py, loop_utils/, and fastloop/."
        )
    return root


def _module_file(module: ModuleType | None) -> Path | None:
    value = getattr(module, "__file__", None)
    return None if value is None else Path(value).resolve()


def _purge_foreign_package(name: str, root: Path) -> None:
    """Remove an already-imported top-level package from another tree."""
    existing = sys.modules.get(name)
    loaded = _module_file(existing)
    if existing is None:
        return
    if loaded is not None:
        try:
            loaded.relative_to(root)
            return
        except ValueError:
            pass
    for key in list(sys.modules):
        if key == name or key.startswith(name + "."):
            del sys.modules[key]


def _import_from_root(name: str, root: Path) -> ModuleType:
    """Import one upstream module and reject a same-named foreign module."""
    _purge_foreign_package(name.partition(".")[0], root)

    root_text = str(root)
    # Preserve the caller's path exactly, while making this checkout win over
    # any vggt-long or system package with the same top-level module name.
    saved_path = list(sys.path)
    sys.path[:] = [root_text] + [entry for entry in sys.path if entry != root_text]
    try:
        try:
            module = importlib.import_module(name)
        except Exception as error:
            raise ImportError(
                f"failed to import VGGT-Align module {name!r} from {root}: "
                f"{type(error).__name__}: {error}"
            ) from error
    finally:
        sys.path[:] = saved_path

    loaded = _module_file(module)
    if loaded is not None:
        try:
            loaded.relative_to(root)
        except ValueError as error:
            raise ImportError(
                f"VGGT-Align module {name!r} resolved outside {root}: {loaded}"
            ) from error
    return module


@lru_cache(maxsize=1)
def load_backend() -> dict[str, object]:
    """Load the exact upstream symbols used by post-processing."""
    root = _backend_root()
    scale = _import_from_root("scale_prior", root)
    sim3utils = _import_from_root("loop_utils.sim3utils", root)
    _purge_foreign_package("fastloop", root)
    sim3loop = _import_from_root("loop_utils.sim3loop", root)
    return {
        "root": root,
        "ScalePriorConfig": getattr(scale, "ScalePriorConfig"),
        "ScalePriorEstimator": getattr(scale, "ScalePriorEstimator"),
        "weighted_align_point_maps": getattr(sim3utils, "weighted_align_point_maps"),
        "accumulate_sim3_transforms": getattr(sim3utils, "accumulate_sim3_transforms"),
        "process_loop_list": getattr(sim3utils, "process_loop_list"),
        "compute_sim3_ab": getattr(sim3utils, "compute_sim3_ab"),
        "Sim3LoopOptimizer": getattr(sim3loop, "Sim3LoopOptimizer"),
    }


def __getattr__(name: str):
    """Expose backend symbols lazily, keeping CLI/help imports lightweight."""
    if name in {
        "ScalePriorConfig", "ScalePriorEstimator", "weighted_align_point_maps",
        "process_loop_list", "compute_sim3_ab", "Sim3LoopOptimizer",
        "accumulate_sim3_transforms",
    }:
        return load_backend()[name]
    raise AttributeError(name)


__all__ = [
    "ScalePriorConfig", "ScalePriorEstimator", "Sim3LoopOptimizer",
    "compute_sim3_ab", "load_backend", "process_loop_list",
    "weighted_align_point_maps", "accumulate_sim3_transforms",
]

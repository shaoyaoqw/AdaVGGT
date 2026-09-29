from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from AdaVGGT.pre.loop_cache import _validate_loop_prediction, chunk_ranges
from AdaVGGT.pre.sam3_cache import (
    _model_hw,
    generate_kitti_cache,
    kitti_cache_path,
)


def _loop_payload(path: Path, ranges=((0, 2), (5, 7))) -> None:
    frames = sum(stop - start for start, stop in ranges)
    payload = {
        "world_points": np.zeros((frames, 3, 4, 3), dtype=np.float32),
        "world_points_conf": np.ones((frames, 3, 4), dtype=np.float32),
        "mask": np.ones((frames, 3, 4), dtype=np.bool_),
        "frame_ranges": [list(item) for item in ranges],
    }
    np.save(path, payload, allow_pickle=True)



def test_third_party_runtime_sources_are_vendored() -> None:
    root = Path(__file__).resolve().parents[1] / "third_party"
    required = {
        "sam3": ("sam3/model_builder.py", "sam3/assets/bpe_simple_vocab_16e6.txt.gz"),
        "vggt_long": ("LoopModels/LoopModel.py", "base_models/base_model.py",
                      "loop_utils/sim3utils.py", "configs/kitti.yaml"),
        "vggt_align": ("scale_prior.py", "loop_utils/sim3utils.py",
                       "loop_utils/sim3loop.py", "fastloop/solve_python.py"),
    }
    for name, paths in required.items():
        backend = root / name
        assert backend.is_dir() and not backend.is_symlink()
        assert all((backend / path).is_file() for path in paths)

def test_loop_payload_validator_rejects_wrong_frame_ranges(tmp_path: Path) -> None:
    path = tmp_path / "loop_0_2_5_7.npy"
    _loop_payload(path)
    assert _validate_loop_prediction(path, ((0, 2), (5, 7))) is None
    error = _validate_loop_prediction(path, ((0, 2), (6, 8)))
    assert error is not None and "frame_ranges" in error


def test_loop_chunk_ranges_cover_short_sequences() -> None:
    assert chunk_ranges(0, 60, 30) == []
    assert chunk_ranges(20, 60, 30) == [(0, 20)]
    assert chunk_ranges(61, 60, 30) == [(0, 60), (30, 61)]


def test_complete_sam_cache_needs_no_checkpoint(tmp_path: Path) -> None:
    kitti = tmp_path / "kitti"
    image_dir = kitti / "dataset" / "sequences" / "00" / "image_2"
    image_dir.mkdir(parents=True)
    image = image_dir / "000000.png"
    Image.new("RGB", (10, 4), "blue").save(image)
    cache = tmp_path / "sky"
    cache.mkdir()
    shape = _model_hw(image)
    np.save(kitti_cache_path(cache, "00", 0, shape),
            np.zeros(shape, dtype=np.bool_))

    result = generate_kitti_cache(
        kitti, cache, sequences=("00",), checkpoint_path=None)

    assert result["generated"] == 0
    assert result["pending"] == 0
    provenance = json.loads((cache / "provenance.json").read_text())
    assert provenance["checkpoint"] is None
    assert provenance["text_prompt"] == "sky"
    assert provenance["original_size_order"] == "wh"

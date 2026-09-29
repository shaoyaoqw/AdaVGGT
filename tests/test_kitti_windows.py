from __future__ import annotations

import json
from pathlib import Path

import pytest

from AdaVGGT.pre.kitti_windows import build_manifests, window_ranges


def _fake_kitti(root: Path, sequence: str, frame_count: int,
                pose_count: int | None = None) -> None:
    images = root / "dataset" / "sequences" / sequence / "image_2"
    images.mkdir(parents=True)
    for frame_id in range(frame_count):
        (images / f"{frame_id:06d}.png").write_bytes(b"png")
    poses = root / "dataset" / "poses"
    poses.mkdir(parents=True)
    count = frame_count if pose_count is None else pose_count
    (poses / f"{sequence}.txt").write_text("pose\n" * count)


def test_window_ranges_match_w60_o30_tail_contract() -> None:
    assert window_ranges(60) == ((0, 60),)
    assert window_ranges(61) == ((0, 60), (30, 61))
    assert window_ranges(91) == ((0, 60), (30, 90), (60, 91))


def test_build_manifests_preserves_historical_schema(tmp_path: Path) -> None:
    kitti = tmp_path / "kitti"
    output = tmp_path / "windows"
    _fake_kitti(kitti, "00", 5)

    result = build_manifests(
        kitti, output, ("0",), window=3, overlap=1)

    assert result["complete"] is True
    assert result["rows"][0]["chunks"] == 2
    first = output / "kitti_odometry_00_0"
    second = output / "kitti_odometry_00_1"
    first_metadata = json.loads((first / "metadata.json").read_text())
    second_metadata = json.loads((second / "metadata.json").read_text())
    assert first_metadata == {
        "dataset": "kitti_odometry",
        "scene": "00",
        "scene_id": "kitti_odometry_00",
        "chunk_index": 0,
        "num_selected": 3,
        "selected_indices": [0, 1, 2],
        "mean_sharpness": 0.0,
        "min_sharpness": 0.0,
        "interval_motions": [0.0, 0.0, 0.0],
        "mean_interval_motion": 0.0,
        "motion_step_used": 0.0,
        "chunk_overlap": 1,
        "motion_mode": "none",
        "frame_sharpness": [0.0, 0.0, 0.0],
    }
    assert second_metadata["selected_indices"] == [2, 3, 4]
    assert (first / "frames.txt").read_text().splitlines() == [
        str((kitti / "dataset" / "sequences" / "00" / "image_2" /
             f"{frame_id:06d}.png").resolve())
        for frame_id in range(3)
    ]


def test_build_manifests_rejects_image_pose_mismatch(tmp_path: Path) -> None:
    kitti = tmp_path / "kitti"
    _fake_kitti(kitti, "02", 3, pose_count=2)
    with pytest.raises(RuntimeError, match="image/pose count mismatch"):
        build_manifests(kitti, tmp_path / "windows", ("02",))

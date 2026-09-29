from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from AdaVGGT.inputs import FrameWindow, WindowSource
from AdaVGGT.inputs.generic import build_windows, load_sequence
from AdaVGGT.inputs.kitti import discover_windows


class InputContractTest(unittest.TestCase):
    def test_window_source_is_lazy_and_checks_identity(self) -> None:
        calls = []

        def load(device: torch.device) -> FrameWindow:
            calls.append(device)
            return FrameWindow(
                index=2,
                scene="scene",
                frame_ids=(10, 11),
                images=torch.zeros(2, 3, 4, 5, device=device),
                intrinsics=torch.eye(3, device=device).repeat(2, 1, 1),
                exclude_mask=torch.zeros(2, 4, 5, dtype=torch.bool, device=device),
            )

        source = WindowSource(2, "scene", (10, 11), None, load)
        self.assertEqual(calls, [])
        window = source.load("cpu")
        self.assertEqual(calls, [torch.device("cpu")])
        self.assertEqual(window.image_hw, (4, 5))

    def test_frame_window_rejects_misaligned_tensors(self) -> None:
        with self.assertRaisesRegex(ValueError, "intrinsics"):
            FrameWindow(
                index=0,
                scene="scene",
                frame_ids=(0, 1),
                images=torch.zeros(2, 3, 4, 5),
                intrinsics=torch.eye(3)[None],
                exclude_mask=torch.zeros(2, 4, 5, dtype=torch.bool),
            )


class GenericInputTest(unittest.TestCase):
    def test_geometry_intrinsics_padding_and_lazy_loading(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            Image.new("RGB", (20, 10), "red").save(root / "wide.png")
            Image.new("RGB", (20, 20), "blue").save(root / "square.png")
            intrinsic = [[10.0, 0.0, 5.0], [0.0, 20.0, 4.0], [0.0, 0.0, 1.0]]
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "scene": "synthetic",
                "images": ["wide.png", "square.png"],
                "frame_ids": [7, 9],
                "K": intrinsic,
            }))

            calls = []

            def preprocess(paths, mode="crop"):
                calls.append((tuple(paths), mode))
                return torch.zeros(2, 3, 518, 518)

            sequence = load_sequence(manifest)
            sources = build_windows(sequence, preprocess_fn=preprocess)
            self.assertEqual(len(sources), 1)
            self.assertEqual(sources[0].frame_ids, (7, 9))
            self.assertEqual(calls, [])

            window = sources[0].load("cpu")
            self.assertEqual(len(calls), 1)
            expected_wide = torch.tensor([
                [259.0, 0.0, 129.5],
                [0.0, 504.0, 233.8],
                [0.0, 0.0, 1.0],
            ])
            self.assertTrue(torch.allclose(
                window.intrinsics[0], expected_wide, atol=1e-4))
            self.assertTrue(window.exclude_mask[0, :133].all())
            self.assertFalse(window.exclude_mask[0, 133:385].any())
            self.assertTrue(window.exclude_mask[0, 385:].all())
            self.assertFalse(window.exclude_mask[1].any())

    def test_window_ranges_preserve_source_frame_ids(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            images = []
            for index in range(5):
                name = f"{index}.png"
                Image.new("RGB", (14, 14), "white").save(root / name)
                images.append(name)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({
                "scene": "ranges",
                "images": images,
                "frame_ids": [10, 20, 30, 40, 50],
                "K": np.eye(3).tolist(),
            }))
            sources = build_windows(manifest, window=3, overlap=1)
            self.assertEqual(
                [source.frame_ids for source in sources],
                [(10, 20, 30), (30, 40, 50)],
            )
            self.assertEqual([source.index for source in sources], [0, 1])


class KittiInputTest(unittest.TestCase):
    def test_discovery_overlap_calibration_and_sky_cache(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            data_root = root / "chunks"
            kitti_root = root / "kitti"
            sky_cache = root / "sky"
            data_root.mkdir()
            sky_cache.mkdir()
            image_path = root / "frame.png"
            Image.new("RGB", (10, 4), "white").save(image_path)

            frame_sets = (tuple(range(31)), tuple(range(1, 32)))
            for index, frame_ids in enumerate(frame_sets):
                chunk = data_root / f"kitti_odometry_00_{index}"
                chunk.mkdir()
                (chunk / "metadata.json").write_text(json.dumps({
                    "scene": "00", "selected_indices": frame_ids,
                }))
                (chunk / "frames.txt").write_text(
                    "".join(f"{image_path}\n" for _ in frame_ids))

            calibration_dir = kitti_root / "dataset" / "sequences" / "00"
            calibration_dir.mkdir(parents=True)
            (calibration_dir / "calib.txt").write_text(
                "P2: 10 0 5 0 0 20 2 0 0 0 1 0\n")
            for frame_id in range(32):
                mask = np.zeros((8, 20), dtype=np.bool_)
                if frame_id == 0:
                    mask[0, 0] = True
                np.save(
                    sky_cache / f"kitti_00_f{frame_id:06d}_8x20_sky.npy",
                    mask,
                )

            calls = []

            def preprocess(paths):
                calls.append(tuple(paths))
                return torch.zeros(len(paths), 3, 8, 20)

            sources = discover_windows(
                data_root,
                "0",
                kitti_root=kitti_root,
                sky_cache=sky_cache,
                preprocess_fn=preprocess,
            )
            self.assertEqual([source.index for source in sources], [0, 1])
            self.assertEqual(sources[0].frame_ids[-30:], sources[1].frame_ids[:30])
            self.assertEqual(calls, [])

            window = sources[0].load("cpu")
            self.assertEqual(len(calls), 1)
            expected = torch.tensor([
                [20.0, 0.0, 10.0],
                [0.0, 40.0, 4.0],
                [0.0, 0.0, 1.0],
            ])
            self.assertTrue(torch.equal(window.intrinsics[0], expected))
            self.assertTrue(window.exclude_mask[0, 0, 0])
            self.assertEqual(int(window.exclude_mask.sum()), 1)


if __name__ == "__main__":
    unittest.main()

"""Regression checks for public entry points and optional diagnostics."""
from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from AdaVGGT.inputs import FrameWindow
from AdaVGGT.inputs.generic import load_sequence, load_window
from AdaVGGT.online import window as implementation
from AdaVGGT.online.lora import collect_specs, make_layout
from AdaVGGT.online.objective import ObjectiveResult


def test_preprocessor_typeerror_is_not_retried(tmp_path):
    from PIL import Image

    Image.new("RGB", (14, 14)).save(tmp_path / "frame.png")
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"images": ["frame.png"], "K": np.eye(3).tolist()}))
    sequence = load_sequence(manifest)
    calls = []

    def broken(paths, *, mode):
        calls.append(mode)
        raise TypeError("preprocessor failed internally")

    with pytest.raises(TypeError, match="failed internally"):
        load_window(sequence, "cpu", preprocess_fn=broken)
    assert calls == ["crop"]


class DepthHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, 1)

    def forward(self, tokens, images, patch_start, frames_chunk_size=None):
        depth = self.layer(images.mean(2).unsqueeze(-1)).exp()
        return depth, torch.ones_like(depth[..., 0])


class PoseHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, 9)

    def forward(self, tokens, num_iterations=4, detach_iterative_refinement=True):
        pose = self.layer(tokens[0])
        return [pose]


def test_optional_trace_preserves_adapter_updates(tmp_path, monkeypatch):
    def decode(depth, pose, hw, intrinsics):
        ext = torch.eye(4).expand(pose.shape[1], 4, 4).clone()
        ext[:, :3, 3] = pose[0, :, :3]
        return depth[0, ..., 0], ext, intrinsics

    def objective(images, depth, ext, intrinsics, pairs, sky, *args, **kwargs):
        return ObjectiveResult(depth.square().mean() + ext[:, :3, 3].square().mean(),
                               len(pairs), 1, 1., {})

    monkeypatch.setattr(implementation, "_decode", decode)
    monkeypatch.setattr(implementation, "objective", objective)
    results = []
    for diagnostics in [False, True]:
        torch.manual_seed(4)
        adapter = implementation.WindowAdapter.__new__(implementation.WindowAdapter)
        adapter.device = torch.device("cpu")
        adapter.rank, adapter.seed = 2, 0
        depth, pose = DepthHead(), PoseHead()
        for head in [depth, pose]:
            for parameter in head.parameters():
                parameter.requires_grad_(False)
        adapter.model = SimpleNamespace(depth_head=depth, camera_head=pose)
        adapter.depth_layout, adapter.depth_dim = make_layout(collect_specs(depth), 2)
        adapter.pose_layout, adapter.pose_dim = make_layout(collect_specs(pose), 2)
        images = torch.rand(2, 3, 4, 6)

        def frozen(images):
            batched = images[None]
            tokens = [batched.mean((2, 3, 4))[..., None]]
            with torch.no_grad():
                stock_depth, stock_conf = depth(tokens, batched, 0)
                stock_pose = pose(tokens)[-1]
            return batched, tokens, 0, stock_pose, stock_depth, stock_conf

        adapter._forward_frozen = frozen
        frame = FrameWindow(0, "test", (0, 1), images,
                            torch.eye(3).repeat(2, 1, 1),
                            torch.zeros(2, 4, 6, dtype=torch.bool))
        output = tmp_path / str(diagnostics)
        output.mkdir()
        dstate, pstate, summary = adapter.adapt(
            frame, None, None, 2, 3e-4, 3e-4, output, save_trace=diagnostics)
        assert ("trace" in summary) == diagnostics
        if diagnostics:
            assert len(summary["trace"]) == 2
        results.append((dstate.values.detach(), pstate.values.detach()))
    assert all(torch.equal(a, b) for a, b in zip(*results))


def test_alignment_backend_is_quiet_and_recovers_similarity(capsys):
    from AdaVGGT.post.upstream import load_backend

    backend = load_backend()
    target = np.random.default_rng(4).normal(size=(2, 4, 5, 3)).astype(np.float32)
    translation = np.array([.3, -.1, .2], dtype=np.float32)
    source = (target - translation) / 1.2
    confidence = np.ones(target.shape[:-1], dtype=np.float32)
    config = {"Model": {"using_sim3": True, "align_method": "numba",
                        "IRLS": {"delta": .1, "max_iters": 5, "tol": "1e-9"}}}
    scale, rotation, shift = backend["weighted_align_point_maps"](
        target, confidence, source, confidence, None, conf_threshold=0., config=config)
    np.testing.assert_allclose(scale, 1.2, atol=1e-5)
    np.testing.assert_allclose(rotation, np.eye(3), atol=1e-5)
    np.testing.assert_allclose(shift, translation, atol=1e-5)
    assert not capsys.readouterr().out


def test_stitch_diagnostics_do_not_change_trajectory(tmp_path, monkeypatch):
    import importlib
    stitch = importlib.import_module("AdaVGGT.post.stitch")

    class Prior:
        def __init__(self, config):
            self.chunk_heights = {}

        def estimate_chunk(self, index, *args):
            self.chunk_heights[index] = 1.

        def get_corrected_scale(self, index, scale, rotation, translation, points):
            return scale, translation, {"source": "ground", "s_ground": 1.}

    identity = (1., np.eye(3), np.zeros(3))
    monkeypatch.setattr(stitch.upstream, "load_backend", lambda: {
        "ScalePriorConfig": lambda **kwargs: kwargs,
        "ScalePriorEstimator": Prior,
        "weighted_align_point_maps": lambda *args, **kwargs: identity,
        "accumulate_sim3_transforms": lambda edges: [identity for _ in edges],
    })
    cache = tmp_path / "cache"
    cache.mkdir()
    gt = np.tile(np.eye(4), (3, 1, 1))
    gt[:, 0, 3] = np.arange(3)
    for chunk in range(2):
        np.save(cache / f"chunk_{chunk}.npy", {
            "world_points": np.ones((2, 2, 2, 3), dtype=np.float32),
            "world_points_conf": np.ones((2, 2, 2), dtype=np.float32),
            "extrinsic": gt[chunk:chunk + 2],
            "frame_ids": np.arange(chunk, chunk + 2),
        })
    gt_path = tmp_path / "gt.txt"
    np.savetxt(gt_path, gt[:, :3].reshape(3, 12))
    trajectories = []
    for diagnostics in [False, True]:
        output = tmp_path / str(diagnostics)
        summary = stitch.stitch(cache, output, "00", gt_path, overlap=1, diagnostics=diagnostics)
        assert summary["post_loop_metrics"]["ate_rmse_m"] < 1e-8
        assert (output / "edges.json").exists() == diagnostics
        assert (output / "loop_edges.json").exists() == diagnostics
        trajectories.append(np.loadtxt(output / "poses_aligned.txt"))
    np.testing.assert_array_equal(*trajectories)

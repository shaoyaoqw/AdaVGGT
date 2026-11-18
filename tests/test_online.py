from __future__ import annotations

import json

import pytest
import torch
from torch import nn

from AdaVGGT.inputs import FrameWindow, WindowSource
from AdaVGGT.online import runner
from AdaVGGT.online.lora import (
    AdamState,
    adam_step,
    call_pose,
    collect_specs,
    init_state,
    make_layout,
    restore,
    serialize,
    STATE_FORMAT,
)
from AdaVGGT.online.objective import directed_pairs, objective


def test_directed_pairs_preserve_stride_and_direction_order() -> None:
    assert directed_pairs(6, (1, 3, 5)) == [
        (0, 1), (1, 0), (1, 2), (2, 1), (2, 3), (3, 2),
        (3, 4), (4, 3), (4, 5), (5, 4),
        (0, 3), (3, 0), (1, 4), (4, 1), (2, 5), (5, 2),
        (0, 5), (5, 0),
    ]


def test_empty_objective_is_a_differentiable_zero() -> None:
    images = torch.zeros(2, 3, 4, 5)
    depths = torch.ones(2, 4, 5, requires_grad=True)
    extrinsics = torch.eye(4).repeat(2, 1, 1)
    intrinsics = torch.eye(3).repeat(2, 1, 1)
    excluded = torch.zeros(2, 4, 5, dtype=torch.bool)

    result = objective(
        images, depths, extrinsics, intrinsics, [], excluded,
        collect_automask=True)

    assert result.loss.item() == 0.0
    assert result.valid_pairs == 0
    assert result.valid_pixels == 0
    assert result.coverage == 0.0
    assert result.automasks == {}
    result.loss.backward()
    assert torch.equal(depths.grad, torch.zeros_like(depths))


def test_lora_initialization_adam_and_serialization_round_trip() -> None:
    head = nn.Sequential(nn.Linear(3, 2), nn.ReLU(), nn.Linear(2, 1))
    specs = collect_specs(head)
    layout, size = make_layout(specs, rank=2)
    first = init_state(layout, size, "depth", 2, torch.device("cpu"), seed=7)
    second = init_state(layout, size, "depth", 2, torch.device("cpu"), seed=7)
    assert torch.equal(first.values, second.values)
    for section in layout.values():
        start, stop = section["b"]
        assert torch.equal(first.values[start:stop], torch.zeros(stop - start))

    updated = adam_step(first, torch.ones_like(first.values), 3.0e-4)
    payload = serialize(
        updated, updated, layout, layout, rank=2, seed=7, frames=5)
    assert list(payload) == [
        "depth_parameters", "pose_parameters", "depth_adam", "pose_adam",
        "layout", "state_format", "lora_parameterization",
    ]
    assert payload["state_format"] == STATE_FORMAT
    assert set(payload["depth_adam"]) == {
        "first_moment", "second_moment", "step"}
    assert payload["layout"]["frames"] == 5
    assert payload["layout"]["attachment"] == "full_head_weight"
    assert payload["layout"]["depth"]["0"]["a"] == [0, 6]
    restored_depth, restored_pose = restore(
        payload, layout, layout, torch.device("cpu"))
    for restored in (restored_depth, restored_pose):
        assert torch.equal(restored.values, updated.values)
        assert torch.equal(restored.first, updated.first)
        assert torch.equal(restored.second, updated.second)
        assert restored.step == updated.step == 1
        assert restored.values.requires_grad


def _complete_window(path, state: AdamState) -> None:
    path.mkdir(parents=True)
    layout = {
        "layer": {
            "shape": (1, 1), "rank": 1, "rows": 1, "columns": 1,
            "a": (0, 1), "b": (1, 2),
        }
    }
    torch.save(
        serialize(state, state, layout, layout, 1, 0, frames=1),
        path / "state.pt",
    )
    (path / "postloop_raw.npy").write_bytes(b"raw")
    (path / "postloop_ttt.npy").write_bytes(b"ttt")
    (path / "summary.json").write_text(json.dumps({
        "schema": "adavgtt_chunk_v1", "complete": True, "frame_ids": [0],
    }))


def test_resume_restores_state_without_loading_window(tmp_path, monkeypatch) -> None:
    layout = {
        "layer": {
            "shape": (1, 1), "rank": 1, "rows": 1, "columns": 1,
            "a": (0, 1), "b": (1, 2),
        }
    }

    class FakeAdapter:
        depth_layout = layout
        pose_layout = layout

        def __init__(self, *args, **kwargs):
            pass

        def adapt(self, *args, **kwargs):
            raise AssertionError("completed windows must not be adapted")

    monkeypatch.setattr(runner, "WindowAdapter", FakeAdapter)
    state = AdamState(
        torch.zeros(2, requires_grad=True), torch.zeros(2), torch.zeros(2), 4)
    output_root = tmp_path / "output"
    _complete_window(output_root / "chunk_0000", state)

    loaded = False

    def load_fn(device):
        nonlocal loaded
        loaded = True
        raise AssertionError("completed windows must not be loaded")

    source = WindowSource(0, "scene", (0,), None, load_fn)
    result = runner.run_windows(
        [source], tmp_path / "unused.pt", output_root,
        sequence_name="scene", device="cpu")

    assert not loaded
    assert result["chunks"] == 1
    assert json.loads((output_root / "chunk_0000/summary.json").read_text())["complete"]


def test_runner_loads_on_demand_and_carries_state(tmp_path, monkeypatch) -> None:
    incoming = []

    class FakeAdapter:
        depth_layout = {}
        pose_layout = {}

        def __init__(self, *args, **kwargs):
            pass

        def adapt(self, window, depth_state, pose_state, steps,
                  depth_lr, pose_lr, output, *, save_trace=False):
            incoming.append((window.index, depth_state, pose_state))
            output.mkdir(parents=True, exist_ok=True)
            next_depth = object()
            next_pose = object()
            return next_depth, next_pose, {
                "schema": "adavgtt_chunk_v1", "complete": True,
                "frame_ids": list(window.frame_ids),
            }

    monkeypatch.setattr(runner, "WindowAdapter", FakeAdapter)
    load_order = []

    def source(index: int) -> WindowSource:
        def load_fn(device):
            load_order.append(index)
            return FrameWindow(
                index=index, scene="scene", frame_ids=(index,),
                images=torch.zeros(1, 3, 2, 3, device=device),
                intrinsics=torch.eye(3, device=device).unsqueeze(0),
                exclude_mask=torch.zeros(1, 2, 3, dtype=torch.bool, device=device),
            )

        return WindowSource(index, "scene", (index,), None, load_fn)

    result = runner.run_windows(
        [source(0), source(1)], tmp_path / "unused.pt", tmp_path / "output",
        sequence_name="scene", device="cpu", resume=False)

    assert load_order == [0, 1]
    assert incoming[0] == (0, None, None)
    assert incoming[1][0] == 1
    assert incoming[1][1] is not None
    assert incoming[1][2] is not None
    assert result["chunks"] == 2



def test_camera_lora_bridge_matches_host_forward_and_gradient() -> None:
    from torch.func import functional_call

    from AdaVGGT.online.vggt import load_backend
    from AdaVGGT.online.lora import overrides

    load_backend()
    from vggt.heads.camera_head import CameraHead

    torch.manual_seed(17)
    head = CameraHead(dim_in=32, trunk_depth=2, num_heads=4).eval()
    specs = collect_specs(head)
    layout, size = make_layout(specs, rank=2)
    values = torch.randn(size, requires_grad=True)
    actual_values = values.detach().clone().requires_grad_(True)
    aggregated = [torch.randn(2, 3, 7, 32, requires_grad=True)]
    actual_aggregated = [aggregated[0].detach().clone().requires_grad_(True)]

    expected = functional_call(
        head, overrides(head, values, layout), (aggregated,),
        {"num_iterations": 4, "detach_iterative_refinement": True},
        strict=False,
    )[-1]
    actual = call_pose(head, actual_aggregated, actual_values, layout)
    assert torch.equal(actual, expected)

    expected.square().sum().backward()
    actual.square().sum().backward()
    assert torch.equal(actual_values.grad, values.grad)
    assert torch.equal(actual_aggregated[0].grad, aggregated[0].grad)


def test_default_vggt_source_is_bundled(monkeypatch) -> None:
    from pathlib import Path
    from AdaVGGT.online.vggt import source_root

    monkeypatch.delenv("ADAVGGT_VGGT_ROOT", raising=False)
    assert source_root() == Path(__file__).resolve().parents[1] / "vggt"


@pytest.mark.parametrize("detach_feedback", [True, False])
def test_camera_refinement_preserves_all_delta_gradients(detach_feedback) -> None:
    from AdaVGGT.online.vggt import load_backend

    load_backend()
    from vggt.heads.camera_head import CameraHead

    torch.manual_seed(17)
    head = CameraHead(dim_in=32, trunk_depth=2, num_heads=4).eval()
    tokens = [torch.randn(1, 6, 7, 32)]
    deltas = []
    hook = head.pose_branch.register_forward_hook(
        lambda module, args, output: deltas.append(output))
    try:
        prediction = head(
            tokens, num_iterations=4,
            detach_iterative_refinement=detach_feedback)[-1]
    finally:
        hook.remove()

    # All four additive updates must contribute to the final pose loss.
    gradients = torch.autograd.grad(
        prediction[..., :7].square().mean(), deltas,
        retain_graph=True, allow_unused=True)
    assert len(gradients) == 4
    assert all(gradient is not None and bool(gradient.abs().any())
               for gradient in gradients)

    # Only the False mode should connect later deltas to earlier predictions.
    feedback = torch.autograd.grad(
        deltas[-1][..., :7].square().mean(), deltas[:-1], allow_unused=True)
    if detach_feedback:
        assert all(gradient is None for gradient in feedback)
        assert all(torch.equal(gradient, gradients[-1]) for gradient in gradients)
    else:
        assert all(gradient is not None and bool(gradient.abs().any())
                   for gradient in feedback)

    with torch.no_grad():
        other = head(
            tokens, num_iterations=4,
            detach_iterative_refinement=not detach_feedback)[-1]
    assert torch.equal(prediction.detach(), other)

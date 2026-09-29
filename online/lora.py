"""Direct A/B LoRA for the complete VGGT depth and camera heads."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Mapping, Sequence, Tuple

import torch
from torch import nn
from torch.func import functional_call


SUPPORTED = (nn.Linear, nn.Conv2d, nn.ConvTranspose2d)
STATE_FORMAT = "full_weight_lora_direct_ab_adam_carry_v3"
LORA_PARAMETERIZATION = "direct_ab"


@dataclass
class AdamState:
    values: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor
    step: int = 0


def collect_specs(head: nn.Module) -> Dict[str, Tuple[int, ...]]:
    """Collect modules in the same named-module order as the main result."""
    specs: Dict[str, Tuple[int, ...]] = {}
    for name, module in head.named_modules():
        if isinstance(module, SUPPORTED):
            shape = tuple(int(x) for x in module.weight.shape)
            if not name or len(shape) < 2:
                raise ValueError(f"invalid LoRA module {name!r}: {shape}")
            specs[name] = shape
    if not specs:
        raise ValueError(f"no supported weights in {type(head).__name__}")
    return specs


def make_layout(specs: Mapping[str, Tuple[int, ...]], rank: int) -> Tuple[Dict[str, dict], int]:
    if rank < 1:
        raise ValueError("LoRA rank must be positive")
    layout: Dict[str, dict] = {}
    offset = 0
    for name, shape in specs.items():
        rows = int(shape[0])
        columns = math.prod(shape[1:])
        a = rank * columns
        b = rows * rank
        layout[name] = {
            "shape": tuple(shape), "rank": int(rank), "rows": rows,
            "columns": columns, "a": (offset, offset + a),
            "b": (offset + a, offset + a + b),
        }
        offset += a + b
    return layout, offset


def _name_seed(namespace: str, name: str) -> int:
    return sum((i + 1) * ord(c) for i, c in enumerate(f"{namespace}.{name}"))


def init_state(layout: Mapping[str, dict], size: int, namespace: str,
               rank: int, device: torch.device, seed: int = 0) -> AdamState:
    """A~N(0,1/n), B=0; effective correction is exactly zero."""
    values = torch.zeros(size, device=device, dtype=torch.float32)
    for name, section in layout.items():
        a0, a1 = section["a"]
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(seed) * 1_000_003 + _name_seed(namespace, name))
        value = torch.randn(
            (int(section["rank"]), int(section["columns"])),
            generator=generator, dtype=torch.float32,
        ) / math.sqrt(float(section["columns"]))
        values[a0:a1] = value.reshape(-1).to(device)
    return AdamState(values.requires_grad_(True), torch.zeros_like(values),
                     torch.zeros_like(values), 0)


def _slice(values: torch.Tensor, bounds: Tuple[int, int]) -> torch.Tensor:
    return values[bounds[0]:bounds[1]]


def overrides(head: nn.Module, values: torch.Tensor,
              layout: Mapping[str, dict]) -> Dict[str, torch.Tensor]:
    modules = dict(head.named_modules())
    result: Dict[str, torch.Tensor] = {}
    for name, section in layout.items():
        module = modules.get(name)
        if not isinstance(module, SUPPORTED):
            raise ValueError(f"layout/module mismatch: {name}")
        rank = int(section["rank"])
        a = _slice(values, section["a"]).reshape(rank, int(section["columns"]))
        b = _slice(values, section["b"]).reshape(int(section["rows"]), rank)
        delta = (b @ a).reshape(tuple(section["shape"]))
        result[f"{name}.weight"] = module.weight.detach() + delta.to(module.weight.dtype)
    return result


def call_depth(head: nn.Module, aggregated: Sequence[torch.Tensor], images: torch.Tensor,
               patch_start_idx: int, values: torch.Tensor,
               layout: Mapping[str, dict]):
    return functional_call(
        head, overrides(head, values, layout),
        (list(aggregated), images, int(patch_start_idx)),
        {"frames_chunk_size": None}, strict=False,
    )


def call_pose(head: nn.Module, aggregated: Sequence[torch.Tensor], values: torch.Tensor,
              layout: Mapping[str, dict]):
    predictions = functional_call(
        head, overrides(head, values, layout), (list(aggregated),),
        {"num_iterations": 4, "detach_iterative_refinement": True},
        strict=False,
    )
    return predictions[-1]


def adam_step(state: AdamState, gradient: torch.Tensor, lr: float,
              beta1: float = 0.9, beta2: float = 0.999,
              eps: float = 1.0e-8) -> AdamState:
    step = int(state.step) + 1
    first = beta1 * state.first + (1.0 - beta1) * gradient
    second = beta2 * state.second + (1.0 - beta2) * gradient.square()
    first_hat = first / (1.0 - beta1 ** step)
    second_hat = second / (1.0 - beta2 ** step)
    values = state.values - float(lr) * first_hat / (second_hat.sqrt() + eps)
    return AdamState(values.detach().requires_grad_(True), first.detach(),
                     second.detach(), step)


def clone_state(state: AdamState) -> AdamState:
    return AdamState(state.values.detach().clone().requires_grad_(True),
                     state.first.detach().clone(), state.second.detach().clone(),
                     int(state.step))


def _serialized_sections(layout: Mapping[str, dict]) -> Dict[str, dict]:
    """Convert one runtime layout to the historical portable representation."""
    result: Dict[str, dict] = {}
    for name, section in layout.items():
        result[name] = {
            "rank": int(section["rank"]),
            "shape": tuple(int(value) for value in section["shape"]),
            "rows": int(section["rows"]),
            "columns": int(section["columns"]),
            "a": [int(value) for value in section["a"]],
            "b": [int(value) for value in section["b"]],
        }
    return result


def _layout_size(layout: Mapping[str, dict]) -> int:
    return sum(
        int(section["a"][1] - section["a"][0]
            + section["b"][1] - section["b"][0])
        for section in layout.values()
    )


def serialize(depth: AdamState, pose: AdamState, depth_layout: Mapping[str, dict],
              pose_layout: Mapping[str, dict], rank: int, seed: int, *,
              frames: int = 1, pose_channels: int = 2048,
              pose_iterations: int = 4) -> dict:
    """Write the state contract used by the published geometry_tta run."""
    if frames < 1:
        raise ValueError("state layout requires at least one frame")
    serialized_depth = _serialized_sections(depth_layout)
    serialized_pose = _serialized_sections(pose_layout)
    ranks = {
        int(section["rank"])
        for section in (*serialized_depth.values(), *serialized_pose.values())
    }
    if ranks and ranks != {int(rank)}:
        raise ValueError(f"state rank mismatch: layout={sorted(ranks)}, rank={rank}")
    for namespace, state, layout in (
        ("depth", depth, depth_layout), ("pose", pose, pose_layout),
    ):
        if state.values.numel() != _layout_size(layout):
            raise ValueError(f"{namespace} state dimension does not match layout")
        if state.first.shape != state.values.shape or state.second.shape != state.values.shape:
            raise ValueError(f"{namespace} Adam state shape does not match values")
    return {
        "depth_parameters": depth.values.detach().cpu(),
        "pose_parameters": pose.values.detach().cpu(),
        "depth_adam": {
            "first_moment": depth.first.detach().cpu(),
            "second_moment": depth.second.detach().cpu(),
            "step": int(depth.step),
        },
        "pose_adam": {
            "first_moment": pose.first.detach().cpu(),
            "second_moment": pose.second.detach().cpu(),
            "step": int(pose.step),
        },
        "layout": {
            "frames": int(frames),
            "depth": serialized_depth,
            "depth_dim": _layout_size(depth_layout),
            "pose": serialized_pose,
            "pose_dim": _layout_size(pose_layout),
            "pose_channels": int(pose_channels),
            "pose_iterations": int(pose_iterations),
            "attachment": "full_head_weight",
            "lora_seed": int(seed),
            "lora_parameterization": LORA_PARAMETERIZATION,
            "full_depth_rank": int(rank),
            "full_pose_rank": int(rank),
            "depth_module_count": len(serialized_depth),
            "pose_module_count": len(serialized_pose),
        },
        "state_format": STATE_FORMAT,
        "lora_parameterization": LORA_PARAMETERIZATION,
    }


def restore(payload: dict, depth_layout: Mapping[str, dict], pose_layout: Mapping[str, dict],
            device: torch.device) -> Tuple[AdamState, AdamState]:
    """Restore the historical values-plus-functional-Adam carry contract."""
    if payload.get("state_format") != STATE_FORMAT:
        raise ValueError(
            f"unsupported AdaVGGT state format: {payload.get('state_format')!r}")
    if payload.get("lora_parameterization") != LORA_PARAMETERIZATION:
        raise ValueError(
            "state does not use the direct A/B LoRA parameterization")
    saved_layout = payload.get("layout")
    if not isinstance(saved_layout, Mapping):
        raise ValueError("state is missing the historical layout mapping")
    for namespace, expected in (("depth", depth_layout), ("pose", pose_layout)):
        if saved_layout.get(namespace) != _serialized_sections(expected):
            raise ValueError(f"{namespace} state layout mismatch")
        if saved_layout.get(f"{namespace}_dim") != _layout_size(expected):
            raise ValueError(f"{namespace} state dimension metadata mismatch")

    def one(namespace: str, layout: Mapping[str, dict]) -> AdamState:
        raw_value = payload.get(f"{namespace}_parameters")
        if not isinstance(raw_value, torch.Tensor):
            raise ValueError(f"state is missing {namespace}_parameters tensor")
        value = raw_value.reshape(-1).float().to(device)
        raw = payload.get(f"{namespace}_adam")
        if not isinstance(raw, Mapping):
            raise ValueError(f"state is missing {namespace}_adam mapping")
        first_raw = raw.get("first_moment")
        second_raw = raw.get("second_moment")
        if not isinstance(first_raw, torch.Tensor) or not isinstance(second_raw, torch.Tensor):
            raise ValueError(f"{namespace} Adam state is missing moment tensors")
        first = first_raw.reshape(-1).float().to(device)
        second = second_raw.reshape(-1).float().to(device)
        if value.numel() != _layout_size(layout):
            raise ValueError(f"{namespace} state dimension mismatch")
        if first.shape != value.shape or second.shape != value.shape:
            raise ValueError(f"{namespace} Adam state shape mismatch")
        if not all(bool(torch.isfinite(item).all()) for item in (value, first, second)):
            raise ValueError(f"{namespace} state contains non-finite values")
        step = raw.get("step")
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"{namespace} Adam step is invalid")
        return AdamState(value.requires_grad_(True), first, second, step)

    return one("depth", depth_layout), one("pose", pose_layout)


__all__ = [
    "AdamState", "LORA_PARAMETERIZATION", "STATE_FORMAT", "collect_specs",
    "make_layout", "init_state", "overrides", "call_depth", "call_pose",
    "adam_step", "clone_state", "serialize", "restore",
]

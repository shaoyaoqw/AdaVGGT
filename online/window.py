"""Prediction and online adaptation for one loaded frame window."""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
import torch

from ..inputs import FrameWindow
from .vggt import create_vggt, pose_encoding_to_extri_intri
from .lora import (
    AdamState,
    adam_step,
    call_depth,
    call_pose,
    collect_specs,
    init_state,
    make_layout,
    serialize,
    STATE_FORMAT,
)
from .objective import directed_pairs, objective


def _decode(depth_prediction: torch.Tensor, pose_prediction: torch.Tensor,
            image_hw: tuple[int, int], calibrated_k: torch.Tensor):
    depth = depth_prediction[0, :, :, :, 0]
    extri, _ = pose_encoding_to_extri_intri(pose_prediction, image_hw)
    extri = extri[0]
    bottom = torch.zeros((*extri.shape[:-2], 1, 4), device=extri.device, dtype=extri.dtype)
    bottom[..., 0, 3] = 1.0
    ext4 = torch.cat((extri, bottom), dim=-2)
    return depth, ext4, calibrated_k


def _world_points(depth: torch.Tensor, extrinsics_w2c: torch.Tensor,
                  intrinsics: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    depth = depth.detach().float()
    ext = extrinsics_w2c.detach().float()
    k = intrinsics.detach().float()
    h, w = depth.shape[-2:]
    v, u = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float32),
                          torch.arange(w, device=depth.device, dtype=torch.float32), indexing="ij")
    pixels = torch.stack((u, v, torch.ones_like(u)), dim=-1)
    c2w_r = ext[:, :3, :3].transpose(1, 2)
    centers = -(c2w_r @ ext[:, :3, 3:4]).squeeze(-1)
    rays = torch.einsum("fij,hwj->fhwi", torch.linalg.inv(k), pixels)
    points = torch.einsum("fij,fhwj->fhwi", c2w_r, rays * depth[..., None])
    points = points + centers[:, None, None, :]
    valid = torch.isfinite(depth) & (depth > 0)
    return points.cpu().numpy().astype(np.float32), valid.cpu().numpy().astype(bool)


def _write_cache(path: Path, images: torch.Tensor, depth: torch.Tensor,
                 ext: torch.Tensor, k: torch.Tensor, confidence: torch.Tensor,
                 frame_ids: np.ndarray, mask: torch.Tensor,
                 adapted_confidence: torch.Tensor | None = None) -> None:
    points, valid = _world_points(depth, ext, k)
    w2c = ext.detach().float()
    rotation_t = w2c[:, :3, :3].transpose(1, 2)
    center = -torch.bmm(rotation_t, w2c[:, :3, 3:4]).squeeze(-1)
    c2w = torch.zeros_like(w2c)
    c2w[:, :3, :3] = rotation_t
    c2w[:, :3, 3] = center
    c2w[:, 3, 3] = 1.0
    payload = {
        "images": images.detach().float().cpu().numpy().astype(np.float32),
        "world_points": points,
        "world_points_conf": confidence.detach().float().cpu().numpy().astype(np.float32),
        "extrinsic": c2w.cpu().numpy(),
        "frame_ids": np.asarray(frame_ids, dtype=np.int64),
        "mask": (valid & mask.detach().cpu().numpy().astype(bool)),
        "depth": depth.detach().float().cpu().numpy().astype(np.float32),
        "intrinsic": k.detach().float().cpu().numpy().astype(np.float32),
        "depth_conf": confidence.detach().float().cpu().numpy().astype(np.float32),
    }
    if adapted_confidence is not None:
        adapted = adapted_confidence.detach().float().cpu().numpy().astype(np.float32)
        if adapted.shape != payload["depth_conf"].shape:
            raise ValueError("adapted confidence shape does not match depth")
        payload["ttt_world_points_conf"] = adapted
        payload["ttt_depth_conf"] = adapted
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.save(handle, payload, allow_pickle=True)
    temporary.replace(path)


class WindowAdapter:
    """Own the frozen VGGT model and adapt one already-loaded window."""

    def __init__(self, checkpoint: Path, device: torch.device, rank: int = 8,
                 seed: int = 0):
        self.device = device
        self.model = create_vggt(enable_point=False, enable_track=False).to(device).eval()
        checkpoint_data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        incompatible = self.model.load_state_dict(checkpoint_data, strict=False)
        unexpected = [x for x in incompatible.unexpected_keys
                      if not x.startswith(("point_head.", "track_head."))]
        if incompatible.missing_keys or unexpected:
            raise RuntimeError(f"checkpoint mismatch: {incompatible}")
        del checkpoint_data
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.depth_specs = collect_specs(self.model.depth_head)
        self.pose_specs = collect_specs(self.model.camera_head)
        self.depth_layout, self.depth_dim = make_layout(self.depth_specs, rank)
        self.pose_layout, self.pose_dim = make_layout(self.pose_specs, rank)
        self.rank, self.seed = int(rank), int(seed)

    def initial_state(self) -> tuple[AdamState, AdamState]:
        return (
            init_state(self.depth_layout, self.depth_dim, "depth", self.rank, self.device, self.seed),
            init_state(self.pose_layout, self.pose_dim, "pose", self.rank, self.device, self.seed),
        )

    def _forward_frozen(self, images: torch.Tensor):
        batched = images.unsqueeze(0)
        with torch.no_grad():
            aggregated, patch_start = self.model.aggregator(batched)
            aggregated = tuple(x.detach() if x is not None else None for x in aggregated)
            stock_pose = self.model.camera_head(list(aggregated))[-1].detach()
            stock_depth, stock_conf = self.model.depth_head(
                list(aggregated), batched, patch_start, frames_chunk_size=None)
            stock_depth, stock_conf = stock_depth.detach(), stock_conf.detach()
        return batched, aggregated, int(patch_start), stock_pose, stock_depth, stock_conf

    def adapt(self, window: FrameWindow, depth_state: AdamState | None,
              pose_state: AdamState | None, steps: int, depth_lr: float,
              pose_lr: float, output: Path, *, save_trace: bool = False
              ) -> tuple[AdamState, AdamState, dict]:
        torch.manual_seed(0)
        np.random.seed(0)
        images = window.images
        calibrated_k = window.intrinsics
        sky = window.exclude_mask
        frame_ids = np.asarray(window.frame_ids, dtype=np.int64)
        if images.shape[0] != len(frame_ids):
            raise ValueError(f"window has {images.shape[0]} images for {len(frame_ids)} frame ids")
        if calibrated_k.shape != (len(frame_ids), 3, 3):
            raise ValueError(f"window K shape {tuple(calibrated_k.shape)} != {(len(frame_ids), 3, 3)}")
        if sky.shape != (len(frame_ids), images.shape[-2], images.shape[-1]):
            raise ValueError(
                f"window exclusion-mask shape {tuple(sky.shape)} does not match images {tuple(images.shape)}"
            )
        batched, aggregated, patch_start, stock_pose, stock_depth, stock_conf = self._forward_frozen(images)
        if depth_state is None or pose_state is None:
            depth_state, pose_state = self.initial_state()
        pairs = directed_pairs(len(frame_ids), (1, 3, 5))
        image_hw = (int(images.shape[-2]), int(images.shape[-1]))

        def predict(dstate: AdamState, pstate: AdamState):
            depth_pred, confidence = call_depth(
                self.model.depth_head, aggregated, batched, patch_start,
                dstate.values, self.depth_layout)
            pose_pred = call_pose(self.model.camera_head, aggregated,
                                  pstate.values, self.pose_layout)
            # Freezes the predicted focal/FOV channels and adapts only translation + quaternion channels.
            pose_pred = torch.cat((pose_pred[..., :7], stock_pose[..., 7:].detach()), dim=-1)
            return depth_pred, confidence, pose_pred

        raw_depth, raw_ext, _ = _decode(stock_depth, stock_pose, image_hw, calibrated_k)
        raw_conf = stock_conf[0].float()
        raw_objective = objective(
            images, raw_depth, raw_ext, calibrated_k, pairs, sky,
            lambda_depth=0.5, threshold=0.9, erosion_radius=3,
            min_valid_fraction=0.15, collect_automask=True)
        fixed_auto = raw_objective.automasks or {}
        trace = []
        for step in range(int(steps)):
            depth_pred, _, pose_pred = predict(depth_state, pose_state)
            depth, ext, intrinsics = _decode(depth_pred, pose_pred, image_hw, calibrated_k)
            result = objective(
                images, depth, ext, intrinsics, pairs, sky, fixed_auto,
                lambda_depth=0.5, threshold=0.9, erosion_radius=3,
                min_valid_fraction=0.15)
            if result.valid_pairs > 0:
                gradients = torch.autograd.grad(
                    result.loss, (depth_state.values, pose_state.values),
                    allow_unused=True, retain_graph=False)
                depth_grad = gradients[0] if gradients[0] is not None else torch.zeros_like(depth_state.values)
                pose_grad = gradients[1] if gradients[1] is not None else torch.zeros_like(pose_state.values)
                depth_state = adam_step(depth_state, depth_grad.detach(), depth_lr)
                pose_state = adam_step(pose_state, pose_grad.detach(), pose_lr)
            if save_trace:
                trace.append({"step": step + 1, "loss": float(result.loss.detach()),
                              "valid_pairs": result.valid_pairs,
                              "coverage": result.coverage,
                              "depth_optimizer_step": depth_state.step,
                              "pose_optimizer_step": pose_state.step})

        with torch.no_grad():
            final_depth_pred, final_confidence, final_pose_pred = predict(depth_state, pose_state)
            final_depth, final_ext, final_k = _decode(
                final_depth_pred, final_pose_pred, image_hw, calibrated_k)
        non_sky = ~sky
        _write_cache(output / "postloop_raw.npy", images, raw_depth, raw_ext,
                     calibrated_k, raw_conf, frame_ids, non_sky,
                     adapted_confidence=raw_conf)
        _write_cache(output / "postloop_ttt.npy", images, final_depth, final_ext,
                     calibrated_k, raw_conf, frame_ids, non_sky,
                     adapted_confidence=final_confidence[0])
        state_payload = serialize(depth_state, pose_state, self.depth_layout,
                                  self.pose_layout, self.rank, self.seed,
                                  frames=len(frame_ids))
        state_tmp = output / "state.pt.tmp"
        torch.save(state_payload, state_tmp)
        state_tmp.replace(output / "state.pt")
        scene_name = (Path(window.path).name if window.path is not None
                      else str(window.scene))
        summary = {
            "schema": "adavgtt_chunk_v1", "complete": True,
            "scene": scene_name,
            "frame_ids": frame_ids.tolist(), "frames": len(frame_ids),
            "steps": int(steps), "selected_step": int(steps),
            "executed_updates": int(depth_state.step),
            "pair_strides": [1, 3, 5], "train_pairs": len(pairs),
            "pair_counts_by_stride": {
                str(stride): max(len(frame_ids) - stride, 0)
                for stride in (1, 3, 5)
            },
            "freeze_intrinsics": True, "intrinsics_source": "batch_calibration_full_K",
            "photo_resolution": list(image_hw), "photo_automask": True,
            "photo_automask_kind": "fixed_step0_raw",
            "sc_mask_kind": "dynamic_binary_erosion_radius3", "sc_threshold": 0.9,
            "sc_erosion_radius": 3, "lambda_depth_consistency": 0.5,
            "min_valid_pair_fraction": 0.15, "rank": self.rank,
            "lora_seed": self.seed, "adam_carry_semantics": "moments_and_step_carried",
            "state_format": STATE_FORMAT,
        }
        if save_trace:
            summary["trace"] = trace
        output.mkdir(parents=True, exist_ok=True)
        summary_tmp = output / "summary.json.tmp"
        summary_tmp.write_text(json.dumps(summary, indent=2) + "\n")
        summary_tmp.replace(output / "summary.json")
        del images, batched, aggregated, stock_depth, stock_pose, stock_conf
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
        return depth_state, pose_state, summary


__all__ = ["WindowAdapter"]

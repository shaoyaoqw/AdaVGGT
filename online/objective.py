"""The exact masked SSIM/L1 + cross-frame depth objective used by KITTI 70/70."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

Tensor = torch.Tensor
Pair = Tuple[int, int]


class SSIM3x3(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self._kernels: dict[tuple[int, torch.device], Tensor] = {}

    def forward(self, left: Tensor, right: Tensor) -> Tensor:
        left, right = left.float(), right.float()
        channels = int(left.shape[1])
        key = (channels, left.device)
        kernel = self._kernels.get(key)
        if kernel is None:
            kernel = torch.ones(channels, 1, 3, 3, device=left.device) / 9.0
            self._kernels[key] = kernel
        c1, c2 = 0.01 ** 2, 0.03 ** 2
        mu_l = F.conv2d(left, kernel, padding=1, groups=channels)
        mu_r = F.conv2d(right, kernel, padding=1, groups=channels)
        var_l = F.conv2d(left * left, kernel, padding=1, groups=channels) - mu_l * mu_l
        var_r = F.conv2d(right * right, kernel, padding=1, groups=channels) - mu_r * mu_r
        cov = F.conv2d(left * right, kernel, padding=1, groups=channels) - mu_l * mu_r
        return (((2 * mu_l * mu_r + c1) * (2 * cov + c2)) /
                ((mu_l * mu_l + mu_r * mu_r + c1) * (var_l + var_r + c2))).mean(1, keepdim=True)


def pixel_grid(height: int, width: int, device: torch.device) -> Tensor:
    v, u = torch.meshgrid(
        torch.arange(height, device=device, dtype=torch.float32),
        torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack((u, v, torch.ones_like(u)), dim=0).reshape(3, height * width)


def erode(mask: Tensor, radius: int) -> Tensor:
    if radius < 0:
        raise ValueError("erosion radius must be nonnegative")
    if radius == 0:
        return mask.bool()
    invalid = (~mask.bool()).float().reshape(-1, 1, *mask.shape[-2:])
    expanded = F.max_pool2d(invalid, 2 * radius + 1, stride=1, padding=radius)
    return ~(expanded > 0.5).reshape(mask.shape)


@dataclass
class ObjectiveResult:
    loss: Tensor
    valid_pairs: int
    valid_pixels: int
    coverage: float
    automasks: Optional[Dict[Pair, Tensor]] = None


def _photo(ssim: SSIM3x3, target: Tensor, warped: Tensor) -> Tensor:
    ssim_map = ssim(warped, target)
    l1 = (warped - target).abs().mean(dim=1, keepdim=True)
    return (0.85 * (1.0 - ssim_map) * 0.5 + 0.15 * l1)[:, 0]


def _pair(
    images: Tensor, depths: Tensor, extrinsics: Tensor, intrinsics: Tensor,
    target_ids: Tensor, source_ids: Tensor, sky: Tensor, ssim: SSIM3x3,
    fixed_auto: Optional[Mapping[Pair, Tensor]], pairs: Sequence[Pair],
    threshold: float, erosion_radius: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Return photo, normalized geo, support, raw automask and grid, z."""
    _, _, height, width = images.shape
    medians = depths.detach().flatten(1).median(dim=1).values
    lower = (0.05 * medians).clamp_min(1.0e-4)
    upper = (10.0 * medians).clamp_max(200.0)
    clamped = torch.maximum(torch.minimum(depths.float(), upper[:, None, None]), lower[:, None, None])
    target_depth = clamped.index_select(0, target_ids)
    source_depth = clamped.index_select(0, source_ids)
    target_k = intrinsics.index_select(0, target_ids).float()
    source_k = intrinsics.index_select(0, source_ids).float()
    target_e = extrinsics.index_select(0, target_ids).float()
    source_e = extrinsics.index_select(0, source_ids).float()
    rays = torch.matmul(torch.linalg.inv(target_k), pixel_grid(height, width, images.device))
    points_target = rays * target_depth.flatten(1).unsqueeze(1)
    target_r, target_t = target_e[:, :3, :3], target_e[:, :3, 3:4]
    source_r, source_t = source_e[:, :3, :3], source_e[:, :3, 3:4]
    points_world = torch.matmul(target_r.transpose(1, 2), points_target - target_t)
    points_source = torch.matmul(source_r, points_world) + source_t
    projected = torch.matmul(source_k, points_source)
    z = points_source[:, 2].reshape(-1, height, width)
    u = (projected[:, 0] / (projected[:, 2] + 1.0e-7)).reshape(-1, height, width)
    v = (projected[:, 1] / (projected[:, 2] + 1.0e-7)).reshape(-1, height, width)
    grid = torch.stack((2.0 * u / (width - 1) - 1.0,
                        2.0 * v / (height - 1) - 1.0), dim=-1)
    source_images = images.index_select(0, source_ids).float()
    target_images = images.index_select(0, target_ids).float()
    warped = F.grid_sample(source_images, grid, mode="bilinear",
                           padding_mode="zeros", align_corners=True)
    ones = F.grid_sample(torch.ones(len(pairs), 1, height, width, device=images.device),
                         grid, mode="bilinear", padding_mode="zeros", align_corners=True)[:, 0]
    valid = (ones > 0.5) & torch.isfinite(u) & torch.isfinite(v) & torch.isfinite(z) & (z > 0)
    projection = erode(valid, 1)

    target_sky = sky.index_select(0, target_ids)
    source_sky = F.grid_sample(
        sky.index_select(0, source_ids).float().unsqueeze(1), grid,
        mode="nearest", padding_mode="zeros", align_corners=True)[:, 0] > 0.5
    support = projection & ~target_sky & ~source_sky

    photo = _photo(ssim, target_images, warped)
    identity = _photo(ssim, target_images, source_images)
    raw_auto = photo.detach() < identity.detach()
    if fixed_auto is None:
        auto = raw_auto
    else:
        auto = torch.stack([fixed_auto[p] for p in pairs]).to(images.device)
    support = support & auto

    sampled_depth = F.grid_sample(source_depth.unsqueeze(1), grid,
                                  mode="bilinear", padding_mode="zeros",
                                  align_corners=True)[:, 0]
    geo = ((z - sampled_depth).abs() /
           (z + sampled_depth + 1.0e-7)).clamp(0.0, 1.0)
    sc = erode((1.0 - geo.detach()) > float(threshold), erosion_radius)
    support = support & sc
    return photo, geo, support, raw_auto, grid, z


def objective(
    images: Tensor, depths: Tensor, extrinsics: Tensor, intrinsics: Tensor,
    pairs: Sequence[Pair], sky: Tensor,
    fixed_automask: Optional[Mapping[Pair, Tensor]] = None,
    *, lambda_depth: float = 0.5, threshold: float = 0.9,
    erosion_radius: int = 3, min_valid_fraction: float = 0.15,
    collect_automask: bool = False,
) -> ObjectiveResult:
    if not pairs:
        zero = depths.sum() * 0.0
        return ObjectiveResult(zero, 0, 0, 0.0, {} if collect_automask else None)
    if not 0.0 <= min_valid_fraction <= 1.0:
        raise ValueError("min_valid_fraction must lie in [0,1]")
    target_ids = torch.tensor([p[0] for p in pairs], device=images.device, dtype=torch.long)
    source_ids = torch.tensor([p[1] for p in pairs], device=images.device, dtype=torch.long)
    ssim = SSIM3x3().to(images.device)
    photo, geo, support, raw_auto, _, _ = _pair(
        images, depths, extrinsics, intrinsics, target_ids, source_ids, sky,
        ssim, fixed_automask, pairs, threshold, erosion_radius)
    counts = support.sum((-2, -1))
    gate_pixels = int(torch.ceil(torch.tensor(min_valid_fraction * images.shape[-2] * images.shape[-1])).item())
    admitted = counts >= max(1, gate_pixels)
    photo_weight = torch.ones_like(photo) * support
    pair_photo = ((photo_weight * photo).sum((-2, -1))
                  / photo_weight.sum((-2, -1)).clamp_min(1))
    pair_geo = (geo * support).sum((-2, -1)) / counts.clamp_min(1)
    pair_loss = pair_photo + float(lambda_depth) * pair_geo
    if bool(admitted.any()):
        admitted_count = admitted.sum()
        loss = (pair_loss.masked_select(admitted).to(torch.float64).sum()
                / admitted_count.to(torch.float64)).to(pair_loss.dtype)
        valid_pairs = int(admitted_count.item())
        valid_pixels = int(counts.masked_select(admitted).sum().item())
    else:
        loss = depths.sum() * 0.0
        valid_pairs = valid_pixels = 0
    coverage = float(valid_pixels) / float(max(valid_pairs * images.shape[-2] * images.shape[-1], 1))
    auto_result = None
    if collect_automask:
        auto_result = {pair: raw_auto[i].detach().clone() for i, pair in enumerate(pairs)}
    return ObjectiveResult(loss, valid_pairs, valid_pixels, coverage, auto_result)


def directed_pairs(frame_count: int, strides: Sequence[int] = (1, 3, 5)) -> list[Pair]:
    pairs: list[Pair] = []
    for stride in strides:
        for target in range(frame_count - int(stride)):
            source = target + int(stride)
            pairs.extend(((target, source), (source, target)))
    return pairs


__all__ = ["ObjectiveResult", "SSIM3x3", "directed_pairs", "objective"]

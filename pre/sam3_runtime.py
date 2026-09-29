"""Thin adapter around the external SAM3 image API.

The segmentation implementation lives in ``AdaVGGT/third_party/sam3``.  This
module only preserves the legacy AdaVGGT cache contract: the old producer sent
``InferenceMetadata.original_size`` as ``[width, height]`` and resized the
union mask with nearest-neighbour interpolation.
"""
from __future__ import annotations

import contextlib
import importlib
import os
import sys
from pathlib import Path
from typing import Dict, Sequence

import torch
import torch.nn.functional as F


_MODEL = None
_TRANSFORM = None
_POSTPROCESS = None
_MODEL_KEY = None


def source_root() -> Path:
    value = os.environ.get("ADAVGGT_SAM3_ROOT")
    if value:
        return Path(value).expanduser().resolve()
    return (Path(__file__).resolve().parents[1] / "third_party" / "sam3").resolve()


def _ensure_importable() -> Path:
    root = source_root()
    package = root / "sam3"
    if not (package / "model_builder.py").is_file():
        raise FileNotFoundError(
            f"SAM3 source is missing: {package}; initialize AdaVGGT/third_party/sam3"
        )
    root_text = str(root)
    loaded = sys.modules.get("sam3")
    if loaded is not None:
        loaded_file = getattr(loaded, "__file__", "")
        if loaded_file and not Path(loaded_file).resolve().is_relative_to(package):
            raise RuntimeError(
                f"sam3 is already imported from {loaded_file}; expected {package}"
            )
    if root_text not in sys.path:
        sys.path.insert(0, root_text)
    importlib.invalidate_caches()
    return root


def _ensure_loaded(device: torch.device, checkpoint_path: str | Path | None) -> None:
    global _MODEL, _TRANSFORM, _POSTPROCESS, _MODEL_KEY
    root = _ensure_importable()
    checkpoint_value = checkpoint_path or os.environ.get("SAM3_CHECKPOINT")
    if not checkpoint_value:
        raise ValueError("SAM3_CHECKPOINT or checkpoint_path is required")
    checkpoint = Path(checkpoint_value).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"SAM3 checkpoint does not exist: {checkpoint}")
    key = (str(root), str(checkpoint), str(device))
    if _MODEL is not None and _MODEL_KEY == key:
        return

    from sam3.model_builder import build_sam3_image_model
    from sam3.train.transforms.basic_for_api import (
        ComposeAPI, NormalizeAPI, RandomResizeAPI, ToTensorAPI,
    )
    from sam3.eval.postprocessors import PostProcessImage

    bpe = root / "sam3" / "assets" / "bpe_simple_vocab_16e6.txt.gz"
    if not bpe.is_file():
        raise FileNotFoundError(f"SAM3 BPE vocabulary does not exist: {bpe}")
    _MODEL = build_sam3_image_model(
        checkpoint_path=str(checkpoint),
        load_from_HF=False,
        device=str(device),
        eval_mode=True,
        enable_segmentation=True,
        enable_inst_interactivity=False,
        compile=False,
        bpe_path=str(bpe),
    ).to(device).eval()
    _TRANSFORM = ComposeAPI(transforms=[
        RandomResizeAPI(sizes=1008, max_size=1008, square=True,
                        consistent_transform=False),
        ToTensorAPI(),
        NormalizeAPI(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    _POSTPROCESS = PostProcessImage(
        max_dets_per_img=-1,
        iou_type="segm",
        use_original_sizes_box=True,
        use_original_sizes_mask=True,
        convert_mask_to_rle=False,
        always_interpolate_masks_on_gpu=(device.type == "cuda"),
        detection_threshold=0.3,
        to_cpu=False,
    )
    _MODEL_KEY = key


def _resize_union_mask(value: object, target_hw: tuple[int, int], device: torch.device) -> torch.Tensor:
    height, width = map(int, target_hw)
    mask = value if torch.is_tensor(value) else torch.as_tensor(value, device=device)
    mask = mask.to(device).bool()
    while mask.dim() > 2:
        mask = mask.any(dim=0)
    return F.interpolate(
        mask.float()[None, None], size=(height, width), mode="nearest"
    )[0, 0].bool()


def _compute_one(
    pil_images: Sequence[object],
    target_hw: tuple[int, int],
    device: torch.device | str,
    text_prompt: str,
    checkpoint_path: str | Path | None = None,
    *,
    original_size_order: str = "wh",
) -> torch.Tensor:
    device = torch.device(device)
    if original_size_order not in {"hw", "wh"}:
        raise ValueError("original_size_order must be 'hw' or 'wh'")
    _ensure_loaded(device, checkpoint_path)
    from sam3.train.data.sam3_image_dataset import (
        Datapoint, FindQueryLoaded, Image as SAMImage, InferenceMetadata,
    )
    from sam3.train.data.collator import collate_fn_api as collate
    from sam3.model.utils.misc import copy_data_to_device

    height, width = map(int, target_hw)
    masks = torch.zeros((len(pil_images), height, width), dtype=torch.bool, device=device)
    datapoints = []
    query_ids = []
    for index, image in enumerate(pil_images):
        image_width, image_height = image.size
        identifier = index + 1
        original_size = (
            [image_height, image_width]
            if original_size_order == "hw"
            else [image_width, image_height]
        )
        datapoint = Datapoint(find_queries=[], images=[
            SAMImage(data=image, objects=[], size=[image_height, image_width])
        ])
        datapoint.find_queries.append(FindQueryLoaded(
            query_text=text_prompt,
            image_id=0,
            object_ids_output=[],
            is_exhaustive=True,
            query_processing_order=0,
            inference_metadata=InferenceMetadata(
                coco_image_id=identifier,
                original_image_id=identifier,
                original_category_id=1,
                original_size=original_size,
                object_id=0,
                frame_index=0,
            ),
        ))
        query_ids.append(identifier)
        datapoints.append(_TRANSFORM(datapoint))

    batch = collate(datapoints, dict_key="x")["x"]
    batch = copy_data_to_device(batch, device, non_blocking=True)
    autocast = (torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if device.type == "cuda" else contextlib.nullcontext())
    with torch.no_grad(), autocast:
        output = _MODEL(batch)
    processed = _POSTPROCESS.process_results(output, batch.find_metadatas)
    for index, identifier in enumerate(query_ids):
        result = processed.get(identifier)
        if result is not None and "masks" in result:
            masks[index] = _resize_union_mask(result["masks"], (height, width), device)
    return masks


def compute_text_masks(
    pil_images: Sequence[object],
    target_hw: tuple[int, int],
    device: torch.device | str,
    text_prompts: Sequence[str],
    checkpoint_path: str | Path | None = None,
    *,
    original_size_order: str = "wh",
) -> Dict[str, torch.Tensor]:
    prompts = list(dict.fromkeys(str(prompt) for prompt in text_prompts))
    if not prompts:
        raise ValueError("text_prompts must be non-empty")
    return {
        prompt: _compute_one(
            pil_images, target_hw, device, prompt, checkpoint_path,
            original_size_order=original_size_order,
        )
        for prompt in prompts
    }


def compute_sky_masks(
    pil_images: Sequence[object],
    target_hw: tuple[int, int],
    device: torch.device | str,
    text_prompt: str = "sky",
    checkpoint_path: str | Path | None = None,
    *,
    original_size_order: str = "wh",
) -> torch.Tensor:
    return compute_text_masks(
        pil_images, target_hw, device, [text_prompt], checkpoint_path,
        original_size_order=original_size_order,
    )[text_prompt]


__all__ = ["compute_sky_masks", "compute_text_masks", "source_root"]

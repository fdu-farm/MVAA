#!/usr/bin/env python3
"""
Compute binary Dice on the MVAA Task3 validation split for SAM3 LoRA weights.

Default use evaluates best EMA weights under outputs/sweeps:

    python infer_valid_dice.py \
      --sweep-root outputs/sweeps \
      --val-data-dir data/mvaa_task3_512/valid \
      --output-csv outputs/sweeps/valid_dice_best_ema.csv

For a single checkpoint:

    python infer_valid_dice.py \
      --weights outputs/sweeps/mvaa_task3_from_medsam3_lora/rank16_lr_1e-4/best_ema_lora_weights.pt \
      --config outputs/sweeps/mvaa_task3_from_medsam3_lora/rank16_lr_1e-4/run_config.yaml
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import yaml

from sam3_image_preprocess import (
    PREPROCESS_MODES,
    SpatialTransform,
    build_spatial_transform,
    preprocess_pil_image,
    validate_preprocess_mode,
)


def load_runtime_dependencies() -> None:
    """Import heavy inference dependencies only when evaluation actually runs."""
    global np, mask_utils, torch, F, PILImage, DataLoader, v2, tqdm
    global LoRAConfig, LoRALayer, apply_lora_to_model
    global SAM3Output, build_sam3_image_model, collate_fn_api
    global Datapoint, FindQueryLoaded, Image, InferenceMetadata

    import numpy as np  # noqa: F401
    import pycocotools.mask as mask_utils  # noqa: F401
    import torch  # noqa: F401
    import torch.nn.functional as F  # noqa: F401
    from PIL import Image as PILImage  # noqa: F401
    from torch.utils.data import DataLoader  # noqa: F401
    from torchvision.transforms import v2  # noqa: F401
    from tqdm import tqdm  # noqa: F401

    from lora_layers import LoRAConfig, LoRALayer, apply_lora_to_model  # noqa: F401
    from sam3.model.model_misc import SAM3Output  # noqa: F401
    from sam3.model_builder import build_sam3_image_model  # noqa: F401
    from sam3.train.data.collator import collate_fn_api  # noqa: F401
    from sam3.train.data.sam3_image_dataset import (  # noqa: F401
        Datapoint,
        FindQueryLoaded,
        Image,
        InferenceMetadata,
    )


@dataclass(frozen=True)
class CheckpointItem:
    weights_path: Path
    config_path: Path


class ValidDiceDataset:
    """COCO-RLE validation dataset that returns inference datapoints and GT masks."""

    def __init__(
        self,
        val_data_dir: Path,
        resolution: int = 1008,
        prompt: Optional[str] = None,
        skip_empty_gt: bool = True,
        image_preprocess: str = "stretch",
    ):
        self.val_data_dir = Path(val_data_dir)
        self.resolution = int(resolution)
        self.skip_empty_gt = bool(skip_empty_gt)
        self.image_preprocess = validate_preprocess_mode(image_preprocess)

        ann_file = self.val_data_dir / "_annotations.coco.json"
        if not ann_file.exists():
            raise FileNotFoundError(f"COCO annotation file not found: {ann_file}")
        with ann_file.open("r") as f:
            self.coco_data = json.load(f)

        self.images_by_id = {int(img["id"]): img for img in self.coco_data["images"]}
        self.categories = {
            int(cat["id"]): cat["name"] for cat in self.coco_data.get("categories", [])
        }
        self.default_prompt = (
            prompt if prompt is not None else next(iter(self.categories.values()), "object")
        ).lower()

        self.anns_by_image_id: Dict[int, List[dict]] = {}
        for ann in self.coco_data.get("annotations", []):
            self.anns_by_image_id.setdefault(int(ann["image_id"]), []).append(ann)

        image_ids = sorted(self.images_by_id)
        if self.skip_empty_gt:
            image_ids = [img_id for img_id in image_ids if self.anns_by_image_id.get(img_id)]
        self.image_ids = image_ids

        self.transform = v2.Compose(
            [
                v2.ToImage(),
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.image_ids)

    def _decode_segmentation(self, segmentation, height: int, width: int) -> np.ndarray:
        if isinstance(segmentation, dict):
            decoded = mask_utils.decode(segmentation)
        elif isinstance(segmentation, list):
            rles = mask_utils.frPyObjects(segmentation, height, width)
            decoded = mask_utils.decode(mask_utils.merge(rles))
        else:
            raise ValueError(f"Unsupported segmentation format: {type(segmentation)}")

        if decoded.ndim == 3:
            decoded = np.any(decoded > 0, axis=2)
        return decoded.astype(bool)

    def _gt_mask(self, img_info: dict, annotations: Sequence[dict]) -> torch.Tensor:
        height = int(img_info["height"])
        width = int(img_info["width"])
        mask = np.zeros((height, width), dtype=bool)
        for ann in annotations:
            segmentation = ann.get("segmentation")
            if segmentation is None:
                continue
            mask |= self._decode_segmentation(segmentation, height, width)
        return torch.from_numpy(mask)

    def __getitem__(self, idx: int) -> dict:
        image_id = self.image_ids[idx]
        img_info = self.images_by_id[image_id]
        annotations = self.anns_by_image_id.get(image_id, [])

        image_path = self.val_data_dir / img_info["file_name"]
        pil_image = PILImage.open(image_path).convert("RGB")
        orig_w, orig_h = pil_image.size
        if (orig_w, orig_h) != (int(img_info["width"]), int(img_info["height"])):
            raise ValueError(
                f"Image size mismatch for {image_path}: PIL={orig_w}x{orig_h}, "
                f"COCO={img_info['width']}x{img_info['height']}"
            )

        spatial_transform = build_spatial_transform(
            orig_w, orig_h, self.resolution, self.image_preprocess
        )
        model_image = preprocess_pil_image(pil_image, spatial_transform, PILImage.BILINEAR)
        image_tensor = self.transform(model_image)
        image_obj = Image(data=image_tensor, objects=[], size=(self.resolution, self.resolution))

        query = FindQueryLoaded(
            query_text=self.default_prompt,
            image_id=0,
            object_ids_output=[],
            is_exhaustive=True,
            query_processing_order=0,
            inference_metadata=InferenceMetadata(
                coco_image_id=image_id,
                original_image_id=image_id,
                original_category_id=0,
                original_size=(orig_h, orig_w),
                object_id=-1,
                frame_index=-1,
            ),
        )

        return {
            "datapoint": Datapoint(
                find_queries=[query],
                images=[image_obj],
                raw_images=[model_image],
            ),
            "gt_mask": self._gt_mask(img_info, annotations),
            "image_id": image_id,
            "file_name": img_info["file_name"],
            "original_size": (orig_h, orig_w),
            "spatial_transform": spatial_transform.as_dict(),
        }


def collate_for_inference(batch: Sequence[dict]) -> dict:
    datapoints = [item["datapoint"] for item in batch]
    batch_dict = collate_fn_api(datapoints, dict_key="input", with_seg_masks=True)
    metas = [
        {
            "gt_mask": item["gt_mask"],
            "image_id": item["image_id"],
            "file_name": item["file_name"],
            "original_size": item["original_size"],
            "spatial_transform": item["spatial_transform"],
        }
        for item in batch
    ]
    return {"input": batch_dict["input"], "metas": metas}


def move_to_device(obj, device: torch.device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device, non_blocking=True)
    if isinstance(obj, list):
        return [move_to_device(x, device) for x in obj]
    if isinstance(obj, tuple):
        return tuple(move_to_device(x, device) for x in obj)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if hasattr(obj, "__dataclass_fields__"):
        for field in obj.__dataclass_fields__:
            setattr(obj, field, move_to_device(getattr(obj, field), device))
        return obj
    return obj


def load_yaml(path: Path) -> dict:
    with Path(path).open("r") as f:
        return yaml.safe_load(f)


def config_signature(config: dict) -> Tuple[str, str]:
    """Only fields that change model topology/base weights should trigger a rebuild."""
    model_cfg = dict(config.get("model", {}))
    model_sig = {
        "checkpoint_path": model_cfg.get("checkpoint_path"),
        "load_from_HF": bool(model_cfg.get("load_from_HF", True)),
    }
    return (
        json.dumps(model_sig, sort_keys=True),
        json.dumps(config.get("lora", {}), sort_keys=True),
    )


def make_lora_config(config: dict) -> LoRAConfig:
    lora_cfg = config["lora"]
    return LoRAConfig(
        rank=lora_cfg["rank"],
        alpha=lora_cfg["alpha"],
        dropout=0.0,
        target_modules=lora_cfg["target_modules"],
        apply_to_vision_encoder=lora_cfg["apply_to_vision_encoder"],
        apply_to_text_encoder=lora_cfg["apply_to_text_encoder"],
        apply_to_geometry_encoder=lora_cfg["apply_to_geometry_encoder"],
        apply_to_detr_encoder=lora_cfg["apply_to_detr_encoder"],
        apply_to_detr_decoder=lora_cfg["apply_to_detr_decoder"],
        apply_to_mask_decoder=lora_cfg["apply_to_mask_decoder"],
        train_segmentation_head=bool(lora_cfg.get("train_segmentation_head", False)),
    )


def build_lora_model(config: dict, device: torch.device):
    model_cfg = config.get("model", {})
    checkpoint_path = model_cfg.get("checkpoint_path")
    if checkpoint_path:
        checkpoint_path = str(Path(checkpoint_path).expanduser())
        if not Path(checkpoint_path).exists():
            raise FileNotFoundError(f"SAM3 checkpoint not found: {checkpoint_path}")

    print("Building SAM3 image model")
    print(f"  checkpoint: {checkpoint_path or 'HF/default'}")
    model = build_sam3_image_model(
        device="cpu",
        compile=False,
        checkpoint_path=checkpoint_path,
        load_from_HF=bool(model_cfg.get("load_from_HF", True)),
        bpe_path="sam3/assets/bpe_simple_vocab_16e6.txt.gz",
        eval_mode=True,
    )
    model = apply_lora_to_model(model, make_lora_config(config))
    model.to(device)
    model.eval()
    return model


def lora_state_keys(model) -> set:
    return {
        f"{name}.lora_A"
        for name, module in model.named_modules()
        if isinstance(module, LoRALayer)
    } | {
        f"{name}.lora_B"
        for name, module in model.named_modules()
        if isinstance(module, LoRALayer)
    }


def load_lora_weights_checked(model, weights_path: Path) -> None:
    state = torch.load(weights_path, map_location="cpu", weights_only=False)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if not isinstance(state, dict):
        raise ValueError(f"Unsupported checkpoint format: {weights_path}")

    state = {
        (key[len("module.") :] if key.startswith("module.") else key): value
        for key, value in state.items()
    }
    # Every trainable adaptation parameter is persisted now: LoRA A/B tensors
    # plus any explicitly unfrozen segmentation-head parameters.
    expected = {
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    found = set(state)
    missing = sorted(expected - found)
    # New checkpoints also contain explicitly unfrozen non-LoRA parameters
    # (currently the complete image segmentation_head).  Accept any key that
    # belongs to the instantiated model while still rejecting typos or a
    # checkpoint from an incompatible topology.
    model_keys = set(model.state_dict())
    unexpected = sorted(found - model_keys)
    if missing or unexpected:
        details = []
        if missing:
            details.append(
                f"missing trainable adaptation keys: {len(missing)}; first={missing[:3]}"
            )
        if unexpected:
            details.append(f"unexpected keys: {len(unexpected)}; first={unexpected[:3]}")
        raise RuntimeError(f"LoRA checkpoint does not match model: {weights_path} ({'; '.join(details)})")

    model.load_state_dict(state, strict=False)


def extract_final_outputs(outputs):
    try:
        with SAM3Output.iteration_mode(
            outputs, iter_mode=SAM3Output.IterMode.ALL_STEPS_PER_STAGE
        ) as outputs_iter:
            final_stage = list(outputs_iter)[-1]
            return final_stage[-1]
    except Exception:
        if isinstance(outputs, (list, tuple)):
            return outputs[-1]
        if isinstance(outputs, dict):
            return outputs
        raise


def mask_iou(mask_a: torch.Tensor, mask_b: torch.Tensor) -> float:
    intersection = torch.logical_and(mask_a, mask_b).sum().item()
    union = torch.logical_or(mask_a, mask_b).sum().item()
    return intersection / union if union > 0 else 0.0


def nms_binary_masks(binary_masks: torch.Tensor, scores: torch.Tensor, iou_threshold: float) -> torch.Tensor:
    if binary_masks.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)

    order = torch.argsort(scores, descending=True)
    keep: List[int] = []
    for idx in order.tolist():
        candidate = binary_masks[idx]
        if all(mask_iou(candidate, binary_masks[kept_idx]) <= iou_threshold for kept_idx in keep):
            keep.append(idx)
    return torch.tensor(keep, dtype=torch.long, device=scores.device)


def select_prediction_indices(
    scores: torch.Tensor,
    mask_logits: torch.Tensor,
    select: str,
    score_threshold: float,
    mask_threshold: float,
    nms_iou: float,
    max_masks: int,
) -> torch.Tensor:
    if scores.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=scores.device)

    if select == "top1":
        top_idx = torch.argmax(scores).view(1)
        if score_threshold > 0 and scores[top_idx[0]] < score_threshold:
            return torch.empty(0, dtype=torch.long, device=scores.device)
        return top_idx

    valid = torch.nonzero(scores >= score_threshold, as_tuple=False).flatten()
    if valid.numel() == 0:
        return valid
    valid = valid[torch.argsort(scores[valid], descending=True)]
    if max_masks > 0:
        valid = valid[:max_masks]

    if select == "union":
        return valid

    if select == "nms":
        masks = torch.sigmoid(mask_logits[valid]) > mask_threshold
        keep_local = nms_binary_masks(masks.cpu(), scores[valid].cpu(), nms_iou)
        return valid[keep_local.to(valid.device)]

    raise ValueError(f"Unknown selection mode: {select}")


def prediction_to_binary_mask(
    pred_logits: torch.Tensor,
    pred_masks: torch.Tensor,
    original_size: Tuple[int, int],
    select: str,
    score_threshold: float,
    mask_threshold: float,
    nms_iou: float,
    max_masks: int,
    spatial_transform: Optional[dict] = None,
) -> Tuple[torch.Tensor, dict]:
    orig_h, orig_w = original_size
    if pred_logits.ndim == 2:
        scores = pred_logits.sigmoid().max(dim=-1).values
    else:
        scores = pred_logits.sigmoid().flatten()

    selected = select_prediction_indices(
        scores=scores,
        mask_logits=pred_masks,
        select=select,
        score_threshold=score_threshold,
        mask_threshold=mask_threshold,
        nms_iou=nms_iou,
        max_masks=max_masks,
    )

    if selected.numel() == 0:
        empty = torch.zeros((orig_h, orig_w), dtype=torch.bool)
        return empty, {
            "num_selected": 0,
            "max_score": float(scores.max().item()) if scores.numel() else math.nan,
            "selected_score": math.nan,
            "pred_area": 0,
            "mask_logit_hw": list(pred_masks.shape[-2:]),
        }

    selected_logits = pred_masks[selected].float()
    selected_probs = torch.sigmoid(selected_logits)
    upsampled = restore_model_probabilities(
        selected_probs,
        original_size=(orig_h, orig_w),
        spatial_transform=spatial_transform,
    )
    binary = upsampled > mask_threshold
    pred_mask = torch.any(binary.cpu(), dim=0)

    return pred_mask, {
        "num_selected": int(selected.numel()),
        "max_score": float(scores.max().item()),
        "selected_score": float(scores[selected].max().item()),
        "pred_area": int(pred_mask.sum().item()),
        "mask_logit_hw": list(pred_masks.shape[-2:]),
    }


def prediction_to_prob_mask(
    pred_logits: torch.Tensor,
    pred_masks: torch.Tensor,
    original_size: Tuple[int, int],
    select: str,
    score_threshold: float,
    nms_iou: float,
    max_masks: int,
    selection_mask_threshold: float,
    spatial_transform: Optional[dict] = None,
) -> Tuple[torch.Tensor, dict]:
    """Convert one model view into an original-resolution foreground probability map."""
    orig_h, orig_w = original_size
    if pred_logits.ndim == 2:
        scores = pred_logits.sigmoid().max(dim=-1).values
    else:
        scores = pred_logits.sigmoid().flatten()

    selected = select_prediction_indices(
        scores=scores,
        mask_logits=pred_masks,
        select=select,
        score_threshold=score_threshold,
        mask_threshold=selection_mask_threshold,
        nms_iou=nms_iou,
        max_masks=max_masks,
    )

    base_info = {
        "num_selected": int(selected.numel()),
        "max_score": float(scores.max().item()) if scores.numel() else math.nan,
        "selected_score": math.nan,
        "mask_logit_hw": list(pred_masks.shape[-2:]),
    }
    if selected.numel() == 0:
        return torch.zeros((orig_h, orig_w), dtype=torch.float32), base_info

    selected_probs = torch.sigmoid(pred_masks[selected].float())
    upsampled = restore_model_probabilities(
        selected_probs,
        original_size=(orig_h, orig_w),
        spatial_transform=spatial_transform,
    )
    prob_mask = upsampled.max(dim=0).values.cpu()
    base_info["selected_score"] = float(scores[selected].max().item())
    return prob_mask, base_info


def restore_model_probabilities(
    probabilities: torch.Tensor,
    original_size: Tuple[int, int],
    spatial_transform: Optional[dict] = None,
) -> torch.Tensor:
    """Map [N,h,w] SAM3 mask probabilities back to the source image domain.

    ``stretch`` deliberately retains the historic direct-resize calculation,
    allowing older checkpoints/configs to reproduce their existing outputs.
    """
    orig_h, orig_w = (int(original_size[0]), int(original_size[1]))
    if spatial_transform is None:
        return F.interpolate(
            probabilities.unsqueeze(1),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

    geometry = SpatialTransform.from_dict(spatial_transform)
    if geometry.mode == "stretch":
        return F.interpolate(
            probabilities.unsqueeze(1),
            size=(orig_h, orig_w),
            mode="bilinear",
            align_corners=False,
        ).squeeze(1)

    square_probs = F.interpolate(
        probabilities.unsqueeze(1),
        size=(geometry.target_size, geometry.target_size),
        mode="bilinear",
        align_corners=False,
    )
    x0, y0, x1, y1 = geometry.content_box_xyxy
    content_probs = square_probs[:, :, y0:y1, x0:x1]
    return F.interpolate(
        content_probs,
        size=(orig_h, orig_w),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)


TTAOps = Tuple[str, ...]


def tta_flip_dims(tta_name: str) -> List[Tuple[str, TTAOps]]:
    if tta_name == "none":
        return [("orig", ())]
    if tta_name == "hflip":
        return [("orig", ()), ("hflip", ("hflip",))]
    if tta_name == "vflip":
        return [("orig", ()), ("vflip", ("vflip",))]
    if tta_name == "all-flips":
        return [
            ("orig", ()),
            ("hflip", ("hflip",)),
            ("vflip", ("vflip",)),
            ("hvflip", ("vflip", "hflip")),
        ]
    if tta_name == "rot90":
        return [
            ("orig", ()),
            ("rot90", ("rot90",)),
            ("rot180", ("rot180",)),
            ("rot270", ("rot270",)),
        ]
    if tta_name == "all-flips-rot90":
        return [
            ("orig", ()),
            ("hflip", ("hflip",)),
            ("vflip", ("vflip",)),
            ("hvflip", ("vflip", "hflip")),
            ("rot90", ("rot90",)),
            ("rot180", ("rot180",)),
            ("rot270", ("rot270",)),
        ]
    raise ValueError(f"Unknown TTA mode: {tta_name}")


def _apply_tta_ops(tensor: torch.Tensor, ops: TTAOps) -> torch.Tensor:
    out = tensor
    for op in ops:
        if op == "hflip":
            out = torch.flip(out, dims=[-1])
        elif op == "vflip":
            out = torch.flip(out, dims=[-2])
        elif op == "rot90":
            out = torch.rot90(out, k=1, dims=(-2, -1))
        elif op == "rot180":
            out = torch.rot90(out, k=2, dims=(-2, -1))
        elif op == "rot270":
            out = torch.rot90(out, k=3, dims=(-2, -1))
        else:
            raise ValueError(f"Unknown TTA op: {op}")
    return out


def _inverse_tta_ops(tensor: torch.Tensor, ops: TTAOps) -> torch.Tensor:
    inverse_ops = {
        "hflip": "hflip",
        "vflip": "vflip",
        "rot90": "rot270",
        "rot180": "rot180",
        "rot270": "rot90",
    }
    return _apply_tta_ops(tensor, tuple(inverse_ops[op] for op in reversed(ops)))


def make_tta_batch(input_batch, tta_ops: TTAOps):
    if not tta_ops:
        return input_batch
    transformed_img_batch = _apply_tta_ops(input_batch.img_batch, tta_ops).contiguous()
    if hasattr(input_batch, "__dataclass_fields__"):
        return replace(input_batch, img_batch=transformed_img_batch)
    input_batch.img_batch = transformed_img_batch
    return input_batch


def inverse_tta_masks(pred_masks: torch.Tensor, tta_ops: TTAOps) -> torch.Tensor:
    if not tta_ops:
        return pred_masks
    return _inverse_tta_ops(pred_masks, tta_ops)


def tta_prediction_to_binary_mask(
    tta_outputs: Sequence[Tuple[torch.Tensor, torch.Tensor]],
    batch_idx: int,
    original_size: Tuple[int, int],
    select: str,
    score_threshold: float,
    mask_threshold: float,
    nms_iou: float,
    max_masks: int,
    spatial_transform: Optional[dict] = None,
) -> Tuple[torch.Tensor, dict]:
    prob_maps = []
    infos = []
    for pred_logits_batch, pred_masks_batch in tta_outputs:
        prob_mask, info = prediction_to_prob_mask(
            pred_logits=pred_logits_batch[batch_idx],
            pred_masks=pred_masks_batch[batch_idx],
            original_size=original_size,
            select=select,
            score_threshold=score_threshold,
            nms_iou=nms_iou,
            max_masks=max_masks,
            selection_mask_threshold=mask_threshold,
            spatial_transform=spatial_transform,
        )
        prob_maps.append(prob_mask)
        infos.append(info)

    mean_prob = torch.stack(prob_maps, dim=0).mean(dim=0)
    pred_mask = mean_prob > mask_threshold
    selected_scores = [
        info["selected_score"] for info in infos if not math.isnan(info["selected_score"])
    ]
    return pred_mask, {
        "num_selected": int(sum(info["num_selected"] for info in infos)),
        "max_score": float(max(info["max_score"] for info in infos)),
        "selected_score": float(max(selected_scores)) if selected_scores else math.nan,
        "pred_area": int(pred_mask.sum().item()),
        "mask_logit_hw": infos[0]["mask_logit_hw"] if infos else None,
        "tta_views": len(infos),
    }


def dice_from_masks(pred_mask: torch.Tensor, gt_mask: torch.Tensor) -> Tuple[float, int, int, int]:
    pred_mask = pred_mask.bool()
    gt_mask = gt_mask.bool()
    intersection = int(torch.logical_and(pred_mask, gt_mask).sum().item())
    pred_area = int(pred_mask.sum().item())
    gt_area = int(gt_mask.sum().item())
    denom = pred_area + gt_area
    dice = 1.0 if denom == 0 else (2.0 * intersection / denom)
    return dice, intersection, pred_area, gt_area


def amp_context(device: torch.device, enabled: bool, dtype_name: str):
    if not enabled or device.type != "cuda":
        return nullcontext()
    dtype = torch.bfloat16 if dtype_name == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)


def evaluate_checkpoint(
    model,
    weights_path: Path,
    dataloader: DataLoader,
    device: torch.device,
    select: str,
    score_threshold: float,
    mask_threshold: float,
    nms_iou: float,
    max_masks: int,
    use_amp: bool,
    amp_dtype: str,
    tta: str,
    num_samples: Optional[int] = None,
) -> Tuple[dict, List[dict]]:
    print(f"\nLoading LoRA weights: {weights_path}")
    load_lora_weights_checked(model, weights_path)
    model.eval()

    per_image: List[dict] = []
    totals = {"intersection": 0, "pred_area": 0, "gt_area": 0}

    seen = 0
    tta_views = tta_flip_dims(tta)
    with torch.no_grad():
        for batch in tqdm(dataloader, desc=weights_path.parent.name, leave=False):
            input_batch = move_to_device(batch["input"], device)
            tta_outputs = []
            for _, flip_dims in tta_views:
                tta_batch = make_tta_batch(input_batch, flip_dims)
                with amp_context(device, use_amp, amp_dtype):
                    outputs = model(tta_batch)
                final_outputs = extract_final_outputs(outputs)

                pred_logits_batch = final_outputs["pred_logits"].detach().cpu()
                pred_masks_batch = inverse_tta_masks(
                    final_outputs["pred_masks"].detach().cpu(),
                    flip_dims,
                )
                tta_outputs.append((pred_logits_batch, pred_masks_batch))

            for batch_idx, meta in enumerate(batch["metas"]):
                if num_samples is not None and seen >= num_samples:
                    break
                pred_mask, pred_info = tta_prediction_to_binary_mask(
                    tta_outputs=tta_outputs,
                    batch_idx=batch_idx,
                    original_size=meta["original_size"],
                    select=select,
                    score_threshold=score_threshold,
                    mask_threshold=mask_threshold,
                    nms_iou=nms_iou,
                    max_masks=max_masks,
                    spatial_transform=meta.get("spatial_transform"),
                )
                dice, intersection, pred_area, gt_area = dice_from_masks(pred_mask, meta["gt_mask"])
                totals["intersection"] += intersection
                totals["pred_area"] += pred_area
                totals["gt_area"] += gt_area
                per_image.append(
                    {
                        "image_id": int(meta["image_id"]),
                        "file_name": meta["file_name"],
                        "dice": dice,
                        "intersection": intersection,
                        "pred_area": pred_area,
                        "gt_area": gt_area,
                        **pred_info,
                    }
                )
                seen += 1
            if num_samples is not None and seen >= num_samples:
                break

    dice_values = [row["dice"] for row in per_image]
    global_denom = totals["pred_area"] + totals["gt_area"]
    summary = {
        "weights": str(weights_path),
        "run": str(weights_path.parent),
        "num_images": len(per_image),
        "mean_dice": float(np.mean(dice_values)) if dice_values else math.nan,
        "median_dice": float(np.median(dice_values)) if dice_values else math.nan,
        "min_dice": float(np.min(dice_values)) if dice_values else math.nan,
        "max_dice": float(np.max(dice_values)) if dice_values else math.nan,
        "global_dice": float(2.0 * totals["intersection"] / global_denom) if global_denom else math.nan,
        "total_intersection": totals["intersection"],
        "total_pred_area": totals["pred_area"],
        "total_gt_area": totals["gt_area"],
        "empty_pred_images": int(sum(row["pred_area"] == 0 for row in per_image)),
        "mean_selected_masks": float(np.mean([row["num_selected"] for row in per_image]))
        if per_image
        else math.nan,
        "mean_max_score": float(np.mean([row["max_score"] for row in per_image]))
        if per_image
        else math.nan,
        "mask_logit_hw": per_image[0]["mask_logit_hw"] if per_image else None,
        "tta": tta,
        "tta_views": len(tta_views),
    }
    print(
        f"Dice | mean={summary['mean_dice']:.4f} | "
        f"global={summary['global_dice']:.4f} | "
        f"empty_pred={summary['empty_pred_images']}/{summary['num_images']} | "
        f"mask_logits={summary['mask_logit_hw']}"
    )
    return summary, per_image


def discover_checkpoints(
    sweep_root: Path,
    weight_names: Sequence[str],
    explicit_weights: Optional[Sequence[str]],
    explicit_config: Optional[str],
) -> List[CheckpointItem]:
    if explicit_weights:
        items = []
        for weight in explicit_weights:
            weights_path = Path(weight)
            config_path = Path(explicit_config) if explicit_config else weights_path.parent / "run_config.yaml"
            if not config_path.exists():
                raise FileNotFoundError(
                    f"Config not found for {weights_path}. Pass --config or place run_config.yaml next to weights."
                )
            items.append(CheckpointItem(weights_path=weights_path, config_path=config_path))
        return items

    root = Path(sweep_root)
    items = []
    for name in weight_names:
        for weights_path in sorted(root.rglob(name)):
            config_path = weights_path.parent / "run_config.yaml"
            if not config_path.exists():
                print(f"Skipping {weights_path}: missing {config_path}")
                continue
            items.append(CheckpointItem(weights_path=weights_path, config_path=config_path))

    # Stable order: group by sweep branch/run directory, then weight filename.
    return sorted(items, key=lambda item: str(item.weights_path))


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "weights",
        "run",
        "num_images",
        "mean_dice",
        "global_dice",
        "median_dice",
        "min_dice",
        "max_dice",
        "empty_pred_images",
        "mean_selected_masks",
        "mean_max_score",
        "mask_logit_hw",
        "tta",
        "tta_views",
        "total_intersection",
        "total_pred_area",
        "total_gt_area",
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key) for key in fieldnames})


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(payload, f, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute valid Dice for SAM3 LoRA weights.")
    parser.add_argument("--val-data-dir", type=str, default="data/mvaa_task3_512/valid")
    parser.add_argument("--sweep-root", type=str, default="outputs/sweeps")
    parser.add_argument("--weights", type=str, nargs="*", default=None)
    parser.add_argument(
        "--weight-name",
        type=str,
        action="append",
        default=None,
        help="Checkpoint filename to scan under --sweep-root. Can be repeated.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Config YAML for --weights. If omitted, uses run_config.yaml next to each weight.",
    )
    parser.add_argument("--output-csv", type=str, default=None)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument("--per-image-json", type=str, default=None)
    parser.add_argument("--list-checkpoints", action="store_true")

    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument(
        "--image-preprocess",
        choices=["auto", *PREPROCESS_MODES],
        default="auto",
        help=(
            "Square-input geometry. 'auto' reads training.image_preprocess from "
            "run_config.yaml and falls back to legacy stretch."
        ),
    )
    parser.add_argument("--prompt", type=str, default=None)
    parser.add_argument("--include-empty-gt", action="store_true")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use: auto, cpu, cuda, cuda:0, ...",
    )
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16")

    parser.add_argument("--select", choices=["top1", "union", "nms"], default="top1")
    parser.add_argument("--score-threshold", type=float, default=0.0)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--max-masks", type=int, default=100)
    parser.add_argument(
        "--tta",
        choices=["none", "hflip", "vflip", "all-flips", "rot90", "all-flips-rot90"],
        default="none",
        help=(
            "Test-time augmentation. hflip/vflip add original+one flip; "
            "all-flips uses original, hflip, vflip, and hvflip; "
            "rot90 uses original plus 90/180/270 rotations; "
            "all-flips-rot90 combines both sets."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    weight_names = args.weight_name or ["best_lora_weights.pt"]
    checkpoints = discover_checkpoints(
        sweep_root=Path(args.sweep_root),
        weight_names=weight_names,
        explicit_weights=args.weights,
        explicit_config=args.config,
    )
    if not checkpoints:
        raise FileNotFoundError("No checkpoints found.")

    if args.list_checkpoints:
        for item in checkpoints:
            print(f"{item.weights_path}\tconfig={item.config_path}")
        return

    load_runtime_dependencies()

    first_config = load_yaml(checkpoints[0].config_path)
    image_preprocess = (
        str(first_config.get("training", {}).get("image_preprocess", "stretch"))
        if args.image_preprocess == "auto"
        else args.image_preprocess
    )
    image_preprocess = validate_preprocess_mode(image_preprocess)
    dataset = ValidDiceDataset(
        val_data_dir=Path(args.val_data_dir),
        resolution=args.resolution,
        prompt=args.prompt,
        skip_empty_gt=not args.include_empty_gt,
        image_preprocess=image_preprocess,
    )
    if len(dataset) == 0:
        raise RuntimeError("No validation images selected.")

    batch_size = args.batch_size or int(first_config.get("training", {}).get("batch_size", 1))
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collate_for_inference,
    )
    print(
        f"Validation images: {len(dataset)} | prompt='{dataset.default_prompt}' | "
        f"input={args.resolution}x{args.resolution} ({image_preprocess}) | batch_size={batch_size}"
    )
    print(
        f"Postprocess: select={args.select}, score_threshold={args.score_threshold}, "
        f"mask_threshold={args.mask_threshold}, tta={args.tta}"
    )

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    elif args.device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU")
        device = torch.device("cpu")
    else:
        device = torch.device(args.device)
    summaries: List[dict] = []
    per_checkpoint_images: Dict[str, List[dict]] = {}
    model = None
    active_signature = None

    for item in checkpoints:
        config = load_yaml(item.config_path)
        signature = config_signature(config)
        if model is None or signature != active_signature:
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model = build_lora_model(config, device)
            active_signature = signature

        summary, per_image = evaluate_checkpoint(
            model=model,
            weights_path=item.weights_path,
            dataloader=dataloader,
            device=device,
            select=args.select,
            score_threshold=args.score_threshold,
            mask_threshold=args.mask_threshold,
            nms_iou=args.nms_iou,
            max_masks=args.max_masks,
            use_amp=not args.no_amp,
            amp_dtype=args.amp_dtype,
            tta=args.tta,
            num_samples=args.num_samples,
        )
        summary["config"] = str(item.config_path)
        summaries.append(summary)
        per_checkpoint_images[str(item.weights_path)] = per_image

    summaries = sorted(summaries, key=lambda row: row["mean_dice"], reverse=True)
    print("\nBest checkpoints by mean Dice:")
    for row in summaries[:10]:
        print(f"  {row['mean_dice']:.4f}  {row['global_dice']:.4f}  {row['weights']}")

    if args.output_csv:
        write_csv(Path(args.output_csv), summaries)
        print(f"\nWrote CSV: {args.output_csv}")
    if args.output_json:
        write_json(Path(args.output_json), summaries)
        print(f"Wrote JSON: {args.output_json}")
    if args.per_image_json:
        write_json(Path(args.per_image_json), per_checkpoint_images)
        print(f"Wrote per-image JSON: {args.per_image_json}")


if __name__ == "__main__":
    main()

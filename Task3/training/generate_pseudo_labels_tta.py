#!/usr/bin/env python3
"""Generate TTA pseudo labels and a merged self-training COCO dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import infer_valid_dice as ivd
import yaml


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
DEFAULT_UNLABELED_IMAGES = (
    "/mnt/nas1/disk02/jiexu/DataSet/MVAA/Task3/Res-512/ssl/120/unlabeled/images"
)


@dataclass(frozen=True)
class ImageItem:
    path: Path
    rel_path: Path
    case_id: str


class UnlabeledImageDataset:
    def __init__(
        self,
        images_dir: Path,
        resolution: int,
        prompt: str,
        recursive: bool = True,
        limit: Optional[int] = None,
        image_preprocess: str = "stretch",
    ):
        self.images_dir = Path(images_dir)
        self.resolution = int(resolution)
        self.prompt = prompt.lower()
        self.image_preprocess = ivd.validate_preprocess_mode(image_preprocess)
        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory does not exist: {self.images_dir}")
        iterator = self.images_dir.rglob("*") if recursive else self.images_dir.iterdir()
        paths = sorted(
            path
            for path in iterator
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        )
        if limit is not None:
            paths = paths[: int(limit)]
        if not paths:
            raise FileNotFoundError(f"No images found under {self.images_dir}")
        self.items = [
            ImageItem(path=path, rel_path=path.relative_to(self.images_dir), case_id=path.stem)
            for path in paths
        ]
        self.transform = ivd.v2.Compose(
            [
                ivd.v2.ToImage(),
                ivd.v2.ToDtype(ivd.torch.float32, scale=True),
                ivd.v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        pil_image = ivd.PILImage.open(item.path).convert("RGB")
        orig_w, orig_h = pil_image.size
        spatial_transform = ivd.build_spatial_transform(
            orig_w, orig_h, self.resolution, self.image_preprocess
        )
        model_image = ivd.preprocess_pil_image(pil_image, spatial_transform, ivd.PILImage.BILINEAR)
        image_tensor = self.transform(model_image)
        image_obj = ivd.Image(
            data=image_tensor,
            objects=[],
            size=(self.resolution, self.resolution),
        )
        query = ivd.FindQueryLoaded(
            query_text=self.prompt,
            image_id=0,
            object_ids_output=[],
            is_exhaustive=True,
            query_processing_order=0,
            inference_metadata=ivd.InferenceMetadata(
                coco_image_id=idx,
                original_image_id=idx,
                original_category_id=0,
                original_size=(orig_h, orig_w),
                object_id=-1,
                frame_index=-1,
            ),
        )
        return {
            "datapoint": ivd.Datapoint(
                find_queries=[query],
                images=[image_obj],
                raw_images=[model_image],
            ),
            "index": idx,
            "path": item.path,
            "rel_path": item.rel_path,
            "case_id": item.case_id,
            "original_size": (orig_h, orig_w),
            "spatial_transform": spatial_transform.as_dict(),
        }


def collate_for_prediction(batch: Sequence[dict]) -> dict:
    datapoints = [item["datapoint"] for item in batch]
    batch_dict = ivd.collate_fn_api(datapoints, dict_key="input", with_seg_masks=True)
    metas = [
        {
            "path": item["path"],
            "rel_path": item["rel_path"],
            "case_id": item["case_id"],
            "index": item["index"],
            "original_size": item["original_size"],
            "spatial_transform": item["spatial_transform"],
        }
        for item in batch
    ]
    return {"input": batch_dict["input"], "metas": metas}


def parse_size_from_image(path: Path) -> Tuple[int, int]:
    with ivd.PILImage.open(path) as image:
        return image.size


def resolve_device(device_arg: str):
    if device_arg == "auto":
        return ivd.torch.device("cuda" if ivd.torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda") and not ivd.torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU")
        return ivd.torch.device("cpu")
    return ivd.torch.device(device_arg)


def safe_name(prefix: str, rel_path: Path) -> str:
    stem = "__".join(rel_path.with_suffix("").parts)
    return f"{prefix}__{stem}{rel_path.suffix.lower()}"


def copy_or_link(src: Path, dst: Path, link: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if link:
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def encode_binary_mask(mask_np) -> Tuple[dict, int, List[float]]:
    mask_u8 = mask_np.astype("uint8")
    rle = ivd.mask_utils.encode(ivd.np.asfortranarray(mask_u8))
    if isinstance(rle.get("counts"), bytes):
        rle["counts"] = rle["counts"].decode("utf-8")
    area = int(ivd.mask_utils.area(rle))
    bbox = [float(x) for x in ivd.mask_utils.toBbox(rle).tolist()]
    return rle, area, bbox


def binary_entropy(prob_map) -> Tuple[float, float]:
    p = ivd.np.asarray(prob_map, dtype=ivd.np.float32)
    p = ivd.np.clip(p, 1e-6, 1.0 - 1e-6)
    entropy = -(p * ivd.np.log(p) + (1.0 - p) * ivd.np.log(1.0 - p))
    return float(entropy.sum()), float(entropy.mean())


def prob_to_u8(prob_map):
    return ivd.np.clip(ivd.np.rint(prob_map * 255.0), 0, 255).astype("uint8")


def save_u8_png(array, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ivd.PILImage.fromarray(array).save(path)


def tta_prediction_to_prob_mask(
    tta_outputs,
    batch_idx: int,
    original_size: Tuple[int, int],
    args: argparse.Namespace,
    spatial_transform: Optional[dict] = None,
):
    prob_maps = []
    infos = []
    for pred_logits_batch, pred_masks_batch in tta_outputs:
        prob_mask, info = ivd.prediction_to_prob_mask(
            pred_logits=pred_logits_batch[batch_idx],
            pred_masks=pred_masks_batch[batch_idx],
            original_size=original_size,
            select=args.select,
            score_threshold=args.score_threshold,
            nms_iou=args.nms_iou,
            max_masks=args.max_masks,
            selection_mask_threshold=args.mask_threshold,
            spatial_transform=spatial_transform,
        )
        prob_maps.append(prob_mask)
        infos.append(info)
    mean_prob = ivd.torch.stack(prob_maps, dim=0).mean(dim=0)
    selected_scores = [
        info["selected_score"] for info in infos if not math.isnan(info["selected_score"])
    ]
    return mean_prob, {
        "num_selected": int(sum(info["num_selected"] for info in infos)),
        "max_score": float(max(info["max_score"] for info in infos)),
        "selected_score": float(max(selected_scores)) if selected_scores else math.nan,
        "mask_logit_hw": infos[0]["mask_logit_hw"] if infos else None,
        "tta_views": len(infos),
    }


def generate_probability_maps(model, dataloader, output_root: Path, device, args) -> List[dict]:
    raw_prob_dir = output_root / "pseudo_probs_raw_u8"
    tta_views = ivd.tta_flip_dims(args.tta)
    rows: List[dict] = []

    with ivd.torch.no_grad():
        for batch in ivd.tqdm(dataloader, desc="TTA pseudo probs"):
            input_batch = ivd.move_to_device(batch["input"], device)
            tta_outputs = []
            for _, flip_dims in tta_views:
                tta_batch = ivd.make_tta_batch(input_batch, flip_dims)
                with ivd.amp_context(device, not args.no_amp, args.amp_dtype):
                    outputs = model(tta_batch)
                final_outputs = ivd.extract_final_outputs(outputs)
                pred_logits_batch = final_outputs["pred_logits"].detach().cpu()
                pred_masks_batch = ivd.inverse_tta_masks(
                    final_outputs["pred_masks"].detach().cpu(),
                    flip_dims,
                )
                tta_outputs.append((pred_logits_batch, pred_masks_batch))

            for batch_idx, meta in enumerate(batch["metas"]):
                prob_mask, pred_info = tta_prediction_to_prob_mask(
                    tta_outputs=tta_outputs,
                    batch_idx=batch_idx,
                    original_size=meta["original_size"],
                    args=args,
                    spatial_transform=meta.get("spatial_transform"),
                )
                prob_np = prob_mask.cpu().numpy().astype("float32")
                entropy_sum, entropy_mean = binary_entropy(prob_np)
                raw_name = safe_name("pseudo", meta["rel_path"])
                raw_path = raw_prob_dir / raw_name
                save_u8_png(prob_to_u8(prob_np), raw_path)
                rows.append(
                    {
                        "image": str(meta["path"]),
                        "rel_path": meta["rel_path"].as_posix(),
                        "case_id": meta["case_id"],
                        "raw_prob": str(raw_path),
                        "width": int(meta["original_size"][1]),
                        "height": int(meta["original_size"][0]),
                        "entropy_sum": entropy_sum,
                        "entropy_mean": entropy_mean,
                        **pred_info,
                    }
                )
    return rows


def generate_probability_maps_ensemble(
    model,
    dataloader,
    weights_paths: Sequence[Path],
    output_root: Path,
    device,
    args,
) -> List[dict]:
    raw_prob_dir = output_root / "pseudo_probs_raw_u8"
    tta_views = ivd.tta_flip_dims(args.tta)
    prob_sums: List[Optional[object]] = [None for _ in range(len(dataloader.dataset))]
    base_rows: List[Optional[dict]] = [None for _ in range(len(dataloader.dataset))]
    per_model_infos: List[List[Optional[dict]]] = []

    for model_idx, weights_path in enumerate(weights_paths):
        print(f"\nLoading LoRA weights [{model_idx + 1}/{len(weights_paths)}]: {weights_path}")
        ivd.load_lora_weights_checked(model, weights_path)
        model.eval()
        model_infos: List[Optional[dict]] = [None for _ in range(len(dataloader.dataset))]

        with ivd.torch.no_grad():
            for batch in ivd.tqdm(
                dataloader,
                desc=f"TTA pseudo probs model {model_idx + 1}/{len(weights_paths)}",
            ):
                input_batch = ivd.move_to_device(batch["input"], device)
                tta_outputs = []
                for _, flip_dims in tta_views:
                    tta_batch = ivd.make_tta_batch(input_batch, flip_dims)
                    with ivd.amp_context(device, not args.no_amp, args.amp_dtype):
                        outputs = model(tta_batch)
                    final_outputs = ivd.extract_final_outputs(outputs)
                    pred_logits_batch = final_outputs["pred_logits"].detach().cpu()
                    pred_masks_batch = ivd.inverse_tta_masks(
                        final_outputs["pred_masks"].detach().cpu(),
                        flip_dims,
                    )
                    tta_outputs.append((pred_logits_batch, pred_masks_batch))

                for batch_idx, meta in enumerate(batch["metas"]):
                    dataset_idx = int(meta["index"])
                    prob_mask, pred_info = tta_prediction_to_prob_mask(
                        tta_outputs=tta_outputs,
                        batch_idx=batch_idx,
                        original_size=meta["original_size"],
                        args=args,
                        spatial_transform=meta.get("spatial_transform"),
                    )
                    prob_float = prob_mask.detach().cpu().float()
                    if prob_sums[dataset_idx] is None:
                        prob_sums[dataset_idx] = prob_float
                    else:
                        prob_sums[dataset_idx] += prob_float
                    model_infos[dataset_idx] = pred_info
                    if base_rows[dataset_idx] is None:
                        base_rows[dataset_idx] = {
                            "image": str(meta["path"]),
                            "rel_path": meta["rel_path"].as_posix(),
                            "case_id": meta["case_id"],
                            "width": int(meta["original_size"][1]),
                            "height": int(meta["original_size"][0]),
                        }

        per_model_infos.append(model_infos)

    rows: List[dict] = []
    for dataset_idx, base_row in enumerate(base_rows):
        if base_row is None or prob_sums[dataset_idx] is None:
            raise RuntimeError(f"Missing probability map for dataset index {dataset_idx}")
        mean_prob = prob_sums[dataset_idx] / float(len(weights_paths))
        prob_np = mean_prob.cpu().numpy().astype("float32")
        entropy_sum, entropy_mean = binary_entropy(prob_np)

        raw_name = safe_name("pseudo", Path(base_row["rel_path"]))
        raw_path = raw_prob_dir / raw_name
        save_u8_png(prob_to_u8(prob_np), raw_path)

        model_infos = [infos[dataset_idx] for infos in per_model_infos]
        if any(info is None for info in model_infos):
            raise RuntimeError(f"Missing prediction info for dataset index {dataset_idx}")
        selected_scores = [
            info["selected_score"]
            for info in model_infos
            if not math.isnan(info["selected_score"])
        ]
        max_scores = [
            info["max_score"] for info in model_infos if not math.isnan(info["max_score"])
        ]
        first_info = model_infos[0]
        rows.append(
            {
                **base_row,
                "raw_prob": str(raw_path),
                "entropy_sum": entropy_sum,
                "entropy_mean": entropy_mean,
                "ensemble_size": len(weights_paths),
                "num_selected": int(sum(info["num_selected"] for info in model_infos)),
                "max_score": float(max(max_scores)) if max_scores else math.nan,
                "selected_score": float(max(selected_scores)) if selected_scores else math.nan,
                "mask_logit_hw": first_info["mask_logit_hw"],
                "tta_views": first_info["tta_views"],
            }
        )
    return rows


def add_labeled_train(coco_out, labeled_data_dir: Path, train_dst: Path, next_image_id: int, next_ann_id: int, link_images: bool):
    train_src = labeled_data_dir / "train"
    with (train_src / "_annotations.coco.json").open("r", encoding="utf-8") as f:
        labeled = json.load(f)
    id_map = {}
    for image in labeled["images"]:
        old_id = int(image["id"])
        dst_name = safe_name("labeled", Path(image["file_name"]))
        copy_or_link(train_src / image["file_name"], train_dst / dst_name, link=link_images)
        id_map[old_id] = next_image_id
        coco_out["images"].append(
            {
                **image,
                "id": next_image_id,
                "file_name": dst_name,
                "source": "labeled",
            }
        )
        next_image_id += 1

    for ann in labeled.get("annotations", []):
        new_ann = dict(ann)
        new_ann["id"] = next_ann_id
        new_ann["image_id"] = id_map[int(ann["image_id"])]
        coco_out["annotations"].append(new_ann)
        next_ann_id += 1
    return next_image_id, next_ann_id, len(id_map), len(labeled.get("annotations", []))


def copy_valid_split(labeled_data_dir: Path, data_out_dir: Path, link_images: bool) -> None:
    valid_src = labeled_data_dir / "valid"
    valid_dst = data_out_dir / "valid"
    valid_dst.mkdir(parents=True, exist_ok=True)
    for path in valid_src.iterdir():
        dst = valid_dst / path.name
        if path.name == "_annotations.coco.json":
            shutil.copy2(path, dst)
        elif path.is_file():
            copy_or_link(path, dst, link=link_images)


def threshold_ge_u8(threshold: float) -> int:
    return int(ivd.np.ceil(float(threshold) * 255.0))


def threshold_le_u8(threshold: float) -> int:
    return int(ivd.np.floor(float(threshold) * 255.0))


def build_self_training_dataset(rows: List[dict], output_root: Path, data_out_dir: Path, args) -> dict:
    labeled_data_dir = Path(args.labeled_data_dir)
    train_dst = data_out_dir / "train"
    train_dst.mkdir(parents=True, exist_ok=True)
    copy_valid_split(labeled_data_dir, data_out_dir, link_images=args.link_images)

    with (labeled_data_dir / "train" / "_annotations.coco.json").open("r", encoding="utf-8") as f:
        labeled_train = json.load(f)
    coco_out = {
        "images": [],
        "annotations": [],
        "categories": labeled_train.get(
            "categories",
            [{"id": 1, "name": "mitral valve", "supercategory": "medical"}],
        ),
    }
    next_image_id, next_ann_id = 1, 1
    next_image_id, next_ann_id, labeled_images, labeled_annotations = add_labeled_train(
        coco_out,
        labeled_data_dir,
        train_dst,
        next_image_id,
        next_ann_id,
        link_images=args.link_images,
    )

    keep_count = max(1, int(math.ceil(len(rows) * float(args.keep_fraction))))
    ranked_rows = sorted(rows, key=lambda row: (row["entropy_sum"], row["rel_path"]))
    keep_rel_paths = {row["rel_path"] for row in ranked_rows[:keep_count]}
    rank_by_rel_path = {
        row["rel_path"]: rank for rank, row in enumerate(ranked_rows, start=1)
    }

    fg_dir = output_root / f"pseudo_masks_fg_ge_{args.fixmatch_foreground_threshold:g}"
    valid_dir = output_root / (
        f"pseudo_valid_bg_le_{args.fixmatch_background_threshold:g}_or_fg_ge_"
        f"{args.fixmatch_foreground_threshold:g}"
    )
    bbox_dir = output_root / f"pseudo_masks_bbox_ge_{args.bbox_threshold:g}"
    label_dir = output_root / "pseudo_labels_0_1_255"
    train_valid_dir = train_dst / "valid_regions"
    for path in [fg_dir, valid_dir, bbox_dir, label_dir, train_valid_dir]:
        path.mkdir(parents=True, exist_ok=True)

    fg_thr = threshold_ge_u8(args.fixmatch_foreground_threshold)
    bg_thr = threshold_le_u8(args.fixmatch_background_threshold)
    bbox_thr = threshold_ge_u8(args.bbox_threshold)

    pseudo_seen = 0
    pseudo_entropy_kept = 0
    pseudo_images_added = 0
    pseudo_annotations_added = 0
    skipped_uncertain = 0
    skipped_empty_or_small = 0
    manifest_rows = []

    for row in rows:
        pseudo_seen += 1
        entropy_rank = rank_by_rel_path[row["rel_path"]]
        selected_by_entropy = row["rel_path"] in keep_rel_paths
        if selected_by_entropy:
            pseudo_entropy_kept += 1
        else:
            skipped_uncertain += 1

        raw_u8 = ivd.np.array(ivd.PILImage.open(row["raw_prob"]).convert("L"))
        fg_mask = raw_u8 >= fg_thr
        valid_mask = (raw_u8 >= fg_thr) | (raw_u8 <= bg_thr)
        bbox_mask = raw_u8 >= bbox_thr
        if not bbox_mask.any():
            bbox_mask = fg_mask

        raw_name = Path(row["raw_prob"]).name
        fg_path = fg_dir / raw_name
        valid_path = valid_dir / raw_name
        bbox_path = bbox_dir / raw_name
        label_path = label_dir / raw_name
        save_u8_png(fg_mask.astype("uint8") * 255, fg_path)
        save_u8_png(valid_mask.astype("uint8") * 255, valid_path)
        save_u8_png(bbox_mask.astype("uint8") * 255, bbox_path)
        label_u8 = ivd.np.full(raw_u8.shape, 255, dtype="uint8")
        label_u8[raw_u8 <= bg_thr] = 0
        label_u8[raw_u8 >= fg_thr] = 1
        save_u8_png(label_u8, label_path)

        fg_area = int(fg_mask.sum())
        valid_area = int(valid_mask.sum())
        bbox_area = int(bbox_mask.sum())
        skip_reason = ""
        added_to_train = 0
        if not selected_by_entropy:
            skip_reason = "uncertainty_bottom_50_percent"
        elif fg_area < int(args.min_area) and not args.include_empty_pseudo_images:
            skipped_empty_or_small += 1
            skip_reason = "foreground_empty_or_small"
        else:
            src_img = Path(row["image"])
            dst_name = safe_name("pseudo", Path(row["rel_path"]))
            copy_or_link(src_img, train_dst / dst_name, link=args.link_images)
            coco_out["images"].append(
                {
                    "id": next_image_id,
                    "file_name": dst_name,
                    "width": int(row["width"]),
                    "height": int(row["height"]),
                    "source": "pseudo",
                    "entropy_rank": entropy_rank,
                    "entropy_sum": row["entropy_sum"],
                    "entropy_mean": row["entropy_mean"],
                }
            )
            pseudo_images_added += 1
            train_valid_name = f"{Path(dst_name).stem}.png"
            shutil.copy2(valid_path, train_valid_dir / train_valid_name)

            if fg_area >= int(args.min_area):
                fg_rle, fg_rle_area, _ = encode_binary_mask(fg_mask)
                bbox_rle, _, bbox = encode_binary_mask(bbox_mask)
                coco_out["annotations"].append(
                    {
                        "id": next_ann_id,
                        "image_id": next_image_id,
                        "category_id": 1,
                        "segmentation": fg_rle,
                        "area": fg_rle_area,
                        "bbox": bbox,
                        "iscrowd": 0,
                        "mask_valid_region": f"valid_regions/{train_valid_name}",
                        "bbox_segmentation": bbox_rle,
                        "pseudo_label_type": "tta_entropy_top50_fixmatch_ignore",
                        "foreground_threshold": args.fixmatch_foreground_threshold,
                        "background_threshold": args.fixmatch_background_threshold,
                        "bbox_threshold": args.bbox_threshold,
                        "entropy_rank": entropy_rank,
                        "entropy_sum": row["entropy_sum"],
                        "entropy_mean": row["entropy_mean"],
                    }
                )
                next_ann_id += 1
                pseudo_annotations_added += 1
                added_to_train = 1
            else:
                skipped_empty_or_small += 1
            next_image_id += 1

        manifest_rows.append(
            {
                **row,
                "entropy_rank": entropy_rank,
                "selected_by_entropy": int(selected_by_entropy),
                "uncertainty_discarded": int(not selected_by_entropy),
                "foreground_mask": str(fg_path),
                "valid_region_mask": str(valid_path),
                "bbox_mask": str(bbox_path),
                "fixmatch_label_0_1_255": str(label_path),
                "foreground_area": fg_area,
                "valid_area": valid_area,
                "bbox_area": bbox_area,
                "added_to_train": added_to_train,
                "skip_reason": skip_reason,
            }
        )

    with (train_dst / "_annotations.coco.json").open("w", encoding="utf-8") as f:
        json.dump(coco_out, f, ensure_ascii=False, indent=2)

    return {
        "manifest_rows": manifest_rows,
        "labeled_train_images": labeled_images,
        "labeled_train_annotations": labeled_annotations,
        "pseudo_images_seen": pseudo_seen,
        "pseudo_entropy_keep_count": keep_count,
        "pseudo_entropy_kept": pseudo_entropy_kept,
        "pseudo_images_added": pseudo_images_added,
        "pseudo_annotations_added": pseudo_annotations_added,
        "pseudo_skipped_uncertain": skipped_uncertain,
        "pseudo_skipped_empty_or_small": skipped_empty_or_small,
        "train_images": len(coco_out["images"]),
        "train_annotations": len(coco_out["annotations"]),
    }


def write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate TTA pseudo labels for MVAA Task3 unlabeled images."
    )
    parser.add_argument("--unlabeled-images-dir", default=DEFAULT_UNLABELED_IMAGES)
    parser.add_argument("--labeled-data-dir", default="data/mvaa_task3_512")
    parser.add_argument(
        "--output-root",
        default="outputs/pseudo_labels/mvaa_task3_tta_union_s03_fixmatch095_top50",
    )
    parser.add_argument(
        "--data-out-dir",
        default="data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        default=["outputs/sweeps/mvaa_task3_from_sam3/rank16_lr_2e-4/best_lora_weights.pt"],
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("--prompt", default="mitral valve")
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument(
        "--image-preprocess",
        choices=["auto", *ivd.PREPROCESS_MODES],
        default="auto",
        help="Square-input geometry. auto uses training.image_preprocess from run_config.yaml.",
    )
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--list-images", action="store_true")
    parser.add_argument("--no-recursive", action="store_true")

    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16"], default="bf16")
    parser.add_argument("--select", choices=["top1", "union", "nms"], default="union")
    parser.add_argument("--score-threshold", type=float, default=0.3)
    parser.add_argument("--mask-threshold", type=float, default=0.40)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--max-masks", type=int, default=100)
    parser.add_argument(
        "--tta",
        choices=["none", "hflip", "vflip", "all-flips", "rot90", "all-flips-rot90"],
        default="all-flips",
    )

    parser.add_argument("--keep-fraction", type=float, default=0.5)
    parser.add_argument("--fixmatch-foreground-threshold", type=float, default=0.95)
    parser.add_argument("--fixmatch-background-threshold", type=float, default=0.05)
    parser.add_argument("--bbox-threshold", type=float, default=0.40)
    parser.add_argument("--min-area", type=int, default=16)
    parser.add_argument("--include-empty-pseudo-images", action="store_true")
    parser.add_argument("--link-images", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def normalize_weight_paths(raw_weights: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for raw in raw_weights:
        for part in str(raw).replace(",", " ").split():
            if part:
                paths.append(Path(part))
    if not paths:
        raise ValueError("At least one --weights path is required.")
    return paths


def main() -> None:
    args = parse_args()
    if not 0.0 < float(args.keep_fraction) <= 1.0:
        raise ValueError("--keep-fraction must be in (0, 1].")
    if not 0.5 <= float(args.fixmatch_foreground_threshold) <= 1.0:
        raise ValueError("--fixmatch-foreground-threshold must be in [0.5, 1.0].")
    if not 0.0 <= float(args.fixmatch_background_threshold) <= 0.5:
        raise ValueError("--fixmatch-background-threshold must be in [0.0, 0.5].")

    output_root = Path(args.output_root)
    data_out_dir = Path(args.data_out_dir)
    if (output_root.exists() or data_out_dir.exists()) and not args.overwrite:
        raise FileExistsError(
            f"Output already exists: {output_root} or {data_out_dir}. "
            "Use --overwrite or choose another run name."
        )
    output_root.mkdir(parents=True, exist_ok=True)
    data_out_dir.mkdir(parents=True, exist_ok=True)

    weights_paths = normalize_weight_paths(args.weights)
    for weights_path in weights_paths:
        if not weights_path.exists():
            raise FileNotFoundError(f"Missing weights: {weights_path}")
    config_paths = [
        Path(args.config) if args.config else weights_path.parent / "run_config.yaml"
        for weights_path in weights_paths
    ]
    for config_path in config_paths:
        if not config_path.exists():
            raise FileNotFoundError(f"Missing config: {config_path}")

    config = ivd.load_yaml(config_paths[0])
    image_preprocess = (
        str(config.get("training", {}).get("image_preprocess", "stretch"))
        if args.image_preprocess == "auto"
        else args.image_preprocess
    )
    image_preprocess = ivd.validate_preprocess_mode(image_preprocess)
    ivd.load_runtime_dependencies()
    dataset = UnlabeledImageDataset(
        images_dir=Path(args.unlabeled_images_dir),
        resolution=args.resolution,
        prompt=args.prompt,
        recursive=not args.no_recursive,
        limit=args.limit,
        image_preprocess=image_preprocess,
    )
    if args.list_images:
        for item in dataset.items:
            print(item.path)
        return

    batch_size = args.batch_size or int(config.get("training", {}).get("batch_size", 1))
    dataloader = ivd.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=ivd.torch.cuda.is_available(),
        collate_fn=collate_for_prediction,
    )

    device = resolve_device(args.device)
    print(f"Unlabeled images: {len(dataset)} from {args.unlabeled_images_dir}")
    print(f"Image preprocess: {image_preprocess} -> {args.resolution}x{args.resolution}")
    print(f"Weights ({len(weights_paths)}):")
    for weights_path in weights_paths:
        print(f"  - {weights_path}")
    print(
        f"TTA pseudo: select={args.select}, score_threshold={args.score_threshold}, "
        f"mask_threshold={args.mask_threshold}, tta={args.tta}"
    )
    print(
        f"Filtering: entropy keep_fraction={args.keep_fraction}, "
        f"FixMatch fg>={args.fixmatch_foreground_threshold}, "
        f"bg<={args.fixmatch_background_threshold}"
    )

    model = ivd.build_lora_model(config, device)
    rows = generate_probability_maps_ensemble(
        model=model,
        dataloader=dataloader,
        weights_paths=weights_paths,
        output_root=output_root,
        device=device,
        args=args,
    )
    build_stats = build_self_training_dataset(rows, output_root, data_out_dir, args)
    manifest_rows = build_stats.pop("manifest_rows")
    manifest_csv = output_root / "pseudo_manifest.csv"
    write_csv(manifest_csv, manifest_rows)

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "weights": [str(path) for path in weights_paths],
        "configs": [str(path) for path in config_paths],
        "ensemble_size": len(weights_paths),
        "unlabeled_images_dir": str(Path(args.unlabeled_images_dir)),
        "labeled_data_dir": str(Path(args.labeled_data_dir)),
        "output_root": str(output_root),
        "data_out_dir": str(data_out_dir),
        "num_unlabeled_images": len(rows),
        "resolution": args.resolution,
        "prompt": args.prompt,
        "postprocess": {
            "select": args.select,
            "score_threshold": args.score_threshold,
            "mask_threshold": args.mask_threshold,
            "nms_iou": args.nms_iou,
            "max_masks": args.max_masks,
            "tta": args.tta,
            "tta_views": len(ivd.tta_flip_dims(args.tta)),
        },
        "filters": {
            "entropy": "binary entropy sum over TTA mean foreground probability",
            "keep_fraction": args.keep_fraction,
            "fixmatch_foreground_threshold": args.fixmatch_foreground_threshold,
            "fixmatch_background_threshold": args.fixmatch_background_threshold,
            "bbox_threshold": args.bbox_threshold,
            "min_area": args.min_area,
            "include_empty_pseudo_images": args.include_empty_pseudo_images,
        },
        "manifest_csv": str(manifest_csv),
        **build_stats,
    }
    write_json(output_root / "summary.json", summary)
    print("\nPseudo-label generation complete")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

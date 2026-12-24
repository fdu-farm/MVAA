#!/usr/bin/env python3
"""Predict MVAA Task3 video-val masks with the current SAM3 LoRA inference path."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import infer_valid_dice as ivd


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class ImageItem:
    path: Path
    rel_path: Path
    video_id: str
    case_id: str


class T3VidValDataset:
    """Image-only validation data for competition mask submission."""

    def __init__(
        self,
        images_dir: Path,
        resolution: int,
        pre_resize_size: Tuple[int, int],
        prompt: str,
        output_size: Optional[Tuple[int, int]] = None,
        recursive: bool = True,
        limit: Optional[int] = None,
        image_preprocess: str = "stretch",
    ):
        self.images_dir = Path(images_dir)
        self.resolution = int(resolution)
        self.pre_resize_size = pre_resize_size
        self.output_size = output_size
        self.prompt = prompt.lower()
        self.image_preprocess = ivd.validate_preprocess_mode(image_preprocess)

        if not self.images_dir.exists():
            raise FileNotFoundError(f"Images directory does not exist: {self.images_dir}")
        paths = self._list_images(recursive=recursive)
        if limit is not None:
            paths = paths[: int(limit)]
        if not paths:
            raise FileNotFoundError(f"No images found under {self.images_dir}")

        self.items = [
            ImageItem(
                path=path,
                rel_path=path.relative_to(self.images_dir),
                video_id=path.relative_to(self.images_dir).parent.as_posix(),
                case_id=path.stem,
            )
            for path in paths
        ]
        self.transform = ivd.v2.Compose(
            [
                ivd.v2.ToImage(),
                ivd.v2.ToDtype(ivd.torch.float32, scale=True),
                ivd.v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def _list_images(self, recursive: bool) -> List[Path]:
        iterator = self.images_dir.rglob("*") if recursive else self.images_dir.iterdir()
        return sorted(
            path
            for path in iterator
            if path.is_file() and path.suffix.lower() in IMAGE_EXTS
        )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict:
        item = self.items[idx]
        pil_image = ivd.PILImage.open(item.path).convert("RGB")
        src_w, src_h = pil_image.size
        out_w, out_h = self.output_size or (src_w, src_h)

        pre_w, pre_h = self.pre_resize_size
        pre_resized = pil_image.resize((pre_w, pre_h), ivd.PILImage.BILINEAR)
        spatial_transform = ivd.build_spatial_transform(
            pre_w, pre_h, self.resolution, self.image_preprocess
        )
        model_image = ivd.preprocess_pil_image(
            pre_resized, spatial_transform, ivd.PILImage.BILINEAR
        )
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
                original_size=(out_h, out_w),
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
            "path": item.path,
            "rel_path": item.rel_path,
            "video_id": item.video_id,
            "case_id": item.case_id,
            "index": idx,
            "original_size": (out_h, out_w),
            "source_size": (src_h, src_w),
            "pre_resize_size": (pre_h, pre_w),
            "spatial_transform": spatial_transform.as_dict(),
        }


def collate_for_prediction(batch: Sequence[dict]) -> dict:
    datapoints = [item["datapoint"] for item in batch]
    batch_dict = ivd.collate_fn_api(datapoints, dict_key="input", with_seg_masks=True)
    metas = [
        {
            "path": item["path"],
            "rel_path": item["rel_path"],
            "video_id": item["video_id"],
            "case_id": item["case_id"],
            "index": item["index"],
            "original_size": item["original_size"],
            "source_size": item["source_size"],
            "pre_resize_size": item["pre_resize_size"],
            "spatial_transform": item["spatial_transform"],
        }
        for item in batch
    ]
    return {"input": batch_dict["input"], "metas": metas}


def resolve_device(device_arg: str):
    if device_arg == "auto":
        return ivd.torch.device("cuda" if ivd.torch.cuda.is_available() else "cpu")
    if device_arg.startswith("cuda") and not ivd.torch.cuda.is_available():
        print("CUDA requested but not available; falling back to CPU")
        return ivd.torch.device("cpu")
    return ivd.torch.device(device_arg)


def output_mask_path(output_dir: Path, rel_image_path: Path, mask_suffix: str) -> Path:
    return output_dir / rel_image_path.parent / f"{rel_image_path.stem}{mask_suffix}.png"


def save_binary_mask(mask, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mask_np = mask.cpu().numpy().astype("uint8") * 255
    ivd.PILImage.fromarray(mask_np, mode="L").save(path)


def rel_posix(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def json_safe(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [json_safe(item) for item in value]
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, ensure_ascii=False, indent=2, allow_nan=False)


def parse_size(value: str, arg_name: str) -> Tuple[int, int]:
    normalized = value.lower().replace(",", "x")
    parts = normalized.split("x")
    if len(parts) != 2:
        raise ValueError(f"{arg_name} expects WIDTHxHEIGHT, got: {value}")
    width, height = int(parts[0]), int(parts[1])
    if width <= 0 or height <= 0:
        raise ValueError(f"{arg_name} must be positive, got: {value}")
    return width, height


def apply_dense_crf(prob_mask, image_path: Path, args: argparse.Namespace):
    try:
        import numpy as np
        import pydensecrf.densecrf as dcrf
    except ImportError as exc:
        raise RuntimeError(
            "DenseCRF requested but pydensecrf is not installed in this environment."
        ) from exc

    prob_np = prob_mask.cpu().numpy().astype("float32")
    h, w = prob_np.shape
    image = ivd.PILImage.open(image_path).convert("RGB")
    if image.size != (w, h):
        image = image.resize((w, h), ivd.PILImage.BILINEAR)
    image_np = np.ascontiguousarray(np.asarray(image, dtype=np.uint8)).copy()

    eps = 1e-6
    prob_np = np.clip(prob_np, eps, 1.0 - eps)
    probs = np.stack([1.0 - prob_np, prob_np], axis=0)
    unary = -np.log(probs).reshape(2, -1).astype("float32")
    unary = np.ascontiguousarray(unary)

    crf = dcrf.DenseCRF2D(w, h, 2)
    crf.setUnaryEnergy(unary)
    if args.crf_gaussian_compat > 0:
        crf.addPairwiseGaussian(
            sxy=(args.crf_gaussian_sxy, args.crf_gaussian_sxy),
            compat=args.crf_gaussian_compat,
        )
    if args.crf_bilateral_compat > 0:
        crf.addPairwiseBilateral(
            sxy=(args.crf_bilateral_sxy, args.crf_bilateral_sxy),
            srgb=(args.crf_bilateral_srgb,) * 3,
            rgbim=image_np,
            compat=args.crf_bilateral_compat,
        )
    refined = np.asarray(crf.inference(args.crf_iters), dtype="float32")[1].reshape(h, w)
    return ivd.torch.from_numpy(refined)


def predict_masks(
    model,
    dataloader,
    output_dir: Path,
    device,
    args: argparse.Namespace,
) -> Tuple[List[dict], List[dict]]:
    tta_views = ivd.tta_flip_dims(args.tta)
    cases: List[dict] = []
    details: List[dict] = []

    with ivd.torch.no_grad():
        for batch in ivd.tqdm(dataloader, desc="Predicting masks"):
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
                pred_mask, pred_info = ivd.tta_prediction_to_binary_mask(
                    tta_outputs=tta_outputs,
                    batch_idx=batch_idx,
                    original_size=meta["original_size"],
                    select=args.select,
                    score_threshold=args.score_threshold,
                    mask_threshold=args.mask_threshold,
                    nms_iou=args.nms_iou,
                    max_masks=args.max_masks,
                    spatial_transform=meta.get("spatial_transform"),
                )
                pred_path = output_mask_path(output_dir, meta["rel_path"], args.mask_suffix)
                save_binary_mask(pred_mask, pred_path)

                case = {
                    "case_id": meta["case_id"],
                    "segmentation": rel_posix(pred_path, output_dir),
                }
                cases.append(case)
                details.append(
                    {
                        **case,
                        "image": str(meta["path"]),
                        "original_size_hw": list(meta["original_size"]),
                        "source_size_hw": list(meta["source_size"]),
                        "pre_resize_size_hw": list(meta["pre_resize_size"]),
                        **pred_info,
                    }
                )

    return cases, details


def predict_prob_maps(
    model,
    dataloader,
    device,
    args: argparse.Namespace,
    desc: str,
) -> Tuple[List[Optional[object]], List[dict]]:
    tta_views = ivd.tta_flip_dims(args.tta)
    prob_maps: List[Optional[object]] = [None for _ in range(len(dataloader.dataset))]
    info_by_index: List[dict] = [{} for _ in range(len(dataloader.dataset))]

    with ivd.torch.no_grad():
        for batch in ivd.tqdm(dataloader, desc=desc):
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
                view_probs = []
                view_infos = []
                for pred_logits_batch, pred_masks_batch in tta_outputs:
                    prob_mask, info = ivd.prediction_to_prob_mask(
                        pred_logits=pred_logits_batch[batch_idx],
                        pred_masks=pred_masks_batch[batch_idx],
                        original_size=meta["original_size"],
                        select=args.select,
                        score_threshold=args.score_threshold,
                        nms_iou=args.nms_iou,
                        max_masks=args.max_masks,
                        selection_mask_threshold=args.mask_threshold,
                        spatial_transform=meta.get("spatial_transform"),
                    )
                    view_probs.append(prob_mask)
                    view_infos.append(info)

                mean_prob = ivd.torch.stack(view_probs, dim=0).mean(dim=0)
                selected_scores = [
                    info["selected_score"]
                    for info in view_infos
                    if not math.isnan(info["selected_score"])
                ]
                dataset_index = int(meta["index"])
                prob_maps[dataset_index] = mean_prob
                info_by_index[dataset_index] = {
                    "num_selected": int(sum(info["num_selected"] for info in view_infos)),
                    "max_score": float(max(info["max_score"] for info in view_infos)),
                    "selected_score": float(max(selected_scores)) if selected_scores else math.nan,
                    "mask_logit_hw": view_infos[0]["mask_logit_hw"] if view_infos else None,
                    "tta_views": len(view_infos),
                }

    return prob_maps, info_by_index


def predict_masks_ensemble(
    model,
    dataloader,
    weights_paths: Sequence[Path],
    output_dir: Path,
    device,
    args: argparse.Namespace,
) -> Tuple[List[dict], List[dict]]:
    prob_sums: List[Optional[object]] = [None for _ in range(len(dataloader.dataset))]
    per_model_infos: List[List[dict]] = []

    for model_idx, weights_path in enumerate(weights_paths):
        print(f"\nLoading LoRA weights [{model_idx + 1}/{len(weights_paths)}]: {weights_path}")
        ivd.load_lora_weights_checked(model, weights_path)
        model.eval()
        model_probs, model_infos = predict_prob_maps(
            model=model,
            dataloader=dataloader,
            device=device,
            args=args,
            desc=f"Predicting model {model_idx + 1}/{len(weights_paths)}",
        )
        per_model_infos.append(model_infos)
        for idx, prob in enumerate(model_probs):
            if prob is None:
                raise RuntimeError(f"Missing probability map for dataset index {idx}")
            if prob_sums[idx] is None:
                prob_sums[idx] = prob.float()
            else:
                prob_sums[idx] += prob.float()

    cases: List[dict] = []
    details: List[dict] = []
    for idx, item in enumerate(dataloader.dataset.items):
        mean_prob = prob_sums[idx] / float(len(weights_paths))
        if args.crf:
            mean_prob = apply_dense_crf(mean_prob, item.path, args)
        pred_mask = mean_prob > args.mask_threshold
        pred_path = output_mask_path(output_dir, item.rel_path, args.mask_suffix)
        save_binary_mask(pred_mask, pred_path)

        selected_scores = [
            model_info[idx].get("selected_score", math.nan)
            for model_info in per_model_infos
        ]
        selected_scores = [score for score in selected_scores if not math.isnan(score)]
        case = {
            "case_id": item.case_id,
            "segmentation": rel_posix(pred_path, output_dir),
        }
        pred_area = int(pred_mask.sum().item())
        cases.append(case)
        details.append(
            {
                **case,
                "image": str(item.path),
                "original_size_hw": list(mean_prob.shape),
                "source_size_hw": list(ivd.PILImage.open(item.path).size[::-1]),
                "pre_resize_size_hw": list(dataloader.dataset.pre_resize_size[::-1]),
                "ensemble_size": len(weights_paths),
                "num_selected": int(
                    sum(model_info[idx].get("num_selected", 0) for model_info in per_model_infos)
                ),
                "max_score": float(
                    max(model_info[idx].get("max_score", math.nan) for model_info in per_model_infos)
                ),
                "selected_score": float(max(selected_scores)) if selected_scores else math.nan,
                "pred_area": pred_area,
                "mask_logit_hw": per_model_infos[0][idx].get("mask_logit_hw"),
                "tta_views": per_model_infos[0][idx].get("tta_views"),
                "crf": bool(args.crf),
            }
        )

    return cases, details


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run SAM3 LoRA inference for MVAA Task3 t3_vid val images and write "
            "competition-style binary masks."
        )
    )
    parser.add_argument(
        "--images-dir",
        default="/mnt/nas1/disk02/jiexu/DataSet/MVAA/reference_data/t3_vid/val/images",
    )
    parser.add_argument(
        "--output-dir",
        default="/mnt/nas1/disk02/jiexu/DataSet/MVAA/reference_data/t3_vid/val/pred/pred_masks_sam3_union_tta",
    )
    parser.add_argument(
        "--weights",
        nargs="+",
        default=["outputs/sweeps/mvaa_task3_from_sam3/rank16_lr_2e-4/best_lora_weights.pt"],
    )
    parser.add_argument(
        "--config",
        default=None,
        help="If omitted, uses run_config.yaml next to --weights.",
    )
    parser.add_argument("--manifest-name", default="predictions.json")
    parser.add_argument("--details-name", default="prediction_details.json")
    parser.add_argument("--prompt", default="mitral valve")
    parser.add_argument("--resolution", type=int, default=1008)
    parser.add_argument(
        "--image-preprocess",
        choices=["auto", *ivd.PREPROCESS_MODES],
        default="auto",
        help="Square-input geometry. auto uses training.image_preprocess from run_config.yaml.",
    )
    parser.add_argument(
        "--pre-resize-size",
        default="512x288",
        help="First resize before square model input, as WIDTHxHEIGHT.",
    )
    parser.add_argument(
        "--output-size",
        default=None,
        help="Optional output mask size as WIDTHxHEIGHT. Defaults to input image size.",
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
    parser.add_argument("--score-threshold", type=float, default=0.2)
    parser.add_argument("--mask-threshold", type=float, default=0.40)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--max-masks", type=int, default=100)
    parser.add_argument(
        "--crf",
        action="store_true",
        help="Apply DenseCRF to the ensembled probability map before thresholding.",
    )
    parser.add_argument("--crf-iters", type=int, default=5)
    parser.add_argument("--crf-gaussian-sxy", type=float, default=3.0)
    parser.add_argument("--crf-gaussian-compat", type=float, default=3.0)
    parser.add_argument("--crf-bilateral-sxy", type=float, default=80.0)
    parser.add_argument("--crf-bilateral-srgb", type=float, default=13.0)
    parser.add_argument("--crf-bilateral-compat", type=float, default=10.0)
    parser.add_argument(
        "--tta",
        choices=["none", "hflip", "vflip", "all-flips", "rot90", "all-flips-rot90"],
        default="all-flips",
    )
    parser.add_argument("--mask-suffix", default="_label_bin")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pre_resize_size = parse_size(args.pre_resize_size, "--pre-resize-size")
    output_size = parse_size(args.output_size, "--output-size") if args.output_size else None
    output_dir = Path(args.output_dir)

    weights_paths = [Path(path) for path in args.weights]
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
    dataset = T3VidValDataset(
        images_dir=Path(args.images_dir),
        resolution=args.resolution,
        pre_resize_size=pre_resize_size,
        prompt=args.prompt,
        output_size=output_size,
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
    print(f"Images: {len(dataset)} from {args.images_dir}")
    output_size_text = (
        f"{output_size[0]}x{output_size[1]}" if output_size else "input image size"
    )
    print(
        f"Resize path: input -> {pre_resize_size[0]}x{pre_resize_size[1]} "
        f"-> {args.resolution}x{args.resolution} ({image_preprocess}); output mask size: {output_size_text}"
    )
    print(f"Weights ({len(weights_paths)}):")
    for weights_path in weights_paths:
        print(f"  - {weights_path}")
    print(f"Postprocess: select={args.select}, score_threshold={args.score_threshold}, "
          f"mask_threshold={args.mask_threshold}, tta={args.tta}, crf={args.crf}")
    if args.crf:
        print(
            "CRF: "
            f"iters={args.crf_iters}, "
            f"gaussian_sxy={args.crf_gaussian_sxy}, "
            f"gaussian_compat={args.crf_gaussian_compat}, "
            f"bilateral_sxy={args.crf_bilateral_sxy}, "
            f"bilateral_srgb={args.crf_bilateral_srgb}, "
            f"bilateral_compat={args.crf_bilateral_compat}"
        )

    model = ivd.build_lora_model(config, device)
    cases, details = predict_masks_ensemble(
        model=model,
        dataloader=dataloader,
        weights_paths=weights_paths,
        output_dir=output_dir,
        device=device,
        args=args,
    )
    manifest_path = output_dir / args.manifest_name
    details_path = output_dir / args.details_name
    write_json(manifest_path, {"cases": cases})
    write_json(
        details_path,
        {
            "weights": [str(path) for path in weights_paths],
            "configs": [str(path) for path in config_paths],
            "ensemble_size": len(weights_paths),
            "images_dir": str(Path(args.images_dir)),
            "num_images": len(cases),
            "prompt": args.prompt,
            "resize_path": {
                "pre_resize_wh": list(pre_resize_size),
                "model_input_wh": [args.resolution, args.resolution],
                "output_wh": list(output_size) if output_size else "input image size",
            },
            "postprocess": {
                "select": args.select,
                "score_threshold": args.score_threshold,
                "mask_threshold": args.mask_threshold,
                "nms_iou": args.nms_iou,
                "max_masks": args.max_masks,
                "tta": args.tta,
                "tta_views": len(ivd.tta_flip_dims(args.tta)),
                "crf": bool(args.crf),
                "crf_iters": args.crf_iters if args.crf else None,
                "crf_gaussian_sxy": args.crf_gaussian_sxy if args.crf else None,
                "crf_gaussian_compat": args.crf_gaussian_compat if args.crf else None,
                "crf_bilateral_sxy": args.crf_bilateral_sxy if args.crf else None,
                "crf_bilateral_srgb": args.crf_bilateral_srgb if args.crf else None,
                "crf_bilateral_compat": args.crf_bilateral_compat if args.crf else None,
            },
            "mean_pred_area": float(
                sum(row["pred_area"] for row in details) / len(details)
            )
            if details
            else math.nan,
            "empty_pred_images": int(sum(row["pred_area"] == 0 for row in details)),
            "cases": details,
        },
    )
    print(f"\nPrediction complete: {len(cases)} images")
    print(f"Output dir: {output_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Details: {details_path}")


if __name__ == "__main__":
    main()

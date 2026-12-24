#!/usr/bin/env python3
"""Convert paired image/mask folders into the COCO layout used by SAM3 training."""

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np
from PIL import Image
from pycocotools import mask as mask_utils
from tqdm import tqdm


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert folders containing images/ and masks/ into COCO RLE annotations. "
            "The output split directories are compatible with train_sam3_lora_native.py."
        )
    )
    parser.add_argument(
        "--train-root",
        type=Path,
        required=True,
        help="Training split root containing images/ and masks/.",
    )
    parser.add_argument(
        "--valid-root",
        type=Path,
        default=None,
        help="Validation/test split root containing images/ and masks/. Written as output split 'valid'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output dataset root. The script writes train/ and valid/ subdirectories.",
    )
    parser.add_argument(
        "--category-name",
        default="object",
        help="Single foreground category name used as the SAM3 text query.",
    )
    parser.add_argument(
        "--mask-threshold",
        type=int,
        default=0,
        help="Pixels greater than this value are treated as foreground.",
    )
    parser.add_argument(
        "--min-area",
        type=int,
        default=1,
        help="Minimum connected-component area, in source-mask pixels, to keep.",
    )
    parser.add_argument(
        "--single-instance",
        action="store_true",
        help="Treat the whole nonzero mask as one object instead of splitting connected components.",
    )
    parser.add_argument(
        "--keep-empty-train",
        action="store_true",
        help="Keep train images with empty masks as no-object samples.",
    )
    parser.add_argument(
        "--keep-empty-valid",
        action="store_true",
        help="Keep valid/test images with empty masks as no-object samples.",
    )
    parser.add_argument(
        "--link-mode",
        choices=("copy", "symlink", "hardlink"),
        default="copy",
        help="How to place images in the output split directory.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete existing output split directories before writing.",
    )
    return parser.parse_args()


def image_files(images_dir: Path) -> List[Path]:
    files = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files)


def find_mask(mask_dir: Path, image_path: Path) -> Path:
    same_name = mask_dir / image_path.name
    if same_name.exists():
        return same_name

    candidates = [p for p in mask_dir.glob(f"{image_path.stem}.*") if p.suffix.lower() in IMAGE_EXTENSIONS]
    if len(candidates) == 1:
        return candidates[0]
    if len(candidates) > 1:
        names = ", ".join(p.name for p in sorted(candidates))
        raise ValueError(f"Multiple masks match {image_path.name}: {names}")
    raise FileNotFoundError(f"No mask found for {image_path.name} in {mask_dir}")


def prepare_split_dir(split_dir: Path, overwrite: bool) -> None:
    if split_dir.exists() and any(split_dir.iterdir()):
        if not overwrite:
            raise FileExistsError(
                f"{split_dir} already exists and is not empty. Use --overwrite to replace it."
            )
        shutil.rmtree(split_dir)
    split_dir.mkdir(parents=True, exist_ok=True)


def place_image(src: Path, dst: Path, link_mode: str) -> None:
    if link_mode == "copy":
        shutil.copy2(src, dst)
    elif link_mode == "symlink":
        dst.symlink_to(src.resolve())
    elif link_mode == "hardlink":
        dst.hardlink_to(src)
    else:
        raise ValueError(f"Unsupported link mode: {link_mode}")


def load_binary_mask(mask_path: Path, threshold: int) -> np.ndarray:
    with Image.open(mask_path) as mask_img:
        mask_arr = np.asarray(mask_img)

    if mask_arr.ndim == 3:
        mask_arr = mask_arr.max(axis=2)

    return mask_arr > threshold


def encode_component(component: np.ndarray) -> Tuple[Dict[str, object], List[float], int]:
    component = np.asfortranarray(component.astype(np.uint8))
    rle = mask_utils.encode(component)
    rle["counts"] = rle["counts"].decode("ascii")
    bbox = [float(v) for v in mask_utils.toBbox(rle).tolist()]
    area = int(mask_utils.area(rle))
    return rle, bbox, area


def split_components(mask: np.ndarray, min_area: int, single_instance: bool) -> Iterable[np.ndarray]:
    if single_instance:
        if int(mask.sum()) >= min_area:
            yield mask
        return

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        mask.astype(np.uint8), connectivity=8
    )
    for label_idx in range(1, num_labels):
        area = int(stats[label_idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        yield labels == label_idx


def convert_split(
    source_root: Path,
    output_root: Path,
    split_name: str,
    category_name: str,
    mask_threshold: int,
    min_area: int,
    single_instance: bool,
    keep_empty: bool,
    link_mode: str,
    overwrite: bool,
) -> Dict[str, object]:
    images_dir = source_root / "images"
    masks_dir = source_root / "masks"
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Missing images directory: {images_dir}")
    if not masks_dir.is_dir():
        raise FileNotFoundError(f"Missing masks directory: {masks_dir}")

    split_dir = output_root / split_name
    prepare_split_dir(split_dir, overwrite=overwrite)

    coco = {
        "images": [],
        "annotations": [],
        "categories": [{"id": 1, "name": category_name, "supercategory": category_name}],
    }

    skipped_empty: List[str] = []
    missing_masks: List[str] = []
    image_id = 1
    annotation_id = 1
    files = image_files(images_dir)

    for image_path in tqdm(files, desc=f"Converting {split_name}"):
        try:
            mask_path = find_mask(masks_dir, image_path)
        except FileNotFoundError:
            missing_masks.append(image_path.name)
            continue

        binary_mask = load_binary_mask(mask_path, threshold=mask_threshold)
        components = list(split_components(binary_mask, min_area=min_area, single_instance=single_instance))
        if not components and not keep_empty:
            skipped_empty.append(image_path.name)
            continue

        with Image.open(image_path) as img:
            width, height = img.size

        output_image_name = image_path.name
        place_image(image_path, split_dir / output_image_name, link_mode=link_mode)

        coco["images"].append(
            {
                "id": image_id,
                "file_name": output_image_name,
                "width": width,
                "height": height,
            }
        )

        for component in components:
            segmentation, bbox, area = encode_component(component)
            coco["annotations"].append(
                {
                    "id": annotation_id,
                    "image_id": image_id,
                    "category_id": 1,
                    "segmentation": segmentation,
                    "bbox": bbox,
                    "area": area,
                    "iscrowd": 0,
                }
            )
            annotation_id += 1

        image_id += 1

    ann_path = split_dir / "_annotations.coco.json"
    with ann_path.open("w", encoding="utf-8") as f:
        json.dump(coco, f)

    return {
        "source_root": str(source_root),
        "split": split_name,
        "images_found": len(files),
        "images_written": len(coco["images"]),
        "annotations_written": len(coco["annotations"]),
        "empty_masks_skipped": len(skipped_empty),
        "empty_mask_files": skipped_empty,
        "missing_masks": missing_masks,
        "annotation_file": str(ann_path),
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summaries = []
    summaries.append(
        convert_split(
            source_root=args.train_root,
            output_root=args.output_dir,
            split_name="train",
            category_name=args.category_name,
            mask_threshold=args.mask_threshold,
            min_area=args.min_area,
            single_instance=args.single_instance,
            keep_empty=args.keep_empty_train,
            link_mode=args.link_mode,
            overwrite=args.overwrite,
        )
    )

    if args.valid_root is not None:
        summaries.append(
            convert_split(
                source_root=args.valid_root,
                output_root=args.output_dir,
                split_name="valid",
                category_name=args.category_name,
                mask_threshold=args.mask_threshold,
                min_area=args.min_area,
                single_instance=args.single_instance,
                keep_empty=args.keep_empty_valid,
                link_mode=args.link_mode,
                overwrite=args.overwrite,
            )
        )

    summary_path = args.output_dir / "dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summaries, f, indent=2)

    print(f"\nWrote dataset to: {args.output_dir}")
    for item in summaries:
        print(
            f"  {item['split']}: {item['images_written']}/{item['images_found']} images, "
            f"{item['annotations_written']} annotations, "
            f"{item['empty_masks_skipped']} empty masks skipped"
        )
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()

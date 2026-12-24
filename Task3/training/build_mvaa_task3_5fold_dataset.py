#!/usr/bin/env python3
"""Build video-level 5-fold COCO splits for MVAA Task3 self-training data."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple


FRAME_SUFFIX_RE = re.compile(r"_(\d+)$")


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def strip_source_prefix(file_name: str) -> str:
    for prefix in ("labeled__", "pseudo__"):
        if file_name.startswith(prefix):
            return file_name[len(prefix):]
    return file_name


def video_id_from_file_name(file_name: str) -> str:
    stem = Path(strip_source_prefix(file_name)).stem
    return FRAME_SUFFIX_RE.sub("", stem)


def is_pseudo_image(image: dict) -> bool:
    source = str(image.get("source", "")).lower()
    file_name = str(image.get("file_name", ""))
    return source == "pseudo" or file_name.startswith("pseudo__")


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
    elif mode == "hardlink":
        os.link(src, dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"Unsupported copy mode: {mode}")


def collect_split(source_dir: Path, split: str) -> List[dict]:
    split_dir = source_dir / split
    coco = load_json(split_dir / "_annotations.coco.json")
    anns_by_image: Dict[int, List[dict]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_image[int(ann["image_id"])].append(ann)

    rows = []
    for image in coco.get("images", []):
        image_id = int(image["id"])
        rows.append(
            {
                "split": split,
                "split_dir": split_dir,
                "image": image,
                "annotations": anns_by_image.get(image_id, []),
                "is_pseudo": is_pseudo_image(image),
                "video_id": video_id_from_file_name(image["file_name"]),
            }
        )
    return rows


def assign_video_folds(labeled_rows: List[dict], folds: int) -> Dict[str, int]:
    video_counts: Dict[str, int] = defaultdict(int)
    for row in labeled_rows:
        video_counts[row["video_id"]] += 1

    if len(video_counts) < folds:
        raise ValueError(
            f"Need at least {folds} labeled videos for {folds}-fold CV, "
            f"found {len(video_counts)}"
        )

    fold_loads = [0 for _ in range(folds)]
    fold_videos: List[List[str]] = [[] for _ in range(folds)]
    video_items = sorted(video_counts.items(), key=lambda item: (-item[1], item[0]))
    for video_id, count in video_items:
        fold_idx = min(range(folds), key=lambda idx: (fold_loads[idx], idx))
        fold_loads[fold_idx] += count
        fold_videos[fold_idx].append(video_id)

    return {
        video_id: fold_idx
        for fold_idx, videos in enumerate(fold_videos)
        for video_id in videos
    }


def copy_annotation_assets(
    ann: dict,
    src_split_dir: Path,
    dst_split_dir: Path,
    copy_mode: str,
) -> dict:
    out = dict(ann)
    valid_region = out.get("mask_valid_region")
    if valid_region:
        src = Path(valid_region)
        if not src.is_absolute():
            src = src_split_dir / src
        rel = Path(valid_region).name
        dst_rel = Path("valid_regions") / rel
        link_or_copy(src, dst_split_dir / dst_rel, copy_mode)
        out["mask_valid_region"] = dst_rel.as_posix()
    return out


def build_split(
    rows: Iterable[dict],
    dst_split_dir: Path,
    categories: List[dict],
    copy_mode: str,
) -> Tuple[int, int]:
    images_out = []
    anns_out = []
    next_image_id = 1
    next_ann_id = 1

    for row in sorted(rows, key=lambda item: (item["video_id"], item["image"]["file_name"])):
        src_split_dir = row["split_dir"]
        image = dict(row["image"])
        old_image_id = int(image["id"])
        image["id"] = next_image_id
        if not image.get("source"):
            image["source"] = "labeled"
        image["video_id"] = row["video_id"]

        src_image = src_split_dir / row["image"]["file_name"]
        dst_image = dst_split_dir / image["file_name"]
        link_or_copy(src_image, dst_image, copy_mode)
        images_out.append(image)

        for ann in row["annotations"]:
            new_ann = copy_annotation_assets(ann, src_split_dir, dst_split_dir, copy_mode)
            new_ann["id"] = next_ann_id
            new_ann["image_id"] = next_image_id
            anns_out.append(new_ann)
            next_ann_id += 1

        next_image_id += 1

    coco = {
        "images": images_out,
        "annotations": anns_out,
        "categories": categories,
    }
    write_json(dst_split_dir / "_annotations.coco.json", coco)
    return len(images_out), len(anns_out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-data-dir",
        default="data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50",
    )
    parser.add_argument(
        "--output-root",
        default="data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50_5fold",
    )
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--copy-mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source_data_dir = Path(args.source_data_dir)
    output_root = Path(args.output_root)

    train_coco = load_json(source_data_dir / "train" / "_annotations.coco.json")
    categories = train_coco.get("categories", [{"id": 1, "name": "mitral valve"}])

    rows = collect_split(source_data_dir, "train") + collect_split(source_data_dir, "valid")
    labeled_rows = [row for row in rows if not row["is_pseudo"]]
    pseudo_rows = [row for row in rows if row["is_pseudo"]]
    video_to_fold = assign_video_folds(labeled_rows, args.folds)

    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{output_root} exists. Pass --overwrite to rebuild.")
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    summary = {
        "source_data_dir": str(source_data_dir),
        "output_root": str(output_root),
        "folds": args.folds,
        "copy_mode": args.copy_mode,
        "num_labeled_images": len(labeled_rows),
        "num_pseudo_images": len(pseudo_rows),
        "video_to_fold": dict(sorted(video_to_fold.items())),
        "folds_detail": [],
    }

    for fold_idx in range(args.folds):
        fold_dir = output_root / f"fold{fold_idx}"
        train_dir = fold_dir / "train"
        valid_dir = fold_dir / "valid"

        valid_video_ids = sorted(
            video_id for video_id, assigned_fold in video_to_fold.items()
            if assigned_fold == fold_idx
        )
        train_rows = [
            row for row in labeled_rows
            if video_to_fold[row["video_id"]] != fold_idx
        ] + list(pseudo_rows)
        valid_rows = [
            row for row in labeled_rows
            if video_to_fold[row["video_id"]] == fold_idx
        ]

        train_images, train_anns = build_split(train_rows, train_dir, categories, args.copy_mode)
        valid_images, valid_anns = build_split(valid_rows, valid_dir, categories, args.copy_mode)

        detail = {
            "fold": fold_idx,
            "valid_video_ids": valid_video_ids,
            "train_images": train_images,
            "train_annotations": train_anns,
            "valid_images": valid_images,
            "valid_annotations": valid_anns,
            "pseudo_train_images": len(pseudo_rows),
        }
        summary["folds_detail"].append(detail)
        print(
            f"fold{fold_idx}: valid_videos={valid_video_ids} | "
            f"train={train_images}/{train_anns} | valid={valid_images}/{valid_anns}"
        )

    write_json(output_root / "fold_summary.json", summary)
    print(f"\nWrote 5-fold dataset: {output_root}")
    print(f"Summary: {output_root / 'fold_summary.json'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"

# Use the same video-level folds as the semi-supervised experiment, but remove
# pseudo-labeled images from train so this remains a pure supervised baseline.
SOURCE_FOLD_DATA_ROOT="${SOURCE_FOLD_DATA_ROOT:-data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50_5fold}"
FOLD_DATA_ROOT="${FOLD_DATA_ROOT:-data/mvaa_task3_512_supervised_5fold_aligned_selftrain_splits}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/supervised/mvaa_task3_512_5fold_aligned_selftrain_splits}"
RUN_NAME="${RUN_NAME:-rank16_lr_2e-4}"
FOLDS="${FOLDS:-0 1 2 3 4}"

COPY_MODE="${COPY_MODE:-symlink}"
BUILD_SUPERVISED_FOLDS="${BUILD_SUPERVISED_FOLDS:-auto}"
OVERWRITE_SUPERVISED_FOLDS="${OVERWRITE_SUPERVISED_FOLDS:-0}"
DRY_RUN="${DRY_RUN:-0}"

export CONFIG="${CONFIG:-configs/mvaa_task3_lora_config.yaml}"
export LR="${LR:-2e-4}"
export RANK="${RANK:-16}"
export PSEUDO_LOSS_WEIGHT="${PSEUDO_LOSS_WEIGHT:-1.0}"
export SOURCE_BALANCED_BATCH=0
export NO_SOURCE_BALANCED_BATCH=1
unset LABELED_PER_BATCH
unset PSEUDO_PER_BATCH
unset SOURCE_BALANCED_EPOCH_MODE
unset SOURCE_BALANCED_EPOCH_BATCHES

if [ ! -d "${SOURCE_FOLD_DATA_ROOT}" ]; then
  echo "Missing source fold data root: ${SOURCE_FOLD_DATA_ROOT}" >&2
  echo "Run sh/data/build_mvaa_task3_5fold_selftrain.sh first, or set SOURCE_FOLD_DATA_ROOT." >&2
  exit 1
fi

should_build=0
case "${BUILD_SUPERVISED_FOLDS}" in
  1|true|yes)
    should_build=1
    ;;
  0|false|no)
    should_build=0
    ;;
  auto)
    if [ ! -d "${FOLD_DATA_ROOT}" ]; then
      should_build=1
    fi
    ;;
  *)
    echo "BUILD_SUPERVISED_FOLDS must be auto, 1, or 0; got: ${BUILD_SUPERVISED_FOLDS}" >&2
    exit 1
    ;;
esac

if [ "${OVERWRITE_SUPERVISED_FOLDS}" = "1" ]; then
  should_build=1
fi

if [ "${should_build}" = "1" ]; then
  overwrite_args=()
  if [ "${OVERWRITE_SUPERVISED_FOLDS}" = "1" ]; then
    overwrite_args+=(--overwrite)
  fi

  "${PYTHON_BIN}" - \
    --source-root "${SOURCE_FOLD_DATA_ROOT}" \
    --output-root "${FOLD_DATA_ROOT}" \
    --copy-mode "${COPY_MODE}" \
    "${overwrite_args[@]}" <<'PY'
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import defaultdict
from pathlib import Path


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def is_pseudo_image(image: dict) -> bool:
    source = str(image.get("source", "")).lower()
    file_name = Path(str(image.get("file_name", ""))).name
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


def copy_annotation_assets(ann: dict, src_split_dir: Path, dst_split_dir: Path, copy_mode: str) -> dict:
    out = dict(ann)
    valid_region = out.get("mask_valid_region")
    if valid_region:
        src = Path(valid_region)
        if not src.is_absolute():
            src = src_split_dir / src
        dst_rel = Path("valid_regions") / Path(valid_region).name
        link_or_copy(src, dst_split_dir / dst_rel, copy_mode)
        out["mask_valid_region"] = dst_rel.as_posix()
    return out


def build_labeled_split(src_split_dir: Path, dst_split_dir: Path, copy_mode: str) -> tuple[int, int]:
    coco = load_json(src_split_dir / "_annotations.coco.json")
    anns_by_image: dict[int, list[dict]] = defaultdict(list)
    for ann in coco.get("annotations", []):
        anns_by_image[int(ann["image_id"])].append(ann)

    images_out = []
    anns_out = []
    next_image_id = 1
    next_ann_id = 1

    images = sorted(coco.get("images", []), key=lambda img: str(img.get("file_name", "")))
    for image in images:
        if is_pseudo_image(image):
            continue

        old_image_id = int(image["id"])
        out_image = dict(image)
        out_image["id"] = next_image_id
        out_image["source"] = "labeled"

        src_image = src_split_dir / image["file_name"]
        dst_image = dst_split_dir / out_image["file_name"]
        link_or_copy(src_image, dst_image, copy_mode)
        images_out.append(out_image)

        for ann in anns_by_image.get(old_image_id, []):
            out_ann = copy_annotation_assets(ann, src_split_dir, dst_split_dir, copy_mode)
            out_ann["id"] = next_ann_id
            out_ann["image_id"] = next_image_id
            anns_out.append(out_ann)
            next_ann_id += 1

        next_image_id += 1

    write_json(
        dst_split_dir / "_annotations.coco.json",
        {
            "images": images_out,
            "annotations": anns_out,
            "categories": coco.get("categories", [{"id": 1, "name": "mitral valve"}]),
        },
    )
    return len(images_out), len(anns_out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--copy-mode", choices=["symlink", "hardlink", "copy"], default="symlink")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    source_root = Path(args.source_root)
    output_root = Path(args.output_root)
    if output_root.exists():
        if not args.overwrite:
            print(f"Supervised fold data exists, reuse: {output_root}")
            return
        shutil.rmtree(output_root)

    summary = {
        "source_fold_data_root": str(source_root),
        "output_root": str(output_root),
        "copy_mode": args.copy_mode,
        "note": "labeled-only folds aligned to the semi-supervised 5-fold split",
        "folds_detail": [],
    }

    fold_dirs = sorted(
        path for path in source_root.iterdir()
        if path.is_dir() and path.name.startswith("fold")
    )
    if not fold_dirs:
        raise FileNotFoundError(f"No fold directories under: {source_root}")

    for fold_dir in fold_dirs:
        out_fold_dir = output_root / fold_dir.name
        train_images, train_anns = build_labeled_split(
            fold_dir / "train",
            out_fold_dir / "train",
            args.copy_mode,
        )
        valid_images, valid_anns = build_labeled_split(
            fold_dir / "valid",
            out_fold_dir / "valid",
            args.copy_mode,
        )
        detail = {
            "fold": fold_dir.name,
            "train_images": train_images,
            "train_annotations": train_anns,
            "valid_images": valid_images,
            "valid_annotations": valid_anns,
            "pseudo_train_images": 0,
        }
        summary["folds_detail"].append(detail)
        print(
            f"{fold_dir.name}: train={train_images}/{train_anns} | "
            f"valid={valid_images}/{valid_anns}"
        )

    write_json(output_root / "fold_summary.json", summary)
    print(f"Wrote supervised 5-fold data: {output_root}")


if __name__ == "__main__":
    main()
PY
fi

if [ ! -d "${FOLD_DATA_ROOT}" ]; then
  echo "Missing supervised fold data root: ${FOLD_DATA_ROOT}" >&2
  echo "Set BUILD_SUPERVISED_FOLDS=1, or provide FOLD_DATA_ROOT." >&2
  exit 1
fi

"${PYTHON_BIN}" - "${FOLD_DATA_ROOT}" ${FOLDS} <<'PY'
from __future__ import annotations

import json
import sys
from pathlib import Path


def is_pseudo_image(image: dict) -> bool:
    source = str(image.get("source", "")).lower()
    file_name = Path(str(image.get("file_name", ""))).name
    return source == "pseudo" or file_name.startswith("pseudo__")


root = Path(sys.argv[1])
folds = sys.argv[2:]
for fold in folds:
    fold_dir = root / f"fold{fold}"
    for split in ("train", "valid"):
        ann_path = fold_dir / split / "_annotations.coco.json"
        if not ann_path.exists():
            raise FileNotFoundError(f"Missing annotation file: {ann_path}")
        coco = json.loads(ann_path.read_text(encoding="utf-8"))
        pseudo_count = sum(1 for image in coco.get("images", []) if is_pseudo_image(image))
        if pseudo_count:
            raise RuntimeError(f"{ann_path} still contains {pseudo_count} pseudo images")
        print(
            f"fold{fold}/{split}: "
            f"images={len(coco.get('images', []))}, "
            f"annotations={len(coco.get('annotations', []))}, "
            "pseudo=0"
        )
PY

for fold in ${FOLDS}; do
  fold_data_dir="${FOLD_DATA_ROOT}/fold${fold}"
  export DATA_DIR="${fold_data_dir}"
  export OUTPUT_DIR="${OUTPUT_ROOT}/fold${fold}/${RUN_NAME}"

  echo "============================================================"
  echo "Training supervised fold${fold}"
  echo "Data dir: ${DATA_DIR}"
  echo "Output dir: ${OUTPUT_DIR}"
  echo "Config: ${CONFIG}"
  echo "LR: ${LR} | RANK: ${RANK}"
  echo "Pseudo data: disabled"
  echo "Source-balanced batch: disabled"
  echo "============================================================"

  if [ "${DRY_RUN}" = "1" ]; then
    echo "DRY_RUN=1, skip training command:"
    printf 'DATA_DIR=%q OUTPUT_DIR=%q LR=%q RANK=%q PSEUDO_LOSS_WEIGHT=%q NO_SOURCE_BALANCED_BATCH=1 %q' \
      "${DATA_DIR}" "${OUTPUT_DIR}" "${LR}" "${RANK}" "${PSEUDO_LOSS_WEIGHT}" \
      "${SCRIPT_DIR}/train_mvaa_task3_lora.sh"
    if [ "$#" -gt 0 ]; then
      printf ' %q' "$@"
    fi
    printf '\n'
  else
    "${SCRIPT_DIR}/train_mvaa_task3_lora.sh" "$@"
  fi
done

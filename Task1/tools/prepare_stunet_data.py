#!/usr/bin/env python3
"""Create the nnU-Net v1 Task501 layout used for the final STU-Net training.

This tool copies (or symlinks) the 27 labelled Task-1 CT volumes into the
``Task501_MVAA_T1CT`` layout.  It intentionally does not resample or modify
voxels.  The supplied five-fold split JSON is validated and retained next to
the generated dataset; ``train_stunet_5fold.sh`` installs its pickle version
in the nnU-Net preprocessed directory before training.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path
from typing import Dict, Iterable, List


NIFTI_SUFFIXES = (".nii.gz", ".nii")


def _natural_key(value: str) -> List[object]:
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", value)]


def _logical_id(path: Path) -> str:
    name = path.name
    for suffix in NIFTI_SUFFIXES:
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    name = re.sub(r"(?:_0000|-seg|_seg|-label|_label|-mask|_mask)$", "", name, flags=re.IGNORECASE)
    return name


def _iter_nifti(directories: Iterable[Path]) -> Iterable[Path]:
    for directory in directories:
        if not directory.is_dir():
            raise FileNotFoundError("Missing directory: {}".format(directory))
        for path in sorted(directory.iterdir(), key=lambda item: _natural_key(item.name)):
            if path.is_file() and any(path.name.endswith(suffix) for suffix in NIFTI_SUFFIXES):
                yield path


def _index_files(directories: Iterable[Path], role: str) -> Dict[str, Path]:
    indexed: Dict[str, Path] = {}
    for path in _iter_nifti(directories):
        case_id = _logical_id(path)
        if case_id in indexed:
            raise ValueError("Duplicate {} case ID {!r}: {} and {}".format(role, case_id, indexed[case_id], path))
        indexed[case_id] = path
    if not indexed:
        raise ValueError("No NIfTI files found for {}.".format(role))
    return indexed


def _replace(destination: Path, source: Path, link: bool, overwrite: bool) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        if not overwrite:
            raise FileExistsError("Refusing to overwrite {}; add --overwrite.".format(destination))
        destination.unlink()
    if link:
        destination.symlink_to(source.resolve())
    else:
        shutil.copy2(str(source), str(destination))


def _validate_splits(splits_path: Path, cases: List[str]) -> List[dict]:
    with splits_path.open("r", encoding="utf-8") as handle:
        splits = json.load(handle)
    if not isinstance(splits, list) or len(splits) != 5:
        raise ValueError("Expected a list of exactly five splits in {}".format(splits_path))
    known = set(cases)
    for fold, split in enumerate(splits):
        if set(split) != {"train", "val"}:
            raise ValueError("Fold {} must contain only train and val.".format(fold))
        train = set(split["train"])
        valid = set(split["val"])
        if train & valid:
            raise ValueError("Fold {} has train/val overlap.".format(fold))
        if train | valid != known:
            missing = sorted(known - (train | valid), key=_natural_key)
            extra = sorted((train | valid) - known, key=_natural_key)
            raise ValueError("Fold {} does not cover the cases; missing={}, extra={}".format(fold, missing, extra))
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images-dir", type=Path, nargs="+", required=True,
                        help="One or more directories containing the labelled CT .nii.gz files.")
    parser.add_argument("--labels-dir", type=Path, nargs="+", required=True,
                        help="One or more directories containing matching segmentation .nii.gz files.")
    parser.add_argument("--output-task-dir", type=Path, required=True,
                        help="Destination, normally $nnUNet_raw_data_base/nnUNet_raw_data/Task501_MVAA_T1CT.")
    parser.add_argument("--splits-json", type=Path, required=True,
                        help="Task1/configs/stunet_splits_final.json.")
    parser.add_argument("--expected-cases", type=int, default=27,
                        help="Set to 0 to disable the final-recipe 27-case check.")
    parser.add_argument("--link", action="store_true", help="Symlink inputs instead of copying them.")
    parser.add_argument("--overwrite", action="store_true", help="Allow replacement of existing destination files.")
    args = parser.parse_args()

    images = _index_files(args.images_dir, "image")
    labels = _index_files(args.labels_dir, "label")
    image_cases = set(images)
    label_cases = set(labels)
    if image_cases != label_cases:
        raise ValueError(
            "Image/label case mismatch. images-only={}, labels-only={}".format(
                sorted(image_cases - label_cases, key=_natural_key),
                sorted(label_cases - image_cases, key=_natural_key),
            )
        )
    cases = sorted(image_cases, key=_natural_key)
    if args.expected_cases and len(cases) != args.expected_cases:
        raise ValueError("Expected {} labelled cases, found {}.".format(args.expected_cases, len(cases)))
    splits = _validate_splits(args.splits_json, cases)

    task_dir = args.output_task_dir
    image_dir = task_dir / "imagesTr"
    label_dir = task_dir / "labelsTr"
    for case_id in cases:
        _replace(image_dir / (case_id + "_0000.nii.gz"), images[case_id], args.link, args.overwrite)
        _replace(label_dir / (case_id + ".nii.gz"), labels[case_id], args.link, args.overwrite)

    dataset = {
        "name": "MVAA_T1CT",
        "description": "MVAA Task 1 CT mitral-valve segmentation",
        "tensorImageSize": "3D",
        "reference": "MVAA competition",
        "licence": "Competition data; do not redistribute",
        "release": "final-submission recipe",
        "modality": {"0": "CT"},
        "labels": {"0": "background", "1": "mitral_valve"},
        "numTraining": len(cases),
        "numTest": 0,
        "training": [
            {"image": "./imagesTr/{}_0000.nii.gz".format(case_id), "label": "./labelsTr/{}.nii.gz".format(case_id)}
            for case_id in cases
        ],
        "test": [],
    }
    task_dir.mkdir(parents=True, exist_ok=True)
    with (task_dir / "dataset.json").open("w", encoding="utf-8") as handle:
        json.dump(dataset, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    with (task_dir / "splits_final.json").open("w", encoding="utf-8") as handle:
        json.dump(splits, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("Prepared {} labelled cases at {}".format(len(cases), task_dir))


if __name__ == "__main__":
    main()

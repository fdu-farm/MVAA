#!/usr/bin/env python3
"""Build the portable Auto3DSeg datalist for the final Task-1 SegResNet run."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List


def natural_key(value: str) -> List[object]:
    return [int(token) if token.isdigit() else token.lower() for token in re.split(r"(\d+)", value)]


def stem(path: Path) -> str:
    value = path.name
    for suffix in (".nii.gz", ".nii"):
        if value.endswith(suffix):
            value = value[: -len(suffix)]
            break
    return re.sub(r"(?:_0000|-seg|_seg|-label|_label|-mask|_mask)$", "", value, flags=re.IGNORECASE)


def nifti_files(directory: Path) -> List[Path]:
    if not directory.is_dir():
        raise FileNotFoundError("Missing directory: {}".format(directory))
    return sorted(
        [path for path in directory.iterdir() if path.is_file() and path.name.endswith((".nii.gz", ".nii"))],
        key=lambda path: natural_key(path.name),
    )


def relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        raise ValueError("{} is not below --data-root {}".format(path, root))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True,
                        help="Root used as data_file_base_dir in the SegResNet configuration.")
    parser.add_argument("--labeled-images-dir", type=Path, required=True)
    parser.add_argument("--labeled-labels-dir", type=Path, required=True)
    parser.add_argument("--unlabeled-images-dir", type=Path, required=True)
    parser.add_argument("--folds-json", type=Path, required=True,
                        help="Task1/configs/segresnet_final_fold_assignment.json.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--strict-final-counts", action="store_true",
                        help="Require the final recipe's 27 labelled and 906 unlabeled volumes.")
    args = parser.parse_args()

    with args.folds_json.open("r", encoding="utf-8") as handle:
        fold_payload = json.load(handle)
    fold_map: Dict[str, int] = {}
    for fold_key, cases in fold_payload["folds"].items():
        for case_id in cases:
            if case_id in fold_map:
                raise ValueError("Case {!r} occurs in more than one fold.".format(case_id))
            fold_map[case_id] = int(fold_key)

    images = {stem(path): path for path in nifti_files(args.labeled_images_dir)}
    labels = {stem(path): path for path in nifti_files(args.labeled_labels_dir)}
    if set(images) != set(labels):
        raise ValueError("Labeled image/label IDs do not match.")
    if set(images) != set(fold_map):
        raise ValueError(
            "Labeled cases do not match the final fold assignment; missing={}, extra={}".format(
                sorted(set(fold_map) - set(images), key=natural_key),
                sorted(set(images) - set(fold_map), key=natural_key),
            )
        )
    unlabeled = nifti_files(args.unlabeled_images_dir)
    if args.strict_final_counts and (len(images) != 27 or len(unlabeled) != 906):
        raise ValueError("Final recipe expects 27 labelled and 906 unlabeled cases; got {} and {}.".format(
            len(images), len(unlabeled)
        ))

    training = []
    for case_id in sorted(images, key=natural_key):
        training.append({
            "image": relative_path(images[case_id], args.data_root),
            "label": relative_path(labels[case_id], args.data_root),
            "fold": fold_map[case_id],
        })
    for path in unlabeled:
        training.append({"image": relative_path(path, args.data_root), "fold": -1})

    payload = {
        "name": "MVAA_Task1_SegResNet_FixMatch_CutMix",
        "description": "Final Task-1 5-fold labelled + online FixMatch/CutMix unlabeled datalist",
        "training": training,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("Wrote {} labelled + {} unlabeled entries to {}".format(len(images), len(unlabeled), args.output))


if __name__ == "__main__":
    main()

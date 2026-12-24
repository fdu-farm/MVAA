#!/usr/bin/env python3
"""Create an empty valid COCO split when all labelled data is supplied as train."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()

    train_annotations = args.data_dir / "train" / "_annotations.coco.json"
    valid_dir = args.data_dir / "valid"
    valid_annotations = valid_dir / "_annotations.coco.json"
    if valid_annotations.exists():
        return
    with train_annotations.open("r", encoding="utf-8") as handle:
        train_payload = json.load(handle)
    valid_dir.mkdir(parents=True, exist_ok=True)
    payload = {"images": [], "annotations": [], "categories": train_payload.get("categories", [])}
    with valid_annotations.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print("Created empty valid split: {}".format(valid_annotations))


if __name__ == "__main__":
    main()

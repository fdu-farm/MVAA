#!/usr/bin/env python3
"""Render an absolute-path-free copy of the original final SegResNet config."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


def replace_key(text: str, key: str, value: object) -> str:
    pattern = r"(?m)^(\s*){}:.*$".format(re.escape(key))

    def replacement(match: re.Match) -> str:
        return "{}{}: {}".format(match.group(1), key, json.dumps(value))

    updated, count = re.subn(pattern, replacement, text, count=1)
    if count != 1:
        raise ValueError("Could not find config key {!r}".format(key))
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bundle-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--datalist", type=Path, required=True)
    parser.add_argument("--unlabeled-cache", type=Path, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    args = parser.parse_args()

    text = args.template.read_text(encoding="utf-8")
    text = replace_key(text, "bundle_root", str(args.bundle_root.resolve()))
    text = replace_key(text, "data_file_base_dir", str(args.data_root.resolve()))
    text = replace_key(text, "data_list_file_path", str(args.datalist.resolve()))
    text = replace_key(text, "fold", args.fold)
    text = replace_key(text, "local_unlabeled_root", str(args.unlabeled_cache.resolve()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text, encoding="utf-8")
    print("Rendered {}".format(args.output))


if __name__ == "__main__":
    main()

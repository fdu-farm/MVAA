#!/usr/bin/env python3
"""Render a runnable SAM3 config without changing the archived final settings."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Archived stage-1 or final stage-2 YAML.")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=None, help="Offline SAM3 base checkpoint.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    with args.input.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if args.checkpoint is not None:
        config.setdefault("model", {})["checkpoint_path"] = str(args.checkpoint.resolve())
    if args.data_dir is not None:
        config.setdefault("training", {})["data_dir"] = str(args.data_dir.resolve())
    if args.output_dir is not None:
        config.setdefault("output", {})["output_dir"] = str(args.output_dir.resolve())

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config, handle, allow_unicode=True, sort_keys=False)
    print("Rendered {}".format(args.output))


if __name__ == "__main__":
    main()

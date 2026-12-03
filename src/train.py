"""End-to-end training & small-batch verification entry point (Day 9 integration)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import yaml


def load_config(config_path: str | Path) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EEG-to-Speech v0.1 pipeline")
    parser.add_argument("--config", type=str, default="configs/small.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max_steps", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _ = load_config(args.config)
    raise NotImplementedError("Wire data_loader + encoder_s4 + dual_head + connector + vocoder on Day 9.")


if __name__ == "__main__":
    main()

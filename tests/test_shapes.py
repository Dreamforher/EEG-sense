"""Shape smoke tests for EEG-to-Speech v0.1 (no accuracy assertions)."""

from __future__ import annotations

from pathlib import Path

import yaml


def test_small_config_loads() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "small.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    assert cfg["data"]["num_channels"] == 128
    assert cfg["data"]["sample_rate_eeg"] == 512
    assert cfg["data"]["n_mels"] == 80
    assert cfg["model"]["encoder_dim"] == 256

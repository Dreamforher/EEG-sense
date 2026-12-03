"""EEG dataset and DataLoader (Owned by Thread A: feat/preprocess)."""

from __future__ import annotations

from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader, Dataset


class N400EEGDataset(Dataset):
    """Dataset yielding paired EEG trials, phoneme/text targets, and Mel/wav targets.

    Supports ``data.mode == "dummy"`` for pipeline smoke tests when raw N400 data
    is unavailable.
    """

    def __init__(self, config: Dict[str, Any], split: str = "train") -> None:
        self.config = config
        self.split = split

    def __len__(self) -> int:
        raise NotImplementedError("Implement in Thread A (feat/preprocess).")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raise NotImplementedError("Implement in Thread A (feat/preprocess).")


def collate_eeg_batch(samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad variable-length sequences and return batch dict defined in INTERFACE.md."""
    raise NotImplementedError("Implement in Thread A (feat/preprocess).")


def build_dataloader(config: Dict[str, Any], split: str = "train") -> DataLoader:
    """Build PyTorch DataLoader from YAML config."""
    raise NotImplementedError("Implement in Thread A (feat/preprocess).")

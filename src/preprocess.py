"""EEG signal preprocessing with SciPy / MNE (Owned by Thread A: feat/preprocess)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import torch


def preprocess_eeg_continuous(
    raw_eeg: np.ndarray,
    sfreq: int = 512,
    bandpass_low_hz: float = 1.0,
    bandpass_high_hz: float = 45.0,
    notch_hz: float = 50.0,
    car_reference: bool = True,
) -> np.ndarray:
    """Apply zero-phase bandpass, notch filter, and CAR BEFORE epoch slicing.

    Args:
        raw_eeg: Continuous EEG array of shape ``[128, N]``.
    Returns:
        Filtered EEG array of shape ``[128, N]``.
    """
    raise NotImplementedError("Implement in Thread A (feat/preprocess).")


def slice_and_normalize_epoch(
    eeg: np.ndarray,
    target_samples: int,
    zscore_per_channel: bool = True,
) -> torch.Tensor:
    """Pad/truncate single trial to ``[128, target_samples]`` and z-score per channel."""
    raise NotImplementedError("Implement in Thread A (feat/preprocess).")


def preprocess_batch(eeg_batch: torch.Tensor, config: Dict[str, Any]) -> torch.Tensor:
    """Batch-level preprocessing wrapper returning ``[B, 128, T_eeg]`` float32 tensor."""
    raise NotImplementedError("Implement in Thread A (feat/preprocess).")

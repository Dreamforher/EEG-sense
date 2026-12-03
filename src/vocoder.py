"""Frozen HiFi-GAN V1 vocoder wrapper with mel_only fallback (Owned by Thread C: feat/vocoder-eval)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch
import torch.nn as nn


class HiFiGANVocoder(nn.Module):
    """Frozen pretrained HiFi-GAN V1 converting ``[B, 80, T_mel]`` -> ``[B, T_wav]`` (22050 Hz)."""

    def __init__(
        self,
        backend: str = "hifigan",
        pretrained_source: str = "speechbrain/tts-hifigan-ljspeech",
        sample_rate: int = 22050,
    ) -> None:
        super().__init__()
        self.backend = backend
        self.pretrained_source = pretrained_source
        self.sample_rate = sample_rate

    @torch.inference_mode()
    def mel_to_wav(self, mel: torch.Tensor) -> torch.Tensor:
        """Convert log-Mel ``[B, 80, T_mel]`` to waveform ``[B, T_wav]``."""
        raise NotImplementedError("Implement in Thread C (feat/vocoder-eval).")

    def save_wav(self, wav: torch.Tensor, out_path: str | Path) -> None:
        """Save single ``[T_wav]`` waveform tensor at 22050 Hz."""
        raise NotImplementedError("Implement in Thread C (feat/vocoder-eval).")


def build_vocoder(config: Dict[str, Any]) -> HiFiGANVocoder:
    """Construct vocoder from YAML config."""
    raise NotImplementedError("Implement in Thread C (feat/vocoder-eval).")

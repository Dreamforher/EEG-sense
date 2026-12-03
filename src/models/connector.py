"""Encoder-to-Mel connector bridging S4 encoder and HiFi-GAN vocoder (Owned by Thread B)."""

from __future__ import annotations

import torch
import torch.nn as nn


class MelConnector(nn.Module):
    """Project and temporally align ``enc_out [B, T', 256]`` to ``pred_mel [B, 80, T_mel]``."""

    def __init__(self, encoder_dim: int = 256, n_mels: int = 80) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.n_mels = n_mels

    def forward(self, enc_out: torch.Tensor, target_mel_frames: int) -> torch.Tensor:
        """Map ``[B, T', 256]`` -> ``[B, 80, target_mel_frames]``."""
        raise NotImplementedError("Implement in Thread B (feat/encoder).")

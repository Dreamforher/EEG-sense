"""Spatial convolution + Pure-PyTorch S4D temporal encoder (Owned by Thread B: feat/encoder)."""

from __future__ import annotations

import torch
import torch.nn as nn


class S4DLayer(nn.Module):
    """Pure-PyTorch Diagonal State Space (S4D) layer using FFT convolution (no CUDA ext)."""

    def __init__(self, d_model: int, d_state: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass on ``[B, T', d_model]`` -> ``[B, T', d_model]``."""
        raise NotImplementedError("Implement in Thread B (feat/encoder).")


class EEGS4Encoder(nn.Module):
    """Spatial conv (128ch -> 64ch) + temporal downsample + stacked S4D layers.

    Input:  ``[B, 128, T_eeg]``
    Output: ``[B, T', 256]`` where ``T' = T_eeg // temporal_downsample``.
    """

    def __init__(
        self,
        in_channels: int = 128,
        spatial_channels: int = 64,
        encoder_dim: int = 256,
        num_layers: int = 4,
        s4_state_dim: int = 64,
        temporal_downsample: int = 4,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.spatial_channels = spatial_channels
        self.encoder_dim = encoder_dim
        self.temporal_downsample = temporal_downsample

    def forward(self, eeg: torch.Tensor) -> torch.Tensor:
        """Encode ``[B, 128, T_eeg]`` -> ``[B, T', 256]``."""
        raise NotImplementedError("Implement in Thread B (feat/encoder).")

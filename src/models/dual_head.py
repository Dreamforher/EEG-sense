"""Dual supervision heads: Phoneme CTC + Semantic Contrastive (Owned by Thread B: feat/encoder)."""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


class DualSupervisionHead(nn.Module):
    """Parallel Phoneme CTC head and Semantic Contrastive alignment head."""

    def __init__(
        self,
        encoder_dim: int = 256,
        vocab_size: int = 45,
        text_embed_dim: int = 384,
        contrastive_temp: float = 0.07,
    ) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.vocab_size = vocab_size
        self.text_embed_dim = text_embed_dim
        self.contrastive_temp = contrastive_temp

    def forward(self, enc_out: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Compute ``ctc_logits`` ``[B, T', vocab_size]`` and ``sem_emb`` ``[B, text_embed_dim]``."""
        raise NotImplementedError("Implement in Thread B (feat/encoder).")

    def compute_losses(
        self,
        ctc_logits: torch.Tensor,
        sem_emb: torch.Tensor,
        enc_lengths: torch.Tensor,
        phonemes: torch.Tensor,
        phoneme_lengths: torch.Tensor,
        text_emb: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Return ``{'loss_ctc': ..., 'loss_contrastive': ...}``."""
        raise NotImplementedError("Implement in Thread B (feat/encoder).")

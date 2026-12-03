"""EEG-to-Speech model components (Owned by Thread B: feat/encoder)."""

from src.models.connector import MelConnector
from src.models.dual_head import DualSupervisionHead
from src.models.encoder_s4 import EEGS4Encoder

__all__ = ["EEGS4Encoder", "DualSupervisionHead", "MelConnector"]

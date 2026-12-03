"""Speech synthesis evaluation: MCD, Mel-Corr, and optional Whisper CER (Owned by Thread C)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional


def compute_mcd(ref_wav_path: str | Path, gen_wav_path: str | Path, sr: int = 22050) -> float:
    """Compute Mel-Cepstral Distortion (dB, lower is better)."""
    raise NotImplementedError("Implement in Thread C (feat/vocoder-eval).")


def compute_mel_corr(ref_wav_path: str | Path, gen_wav_path: str | Path, sr: int = 22050) -> float:
    """Compute frame-aligned Pearson correlation between 80-bin Mel spectrograms."""
    raise NotImplementedError("Implement in Thread C (feat/vocoder-eval).")


def compute_cer(ref_text: str, gen_wav_path: str | Path, whisper_model: str = "tiny") -> float:
    """Compute Character Error Rate via pretrained Whisper transcription."""
    raise NotImplementedError("Implement in Thread C (feat/vocoder-eval).")


def evaluate_pairs(
    pairs: List[Dict[str, str]],
    output_csv: str | Path = "results/small_eval.csv",
    with_cer: bool = False,
    whisper_model: Optional[str] = "tiny",
) -> None:
    """Evaluate pairs of (ref_wav, gen_wav, ref_text) and write CSV summary."""
    raise NotImplementedError("Implement in Thread C (feat/vocoder-eval).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate synthesized EEG-to-Speech outputs")
    parser.add_argument("--results_dir", type=str, default="outputs/small")
    parser.add_argument("--output_csv", type=str, default="results/small_eval.csv")
    parser.add_argument("--with-cer", action="store_true", help="Enable Whisper CER evaluation")
    args = parser.parse_args()
    raise NotImplementedError(f"Implement evaluation runner for {args.results_dir} -> {args.output_csv}")


if __name__ == "__main__":
    main()

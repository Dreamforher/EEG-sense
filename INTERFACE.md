# Module & Tensor Interface Contract (v0.1)

All three parallel worktree threads (**A: preprocess**, **B: encoder**, **C: vocoder-eval**) MUST adhere to this contract so `train.py` can wire modules cleanly on Day 8.

## 1. Tensor Shapes & Sampling Rates
| Stage | Symbol | Shape | Notes |
|---|---|---|---|
| Raw / Preprocessed EEG | `eeg` | `[B, 128, T_eeg]` | `float32`, 512 Hz. Default 3.0s -> `T_eeg = 1536`. |
| EEG Lengths | `eeg_lengths` | `[B]` | `int64`, valid sample counts before padding. |
| Encoder Hidden | `enc_out` | `[B, T', 256]` | `float32`, `T' = T_eeg // temporal_downsample` (default `// 4` -> 384). |
| Phoneme Logits (CTC) | `ctc_logits` | `[B, T', vocab_size]` | `float32`, `blank=0`. |
| Semantic Embedding | `sem_emb` | `[B, text_embed_dim]` | `float32`, L2-normalized pooled sequence representation (`384`). |
| Target Text Embedding | `text_emb` | `[B, text_embed_dim]` | `float32`, L2-normalized target embedding. |
| Predicted Mel | `pred_mel` | `[B, 80, T_mel]` | `float32`, 22050 Hz, `hop_length=256` (~259 frames for 3.0s). |
| Ground-Truth Mel | `gt_mel` | `[B, 80, T_mel]` | `float32`, log-Mel spectrogram matching HiFi-GAN convention. |
| Generated Waveform | `pred_wav` | `[B, T_wav]` | `float32` in `[-1, 1]`, 22050 Hz (`T_wav = T_mel * 256`). |

## 2. Thread Ownership
- **Thread A (`feat/preprocess`)**: `src/data_loader.py`, `src/preprocess.py`, `tests/test_shapes.py` (data & preprocess tests).
  - `Batch` dict keys returned by DataLoader:
    `eeg`, `eeg_lengths`, `phonemes`, `phoneme_lengths`, `mel`, `mel_lengths`, `wav`, `texts`.
  - Filtering (1–45 Hz bandpass, 50 Hz notch) MUST run before epoch slicing (or with reflection/pad margin) to avoid edge ringing.
- **Thread B (`feat/encoder`)**: `src/models/encoder_s4.py`, `src/models/dual_head.py`, `src/models/connector.py`.
  - Pure PyTorch S4D (diagonal state-space via FFT convolution) — NO custom CUDA extensions.
  - `connector.py` projects/resamples `enc_out [B, T', 256]` -> `pred_mel [B, 80, T_mel]`.
- **Thread C (`feat/vocoder-eval`)**: `src/vocoder.py`, `src/evaluate.py`.
  - Frozen pretrained **HiFi-GAN V1** (`[B, 80, T_mel]` -> `[B, T_wav]` at 22050 Hz) + `mel_only` toggle.
  - `evaluate.py` outputs **MCD (dB)** and **Mel-Corr (Pearson r)** by default; **CER (Whisper)** via `--with-cer`.

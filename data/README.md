# Data Directory

Do **not** commit raw EEG data, audio files, or checkpoints to Git.

## Expected Dataset (N400 Corpus, FESDE reference)
- Subjects: 24 total (v0.1 full uses first 20 subjects)
- Sentences: 440 English sentences per subject (~5-8 words, 2-3 seconds each)
- EEG: 128 channels, 512 Hz
- Expected path (configurable via `configs/small.yaml` -> `data.data_root`):
  ```text
  data/raw/n400/
    sub-01/
      ...
  ```

## Fallback Mode (`data.mode: "dummy"`)
When N400 raw data is not yet available locally, set `data.mode: "dummy"` in `configs/small.yaml`.
`src/data_loader.py` will synthesize paired dummy EEG (`[B, 128, 1536]`), dummy 80-bin Mel spectrograms (`[B, 80, T_mel]`), dummy target waveforms (`[B, T_wav]`), phoneme sequences, and text strings/embeddings so the end-to-end training and evaluation pipeline can be verified without blocking on data access.

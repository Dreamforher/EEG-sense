# EEG-sense (EEG-to-Speech v0.1)

Reproducible v0.1 pipeline for EEG-to-Speech synthesis (FESDE-inspired architecture):

```text
EEG (128ch, 512Hz)
  -> Preprocess (1-45Hz bandpass, 50Hz notch, CAR, z-score)
  -> Spatial Conv (128 -> 64) + Pure-PyTorch S4D Encoder
  -> Dual Supervision (Phoneme CTC + Semantic Contrastive) + MelConnector
  -> Frozen HiFi-GAN V1 Vocoder (22050Hz wav)
  -> Evaluation (MCD / Mel-Corr / optional Whisper CER)
```

## Repository Layout
- `configs/small.yaml` — 1-subject, 20-sentence smoke config (supports `mode: "dummy"`)
- `configs/full.yaml` — 20-subject, 440-sentence full config
- `INTERFACE.md` — Shared tensor shapes and module contract across parallel branches
- `data/README.md` — Dataset expectations and dummy fallback mode
- `src/` — Data loading, preprocessing, S4D encoder, dual heads, Mel connector, vocoder, train, and eval
- `tests/test_shapes.py` — Shape smoke tests

## Quickstart
```bash
pip install -r requirements.txt
pytest tests/test_shapes.py

# Once modules are integrated on main:
python -m src.train --config configs/small.yaml --epochs 1 --max_steps 20
python -m src.evaluate --results_dir outputs/small --output_csv results/small_eval.csv
```

## Parallel Worktree Workflow (T3 Code)
1. Commit this Day 0 skeleton to `main` first.
2. Create three isolated worktrees from `main`:
   - `feat/preprocess`: `src/data_loader.py`, `src/preprocess.py`, `tests/test_shapes.py`
   - `feat/encoder`: `src/models/encoder_s4.py`, `src/models/dual_head.py`, `src/models/connector.py`
   - `feat/vocoder-eval`: `src/vocoder.py`, `src/evaluate.py`
3. Merge each branch back to `main` after unit shape checks pass, then wire `src/train.py`.

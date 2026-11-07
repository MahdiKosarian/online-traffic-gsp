# Experimental design and interpretation

## Primary notebook methodology

Source of truth: `notebooks/legacy/00_main_original_twoloop.ipynb`.
Main defaults: `WINDOW=12`, `F_BLOCK=6`, `Future=1`, v5, hidden_size 32,
learning_rate `0.001`, and 25 epochs. Prequential forecasting is performed on
one supplied stream. Each inner step predicts next observation, observes truth,
updates innovation and slides the input window. After `F_BLOCK` steps, one
optimizer update applies the average block MSE. LSTM state is detached at each
step and reset each epoch. Later passes revisit observations already seen and
are not strictly online first-exposure evaluation.

## Model/version comparison

Use a separate config/output directory for v1/v2/v3/v4/v5. The source main
notebook's `get_coefficients` returns a constant 5-vector for every version,
which could confuse v4 `lambda` and v5 `nu`; the refactored implementation
reports named coefficient dictionaries. Numerical graph definitions remain
unchanged. The refactored trainer also supports incomplete final blocks,
whereas the original drops them; this differs on stream lengths not exactly
divisible by `F_BLOCK`.

## What is / is not a valid result

- `train_MAE`, `train_RMSE` reflect **predictions before each block update**, but
  **later epochs have already seen the same stream**.
- `scripts/evaluate.py` freezes weights, but if run on the original data it is
  still an **in-sample diagnostic**.
- Optional augmentation audit uses real-day distributions from its input. It
  cannot validate synthetic realism, traffic plausibility, or out-of-sample
  robustness by itself.
- This repository intentionally does not assert any reproduction of published
  baselines or numerical benchmark results absent a dataset and experiment.

## Suggested academic evaluation (future work)

1. Split original time series *chronologically* into train/validation/test,
   with appropriate gaps if overlapping input windows require them.
2. Fit normalization, graph/data-dependent statistics, PCA generator and GSP
   acceptance thresholds **on training data only**.
3. Decide explicitly whether model/optimizer state may be updated on test
   observations (online adaptation). Log scores **before** updates; compare
   to a frozen-weight model and do not train on future observations.
4. Tune on validation only. Keep the test segment untouched until final
   comparisons, and report per-horizon/per-sensor performance.
5. Run several seeds, provide confidence intervals, and ablate each graph
   component and augmentation method using matched training budgets.

## Reproducibility records

The scripts record configuration, SHA-256 of prepared files, checkpoint state,
and a Git commit hash when available. For archival experiments, also record
Python, PyTorch, GPU/CUDA, raw-data license and dataset version; checkpoints
must be treated as *trusted-only* pickle files.

# Source-to-package traceability

All five original uploaded notebooks are in `notebooks/legacy/` with execution
outputs removed. Code cells are not automatically rewritten or executed as
part of training.

| Original notebook | Primary/extracted component |
| --- | --- |
| `00_main_original_twoloop.ipynb` | `graph/builders.py`, `models/gcn_lstm.py`, `training/online.py`, `training/runner.py`, `scripts/train.py` |
| `01_optional_augmented_extended_original.ipynb` | `augmentation/gsp.py`, `scripts/augment.py`, `scripts/extended.py` |
| `02_METR_LA_Prepare_original.ipynb` | `prepare.py` `prepare_metr_la` |
| `03_PeMSD7_Prepare_original.ipynb` | `prepare.py` `prepare_pemsd7` |
| `04_PeMSD4_Prepare_original.ipynb` | `prepare.py` `prepare_pems04` |

## Checks and intentional differences

- For each v1–v5, we initialized both the original notebook-defined model and
  the package-defined model with identical parameters and compared synthetic
  forward outputs. The predicted tensors and adjacency matrices matched to
  numerical tolerance (`atol=1e-6`) in this verification session.
- The notebook's global `WINDOW` is made an explicit model parameter.
- The refactored baseline processes a partial final block where present,
  instead of dropping samples at the end of a stream.
- Coefficients are recorded by **name**; v4 uses `lambda` and v5 uses `nu`,
  preventing the old five-element positional-vector ambiguity.
- The optional extension is a modular adaptation, not literal Colab notebook
  execution: file paths/configurations/checkpoints are CLI-controlled, and
  epochs store portable output CSVs instead of depending on runtime globals.
- The optional `legacy_chunk_shuffle` method is a day-level approximation,
  not a reproduction of the older notebook's full-stream four-day shuffle.
- Training/evaluation do not claim a new held-out benchmark protocol.

Validation uses small synthetic tensors; no real-data scientific accuracy
claim follows from it.

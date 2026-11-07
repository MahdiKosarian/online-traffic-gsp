# Online Graph–GCN–LSTM Traffic Forecasting · Research Repository

**Primary research:** two-loop online one-step traffic prediction with static,
temporal and innovation graphs on PeMSD7. **Optional research:** graph-aware
traffic-day augmentation, GSP sanity checks, and resumable extended training.

This repository is an organized extraction of the **new primary notebook**
`Online_GCNLSTM_PeMSD7_twoloop.ipynb` provided by the researcher. The older
`online-gcnlstm-pemsd7-twoloop-augmented-GSP-DRIVE-RESUMABLE(1).ipynb`
provides *optional* augmentation and extension ideas. All five uploaded original
notebooks are preserved (outputs cleared) under [`notebooks/legacy/`](notebooks/legacy/).

> **Research status:** This is runnable research source code, not an independently
> reproduced scientific result. Real PeMSD7/METR-LA/PeMSD04 files and trained
> weights are not included. Unit and synthetic integration tests do not establish
> benchmark accuracy. The default online stream uses global normalization and
> multiple passes over all supplied observations; the resulting training scores
> and real-day extension diagnostics are **not held-out generalization scores**.

## Structure

```text
traffic-gsp-academic-research/
├── configs/
│   ├── datasets/                      # paths and preparation notes
│   └── experiments/                   # YAML run configurations
├── src/traffic_gsp/
│   ├── data/io.py                     # validated prepared NPZ interface
│   ├── graph/builders.py              # static Gaussian, temporal cosine graphs
│   ├── models/gcn_lstm.py             # graph fusion v1–v5 + GCN + LSTM
│   ├── training/online.py             # predict→observe→update, block SGD
│   ├── training/runner.py             # reproducible baseline orchestration
│   ├── augmentation/gsp.py            # optional day generators + GSP auditing
│   ├── evaluation/metrics.py          # error metrics
│   ├── utils/common.py                # seeds, configs, fingerprints
│   └── prepare.py                     # three dataset preparation workflows
├── scripts/
│   ├── prepare_data.py                # data preparation entry point
│   ├── train.py                       # MAIN: original online research method
│   ├── evaluate.py                    # frozen-weight IN-SAMPLE diagnostics
│   ├── augment.py                     # OPTIONAL: synthetic days + GSP metrics
│   └── extended.py                    # OPTIONAL: train further using augments
├── notebooks/                        # modular analysis notebooks
│   └── legacy/                       # five originals without saved outputs
├── experiments/                      # notes / experiment definitions
├── tests/                            # synthetic-data checks
├── docs/                             # methodology, data, research caveats, Git
├── data/raw/                         # gitignored raw datasets
├── data/processed/                   # gitignored prepared arrays
├── results/                          # gitignored checkpoints and metrics
└── pyproject.toml                     # pip-installable Python package
```

## Install (local, Python 3.10+)

```bash
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pytest
```

If you want a CUDA build of PyTorch, install the correct wheel for your machine
from the [PyTorch installer](https://pytorch.org/get-started/locally/).

## Prepare PeMSD7 (required before main training)

Download the datasets from a **licensed/authorized source** yourself and place
`PeMSD7_V_228.csv` and `PeMSD7_W_228.csv` in `data/raw/`.

```bash
python scripts/prepare_data.py pemsd7 \
  --traffic data/raw/PeMSD7_V_228.csv \
  --distance data/raw/PeMSD7_W_228.csv \
  --output data/processed/PeMSD7_prepared.npz
```

The resulting NPZ has `X_norm` `(T,N)`, `distance` `(N,N)`,
`speeds_mean`, and `speeds_std`. The preparation code fixes the undefined `N`
found in the original PeMSD7 preparation notebook. Other prep commands and
sensor/feature caveats are in [DATASETS.md](docs/DATASETS.md).

## 1. MAIN: run the primary research method

```bash
python scripts/train.py --config configs/experiments/baseline_pemsd7_v5.yaml
# For a recoverable interruption, run the same command with --resume:
python scripts/train.py --config configs/experiments/baseline_pemsd7_v5.yaml --resume
```

Configured baseline: `WINDOW=12`, `F_BLOCK=6`, `Future=1`, hidden size 32,
learning rate `1e-3`, 25 passes over the stream, and fused v5 graph.
Each block makes up to six sequential one-step predictions, observing truth
and updating innovation after each prediction, then makes one optimizer step.
The model detaches LSTM hidden state between predictions, as in the notebook.
The baseline script does **not** generate augmented data.

Outputs (under `results/baseline_pemsd7_v5/`):
`baseline_latest.pt`, `epoch_metrics.csv`, `epoch_metrics.json`, and
`run_metadata.json`. `--resume` restores the optimizer, model, RNG and history,
and refuses a different configuration/dataset signature. Don't change `epochs`
while resuming an existing baseline run; instead create a new run directory.

### Graph variants

| Version | Computation |
| --- | --- |
| v1 | static distance graph |
| v2 | temporal cosine-similarity graph |
| v3 | innovation-based graph |
| v4 | modulated static/temporal fusion via innovation graph |
| v5 | convex sum of normalized static/temporal/innovation graphs |

Select the variant in `configs/experiments/*.yaml`, and use a **new output
folder per experiment**. Each model also learns sensor weights and `eta`.

## 2. OPTIONAL: augment and audit traffic days (no training)

```bash
python scripts/augment.py \
  --config configs/experiments/augmentation_pemsd7.yaml \
  --method block_bootstrap --days 4 --epoch 1
```

Available: `block_bootstrap`, `safe_shuffle`, `graph_gaussian`,
`magnitude_warp`, `window_warp`, `pca_day`, `hybrid`, and four legacy
transformations. The generator fits its diurnal profile, PCA and GSP audit
ranges to the **provided days**. It saves generated `.npy`, GSP-audit `.csv`,
and a JSON provenance manifest to `results/augmentation_audit/`.

**Important:** GSP acceptance is a heuristic comparison to statistics of the
training days, *not a physical validity proof*. Use only training subsets to
fit these generators if you later introduce held-out evaluation. See
[AUGMENTATION.md](docs/AUGMENTATION.md).

## 3. OPTIONAL: extended augmented training with checkpoints

First complete **step 1** (or supply an existing trusted baseline from this
repository). Then:

```bash
python scripts/extended.py \
  --config configs/experiments/extended_pemsd7.yaml \
  --baseline results/baseline_pemsd7_v5/baseline_latest.pt

# Resume after interruption:
python scripts/extended.py \
  --config configs/experiments/extended_pemsd7.yaml \
  --baseline results/baseline_pemsd7_v5/baseline_latest.pt \
  --resume
```

Change `augmentation.plan`, `generated_days`, `stream_mode` (`replace` or
`append`) and `max_updates_per_day` in YAML. Example plan:

```yaml
augmentation:
  plan:
    - [block_bootstrap, 2]
    - [safe_shuffle, 1]
  generated_days: 44
  stream_mode: replace
```

Every extension epoch saves an independent checkpoint and update-loss CSV plus
a `continuation_latest.pt`, cumulative `epoch_results.csv`, and GSP audit CSV.
Checkpoints are fingerprint-bound to the exact baseline and prepared data.
A schedule can be **extended by appending new epochs**, but not by changing
completed methods. This modular extension follows the main algorithm and the
optional notebook's day-based method, but is a refactoring—not a byte-for-byte
execution of the old Colab-specific experimental notebook.

## 4. Frozen-weight diagnostics (not an unseen test set)

```bash
python scripts/evaluate.py \
  --config configs/experiments/baseline_pemsd7_v5.yaml \
  --checkpoint results/baseline_pemsd7_v5/baseline_latest.pt
```

If evaluating the same prepared dataset used for learning, the reported score
is **in-sample**. See [EXPERIMENTS.md](docs/EXPERIMENTS.md) for publication
methodology and chronological test split recommendations.

## Reproduce with Colab

`notebooks/` contains four modular visualization notebooks;
`notebooks/legacy/` keeps the original Colab-era scripts including hard-coded
Drive paths and `google.colab` imports; they aren't the new recommended local
entry points. For the refactored workflow in Colab, mount Drive, clone this
repo, `pip install -e .`, edit the YAML data/output paths to Drive locations,
and run the corresponding `scripts/*.py` commands. See
[COLAB.md](docs/COLAB.md).

## Cite, license and attribution

If publishing a paper, add a BibTeX entry and study-specific dataset citations
before release. See [TRACEABILITY.md](docs/TRACEABILITY.md) for the mapping
from uploaded notebooks to Python modules. `LICENSE` is currently MIT (a conventional default inherited
from the initial prepared repository); **confirm that you own rights to publish
all included code under this license**. Do not publicly commit private datasets,
Drive credentials or licensed third-party data. See [PUSH_TO_GITHUB.md](docs/PUSH_TO_GITHUB.md).

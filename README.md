# Innovation-Driven Adaptive Graph-LSTM for Online Traffic Forecasting · Research Repository

**Official research repository for the manuscript:**  
*"Innovation-Driven Adaptive Graph-LSTM for Online Traffic Forecasting"* — **Submitted to IEEE Access (Under Review)**

**Authors:** F. Torkamani Azar, and (in alphabetical order) A. R. Karimpour, M. M. Kosarian, and A. H. Nazari

**Primary research:** two-loop online one-step traffic prediction with static,
temporal and innovation graphs on PeMSD7. **Secondary research:** graph-aware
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


## Overview

Most spatio-temporal graph neural networks for traffic forecasting rely on offline batch training and fixed graph topologies, leaving them unable to adapt on the fly to sudden traffic disruptions (e.g., accidents or abrupt bottlenecks). This repository implements an **Innovation-Driven Adaptive Graph-LSTM** framework designed for streaming, online one-step traffic prediction (`Future = 1`). Inspired by the innovation feedback concept in Kalman filtering, the model uses a **two-loop online scheme**:
* **Inner Loop:** Predicts $\hat{x}(k+1)$ from the last `WINDOW` samples, observes $x(k+1)$, immediately updates the innovation graph with the one-step error, and slides the window.
* **Outer Loop (Every `F_BLOCK` Steps):** Backpropagates the mean loss over `F_BLOCK` sequential predictions once to update all model parameters.

<p align="center">
  <img src="images/DiagramV5.jpg" alt="Figure 1: Flowchart of the Two-Loop Online Innovation-Driven Adaptive Graph-LSTM for streaming traffic forecasting" width="500">
  <br>
  <em>Figure 1: Flowchart of the Two-Loop Online Innovation-Driven Adaptive Graph-LSTM for streaming traffic forecasting.</em>
</p>

### Core Methodology

At each streaming step, given the lookback window $X_{\text{win}} \in \mathbb{R}^{\text{WINDOW} \times N}$ and the previous one-step innovation $\varepsilon \in \mathbb{R}^{1 \times N}$, three graphs are built:

* **Static Graph ($A_s$):** Precomputed from pairwise sensor distances $D$ using a Gaussian kernel with bandwidth $\sigma_A = \mathrm{median}\{D_{ij} : D_{ij} \gt 0\}$ and a zeroed diagonal.
* **Temporal Graph ($A_d$):** Computed at each step from $X_{\text{win}}$ via $\ell_2$-normalized pairwise sensor cosine similarity with a zeroed diagonal.
* **Innovation Graph ($A_e$):** Built from the previous one-step error, as defined below.

**Innovation graph.** The innovation is standardized and squashed with $\tanh$ to obtain bounded sensor-level innovations:

$$
e_1 = \tanh\left(\frac{\varepsilon}{\mathrm{std}(\varepsilon) + \epsilon}\right) \in [-1, 1]^N
$$

A node-level error term and a zero-diagonal cross-sensor coupling term are each Frobenius-normalized:

$$
\hat{D}_e = \frac{\mathrm{diag}(e_1)}{\lVert \mathrm{diag}(e_1) \rVert_F},
\qquad
\hat{C}_e = \frac{e_1 e_1^{\top} - \mathrm{diag}(e_1^{2})}{\lVert e_1 e_1^{\top} - \mathrm{diag}(e_1^{2}) \rVert_F}
$$

and combined through a learnable gate $\rho = \sigma(\rho_{\text{raw}}) \in [0, 1]$:

$$
A_e = \rho \ \hat{D}_e + (1 - \rho) \ \hat{C}_e
$$

**Graph fusion (`v1`–`v5`).** The component graphs are Frobenius-normalized, giving $\hat{A}_s$, $\hat{A}_d$ and $\hat{A}_e$. In the primary **Sum Model (`v5`)**, softmax weights $(\alpha, \beta, \nu)$ form a convex combination:

$$
A_{\text{fused}} = \alpha \hat{A}_s + \beta \hat{A}_d + \nu \hat{A}_e,
\qquad \alpha + \beta + \nu = 1
$$

Alternatively, `v4` modulates the static/temporal base graph with the innovation graph:

$$
A_{\text{base}} = \alpha \hat{A}_s + (1 - \alpha) \hat{A}_d,
\qquad
A_{\text{fused}} = A_{\text{base}} \odot \left(1 + \lambda A_e\right)
$$

while `v1`–`v3` use $A_s$, $A_d$, or $A_e$ individually.

**Spatial-temporal prediction and two-loop update.** A lightweight diagonal GCN reweights $A_{\text{fused}}$ with learnable sensor weights $W = \mathrm{diag}(w)$ and blends the filtered signal with the raw inputs via $\eta \in [0, 1]$:

$$
Z = \eta \ W A_{\text{fused}} W X_{\text{win}}^{\top} + (1 - \eta) \ X_{\text{win}}^{\top}
$$

A 1-layer LSTM (`hidden_size = 32`, hidden state detached between steps) and a linear layer project $Z$ to the one-step forecast $\hat{y}$. Upon observing $y_{\text{true}}$, the innovation $\varepsilon \leftarrow \hat{y} - y_{\text{true}}$ is updated immediately for the next step's graph, while the MSE loss is accumulated over `F_BLOCK` steps before a single optimizer update.

**Outer Loop — Block-Averaged Backpropagation (After Every `F_BLOCK` Predictions):**
Once all `F_BLOCK` sequential one-step predictions in block $b$ have been made:

$$
\mathcal{L}_{\text{block}} = \frac{1}{F_{\text{BLOCK}}} \sum_{f=0}^{F_{\text{BLOCK}}-1} \mathcal{L}_f
$$

A single `block_loss.backward()` pass is executed, gradients are clipped (`max_norm = 5.0`), and `optimizer.step()` (Adam, `lr = 1e-3`) updates all model weights and fusion/gating parameters simultaneously.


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

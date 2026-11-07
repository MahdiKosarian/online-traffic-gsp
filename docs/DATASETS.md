# Datasets and preparation contracts

No dataset is distributed. Obtain data under the applicable licenses and verify
sensor ordering, feature semantics and sampling frequency.

## PeMSD7 (primary study)

```bash
python scripts/prepare_data.py pemsd7 \
  --traffic data/raw/PeMSD7_V_228.csv \
  --distance data/raw/PeMSD7_W_228.csv \
  --output data/processed/PeMSD7_prepared.npz
```

The original `PeMSD7_Prepare.ipynb` has an undefined variable `N` in its
distance-shape check. The **CLI** replaces this with `X_norm.shape[1]`. This
notebook is kept as a historical record, not the preferred runnable prep.

## METR-LA

```bash
python scripts/prepare_data.py metr-la \
  --traffic data/raw/metr-la.h5 \
  --locations data/raw/metr-la-locations.csv \
  --output data/processed/METR-LA_prepared.npz
```

The uploaded notebook computes Euclidean distance in latitude/longitude
**degrees** and assumes location rows align with traffic sensor columns. These
values are NOT route distances or meters. If you have actual road-distance
matrices, prefer those for a comparable physical graph.

## PeMSD04

```bash
python scripts/prepare_data.py pems04 \
  --traffic data/raw/PEMS04.npz \
  --edges data/raw/PEMS04.csv \
  --channel 2 \
  --output data/processed/PEMSD04_C2_prepared.npz
```

The uploaded notebook selects channel `2` as its 'speed' feature, but some
PeMSD04 documentation maps channel 2 to occupancy. **Verify** your source
file's feature ordering before interpreting results. Change `--channel` if
required. The output keeps unreachable distances as `inf`, which the static
Gaussian adjacency maps to zero edge weight.

## Important research caveat

Original preparation globally normalizes *all observations*, as in the source
notebooks. If you later report test/validation metrics, split chronologically
first and fit mean/std **on training only** to avoid information leakage.

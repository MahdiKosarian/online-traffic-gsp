"""Prepare METR-LA, PeMSD7, and PeMSD04 traffic arrays for the notebooks.

Each CLI subcommand preserves the source notebook's normalization and selected
input channels. It does not train the GCN-LSTM model or invent missing data.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist


def _normalize_global(x: np.ndarray) -> tuple[np.ndarray, np.float32, np.float32]:
    """Normalize all observations/sensors with one global mean and std."""
    if x.ndim != 2 or min(x.shape) == 0:
        raise ValueError(f"Expected a nonempty (time, sensors) array, got {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("Traffic data contain NaN or infinite values; clean them first.")
    mean = np.float32(x.mean())
    std = np.float32(x.std())
    if std <= 1e-8:
        raise ValueError("Traffic standard deviation is too small to normalize.")
    norm = ((x - mean) / (std + np.float32(1e-8))).astype(np.float32)
    return norm, mean, std


def _load_csv_matrix(path: Path) -> np.ndarray:
    return pd.read_csv(path, header=None).to_numpy(dtype=np.float32)


def _save_npz(path: str | Path, **data: np.ndarray) -> Path:
    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **data)
    return out


def prepare_pemsd7(traffic: str | Path, distance: str | Path, output: str | Path) -> Path:
    """Prepare 228-sensor PeMSD7 CSV traffic/distance matrices."""
    speeds = _load_csv_matrix(Path(traffic))
    normalized, mean, std = _normalize_global(speeds)
    d = _load_csv_matrix(Path(distance))
    n = normalized.shape[1]
    if d.shape != (n, n):
        raise ValueError(f"Distance matrix shape {d.shape}; expected ({n}, {n}).")
    if np.isnan(d).any() or (d < 0).any():
        raise ValueError("Distance matrix contains NaNs or negative distances.")
    d = d.astype(np.float32, copy=True)
    np.fill_diagonal(d, 0)
    if not np.allclose(d, d.T, atol=1e-6):
        print("WARNING: PeMSD7 distance matrix is not symmetric; original data preserved.")
    return _save_npz(output, X_norm=normalized, distance=d,
                     speeds_mean=mean, speeds_std=std)


def prepare_metr_la(traffic: str | Path, locations: str | Path, output: str | Path) -> Path:
    """Prepare METR-LA HDF5 and coordinate-derived Euclidean distance matrix.

    Warning: these coordinate differences are in degrees, not meters/road distance.
    Sensor row ordering must match traffic columns; count alone cannot verify IDs.
    """
    try:
        frame = pd.read_hdf(str(traffic))
    except ImportError as e:
        raise RuntimeError('METR-LA HDF5 needs PyTables: pip install "tables>=3.9"') from e
    speeds = frame.to_numpy(dtype=np.float32)
    normalized, mean, std = _normalize_global(speeds)
    loc = pd.read_csv(locations)
    required = {"latitude", "longitude"}
    if not required.issubset(loc.columns):
        raise ValueError(f"Location CSV requires columns {sorted(required)}.")
    coords = loc[["latitude", "longitude"]].to_numpy(dtype=np.float32)
    if len(coords) != speeds.shape[1] or not np.isfinite(coords).all():
        raise ValueError("Sensor locations must be finite and aligned 1-to-1 with traffic columns.")
    distances = cdist(coords, coords, metric="euclidean").astype(np.float32)
    return _save_npz(output, X_norm=normalized, distance=distances,
                     speeds_mean=mean, speeds_std=std)


def prepare_pems04(
    traffic: str | Path,
    edges: str | Path,
    output: str | Path,
    channel: int = 2,
) -> Path:
    """Prepare PEMS04 NPZ and symmetric, edge-cost-based route distance matrix.

    Channel 2 is the ORIGINAL notebook's choice. Verify the feature semantics
    against the source dataset before describing that channel as traffic speed.
    """
    with np.load(traffic) as source:
        if "data" not in source:
            raise KeyError("PEMS04 NPZ requires a 'data' array (T, N, C).")
        arr = source["data"]
    if arr.ndim != 3:
        raise ValueError(f"Expected PEMS04 (T,N,C), got {arr.shape}")
    if not 0 <= channel < arr.shape[2]:
        raise ValueError(f"Channel {channel} outside 0..{arr.shape[2]-1}")
    normalized, mean, std = _normalize_global(arr[:, :, channel].astype(np.float32))
    n = normalized.shape[1]
    graph = pd.read_csv(edges)
    required = {"from", "to", "cost"}
    if not required.issubset(graph.columns):
        raise ValueError(f"Edge CSV requires columns {sorted(required)}.")
    if graph.empty:
        raise ValueError("Edge CSV is empty.")
    raw_min = min(graph["from"].min(), graph["to"].min())
    raw_max = max(graph["from"].max(), graph["to"].max())
    offset = 1 if raw_min == 1 and raw_max == n else 0
    dist = np.full((n, n), np.inf, dtype=np.float32)
    np.fill_diagonal(dist, 0.0)
    usable = 0
    for src, dst, cost in graph[["from", "to", "cost"]].itertuples(index=False, name=None):
        i, j, weight = int(src)-offset, int(dst)-offset, float(cost)
        if not np.isfinite(weight) or weight < 0:
            raise ValueError(f"Invalid edge cost: {cost}")
        if 0 <= i < n and 0 <= j < n:
            dist[i, j] = weight
            dist[j, i] = weight
            usable += 1
    if not usable:
        raise ValueError("No graph edges matched the sensor IDs; check indexing and input files.")
    if not np.any(np.isfinite(dist) & (dist > 0)):
        raise ValueError("Graph does not contain a positive-distance edge.")
    return _save_npz(output, X_norm=normalized, route_distances=dist,
                     speeds_mean=mean, speeds_std=std)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare traffic datasets for the original research notebooks."
    )
    sub = parser.add_subparsers(dest="dataset", required=True)
    d7 = sub.add_parser("pemsd7", help="Prepare PeMSD7_V_228.csv and PeMSD7_W_228.csv")
    d7.add_argument("--traffic", type=Path, required=True)
    d7.add_argument("--distance", type=Path, required=True)
    d7.add_argument("--output", type=Path, default=Path("data/processed/PeMSD7_prepared.npz"))
    metr = sub.add_parser("metr-la", help="Prepare METR-LA HDF5 and sensor coordinates")
    metr.add_argument("--traffic", type=Path, required=True)
    metr.add_argument("--locations", type=Path, required=True)
    metr.add_argument("--output", type=Path, default=Path("data/processed/METR-LA_prepared.npz"))
    p4 = sub.add_parser("pems04", help="Prepare PEMS04 NPZ and edge list")
    p4.add_argument("--traffic", type=Path, required=True)
    p4.add_argument("--edges", type=Path, required=True)
    p4.add_argument("--channel", type=int, default=2)
    p4.add_argument("--output", type=Path, default=Path("data/processed/PEMSD04_C2_prepared.npz"))
    args = parser.parse_args(argv)
    if args.dataset == "pemsd7":
        out = prepare_pemsd7(args.traffic, args.distance, args.output)
    elif args.dataset == "metr-la":
        out = prepare_metr_la(args.traffic, args.locations, args.output)
    else:
        out = prepare_pems04(args.traffic, args.edges, args.output, args.channel)
    with np.load(out) as saved:
        print(f"Saved: {out.resolve()}")
        print("Arrays:", {key: saved[key].shape for key in saved.files})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

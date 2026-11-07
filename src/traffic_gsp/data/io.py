"""Prepared dataset contract for all training scripts."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

@dataclass(frozen=True)
class PreparedTraffic:
    x: np.ndarray
    distances: np.ndarray
    mean: float
    std: float
    path: Path


def load_prepared(path: str | Path) -> PreparedTraffic:
    path = Path(path).expanduser().resolve()
    with np.load(path, allow_pickle=False) as data:
        if 'X_norm' not in data:
            raise ValueError(f'{path}: missing X_norm')
        key = 'distance' if 'distance' in data else 'route_distances'
        if key not in data:
            raise ValueError(f'{path}: missing distance/route_distances')
        x = np.asarray(data['X_norm'], dtype=np.float32)
        distances = np.asarray(data[key], dtype=np.float32)
        mean, std = float(data['speeds_mean']), float(data['speeds_std'])
    if x.ndim != 2 or x.shape[0] < 3 or x.shape[1] < 2:
        raise ValueError('X_norm must be [time, sensors] with adequate observations')
    if distances.shape != (x.shape[1], x.shape[1]):
        raise ValueError('Distance matrix must be [sensors, sensors]')
    if not np.isfinite(x).all() or np.isnan(distances).any() or (distances < 0).any():
        raise ValueError('Invalid traffic or distance values')
    if not np.isfinite(mean) or not np.isfinite(std) or std <= 0:
        raise ValueError('Invalid speed normalization')
    return PreparedTraffic(x, distances, mean, std, path)

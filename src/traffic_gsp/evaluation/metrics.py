"""One-step prequential error metrics, returned in original speed units."""
import numpy as np

def calculate_metrics(target, pred, mean: float = 0.0, std: float = 1.0):
    target = np.asarray(target, dtype=float) * std + mean
    pred = np.asarray(pred, dtype=float) * std + mean
    if target.shape != pred.shape or target.size == 0:
        raise ValueError('Target/prediction shape mismatch or empty input')
    error = target - pred
    mask = np.abs(target) > 1e-3
    return {'MAE':float(np.abs(error).mean()),
            'RMSE':float(np.sqrt(np.square(error).mean())),
            'MAPE_percent':float(100 * np.abs(error[mask] / target[mask]).mean()) if mask.any() else None,
            'n_values':int(target.size)}

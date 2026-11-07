"""Adjacency builders from the *primary* Online_GCNLSTM notebook.

No hidden graph normalization or self loops are introduced here. The static
Gaussian, dynamic cosine, and innovation-derived graphs match the research code.
"""
import torch
from torch.nn import functional as F


def static_adjacency(distances: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if distances.ndim != 2 or distances.shape[0] != distances.shape[1]:
        raise ValueError('Distances must be a square matrix')
    nonzero = distances[torch.isfinite(distances) & (distances > 0)]
    if nonzero.numel() == 0:
        raise ValueError('Positive finite off-diagonal distances required')
    sigma = torch.median(nonzero)
    # Inf in absent edges becomes zero weight; unlike replacing Inf with 0.
    matrix = torch.exp(-distances.square() / (2 * sigma.square()))
    matrix = matrix.clone()
    matrix.fill_diagonal_(0)
    matrix = (matrix + matrix.T) / 2
    return matrix, sigma


def temporal_adjacency(window: torch.Tensor) -> torch.Tensor:
    if window.ndim != 2:
        raise ValueError('window must have shape [time, sensors]')
    node_norm = F.normalize(window.T, p=2, dim=1, eps=1e-8)
    matrix = node_norm @ node_norm.T
    matrix = matrix.clone()
    matrix.fill_diagonal_(0)
    return matrix

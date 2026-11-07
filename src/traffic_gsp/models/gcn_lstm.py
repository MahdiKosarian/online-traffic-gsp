"""Faithful, importable implementation of the new MAIN research notebook.

Graph versions: v1 static; v2 temporal; v3 innovation; v4 modulated;
v5 convex sum. Output is a single future observation by default.
"""
import torch
from torch import nn
from traffic_gsp.graph.builders import temporal_adjacency

VERSIONS = ('v1','v2','v3','v4','v5')
COEFFICIENT_NAMES = ('alpha','beta','nu','rho','eta')


class GraphFusion(nn.Module):
    def __init__(self, num_sensors: int):
        super().__init__()
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))
        self.lam_raw = nn.Parameter(torch.tensor(0.0))
        self.rho_raw = nn.Parameter(torch.tensor(0.0))
        self.fusion_raw = nn.Parameter(torch.zeros(3))

    def innovation_graph(self, innovation: torch.Tensor) -> torch.Tensor:
        eps = 1e-8
        e = innovation.reshape(-1, innovation.shape[-1])
        e = e / (torch.std(e) + eps)
        e1 = torch.tanh(torch.mean(e, dim=0))
        diagonal = torch.diag(e1)
        cross = torch.outer(e1, e1)
        cross = cross.clone()
        cross.fill_diagonal_(0)
        rho = torch.sigmoid(self.rho_raw)
        diagonal = diagonal / (torch.linalg.norm(diagonal, ord='fro') + eps)
        cross = cross / (torch.linalg.norm(cross, ord='fro') + eps)
        return rho * diagonal + (1 - rho) * cross

    def forward(self, static: torch.Tensor, temporal: torch.Tensor,
                innovation: torch.Tensor, version: str) -> torch.Tensor:
        eps = 1e-8
        if version == 'v1':
            return static
        if version == 'v2':
            return temporal
        if version == 'v3':
            return self.innovation_graph(innovation)
        a_static = static / (torch.linalg.norm(static, ord='fro') + eps)
        a_temporal = temporal / (torch.linalg.norm(temporal, ord='fro') + eps)
        if version == 'v4':
            alpha = torch.sigmoid(self.alpha_raw)
            beta = 1.0 - alpha
            lam = torch.sigmoid(self.lam_raw)
            return (alpha * a_static + beta * a_temporal) * (1.0 + lam * self.innovation_graph(innovation))
        if version == 'v5':
            alpha, beta, nu = torch.softmax(self.fusion_raw, dim=0)
            a_error = self.innovation_graph(innovation)
            a_error = a_error / (torch.linalg.norm(a_error, ord='fro') + eps)
            return alpha * a_static + beta * a_temporal + nu * a_error
        raise ValueError(f'Unknown graph version {version!r}')


class GCNLayer(nn.Module):
    def __init__(self, num_sensors: int):
        super().__init__()
        self.w_raw = nn.Parameter(torch.zeros(num_sensors))
        self.eta_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, X: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        weights = torch.sigmoid(self.w_raw)
        weighted = weights[:, None] * adjacency * weights[None, :]
        eta = torch.sigmoid(self.eta_raw)
        return eta * (weighted @ X) + (1 - eta) * X


class TemporalPredictor(nn.Module):
    def __init__(self, num_sensors: int, hidden_size: int, future: int):
        super().__init__()
        self.lstm = nn.LSTM(input_size=num_sensors, hidden_size=hidden_size,
                            num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden_size, future * num_sensors)
        self.future = future
        self.num_sensors = num_sensors

    def forward(self, Z: torch.Tensor, hc=None):
        sequence = Z.T.unsqueeze(0)
        out, hc = self.lstm(sequence, hc)
        return self.fc(out[:, -1, :]).reshape(self.future, self.num_sensors), hc


class TrafficGCNLSTMModel(nn.Module):
    def __init__(self, num_sensors: int, hidden_size: int = 32,
                 future: int = 1, version: str = 'v5', window: int = 12):
        super().__init__()
        if version not in VERSIONS:
            raise ValueError(f'Unknown version {version}')
        if future != 1:
            raise ValueError('This research implementation supports one-step forecasts (future=1).')
        self.num_sensors = num_sensors
        self.future = future
        self.version = version
        self.window = window
        self.fusion = GraphFusion(num_sensors)
        self.gcn = GCNLayer(num_sensors)
        self.temporal_predictor = TemporalPredictor(num_sensors, hidden_size, future)

    def forward(self, X_window: torch.Tensor, A_stat: torch.Tensor, innovation=None, hc=None):
        if X_window.shape == (self.num_sensors, self.window) and self.num_sensors != self.window:
            X_window = X_window.T
        if X_window.shape != (self.window, self.num_sensors):
            raise ValueError(f'Expected window [{self.window},{self.num_sensors}], got {tuple(X_window.shape)}')
        if innovation is None:
            innovation = X_window.new_zeros((self.future, self.num_sensors))
        A_temporal = temporal_adjacency(X_window)
        A_fused = self.fusion(A_stat, A_temporal, innovation, self.version)
        Z = self.gcn(X_window.T, A_fused)
        y_pred, hc = self.temporal_predictor(Z, hc)
        if hc is not None:
            hc = tuple(h.detach() for h in hc)  # research notebook detaches each step
        return y_pred, A_fused, hc


@torch.no_grad()
def get_coefficients(model: TrafficGCNLSTMModel) -> dict[str, float]:
    """Dictionary avoids ambiguity between lambda (v4) and nu (v5)."""
    fusion = model.fusion
    eta = torch.sigmoid(model.gcn.eta_raw).item()
    if model.version == 'v5':
        alpha,beta,nu = torch.softmax(fusion.fusion_raw,dim=0).tolist()
        return {'alpha': alpha, 'beta': beta, 'nu': nu,
                'rho': torch.sigmoid(fusion.rho_raw).item(), 'eta': eta}
    if model.version == 'v4':
        alpha = torch.sigmoid(fusion.alpha_raw).item()
        return {'alpha': alpha,'beta': 1-alpha,'lambda': torch.sigmoid(fusion.lam_raw).item(),
                'rho': torch.sigmoid(fusion.rho_raw).item(),'eta': eta}
    if model.version == 'v3':
        return {'rho': torch.sigmoid(fusion.rho_raw).item(), 'eta': eta}
    return {'eta': eta}

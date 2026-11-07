from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from traffic_gsp.prepare import _normalize_global, prepare_pemsd7, prepare_pems04, prepare_metr_la


def test_normalization_zero_mean_and_unit_std():
    normalized, mean, std = _normalize_global(np.array([[1, 2], [3, 4]], dtype=np.float32))
    assert normalized.shape == (2, 2)
    assert abs(normalized.mean()) < 1e-6
    assert abs(normalized.std() - 1) < 1e-6
    assert mean == np.float32(2.5)
    assert std > 0


def test_reject_constant_series():
    with pytest.raises(ValueError, match="standard deviation"):
        _normalize_global(np.ones((4, 3), dtype=np.float32))


def test_pemsd7_preparation(tmp_path: Path):
    traffic = tmp_path / "traffic.csv"
    distances = tmp_path / "distance.csv"
    output = tmp_path / "prepared" / "PeMSD7_prepared.npz"
    np.savetxt(traffic, np.arange(15).reshape(5, 3), delimiter=",")
    np.savetxt(distances, [[0, 1, 2], [1, 0, 3], [2, 3, 0]], delimiter=",")
    prepare_pemsd7(traffic, distances, output)
    with np.load(output) as data:
        assert set(data.files) == {"X_norm", "distance", "speeds_mean", "speeds_std"}
        assert data["X_norm"].shape == (5, 3)
        assert data["distance"].shape == (3, 3)
        assert data["X_norm"].dtype == np.float32
        assert abs(data["X_norm"].mean()) < 1e-6


def test_pemsd7_shape_mismatch(tmp_path: Path):
    traffic = tmp_path / "traffic.csv"
    distances = tmp_path / "distance.csv"
    np.savetxt(traffic, np.arange(15).reshape(5, 3), delimiter=",")
    np.savetxt(distances, np.eye(4), delimiter=",")
    with pytest.raises(ValueError, match="expected"):
        prepare_pemsd7(traffic, distances, tmp_path / "out.npz")


def test_pems04_preparation_with_inf_for_missing_edges(tmp_path: Path):
    traffic = tmp_path / "PEMS04.npz"
    edge_csv = tmp_path / "PEMS04.csv"
    # Synthetic toy data only: not asserting any feature/channel interpretation.
    values = np.arange(5 * 4 * 3, dtype=np.float32).reshape(5, 4, 3)
    np.savez(traffic, data=values)
    pd.DataFrame({"from": [1, 2], "to": [2, 4], "cost": [10, 20]}).to_csv(edge_csv, index=False)
    out = prepare_pems04(traffic, edge_csv, tmp_path / "out.npz", channel=2)
    with np.load(out) as d:
        assert d["X_norm"].shape == (5, 4)
        assert d["route_distances"][0, 1] == 10
        assert d["route_distances"][1, 3] == 20
        assert np.isinf(d["route_distances"][0, 3])
        assert np.allclose(d["route_distances"], d["route_distances"].T)


def test_metr_la_preparation(tmp_path: Path):
    pytest.importorskip("tables")
    traffic = tmp_path / "metr-la.h5"
    locations = tmp_path / "graph_sensor_locations.csv"
    output = tmp_path / "metr.npz"
    pd.DataFrame({"sensor-a": [1., 2., 3.], "sensor-b": [4., 5., 6.]}).to_hdf(traffic, key="df")
    pd.DataFrame({"latitude": [10., 11.], "longitude": [20., 21.]}).to_csv(locations, index=False)
    prepare_metr_la(traffic, locations, output)
    with np.load(output) as d:
        assert d["X_norm"].shape == (3, 2)
        assert d["distance"].shape == (2, 2)
        assert np.isclose(d["distance"][0, 1], np.sqrt(2))

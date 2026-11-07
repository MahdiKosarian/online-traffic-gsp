import numpy as np
import pytest
import torch
from traffic_gsp.graph.builders import static_adjacency,temporal_adjacency
from traffic_gsp.models.gcn_lstm import TrafficGCNLSTMModel,get_coefficients
from traffic_gsp.training.online import train_epoch,evaluate_stream

@pytest.fixture(autouse=True)
def single_thread():
    torch.set_num_threads(1)

def fake_graph(n=5):
    d=torch.abs(torch.arange(n)[:,None]-torch.arange(n)[None,:]).float()
    return static_adjacency(d)[0]


def test_graph_adjacencies():
    A,sigma=static_adjacency(torch.tensor([[0.,1.,2.],[1.,0.,4.],[2.,4.,0.]]))
    assert A.shape==(3,3)
    assert torch.allclose(A,A.T)
    assert torch.allclose(torch.diag(A),torch.zeros(3))
    assert torch.allclose(sigma,torch.tensor(2.))
    x=torch.tensor([[1.,2.,3.],[2.,0.,4.],[3.,-1.,1.]])
    At=temporal_adjacency(x)
    assert At.shape==(3,3)
    assert torch.allclose(torch.diag(At),torch.zeros(3))
    assert torch.allclose(At,At.T)


@pytest.mark.parametrize('version',['v1','v2','v3','v4','v5'])
def test_forward_and_gradient(version):
    model=TrafficGCNLSTMModel(num_sensors=5,hidden_size=8,future=1,version=version,window=6)
    window=torch.randn(6,5)
    truth=torch.randn(1,5)
    pred,adj,_=model(window,fake_graph(),innovation=torch.randn(1,5))
    assert pred.shape==(1,5)
    assert adj.shape==(5,5)
    assert torch.isfinite(adj).all()
    (pred-truth).square().mean().backward()
    assert model.temporal_predictor.fc.weight.grad is not None
    params=get_coefficients(model)
    assert 'eta' in params
    if version=='v4': assert 'lambda' in params and 'nu' not in params
    if version=='v5': assert sum(params[k] for k in ('alpha','beta','nu'))==pytest.approx(1)


def test_two_loop_prequential_training():
    rng=np.random.default_rng(8)
    stream=rng.normal(size=(24,5)).astype(np.float32)
    model=TrafficGCNLSTMModel(5,hidden_size=8,version='v5',window=6)
    opt=torch.optim.Adam(model.parameters(),lr=0.001)
    result=train_epoch(model,opt,stream,fake_graph(),0,1,6,4)
    assert result.updates==5  # includes incomplete final block (2 steps)
    assert result.predictions==18*5
    assert np.isfinite(result.MAE)
    assert len(result.update_rows)==result.updates
    eval_result=evaluate_stream(model,stream,fake_graph(),0,1,6)
    assert eval_result['n_values']==18*5


def test_invalid_future_rejected():
    with pytest.raises(ValueError,match='one-step'):
        TrafficGCNLSTMModel(5,future=3)

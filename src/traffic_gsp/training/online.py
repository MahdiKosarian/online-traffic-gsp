"""Two-loop prequential training from the primary notebook.

Inner loop: predict one step, observe truth, detach innovation, move window.
Outer loop: average block losses, backpropagate once per block. LSTM hidden
state is deliberately DETACHED after each step, matching the notebook.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
import torch
from torch import nn
from traffic_gsp.models.gcn_lstm import get_coefficients

@dataclass
class EpochResult:
    train_loss: float
    MAE: float
    RMSE: float
    MAPE_percent: float | None
    updates: int
    predictions: int
    coefficients: dict[str,float]
    last_truth: np.ndarray | None = None
    last_pred: np.ndarray | None = None
    last_graph: np.ndarray | None = None
    update_rows: list[dict] = field(default_factory=list)
    innovation_norms: list[float] = field(default_factory=list)
    prediction_errors: list[float] = field(default_factory=list)


def train_epoch(model, optimizer, streams, A_stat, speeds_mean, speeds_std,
                window=12, block=6, max_updates_per_stream=None, labels=None):
    """Train a pass over one or several day/whole-stream arrays (T, N).

    Separate streams reset innovation and LSTM state, preventing artificial
    cross-day context. `labels` are preserved in update logs.
    """
    if window < 1 or block < 1:
        raise ValueError('window/block must be positive')
    if isinstance(streams,(np.ndarray,torch.Tensor)):
        streams=[streams]
    streams=list(streams)
    if labels is None: labels=['original']*len(streams)
    if len(labels)!=len(streams):raise ValueError('labels/streams differ in length')
    model.train()
    criterion=nn.MSELoss()
    abs_sum=sq_sum=mape_sum=loss_sum=0.0
    n=n_mape=updates=0
    last_truth=last_pred=last_graph=None
    update_rows,innovations,prediction_errors=[],[],[]
    for seg,(stream,tag) in enumerate(zip(streams,labels)):
        x=torch.as_tensor(stream,dtype=torch.float32,device=A_stat.device)
        if x.ndim!=2 or x.shape[1]!=model.num_sensors:
            raise ValueError('Stream must have shape [T,num_sensors]')
        hc=None
        innovation=x.new_zeros((1,model.num_sensors))
        available=(max(0,len(x)-window)+block-1)//block
        limit=available if max_updates_per_stream is None else min(available,max_updates_per_stream)
        for b in range(limit):
            base=b*block
            steps=min(block,len(x)-window-base)
            if steps<=0:break
            optimizer.zero_grad()
            block_loss=0.0
            block_errors=[]
            for f in range(steps):
                s=base+f
                x_win=x[s:s+window]
                truth=x[s+window:s+window+1]
                pred,graph,hc=model(x_win,A_stat,innovation,hc)
                block_loss=block_loss+criterion(pred,truth)
                innovation=(pred.detach()-truth).detach()
                raw_err=(truth-pred.detach())*float(speeds_std)
                ae=raw_err.abs().sum().item()
                se=raw_err.square().sum().item()
                abs_sum+=ae; sq_sum+=se;n+=raw_err.numel()
                true_raw=truth*float(speeds_std)+float(speeds_mean)
                mask=true_raw.abs()>1e-3
                if mask.any():
                    mape_sum+=(raw_err.abs()[mask]/true_raw.abs()[mask]).sum().item()
                    n_mape+=mask.sum().item()
                innovations.append(float(innovation.norm().item()))
                prediction_errors.append(float(innovation.square().mean().item()))
                block_errors.append((ae,se,raw_err.numel()))
                last_truth=truth.detach().cpu().numpy().copy()
                last_pred=pred.detach().cpu().numpy().copy()
                last_graph=graph.detach().cpu().numpy().copy()
            block_loss=block_loss/steps
            block_loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),max_norm=5.0)
            optimizer.step()
            value=float(block_loss.item())
            loss_sum+=value;updates+=1
            bae=sum(t[0] for t in block_errors)
            bse=sum(t[1] for t in block_errors)
            bn=sum(t[2] for t in block_errors)
            update_rows.append({'source':tag,'stream':seg,'block':b,'time_index':base+window,
                                'update_loss':value,'update_mae':bae/bn,'update_rmse':(bse/bn)**0.5,
                                'predicted_values':bn})
    if not updates:
        raise ValueError('No optimizer updates: need at least window+1 samples')
    return EpochResult(train_loss=loss_sum/updates,MAE=abs_sum/n,RMSE=(sq_sum/n)**0.5,
                       MAPE_percent=(100*mape_sum/n_mape if n_mape else None),
                       updates=updates,predictions=n,coefficients=get_coefficients(model),
                       last_truth=last_truth,last_pred=last_pred,last_graph=last_graph,
                       update_rows=update_rows,innovation_norms=innovations,
                       prediction_errors=prediction_errors)


@torch.no_grad()
def evaluate_stream(model, stream, A_stat, mean, std, window=12):
    """Frozen-weight sequential one-step evaluation; can be IN-SAMPLE."""
    model.eval()
    x=torch.as_tensor(stream,dtype=torch.float32,device=A_stat.device)
    if len(x)<=window:raise ValueError('Not enough samples to evaluate')
    innovation=x.new_zeros((1,model.num_sensors))
    hc=None
    abs_sum=sq_sum=mape_sum=0.0
    n=n_mape=0
    for t in range(window,len(x)):
        pred,_,hc=model(x[t-window:t],A_stat,innovation,hc)
        truth=x[t:t+1]
        innovation=(pred-truth).detach()
        diff=(truth-pred)*float(std)
        abs_sum+=diff.abs().sum().item()
        sq_sum+=diff.square().sum().item()
        n+=diff.numel()
        original_truth=truth*float(std)+float(mean)
        mask=original_truth.abs()>1e-3
        if mask.any():
            mape_sum+=(diff.abs()[mask]/original_truth.abs()[mask]).sum().item()
            n_mape+=mask.sum().item()
    return {'MAE':abs_sum/n,'RMSE':(sq_sum/n)**.5,
            'MAPE_percent':100*mape_sum/n_mape if n_mape else None,
            'n_values':n}


def load_trusted_checkpoint(path,device):
    """torch.load/pickle is unsafe for untrusted checkpoint files; load your own only."""
    return torch.load(Path(path),map_location=device,weights_only=False)


def save_checkpoint(path,model,optimizer,epoch,metadata,history):
    """Atomically save a resumable checkpoint. Epoch numbers are 1-based."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    state={'checkpoint_schema_version':3,'epoch':epoch,
           'model_state_dict':model.state_dict(),
           'optimizer_state_dict':optimizer.state_dict(),
           'metadata':metadata,'history':history,
           'rng_numpy':np.random.get_state(),
           'rng_torch':torch.get_rng_state()}
    if torch.cuda.is_available():state['rng_cuda']=torch.cuda.get_rng_state_all()
    temporary=path.with_suffix('.tmp')
    torch.save(state,temporary)
    temporary.replace(path)
    return path


def restore_checkpoint(path,model,optimizer,device,expected_metadata,strict=True):
    state=load_trusted_checkpoint(path,device)
    metadata=state.get('metadata')
    if strict and metadata != expected_metadata:
        raise RuntimeError('Checkpoint config/dataset fingerprint differs. Use a new output directory.')
    model.load_state_dict(state['model_state_dict'])
    optimizer.load_state_dict(state['optimizer_state_dict'])
    if 'rng_numpy' in state:np.random.set_state(state['rng_numpy'])
    if 'rng_torch' in state:torch.set_rng_state(state['rng_torch'].cpu())
    if 'rng_cuda' in state and torch.cuda.is_available():torch.cuda.set_rng_state_all(state['rng_cuda'])
    return state

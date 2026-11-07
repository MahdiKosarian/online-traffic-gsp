"""Baseline train/evaluate orchestration."""
from pathlib import Path
import csv
import torch
from traffic_gsp.data.io import load_prepared
from traffic_gsp.graph.builders import static_adjacency
from traffic_gsp.models.gcn_lstm import TrafficGCNLSTMModel
from traffic_gsp.training.online import (train_epoch, save_checkpoint, restore_checkpoint,
                                           load_trusted_checkpoint, evaluate_stream)
from traffic_gsp.utils.common import set_seed,run_metadata,write_json,file_fingerprint


def build_model(data,cfg,device):
    model_cfg=cfg['model'];train_cfg=cfg['training']
    model=TrafficGCNLSTMModel(num_sensors=data.x.shape[1],
            hidden_size=int(model_cfg.get('hidden_size',32)),window=int(train_cfg.get('window',12)),
            future=1,version=model_cfg.get('version','v5')).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=float(train_cfg.get('learning_rate',1e-3)))
    return model,optimizer


def train_baseline(cfg,output_dir=None,resume=False):
    data=load_prepared(cfg['dataset']['prepared'])
    device=torch.device(cfg['training'].get('device','auto') if cfg['training'].get('device','auto')!='auto'
                        else ('cuda' if torch.cuda.is_available() else 'cpu'))
    set_seed(int(cfg.get('seed',42)))
    model,optimizer=build_model(data,cfg,device)
    out=Path(output_dir or cfg['experiment']['output_dir'])
    out.mkdir(parents=True,exist_ok=True)
    A_stat,_=static_adjacency(torch.tensor(data.distances,device=device))
    meta=run_metadata(cfg,data.path)
    # git commit is captured for provenance but should not invalidate a resume
    resume_signature={'config':cfg,'prepared_sha256':meta['prepared_sha256']}
    write_json(out/'run_metadata.json',meta)
    last=out/'baseline_latest.pt'
    history=[];start=1
    if resume:
        if not last.is_file():raise FileNotFoundError(f'No checkpoint to resume: {last}')
        state=restore_checkpoint(last,model,optimizer,device,resume_signature)
        history=state['history'];start=int(state['epoch'])+1
    epochs=int(cfg['training'].get('epochs',25))
    block=int(cfg['training'].get('block_size',6))
    window=int(cfg['training'].get('window',12))
    for epoch in range(start,epochs+1):
        result=train_epoch(model,optimizer,data.x,A_stat,data.mean,data.std,window,block)
        row={'epoch':epoch,'train_loss':result.train_loss,'train_MAE':result.MAE,
             'train_RMSE':result.RMSE,'train_MAPE_percent':result.MAPE_percent,
             'updates':result.updates,**result.coefficients}
        history.append(row)
        save_checkpoint(last,model,optimizer,epoch,resume_signature,history)
        _save_summary(out,history)
        print(f'Epoch {epoch}/{epochs}: train MAE={result.MAE:.5f}, RMSE={result.RMSE:.5f} checkpoint={last}')
    if start>epochs: print('Baseline already complete; no further epochs requested.')
    return last


def _save_summary(out,history):
    out=Path(out)
    if history:
        with (out/'epoch_metrics.csv').open('w',newline='',encoding='utf-8') as f:
            fields=list(dict.fromkeys(k for row in history for k in row))
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(history)
        write_json(out/'epoch_metrics.json',history)


def load_model_for_evaluation(cfg,checkpoint):
    data=load_prepared(cfg['dataset']['prepared'])
    device=torch.device(cfg['training'].get('device','auto') if cfg['training'].get('device','auto')!='auto'
                        else ('cuda' if torch.cuda.is_available() else 'cpu'))
    model,_=build_model(data,cfg,device)
    state=load_trusted_checkpoint(checkpoint,device)
    recorded=state.get('metadata',{})
    if recorded.get('prepared_sha256') != file_fingerprint(data.path):
        raise RuntimeError('Checkpoint does not match the prepared data fingerprint')
    if recorded.get('config',{}).get('model') != cfg['model']:
        raise RuntimeError('Checkpoint model configuration differs from evaluation configuration')
    model.load_state_dict(state['model_state_dict'])
    A_stat,_=static_adjacency(torch.tensor(data.distances,device=device))
    return model,A_stat,data


def evaluate_checkpoint(cfg,checkpoint,streams=None):
    model,A_stat,data=load_model_for_evaluation(cfg,checkpoint)
    x=data.x if streams is None else streams
    return evaluate_stream(model,x,A_stat,data.mean,data.std,int(cfg['training'].get('window',12)))

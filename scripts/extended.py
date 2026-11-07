#!/usr/bin/env python3
"""OPTIONAL: resumable augmented extension from a completed baseline checkpoint.

Run baseline first. The extension never automatically runs from `scripts/train.py`.
Each extension epoch uses one named augmentation method and generates fresh
synthetic days with epoch-derived random seeds. Saves per-epoch checkpoints,
per-update losses and GSP-audit CSVs. Evaluations of real training days are
explicitly in-sample. Only load checkpoints you trust (PyTorch pickle).
"""
import argparse
from dataclasses import asdict,fields
from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
from traffic_gsp.augmentation.gsp import AugmentConfig, DayAugmenter, METHODS
from traffic_gsp.data.io import load_prepared
from traffic_gsp.graph.builders import static_adjacency
from traffic_gsp.training.runner import build_model
from traffic_gsp.training.online import (train_epoch, evaluate_stream,
    load_trusted_checkpoint, save_checkpoint, restore_checkpoint)
from traffic_gsp.utils.common import load_config,set_seed,file_fingerprint,write_json


def run_extension(cfg,baseline_checkpoint,output_dir=None,resume=False):
    data=load_prepared(cfg['dataset']['prepared'])
    device_arg=cfg['training'].get('device','auto')
    device=torch.device(('cuda' if torch.cuda.is_available() else 'cpu') if device_arg=='auto' else device_arg)
    set_seed(int(cfg.get('seed',2026)))
    model,optimizer=build_model(data,cfg,device)
    A_stat,_=static_adjacency(torch.tensor(data.distances,dtype=torch.float32,device=device))
    baseline_checkpoint=Path(baseline_checkpoint)
    if not baseline_checkpoint.is_file():raise FileNotFoundError(baseline_checkpoint)
    base=load_trusted_checkpoint(baseline_checkpoint,device)
    # Version/hidden_size/window are implicitly verified by state_dict shapes.
    # Cross-check data hash for the baseline checkpoint produced by this repo.
    base_meta=base.get('metadata',{})
    dataset_hash=file_fingerprint(data.path)
    if base_meta.get('prepared_sha256') != dataset_hash:
        raise RuntimeError('Baseline checkpoint and prepared dataset fingerprints differ')
    baseline_cfg = base_meta.get('config', {})
    if baseline_cfg.get('model') != cfg['model']:
        raise RuntimeError('Baseline model version/hidden size differs from extension config')
    original_training = baseline_cfg.get('training', {})
    for field in ('window', 'block_size', 'learning_rate'):
        if original_training.get(field) != cfg['training'].get(field):
            raise RuntimeError(f'Baseline training parameter {field} differs from extension config')
    model.load_state_dict(base['model_state_dict'])
    optimizer.load_state_dict(base['optimizer_state_dict'])
    baseline_epoch=int(base['epoch'])
    aug=cfg['augmentation']
    known={f.name for f in fields(AugmentConfig)}
    augcfg=AugmentConfig(**{k:v for k,v in aug.items() if k in known})
    engine=DayAugmenter(data.x,data.distances,data.mean,data.std,augcfg)
    plan=aug.get('plan',[[aug.get('method','block_bootstrap'),int(aug.get('epochs',1))]])
    schedule=[method for method,count in plan for _ in range(int(count))]
    if not schedule or any(m not in METHODS for m in schedule):
        raise ValueError(f'Invalid augmentation schedule: {schedule}')
    mode=aug.get('stream_mode','replace')
    if mode not in {'replace','append'}:raise ValueError('stream_mode must be replace or append')
    num_days=int(aug.get('generated_days',4))
    max_updates=aug.get('max_updates_per_day')
    window=int(cfg['training'].get('window',12))
    block=int(cfg['training'].get('block_size',6))
    out=Path(output_dir or cfg['experiment']['output_dir'])
    ckptdir=out/'checkpoints'; logdir=out/'iteration_logs'
    ckptdir.mkdir(parents=True,exist_ok=True);logdir.mkdir(parents=True,exist_ok=True)
    signature={
        'dataset_sha256':dataset_hash,
        'baseline_sha256':file_fingerprint(baseline_checkpoint),
        'model':cfg['model'],
        'training_core':{'window':window,'block_size':block,'learning_rate':float(cfg['training']['learning_rate'])},
        'augmentation_settings':asdict(augcfg),
        'stream_mode':mode,'generated_days':num_days,
        'max_updates_per_day':max_updates,
    }
    write_json(out/'experiment_settings.json',{'signature':signature,'schedule':schedule,
               'note':'Real reference diagnostics are in-sample, not held-out evaluation.'})
    latest=out/'continuation_latest.pt'
    rows=[];audit_rows=[]; start=0
    if resume:
        if not latest.exists():raise FileNotFoundError(f'No continuation checkpoint: {latest}')
        state=restore_checkpoint(latest,model,optimizer,device,signature)
        rows=list(state.get('history',[]))
        if len(rows)>len(schedule) or [r['method'] for r in rows] != schedule[:len(rows)]:
            raise RuntimeError('Already completed extension schedule changed; branch into a new run.')
        start=len(rows)
    elif latest.exists():
        raise FileExistsError(f'{latest} already exists. Use --resume or a NEW --out directory.')
    original_days=engine.real_days
    for offset in range(start,len(schedule)):
        method=schedule[offset]
        epoch=baseline_epoch+offset+1
        synth,log=engine.generate(method,num_days,epoch)
        labels=['generated']*len(synth)
        if mode=='append':
            streams=list(original_days)+list(synth)
            labels=['original']*len(original_days)+labels
        else:streams=list(synth)
        result=train_epoch(model,optimizer,streams,A_stat,data.mean,data.std,
                           window=window,block=block,max_updates_per_stream=max_updates,
                           labels=labels)
        # Original data were used by baseline and by audit calibration. NOT held out.
        real_scores=[evaluate_stream(model,day,A_stat,data.mean,data.std,window) for day in original_days[-min(2,len(original_days)):]]
        row={'epoch':epoch,'method':method,'generated_days':len(synth),
             'original_days_processed':len(original_days) if mode=='append' else 0,
             'updates':result.updates,'train_loss':result.train_loss,
             'train_MAE':result.MAE,'train_RMSE':result.RMSE,
             'in_sample_real_reference_MAE':float(np.mean([v['MAE'] for v in real_scores])),
             'in_sample_real_reference_RMSE':float(np.mean([v['RMSE'] for v in real_scores])),
             'gsp_pass_fraction':float(np.mean([r['gsp_pass'] for r in log]))}
        rows.append(row);audit_rows.extend(log)
        if aug.get('save_generated',False):
            np.save(out/f'synthetic_epoch{epoch:03d}_{method}.npy',synth)
        pd.DataFrame(result.update_rows).to_csv(logdir/f'epoch_{epoch:03d}_{method}_updates.csv',index=False)
        pd.DataFrame(rows).to_csv(out/'epoch_results.csv',index=False)
        # Can reconstruct past GSP rows from individual CSVs even after resuming.
        pd.DataFrame(log).to_csv(out/f'gsp_epoch_{epoch:03d}_{method}.csv',index=False)
        save_checkpoint(ckptdir/f'epoch_{epoch:03d}_{method}.pt',model,optimizer,epoch,signature,rows)
        save_checkpoint(latest,model,optimizer,epoch,signature,rows)
        print(f'Extension epoch {epoch}: {method} train MAE={result.MAE:.4f}; '
              f'in-sample reference MAE={row["in_sample_real_reference_MAE"]:.4f}')
    if start==len(schedule):print('All scheduled extension epochs already complete.')
    return latest


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/experiments/extended_pemsd7.yaml')
    p.add_argument('--baseline',required=True,help='trusted baseline checkpoint from scripts/train.py')
    p.add_argument('--out',help='override experiment.output_dir')
    p.add_argument('--resume',action='store_true')
    a=p.parse_args(argv)
    run_extension(load_config(a.config),a.baseline,a.out,a.resume)

if __name__=='__main__':main()

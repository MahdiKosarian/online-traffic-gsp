#!/usr/bin/env python3
"""OPTIONAL: generate synthetic traffic days and a GSP-audit CSV; does not train."""
import argparse
from dataclasses import fields
from pathlib import Path
import numpy as np
import pandas as pd
from traffic_gsp.data.io import load_prepared
from traffic_gsp.augmentation.gsp import AugmentConfig,DayAugmenter,METHODS
from traffic_gsp.utils.common import load_config,write_json,file_fingerprint


def make_engine(cfg):
    data=load_prepared(cfg['dataset']['prepared'])
    values=cfg.get('augmentation',{})
    names={f.name for f in fields(AugmentConfig)}
    params={k:v for k,v in values.items() if k in names}
    engine=DayAugmenter(data.x,data.distances,data.mean,data.std,AugmentConfig(**params))
    return data,engine


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/experiments/augmentation_pemsd7.yaml')
    p.add_argument('--method',choices=METHODS,help='override augmentation.method')
    p.add_argument('--days',type=int,help='override augmentation.generated_days')
    p.add_argument('--epoch',type=int,default=1)
    p.add_argument('--out',help='output folder')
    a=p.parse_args(argv)
    cfg=load_config(a.config)
    data,engine=make_engine(cfg)
    settings=cfg['augmentation']
    method=a.method or settings.get('method','block_bootstrap')
    days=a.days if a.days is not None else int(settings.get('generated_days',4))
    out=Path(a.out or cfg.get('experiment',{}).get('output_dir','results/augmentation'))
    out.mkdir(parents=True,exist_ok=True)
    synthetic,rows=engine.generate(method,days,a.epoch)
    np.save(out/f'synthetic_epoch{a.epoch:03d}_{method}.npy',synthetic)
    pd.DataFrame(rows).to_csv(out/f'gsp_epoch{a.epoch:03d}_{method}.csv',index=False)
    write_json(out/'generation_metadata.json',{
        'config':cfg,'dataset_sha256':file_fingerprint(data.path),
        'gsp_is_heuristic_in_sample':True,
        'synthetic_shape':list(synthetic.shape)})
    print(f'Generated {synthetic.shape} -> {out.resolve()}')
    print(f'GSP pass fraction: {np.mean([r["gsp_pass"] for r in rows]):.1%} (heuristic)')

if __name__=='__main__':main()

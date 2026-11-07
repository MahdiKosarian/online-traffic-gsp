#!/usr/bin/env python3
"""Primary two-loop Online-GCN-LSTM training. Augmentation is NOT enabled here."""
import argparse
from traffic_gsp.training.runner import train_baseline
from traffic_gsp.utils.common import load_config

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/experiments/baseline_pemsd7_v5.yaml')
    p.add_argument('--output-dir',help='override experiment.output_dir')
    p.add_argument('--resume',action='store_true',help='continue own trusted checkpoint')
    a=p.parse_args(argv)
    train_baseline(load_config(a.config),a.output_dir,a.resume)

if __name__=='__main__':main()

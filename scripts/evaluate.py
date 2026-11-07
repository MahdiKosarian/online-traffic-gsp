#!/usr/bin/env python3
"""Frozen-weight sequential one-step diagnostics. Default prepared data are IN-SAMPLE."""
import argparse
from traffic_gsp.training.runner import evaluate_checkpoint
from traffic_gsp.utils.common import load_config

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/experiments/baseline_pemsd7_v5.yaml')
    p.add_argument('--checkpoint',required=True)
    a=p.parse_args(argv)
    result=evaluate_checkpoint(load_config(a.config),a.checkpoint)
    print('WARNING: in-sample / seen-stream diagnostics, NOT a held-out test score.')
    print(result)

if __name__=='__main__':main()

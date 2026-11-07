"""Deterministic seeds, YAML configuration, data fingerprints and run bookkeeping."""
import hashlib
import json
import random
import subprocess
from pathlib import Path
import numpy as np
import torch
import yaml


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, 'cudnn'):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_config(path):
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict):
        raise ValueError(f'Expected configuration mapping in {path}')
    return cfg


def file_fingerprint(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024*1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run_metadata(cfg, dataset_path):
    try:
        sha = subprocess.check_output(['git','rev-parse','HEAD'], stderr=subprocess.DEVNULL, text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        sha = None
    return {'config': cfg, 'prepared_sha256':file_fingerprint(dataset_path),
            'git_commit':sha}


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data,indent=2,allow_nan=False,default=str)+'\n',encoding='utf-8')

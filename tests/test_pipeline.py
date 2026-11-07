from pathlib import Path
import numpy as np
import pytest
import torch
from traffic_gsp.training.runner import train_baseline,evaluate_checkpoint
from traffic_gsp.utils.common import file_fingerprint

@pytest.fixture
def tiny_config(tmp_path):
    torch.set_num_threads(1)
    rng=np.random.default_rng(5)
    x=rng.normal(size=(96,5)).astype(np.float32)
    distances=np.abs(np.arange(5)[:,None]-np.arange(5)[None,:]).astype(np.float32)
    datapath=tmp_path/'prepared.npz'
    np.savez_compressed(datapath,X_norm=x,distance=distances,speeds_mean=30.,speeds_std=10.)
    return {
      'seed':42,
      'experiment':{'name':'test','output_dir':str(tmp_path/'baseline')},
      'dataset':{'prepared':str(datapath)},
      'model':{'version':'v5','hidden_size':7},
      'training':{'window':6,'block_size':3,'learning_rate':.001,'epochs':1,'device':'cpu'},
    }

def test_train_checkpoint_and_evaluation(tiny_config):
    c=tiny_config
    path=train_baseline(c)
    assert Path(path).is_file()
    result=evaluate_checkpoint(c,path)
    assert result['MAE']>0
    c2=dict(c)
    assert train_baseline(c,resume=True)==path
    with pytest.raises(RuntimeError,match='differs'):
        changed={**c,'model':{'version':'v2','hidden_size':7}}
        train_baseline(changed,resume=True)


def test_optional_extended_training_and_resume(tiny_config,tmp_path):
    from scripts.extended import run_extension
    cfg=tiny_config
    baseline=train_baseline(cfg)
    aug={
      'plan':[['block_bootstrap',1]],'stream_mode':'replace','generated_days':2,
      'max_updates_per_day':2,'seed':2026,
      'steps_per_day':24,'graph_k':2,'block_steps':8,'block_overlap':2,
      'shuffle_band':8,'shuffle_chunk':4,'window_length_range':[4,8],
    }
    ext={**cfg,'experiment':{'name':'extension','output_dir':str(tmp_path/'extension')},
         'augmentation':aug}
    ckpt=run_extension(ext,baseline)
    assert Path(ckpt).exists()
    assert (tmp_path/'extension'/'epoch_results.csv').exists()
    assert (tmp_path/'extension'/'gsp_epoch_002_block_bootstrap.csv').exists()
    assert run_extension(ext,baseline,resume=True)==ckpt
    ext['augmentation']={**aug,'plan':[['block_bootstrap',1],['safe_shuffle',1]]}
    assert Path(run_extension(ext,baseline,resume=True)).exists()

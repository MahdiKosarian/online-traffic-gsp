from dataclasses import replace
import numpy as np
import pytest
from traffic_gsp.augmentation.gsp import AugmentConfig,DayAugmenter,METHODS

@pytest.fixture(scope='module')
def engine():
    rng=np.random.default_rng(12)
    t=np.arange(24)
    prototype=np.sin(2*np.pi*t/24)[:,None]*np.arange(1,6)[None,:]*.1
    x=np.concatenate([prototype+rng.normal(0,.1,prototype.shape) for _ in range(4)]).astype(np.float32)
    d=np.abs(np.arange(5)[:,None]-np.arange(5)[None,:]).astype('float32')
    cfg=AugmentConfig(steps_per_day=24,graph_k=2,block_steps=8,block_overlap=2,
       shuffle_band=8,shuffle_chunk=4,window_length_range=(4,8),seed=42)
    return DayAugmenter(x,d,30,10,cfg)

@pytest.mark.parametrize('method',METHODS)
def test_generator_shapes_and_gsp(engine,method):
    days,audit=engine.generate(method,2,epoch=1)
    assert days.shape==(2,24,5)
    assert np.isfinite(days).all()
    assert len(audit)==2
    assert 'normalized_laplacian_energy' in audit[0]


def test_deterministic(engine):
    a,_=engine.generate('hybrid',2,epoch=5)
    b,_=engine.generate('hybrid',2,epoch=5)
    assert np.array_equal(a,b)


def test_strict_raises_if_threshold_impossible(engine):
    old=engine.cfg.strict_gsp
    engine.cfg.strict_gsp=True
    old_upper=engine.upper.copy()
    engine.upper[:]=-10000
    try:
        with pytest.raises(RuntimeError,match='GSP-accepted'):
            engine.generate('block_bootstrap',1,epoch=9)
    finally:
        engine.upper[:]=old_upper
        engine.cfg.strict_gsp=old

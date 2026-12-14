import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from src.ffresearch.stage2 import make_signals,make_weights
from src.ffresearch.backtest import backtest

def test_signal_no_lookahead():
    dates=pd.period_range('2010-01',periods=40,freq='M')
    a=pd.DataFrame({f'T{i}':np.full(40,.01+i*.001) for i in range(10)},index=dates)
    cfg={'momentum_lookback':11,'momentum_skip':1,'vol_lookback':12,'top_fraction':.2,'score_weights':{'momentum':.5,'low_vol':.5}}
    # Distinct vol ensures nonzero cross-sectional SD.
    for i in range(10):a.iloc[:,i]+=np.sin(np.arange(40)*(.3+i*.02))*.001
    first=make_signals(a,cfg)
    changed=a.copy();changed.loc['2012-01':]=.99
    second=make_signals(changed,cfg)
    for name in first:
        pd.testing.assert_frame_equal(first[name].loc[:'2011-12'],second[name].loc[:'2011-12'])
    holding=pd.period_range('2011-02','2011-12',freq='M')
    weights=make_weights(first['composite'],cfg,holding)
    assert np.allclose(weights.sum(axis=1),0)
    assert np.allclose(weights.abs().sum(axis=1),2)
    assert (weights.abs()>0).sum(axis=1).eq(4).all()
    bt=backtest(a.loc[holding],weights,pd.Series(.001,index=holding),10,50)
    assert len(bt)==len(holding)
    assert np.isfinite(bt.to_numpy()).all()

if __name__=='__main__':
    test_signal_no_lookahead()
    print('PASS: no future leakage in signals; weights and accounting sanity checks')

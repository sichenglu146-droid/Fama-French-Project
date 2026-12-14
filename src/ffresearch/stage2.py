"""Point-in-time signal calculations and monthly long/short backtest.
IMPORTANT: the fixed survivor universe is a research limitation, not an unbiased historical universe.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import statsmodels.api as sm
from .data import french_table
from .backtest import backtest, performance
from .models import fit_models


def load_stock_returns(root, cfg):
    root=Path(root)
    path=root/'data/raw/stock_monthly_prices.csv'
    if not path.exists():
        raise FileNotFoundError('Missing real stock data: run python download_stock_data.py first. No synthetic performance is substituted.')
    prices=pd.read_csv(path,index_col=0)
    prices.index=pd.PeriodIndex(prices.index,freq='M')
    prices=prices.astype(float).sort_index()
    if prices.index.has_duplicates or prices.columns.has_duplicates:
        raise ValueError('Duplicate dates or tickers')
    required=pd.period_range(cfg['warmup_start'],cfg['end'],freq='M')
    if not required.isin(prices.index).all():raise ValueError('Missing calendar months in downloaded prices')
    # Monthly adjusted close -> simple returns, first observation must precede warmup.
    ret=prices.pct_change(fill_method=None)
    ret=ret.loc[required]
    good=ret.notna().all() & np.isfinite(ret).all() & (ret > -1).all()
    ret=ret.loc[:,good]
    if ret.shape[1]<cfg['minimum_stocks']:
        raise ValueError(f'Only {ret.shape[1]} fully covered stocks; require >= {cfg["minimum_stocks"]}. Check exclusions in data/raw/download_audit.json')
    return ret


def make_signals(ret,cfg):
    # Signal timestamp s: momentum uses s-12 through s-2; volatility uses s-11 through s.
    # Targets are held the NEXT month, so signal at s never sees the held return.
    momentum=(1+ret).rolling(cfg['momentum_lookback'],min_periods=cfg['momentum_lookback']).apply(np.prod,raw=True).shift(cfg['momentum_skip']+1)-1
    volatility=ret.rolling(cfg['vol_lookback'],min_periods=cfg['vol_lookback']).std(ddof=1)
    def zscore(df):
        mean=df.mean(axis=1)
        sd=df.std(axis=1,ddof=1).replace(0,np.nan)
        return df.sub(mean,axis=0).div(sd,axis=0)
    zm=zscore(momentum); zv=zscore(volatility)
    combined=cfg['score_weights']['momentum']*zm-cfg['score_weights']['low_vol']*zv
    return {'momentum':zm,'low_vol':-zv,'composite':combined}


def make_weights(scores, cfg, holding_dates):
    # score at s becomes target for s+1; skip rows lacking full cross-section.
    aligned=scores.shift(1).loc[holding_dates]
    n=aligned.shape[1]
    k=int(np.floor(n*cfg['top_fraction']))
    if k<1 or 2*k>n:raise ValueError('Invalid selection fraction')
    weights=pd.DataFrame(index=holding_dates,columns=aligned.columns,dtype=float)
    for date,row in aligned.iterrows():
        if row.isna().any():raise ValueError(f'Missing signals for {date}')
        ordered=row.sort_values(kind='stable').index
        weights.loc[date]=0.0
        weights.loc[date,ordered[:k]]=-1/k
        weights.loc[date,ordered[-k:]]=1/k
    return weights


def run(root):
    root=Path(root);cfg=json.loads((root/'config.json').read_text())['stage2']
    out=root/'outputs/tables';fig=root/'outputs/figures'
    out.mkdir(parents=True,exist_ok=True);fig.mkdir(parents=True,exist_ok=True)
    ret=load_stock_returns(root,cfg)
    holding=pd.period_range(cfg['start'],cfg['end'],freq='M')
    signals=make_signals(ret,cfg)
    ff5=french_table(root/'data/raw/ff5.zip').loc[holding]
    ff3=french_table(root/'data/raw/ff3.zip').loc[holding]
    mom=french_table(root/'data/raw/momentum.zip').loc[holding]
    rf=ff5['RF']
    returns=ret.loc[holding]
    all_bt={};summary=[];weights_out={}
    for name,score in signals.items():
        weights=make_weights(score,cfg,holding)
        weights_out[name]=weights
        score.loc[holding].to_csv(out/f'stage2_signal_{name}.csv')
        weights.to_csv(out/f'stage2_weights_{name}.csv')
        for sample,idx in [('development',holding[holding<pd.Period(cfg['oos_start'],freq='M')]),('oos',holding[holding>=pd.Period(cfg['oos_start'],freq='M')]),('full',holding)]:
            bt=backtest(returns.loc[idx],weights.loc[idx],rf,cfg['cost_bps'],cfg['borrow_bps_annual'])
            bt.to_csv(out/f'stage2_{name}_{sample}.csv')
            all_bt[(name,sample)]=bt
            for leg,column in [('net','net_total'),('gross','gross_total')]:
                summary.append({'strategy':name,'sample':sample,'basis':leg,**performance(bt[column],rf)})
    # SPY is a long-only reference, not a dollar-neutral strategy.
    obj=json.loads((root/'data/raw/spy.json').read_text())['chart']['result'][0]
    spy_dates=pd.to_datetime(obj['timestamp'],unit='s',utc=True).tz_convert('America/New_York')
    spy_prices=pd.Series(obj['indicators']['adjclose'][0]['adjclose'],index=pd.PeriodIndex(spy_dates.strftime('%Y-%m'),freq='M'))
    spy_returns=spy_prices.pct_change(fill_method=None).reindex(holding)
    if spy_returns.isna().any():raise ValueError('SPY monthly reference has missing months')
    for sample,idx in [('development',holding[holding<pd.Period(cfg['oos_start'],freq='M')]),('oos',holding[holding>=pd.Period(cfg['oos_start'],freq='M')]),('full',holding)]:
        summary.append({'strategy':'SPY_long_only_reference','sample':sample,'basis':'adjusted_close',**performance(spy_returns.loc[idx],rf)})
    summary=pd.DataFrame(summary)
    summary.to_csv(out/'stage2_performance.csv',index=False)
    # Common-date paired excess return differences, HAC uncertainty.
    tests=[]
    for base in ['momentum','low_vol']:
        for sample in ['development','oos','full']:
            a=all_bt[('composite',sample)]['net_total'];b=all_bt[(base,sample)]['net_total']
            d=a-b
            fit=sm.OLS(d,np.ones((len(d),1))).fit(cov_type='HAC',cov_kwds={'maxlags':min(6,len(d)-1)})
            tests.append({'comparison':f'composite-minus-{base}','sample':sample,'monthly_mean_difference':float(fit.params.iloc[0]),'t_hac':float(fit.tvalues.iloc[0]),'p_hac':float(fit.pvalues.iloc[0]),'months':len(d)})
    pd.DataFrame(tests).to_csv(out/'stage2_paired_tests.csv',index=False)
    attribution=[]
    for name in signals:
        for sample in ['development','oos','full']:
            bt=all_bt[(name,sample)]
            coefs,_,_=fit_models(bt[['net_total']],ff3,ff5,mom,excess=False)
            coefs['strategy']=name;coefs['sample']=sample
            attribution.append(coefs)
    pd.concat(attribution,ignore_index=True).to_csv(out/'stage2_attribution.csv',index=False)
    # Sensitivity analyses: cost and quantile perturbations on a fixed composite score.
    robustness=[]
    for q in [0.1,0.2,0.3]:
        qcfg={**cfg,'top_fraction':q}
        w=make_weights(signals['composite'],qcfg,holding)
        for c in [0,10,25,50]:
            for sample,idx in [('development',holding[holding<pd.Period(cfg['oos_start'],freq='M')]),('oos',holding[holding>=pd.Period(cfg['oos_start'],freq='M')])]:
                bt=backtest(returns.loc[idx],w.loc[idx],rf,c,cfg['borrow_bps_annual'])
                robustness.append({'top_fraction':q,'cost_bps':c,'sample':sample,**performance(bt['net_total'],rf)})
    pd.DataFrame(robustness).to_csv(out/'stage2_robustness.csv',index=False)
    # Real data plots.
    fig0,ax=plt.subplots(figsize=(11,5))
    for name in signals:
        s=all_bt[(name,'full')]['net_total'];ax.plot(s.index.to_timestamp(),(1+s).cumprod(),label=name)
    ax.plot(holding.to_timestamp(),(1+spy_returns).cumprod(),label='SPY long-only reference',ls='--')
    ax.set_title('Net strategy wealth (initial wealth = 1)');ax.legend();fig0.tight_layout();fig0.savefig(fig/'stage2_strategy_wealth.png',dpi=160);plt.close(fig0)
    fig0,ax=plt.subplots(figsize=(11,5))
    for name in signals:
        s=all_bt[(name,'full')]['net_total'];w=(1+s).cumprod();peak=np.maximum.accumulate(np.r_[1,w.to_numpy()])[1:];ax.plot(s.index.to_timestamp(),w/peak-1,label=name)
    ax.set_title('Net drawdown');ax.legend();fig0.tight_layout();fig0.savefig(fig/'stage2_drawdown.png',dpi=160);plt.close(fig0)
    fig0,ax=plt.subplots(figsize=(11,4))
    for name in signals:
        s=all_bt[(name,'full')]['turnover_half'];ax.plot(s.index.to_timestamp(),s,label=name)
    ax.set_title('Half-turnover');ax.legend();fig0.tight_layout();fig0.savefig(fig/'stage2_turnover.png',dpi=160);plt.close(fig0)
    s=all_bt[('composite','full')]['net_total']; heat=pd.DataFrame({'year':s.index.year,'month':s.index.month,'r':s.to_numpy()}).pivot(index='year',columns='month',values='r')
    fig0,ax=plt.subplots(figsize=(10,6));im=ax.imshow(heat*100,aspect='auto',cmap='RdYlGn',vmin=-10,vmax=10);ax.set_xticks(range(12),range(1,13));ax.set_yticks(range(len(heat)),heat.index);fig0.colorbar(im,ax=ax,label='Monthly net return (%)');fig0.tight_layout();fig0.savefig(fig/'stage2_monthly_heatmap.png',dpi=160);plt.close(fig0)
    (out/'stage2_validation.json').write_text(json.dumps({'source':'Yahoo Finance chart adjusted close via downloader','universe':list(ret.columns),'n_stocks':len(ret.columns),'start':cfg['start'],'end':cfg['end'],'limitation':'fixed survivor sample, not a point-in-time historical universe','status':'executed_on_real_data'},indent=2))
    return {'performance':summary,'paired_tests':pd.DataFrame(tests),'n_stocks':len(ret.columns)}

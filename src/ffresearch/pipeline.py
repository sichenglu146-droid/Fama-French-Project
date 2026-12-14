"""Single source for notebooks, command-line analysis, tables and charts."""
from pathlib import Path
import json
import platform
import importlib.metadata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .data import load_data
from .models import fit_models, rolling_betas
from .backtest import signal_weights, backtest, performance


def run(root):
    root = Path(root)
    cfg = json.loads((root / 'config.json').read_text())
    out = root / 'outputs'
    figures = out / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    ff3, ff5, mom, history, spy, audit = load_data(root, cfg['start'], cfg['end'])
    returns = history.loc[ff5.index]
    warm = history.loc[cfg['warmup_start']:cfg['end']]
    if warm.isna().any().any():
        raise ValueError('Warmup includes missing returns')
    for name, frame in [('ff3',ff3),('ff5',ff5),('momentum',mom),('industry_returns',returns)]:
        frame.to_csv(root / f'data/processed/{name}.csv')
    coefficients, diagnostics, fits = fit_models(returns, ff3, ff5, mom, cfg['hac_lags'])
    from statsmodels.stats.multitest import multipletests
    alpha_mask = coefficients['term'].eq('const')
    coefficients.loc[alpha_mask, 'alpha_p_fdr_bh'] = multipletests(
        coefficients.loc[alpha_mask, 'p_hac'], method='fdr_bh')[1]
    coefficients.to_csv(out / 'stage1_coefficients.csv', index=False)
    diagnostics.to_csv(out / 'stage1_diagnostics.csv', index=False)
    rolling = rolling_betas(returns.iloc[:,0], ff5, cfg['rolling_window'])
    rolling.to_csv(out / 'rolling_ff5_betas.csv')
    signal, all_weights = signal_weights(warm, cfg['lookback'], cfg['signal_lag'], cfg['n_select'])
    weights = all_weights.loc[returns.index]
    signal.loc[returns.index].to_csv(out / 'signals.csv')
    weights.to_csv(out / 'weights.csv')
    # Independent sample portfolios start from cash; OOS entry costs are included.
    results, perf = {}, []
    for label, dates in {'full': returns.index,
        'development': returns.index[returns.index < pd.Period(cfg['oos_start'],freq='M')],
        'out_of_sample': returns.index[returns.index >= pd.Period(cfg['oos_start'],freq='M')]}.items():
        bt = backtest(returns.loc[dates], weights.loc[dates], ff5['RF'], cfg['cost_bps'], cfg['borrow_bps_annual'])
        results[label] = bt
        bt.to_csv(out / f'backtest_{label}.csv')
        for strategy, total in {'strategy_net': bt['net_total'], 'strategy_gross': bt['gross_total'],
                                'SPY': spy.loc[dates]}.items():
            perf.append({'sample': label, 'strategy': strategy, **performance(total, ff5['RF'])})
    performance_table = pd.DataFrame(perf)
    performance_table.to_csv(out / 'performance.csv', index=False)
    attribution = []
    for label, bt in results.items():
        # A cash-backed total-return portfolio: regress total minus RF exactly once.
        coefs, _, _ = fit_models(bt[['net_total']], ff3, ff5, mom, cfg['hac_lags'])
        coefs['sample'] = label
        attribution.append(coefs)
    pd.concat(attribution).to_csv(out / 'strategy_attribution.csv', index=False)
    robustness = []
    oos = results['out_of_sample'].index
    for lookback, lag, k in [(11,2,3),(5,2,3),(11,3,3),(11,2,2),(11,2,4)]:
        _, w = signal_weights(warm, lookback, lag, k)
        for cost in [0,10,25,50]:
            bt = backtest(returns.loc[oos], w.loc[oos], ff5['RF'], cost, cfg['borrow_bps_annual'])
            robustness.append({'lookback': lookback, 'lag': lag, 'n_select':k, 'cost_bps':cost,
                               **performance(bt['net_total'],ff5['RF'])})
    pd.DataFrame(robustness).to_csv(out / 'robustness_oos.csv', index=False)
    # Industry exclusion sensitivity; never used to select the headline strategy.
    sectors=[]
    for excluded in returns.columns:
        subset=warm.drop(columns=excluded)
        _, w=signal_weights(subset,cfg['lookback'],cfg['signal_lag'],cfg['n_select'])
        bt=backtest(subset.loc[oos],w.loc[oos],ff5['RF'],cfg['cost_bps'],cfg['borrow_bps_annual'])
        sectors.append({'excluded':excluded, **performance(bt['net_total'],ff5['RF'])})
    pd.DataFrame(sectors).to_csv(out/'industry_exclusion_oos.csv',index=False)
    # Chronological subperiod analysis of continuous full-sample portfolio.
    subperiods=[]
    for a,b in [('2000-01','2007-12'),('2008-01','2015-12'),('2016-01','2020-12'),('2021-01','2025-12')]:
        part=results['full']['net_total'].loc[a:b]
        if len(part): subperiods.append({'start':a,'end':b,**performance(part,ff5['RF'])})
    pd.DataFrame(subperiods).to_csv(out/'subperiods.csv',index=False)
    # Fit on development data and predict OOS: genuine time-series model test.
    predictions=[]
    import statsmodels.api as sm
    from .models import MODELS
    train=returns.index[returns.index < pd.Period(cfg['oos_start'],freq='M')]
    for asset in returns:
        for model in ['CAPM','FF3','FF5']:
            factors=MODELS[model]
            x=ff3 if model in ['CAPM','FF3'] else ff5
            y=returns[asset]-ff5['RF']
            fit=sm.OLS(y.loc[train],sm.add_constant(x.loc[train,factors])).fit()
            pred=fit.predict(sm.add_constant(x.loc[oos,factors],has_constant='add'))
            mse=((y.loc[oos]-pred)**2).mean()
            baseline=((y.loc[oos]-y.loc[train].mean())**2).mean()
            predictions.append({'asset':asset,'model':model,'oos_rmse':np.sqrt(mse),'oos_r2_vs_train_mean':1-mse/baseline})
    pd.DataFrame(predictions).to_csv(out/'model_oos.csv',index=False)
    make_figures(figures, returns, ff5, coefficients, rolling, results['full'], spy, fits)
    audit['config'] = cfg
    audit['oos_notice'] = 'Retrospective chronological holdout; not a prospectively untouched live test.'
    audit['python'] = platform.python_version()
    audit['packages'] = {p:importlib.metadata.version(p) for p in ['numpy','pandas','statsmodels','scipy','matplotlib']}
    (out / 'validation.json').write_text(json.dumps(audit, indent=2))
    return {'config': cfg, 'performance': performance_table, 'coefficients': coefficients,
            'diagnostics': diagnostics, 'backtests': results, 'validation': audit}


def make_figures(folder, returns, ff5, coefficients, rolling, bt, spy, fits):
    plt.rcParams.update({'figure.figsize':(10,5), 'axes.spines.top':False, 'axes.spines.right':False,
                         'font.size':10, 'savefig.dpi':160})
    def save(name):
        plt.tight_layout()
        plt.savefig(folder / name)
        plt.close()
    dates=bt.index.to_timestamp()
    wealth=(1+bt[['net_total','gross_total']]).cumprod()
    plt.figure()
    for col in wealth: plt.plot(dates,wealth[col],label=col)
    plt.plot(dates,(1+spy).cumprod(),label='SPY adjusted (S&P 500 proxy)',alpha=.8)
    plt.yscale('log'); plt.ylabel('Wealth from 1 (log scale)'); plt.legend(); plt.title('Cash-backed strategy vs benchmark | retrospective study')
    save('strategy_vs_spy.png')
    plt.figure()
    w=(1+bt['net_total']).cumprod(); peak=np.maximum.accumulate(np.r_[1.,w.to_numpy()])[1:]
    plt.fill_between(dates,w/peak-1,0,alpha=.5); plt.title('Net strategy drawdown'); plt.ylabel('Drawdown')
    save('drawdown.png')
    plt.figure(); plt.plot(dates,bt['traded_notional']); plt.title('Monthly traded notional / NAV (long + short)')
    save('turnover.png')
    plt.figure(); plt.plot(rolling.index.to_timestamp(),rolling.drop(columns='const')); plt.legend(rolling.drop(columns='const').columns,ncol=5)
    plt.title('First industry: trailing 60-month FF5 betas (descriptive)'); save('rolling_betas.png')
    plt.figure(); plt.plot(ff5.index.to_timestamp(),(1+ff5.drop(columns='RF')).cumprod()); plt.legend(ff5.drop(columns='RF').columns)
    plt.title('Compounded published factor returns (research series)'); save('factor_cumulative.png')
    plt.figure(); corr=ff5.drop(columns='RF').corr(); plt.imshow(corr,vmin=-1,vmax=1,cmap='RdBu_r'); plt.colorbar()
    plt.xticks(range(len(corr)),corr.columns); plt.yticks(range(len(corr)),corr.columns)
    for i in range(len(corr)):
        for j in range(len(corr)): plt.text(j,i,f'{corr.iloc[i,j]:.2f}',ha='center',va='center')
    plt.title('Factor correlation'); save('factor_correlation.png')
    r2=coefficients.query("term == 'const'").pivot(index='asset',columns='model',values='r2')
    r2[['CAPM','FF3','FF5']].plot.bar(); plt.ylabel('In-sample R squared'); save('model_r2.png')
    heat=pd.DataFrame({'year':bt.index.year,'month':bt.index.month,'return':bt['net_total'].to_numpy()}).pivot(index='year',columns='month',values='return')
    plt.figure(figsize=(10,10)); plt.imshow(heat*100,cmap='RdYlGn',aspect='auto',vmin=-10,vmax=10)
    plt.xticks(range(12),range(1,13)); plt.yticks(range(len(heat)),heat.index); plt.colorbar(label='Net return %')
    plt.title('Monthly net strategy returns'); save('monthly_heatmap.png')
    fig,axes=plt.subplots(1,2,figsize=(10,4)); residual=fits[(returns.columns[0],'FF5')].resid
    axes[0].plot(residual.index.to_timestamp(),residual); axes[0].set_title('First industry FF5 residuals')
    axes[1].hist(residual,bins=30); axes[1].set_title('Residual distribution'); save('residuals.png')

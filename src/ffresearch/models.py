"""OLS fits with monthly Newey-West inference on identical observations."""
import pandas as pd
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_breuschpagan
from statsmodels.stats.stattools import jarque_bera

MODELS = {'CAPM': ['Mkt-RF'], 'FF3': ['Mkt-RF', 'SMB', 'HML'],
          'FF5': ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA'],
          'FF5+Mom': ['Mkt-RF', 'SMB', 'HML', 'RMW', 'CMA', 'Mom']}


def fit_models(returns, ff3, ff5, momentum, hac_lags=6, excess=False):
    rows, diagnostics = [], []
    fits = {}
    for asset in returns:
        for model, factors in MODELS.items():
            x = (ff3 if model in ['CAPM', 'FF3'] else ff5).copy()
            x['Mom'] = momentum.iloc[:, 0]
            y = returns[asset] if excess else returns[asset] - ff5['RF']
            aligned = pd.concat([y.rename('y'), x[factors]], axis=1).dropna()
            design = sm.add_constant(aligned[factors])
            fit = sm.OLS(aligned['y'], design).fit(cov_type='HAC', cov_kwds={'maxlags': hac_lags})
            fits[(asset, model)] = fit
            ci = fit.conf_int()
            for term in fit.params.index:
                rows.append({'asset': asset, 'model': model, 'term': term,
                             'estimate': fit.params[term], 't_hac': fit.tvalues[term],
                             'p_hac': fit.pvalues[term], 'ci_low': ci.loc[term, 0],
                             'ci_high': ci.loc[term, 1], 'r2': fit.rsquared,
                             'adj_r2': fit.rsquared_adj, 'aic': fit.aic, 'bic': fit.bic,
                             'n': int(fit.nobs)})
            diagnostics.append({'asset': asset, 'model': model,
                'ljung_box_p12': acorr_ljungbox(fit.resid, lags=[12], return_df=True)['lb_pvalue'].iloc[0],
                'breusch_pagan_p': het_breuschpagan(fit.resid, design)[1],
                'jarque_bera_p': jarque_bera(fit.resid)[1]})
    return pd.DataFrame(rows), pd.DataFrame(diagnostics), fits


def rolling_betas(y, ff5, window=60):
    rows = []
    factors = MODELS['FF5']
    for stop in range(window, len(y) + 1):
        part = y.iloc[stop-window:stop] - ff5['RF'].iloc[stop-window:stop]
        fit = sm.OLS(part, sm.add_constant(ff5[factors].iloc[stop-window:stop])).fit()
        rows.append(fit.params.rename(y.index[stop-1]))
    return pd.DataFrame(rows)

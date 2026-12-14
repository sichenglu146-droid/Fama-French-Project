"""Self-financing 100% long / 100% short research portfolio, monthly NAV accounting."""
import numpy as np
import pandas as pd


def signal_weights(returns, lookback=11, lag=2, n_select=3):
    # Holding month t uses t-12,...,t-2 when lookback=11 and lag=2.
    # t-1 is deliberately excluded; order at t-1 month-end, hold through t month-end.
    signal = (1 + returns).rolling(lookback, min_periods=lookback).apply(np.prod, raw=True).shift(lag) - 1
    weights = pd.DataFrame(np.nan, index=returns.index, columns=returns.columns)
    for date, row in signal.iterrows():
        if row.notna().all():
            ordered = row.sort_values(kind='stable').index
            weights.loc[date] = 0.0
            weights.loc[date, ordered[:n_select]] = -1 / n_select
            weights.loc[date, ordered[-n_select:]] = 1 / n_select
    return signal, weights


def backtest(returns, weights, rf, cost_bps=10, borrow_bps=50):
    returns = returns.loc[weights.index, weights.columns]
    if weights.isna().any().any() or returns.isna().any().any():
        raise ValueError('Missing backtest inputs')
    assert np.allclose(weights.sum(axis=1), 0)
    assert np.allclose(weights.abs().sum(axis=1), 2)
    previous_drift = np.zeros(len(weights.columns))
    rows = []
    for date, target in weights.iterrows():
        w = target.to_numpy()
        r = returns.loc[date].to_numpy()
        traded = np.abs(w - previous_drift).sum()
        transaction = traded * cost_bps / 10000
        borrow = np.abs(np.minimum(w, 0)).sum() * borrow_bps / 10000 / 12
        gross = np.dot(w, r)
        # Initial cash collateral earns RF. Short proceeds finance the long leg.
        net_total = float(rf.loc[date]) + gross - transaction - borrow
        if net_total <= -1:
            raise ValueError('Portfolio insolvency; cannot continue compounding')
        previous_drift = w * (1 + r) / (1 + net_total)
        rows.append({'date': date, 'gross_spread': gross, 'gross_total': float(rf.loc[date]) + gross,
            'net_total': net_total, 'net_excess': gross - transaction - borrow,
            'traded_notional': traded, 'turnover_half': traded / 2,
            'transaction_cost': transaction, 'borrow_cost': borrow})
    return pd.DataFrame(rows).set_index('date')


def performance(total, rf):
    total = total.dropna()
    rf = rf.reindex(total.index)
    excess = total - rf
    wealth = (1 + total).cumprod()
    # Include initial capital so a first-month loss appears in drawdown.
    peaks = np.maximum.accumulate(np.r_[1.0, wealth.to_numpy()])[1:]
    return {'months': len(total), 'cagr': wealth.iloc[-1] ** (12 / len(total)) - 1,
        'vol_ann': total.std(ddof=1) * np.sqrt(12),
        'sharpe_excess': excess.mean() / excess.std(ddof=1) * np.sqrt(12),
        'max_drawdown': float(np.min(wealth.to_numpy() / peaks - 1)),
        'mean_excess_ann': 12 * excess.mean()}

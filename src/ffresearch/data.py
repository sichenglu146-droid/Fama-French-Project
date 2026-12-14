"""Strict monthly parsing and provenance validation."""
from pathlib import Path
import hashlib
import io
import json
import re
import zipfile
import numpy as np
import pandas as pd


def french_table(path):
    """Read first monthly block only (value-weighted for industry portfolios)."""
    with zipfile.ZipFile(path) as archive:
        text = archive.read(archive.namelist()[0]).decode('utf-8-sig')
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if re.match(r'^\s*\d{6},', line))
    stop = start
    while stop < len(lines) and re.match(r'^\s*\d{6},', lines[stop]):
        stop += 1
    header = lines[start - 1].strip()
    frame = pd.read_csv(io.StringIO('\n'.join([header] + lines[start:stop])), index_col=0)
    frame.columns = frame.columns.str.strip()
    frame.index = pd.PeriodIndex(frame.index.astype(str).str.strip(), freq='M')
    frame = frame.replace([-99.99, -999], np.nan).astype(float) / 100
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError('Duplicate or unordered monthly dates')
    if not frame.index.equals(pd.period_range(frame.index.min(), frame.index.max(), freq='M')):
        raise ValueError('Noncontiguous monthly calendar')
    return frame


def load_data(root, start, end):
    raw = root / 'data/raw'
    manifest = json.loads((raw / 'manifest.json').read_text())
    for name, item in manifest.items():
        if 'sha256' in item:
            assert hashlib.sha256((raw / name).read_bytes()).hexdigest() == item['sha256'], name
    ff3, ff5, mom, industries = [french_table(raw / n) for n in
        ['ff3.zip', 'ff5.zip', 'momentum.zip', 'industry12.zip']]
    expected = pd.period_range(start, end, freq='M')
    tables = {'ff3': ff3, 'ff5': ff5, 'momentum': mom, 'industries': industries}
    audit = {}
    for name, frame in tables.items():
        missing = expected.difference(frame.index)
        if len(missing):
            raise ValueError(f'{name}: missing months {missing.tolist()}')
        sample = frame.loc[expected]
        if not np.isfinite(sample.to_numpy()).all():
            raise ValueError(f'{name}: nonfinite observation in requested sample')
        if name == 'industries' and (sample <= -1).any().any():
            raise ValueError('Invalid industry simple return')
        audit[name] = {'raw_start': str(frame.index.min()), 'raw_end': str(frame.index.max()),
                       'sample_months': len(sample), 'columns': list(frame.columns)}
    # Yahoo timestamps can be session-local midnight; align explicitly in New York.
    obj = json.loads((raw / 'spy.json').read_text())['chart']['result'][0]
    dates = pd.to_datetime(obj['timestamp'], unit='s', utc=True).tz_convert('America/New_York')
    prices = pd.Series(obj['indicators']['adjclose'][0]['adjclose'],
                       index=pd.PeriodIndex(dates.strftime('%Y-%m'), freq='M')).dropna()
    if prices.index.has_duplicates:
        raise ValueError('Duplicate SPY months')
    spy = prices.pct_change(fill_method=None).reindex(expected)
    if spy.isna().any():
        raise ValueError('SPY benchmark lacks full monthly coverage')
    audit['benchmark'] = {'name': 'SPY adjusted-close total-return proxy for S&P 500',
                          'sample_months': len(spy)}
    return ff3.loc[expected], ff5.loc[expected], mom.loc[expected], industries, spy, audit

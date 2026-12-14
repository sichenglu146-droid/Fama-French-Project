"""Download Yahoo monthly adjusted closes. Run on a machine with network access.
No substitution, interpolation or synthetic prices. Fixed surviving-stock sample limitation.
"""
from pathlib import Path
import json,time,datetime
import pandas as pd
import requests

ROOT=Path(__file__).resolve().parent
# Predeclared multi-sector tickers, selected without looking at strategy performance.
# This is NOT a historically unbiased universe. Exclusions for insufficient coverage are logged.
TICKERS='''AAPL MSFT GOOGL AMZN META NVDA ORCL IBM CSCO INTC ADBE CRM QCOM TXN AMAT MU ADI KLAC LRCX HPQ
JPM BAC WFC C GS MS USB PNC TFC BK STT AXP COF SCHW BLK SPGI CME ICE MMC AON
JNJ PFE MRK ABBV ABT TMO DHR BMY AMGN GILD ISRG MDT SYK BDX ZTS CI CVS UNH HUM
XOM CVX COP EOG SLB HAL OXY VLO MPC PSX KMI WMB OKE
PG KO PEP CL KMB GIS KHS MDLZ HSY SJM CHD
WMT COST TGT HD LOW TJX ROST BBY DG DLTR
CAT DE GE HON MMM EMR ETN ITW PH GD LMT NOC RTX UPS FDX UNP CSX NSC
NEE DUK SO AEP EXC XEL SRE D ED WEC
VZ T CMCSA DIS NFLX EA OMC IPG
PLD AMT EQIX O SPG PSA WELL VTR'''.split()
TICKERS=list(dict.fromkeys(TICKERS))
START=int(pd.Timestamp('2012-12-01',tz='UTC').timestamp())
END=int(pd.Timestamp('2026-02-01',tz='UTC').timestamp())


def fetch(ticker,session):
    url=f'https://query1.finance.yahoo.com/v8/finance/chart/{ticker}'
    r=session.get(url,params={'period1':START,'period2':END,'interval':'1mo','events':'history','includeAdjustedClose':'true'},timeout=25)
    r.raise_for_status()
    obj=r.json()['chart']['result'][0]
    dates=pd.to_datetime(obj['timestamp'],unit='s',utc=True).tz_convert('America/New_York')
    adjusted=obj['indicators']['adjclose'][0]['adjclose']
    s=pd.Series(adjusted,index=pd.PeriodIndex(dates.strftime('%Y-%m'),freq='M'),dtype='float64').dropna()
    if s.index.has_duplicates:raise ValueError('Duplicate monthly labels')
    return s


def main():
    folder=ROOT/'data/raw';folder.mkdir(parents=True,exist_ok=True)
    session=requests.Session();session.headers.update({'User-Agent':'Mozilla/5.0 (compatible; academic-research/1.0)'})
    series={};errors={}
    for n,ticker in enumerate(TICKERS,1):
        try:
            series[ticker]=fetch(ticker,session)
            print(f'{n}/{len(TICKERS)} OK {ticker}')
        except Exception as exc:
            errors[ticker]=f'{type(exc).__name__}: {exc}'
            print(f'{n}/{len(TICKERS)} FAIL {ticker}: {errors[ticker][:100]}')
        time.sleep(0.15)
    if not series:raise RuntimeError('No Yahoo downloads succeeded; no data or results generated. Check network and Yahoo access.')
    prices=pd.DataFrame(series).sort_index()
    prices.to_csv(folder/'stock_monthly_prices.csv',index_label='month')
    audit={'retrieved_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'source':'Yahoo Finance chart API, monthly adjusted closes','universe_policy':'predeclared surviving US large-cap cross-sector tickers; survivorship bias remains','requested_tickers':TICKERS,'downloaded_tickers':list(series),'errors':errors,'prices_rows':len(prices),'notes':'Missing values are not filled. Research pipeline excludes any stock missing a monthly return over warmup+evaluation.'}
    (folder/'download_audit.json').write_text(json.dumps(audit,indent=2))
    print(f'Downloaded {len(series)} tickers; saved to {folder / "stock_monthly_prices.csv"}')

if __name__=='__main__':main()

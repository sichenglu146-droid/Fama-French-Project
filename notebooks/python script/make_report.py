"""Generate truthful research report from available outputs; pending sections clearly marked."""
from pathlib import Path
import json
import pandas as pd
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,Image,PageBreak
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.units import inch

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'reports/final_research_report.pdf'
styles=getSampleStyleSheet();styles.add(ParagraphStyle(name='SectionCustom',parent=styles['Heading2'],spaceBefore=16,spaceAfter=8,textColor=colors.HexColor('#1f4466')))
body=styles['BodyText'];body.leading=15
story=[]
def h(s):story.append(Paragraph(s,styles['SectionCustom']))
def p(s):story.append(Paragraph(s,body));story.append(Spacer(1,7))
def table(headers,rows):
    values=[[Paragraph(str(c),body) for c in headers]]+[[Paragraph(str(v),body) for v in row] for row in rows]
    t=Table(values,repeatRows=1,hAlign='LEFT',colWidths=[470/len(headers)]*len(headers))
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dce9f0')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),7),('TOPPADDING',(0,0),(-1,-1),7),('LINEBELOW',(0,0),(-1,0),.6,colors.grey)]))
    story.append(t);story.append(Spacer(1,12))

story.append(Paragraph('Fama-French Factor Models and Composite Equity Signals',styles['Title']))
p('Research report | Generated from available project outputs. No unexecuted Stage 2 performance is invented.')
h('1. Research questions')
p('Stage 1: How do CAPM, FF3, FF5 and FF5 plus published momentum explain monthly returns across twelve US industry portfolios? Stage 2: Does a 50/50 blend of momentum and low volatility improve long-short stock selection relative to either individual signal?')
h('2. Data and methods')
p('Stage 1 uses archived Kenneth French FF3, FF5, Momentum and twelve value-weighted industry portfolio files, January 2000 to December 2025. Returns are monthly decimals; OLS estimates use Newey-West HAC standard errors with six lags. Stage 2 uses predeclared surviving US large-cap tickers downloaded from Yahoo Finance as adjusted monthly closes; development 2015-2020 and retrospective chronological holdout 2021-2025.')
p('Momentum is the cumulative return over months s-12 through s-2; low volatility is the sample standard deviation of monthly returns s-11 through s. Monthly cross-sectional z-scores are combined 50/50 with low volatility sign reversed. The next month is held long top 20% and short bottom 20%, equal weighted per side. Rebalance monthly; assumed 10 bps per traded notional and 50 bps annual short borrow. These are modelling assumptions, not observed broker charges.')
h('3. Stage 1 - observed results')
fitpath=ROOT/'outputs/tables/stage1_model_adj_r2.csv'
if fitpath.exists():
    fit=pd.read_csv(fitpath,index_col=0)
    table(['Model','Mean adjusted R-squared across 12 industries'],[(x,f'{fit[x].mean():.3f}') for x in ['CAPM','FF3','FF5','FF5+Mom']])
    p('These are descriptive in-sample fits, not causal evidence. More regressors may improve in-sample fit; adjusted R-squared partially penalises complexity. Alpha inference and residual diagnostics are saved in the CSV outputs.')
else:p('STAGE 1 PENDING: run python run_research.py --stage 1.')
for fname,caption in [('stage1_model_fit.png','Industry model fit (adjusted R-squared)'),('stage1_rolling_betas.png','Time-varying first-industry FF5 exposures'),('stage1_factor_correlation.png','Published factor correlations')]:
    path=ROOT/'outputs/figures'/fname
    if path.exists():
        h(caption);story.append(Image(str(path),width=440,height=210));story.append(Spacer(1,9))
h('4. Stage 2 - empirical status')
path=ROOT/'outputs/tables/stage2_performance.csv'
if path.exists():
    perf=pd.read_csv(path)
    subset=perf[(perf['sample']=='oos')&(perf['basis']=='net')]
    table(['Strategy','OOS CAGR','OOS Sharpe','OOS max drawdown'],[(r.strategy,f'{r.cagr:.2%}',f'{r.sharpe_excess:.3f}',f'{r.max_drawdown:.2%}') for r in subset.itertuples()])
    p('The OOS results are retrospective and must not be used to re-optimise the predeclared strategy. Paired HAC differences and factor attribution are in outputs/tables/.')
    for fname,caption in [('stage2_strategy_wealth.png','Net wealth'),('stage2_drawdown.png','Drawdown'),('stage2_turnover.png','Turnover')]:
        f=ROOT/'outputs/figures'/fname
        if f.exists():h(caption);story.append(Image(str(f),width=440,height=210))
else:
    p('<b>NOT EXECUTED / NO RESULTS AVAILABLE.</b> This environment cannot reach Yahoo Finance to obtain new stock data. The full Stage 2 downloader, signals, portfolio backtest, factor attribution and evaluation code are included, but no empirical strategy performance can be reported until the real prices are downloaded and the code is run successfully.')
h('5. Limitations and interpretation')
p('The Stage 2 universe is a fixed list of surviving stocks, not a point-in-time historical index. Survivorship and selection bias can be material. Yahoo monthly adjusted closes are total-return proxies, not institutional execution prices. Trading at the prior month close after seeing that close is an idealisation; slippage, short constraints, funding and corporate-action details are incompletely modelled. Dollar-neutral weights are not beta-neutral. A retrospective chronological holdout is not a live prospective test. Robustness and predictive significance should be treated cautiously, especially with monthly sample sizes.')
h('6. Provenance and reproducibility')
p('Original archived dataset URLs, retrieval timestamps and SHA-256 values: data/raw/manifest.json. Stage 2 downloaded tickers, errors and retrieval time: data/raw/download_audit.json (created only after successful download). Run instructions: README.md. Data sources: Kenneth French Data Library (mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) and Yahoo Finance (finance.yahoo.com).')
p('Final conclusion: Stage 1 has been executed with genuine archived factor data. Stage 2 conclusions remain conditional until real stock data have been retrieved and the strategy has been executed. No evidence for the superiority of the composite signal is claimed in advance.')
SimpleDocTemplate(str(OUT),pagesize=(595,842),rightMargin=58,leftMargin=58,topMargin=52,bottomMargin=52).build(story)
print('Report:',OUT)

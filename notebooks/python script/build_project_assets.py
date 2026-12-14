from pathlib import Path
import json
import nbformat as nbf
root=Path(__file__).resolve().parent

def nb(title,stage,sections):
    cells=[nbf.v4.new_markdown_cell(f'# {title}\n\nRun from the project root or `notebooks/`. Real data only; no synthetic reported results.'),nbf.v4.new_code_cell('from pathlib import Path\nimport sys\nROOT = Path.cwd().resolve()\nif ROOT.name == "notebooks": ROOT = ROOT.parent\nsys.path.insert(0, str(ROOT))\nprint("Project:", ROOT)')]
    for head,body in sections:
        cells.append(nbf.v4.new_markdown_cell('## '+head))
        cells.append(nbf.v4.new_code_cell(body))
    note=nbf.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
    nbf.validate(note)
    nbf.write(note,root/'notebooks'/f'{stage}.ipynb')

nb('Stage 1: factor model replication','01_stage1_factor_models',[
 ('Run genuine archived Stage 1 research','from src.ffresearch.stage1 import run\nresult = run(ROOT)\nprint(result["model_fit"].round(3))'),
 ('Regression coefficients','result["coefficients"].head(20)'),
 ('HAC residual diagnostics','result["diagnostics"].head(12)'),
 ('Research interpretation','print("The R-squared comparison is in-sample; it does not establish causal factor effects or future predictability.")')])
nb('Stage 2: construct two signals','02_stage2_signals',[
 ('Real stock data prerequisite','from src.ffresearch.stage2 import load_stock_returns, make_signals\nimport json\ncfg=json.loads((ROOT/"config.json").read_text())["stage2"]\nprint("Run python download_stock_data.py before this notebook.")'),
 ('Compute rolling signals','returns=load_stock_returns(ROOT,cfg)\nsignals=make_signals(returns,cfg)\nprint("Stocks:",len(returns.columns))\nprint(signals["composite"].loc["2015-01"].sort_values(ascending=False).head(10))'),
 ('Avoid look-ahead','print("Scores at month s are used for holdings in month s+1, never month s.")')])
nb('Stage 2: monthly long-short backtests','03_stage2_backtest',[
 ('Run all three strategies','from src.ffresearch.stage2 import run\nresult=run(ROOT)\nresult["performance"]'),
 ('Paired return differences with HAC inference','result["paired_tests"]'),
 ('Compare strategies','import pandas as pd\npd.read_csv(ROOT/"outputs/tables/stage2_performance.csv").query("sample == \'oos\' and basis == \'net\'")')])
nb('Research results and interpretation','04_research_results',[
 ('Stage 1 fit','import pandas as pd\npd.read_csv(ROOT/"outputs/tables/stage1_model_adj_r2.csv",index_col=0).round(3)'),
 ('Stage 2 status and results','path=ROOT/"outputs/tables/stage2_performance.csv"\nif path.exists():\n    display(pd.read_csv(path))\nelse:\n    print("Stage 2 empirical results pending real Yahoo price download and local run.")'),
 ('Limitations','print("Fixed survivor universe; Yahoo adjusted close proxy; execution and borrowing approximations; retrospective OOS.")')])

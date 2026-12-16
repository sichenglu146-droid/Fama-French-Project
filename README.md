# Fama–French Factor Models and Composite Equity Signal Research

## Description

This Python project compares CAPM, Fama–French three-factor and five-factor models, and FF5 plus momentum on 12 U.S. industry portfolios from 2000 to 2025. It also backtests monthly long–short stock strategies based on momentum, low volatility, and a 50/50 combination of the two on 120 U.S. stocks from 2015 to 2025. It is intended for students learning factor regressions and portfolio backtesting.

## Requirements

- Python 3.15.2 (version used for this project) and pip
- NumPy, pandas, SciPy, statsmodels, Matplotlib, Requests, ipykernel, nbformat, and ReportLab. Supported version ranges are in [requirements.txt](requirements.txt).
- Optional for notebooks: VS Code with the Python and Jupyter extensions

## Installation

Run these commands from the project folder on macOS or Linux.

1. Create a virtual environment and install the dependencies.

   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   python -m pip install -r requirements.txt
   ```

2. Copy the configuration and launch scripts to the project root, where the code expects them.

   ```bash
   cp -n notebooks/config.json .
   cp -n "notebooks/python script/run_research.py" .
   cp -n "notebooks/python script/make_report.py" .
   ```

## Usage

Run both stages and regenerate the report from the bundled data.

```bash
python run_research.py --stage all
python make_report.py
```

The run prints the regression row count and a strategy performance table. It saves tables to `outputs/tables/`, charts to `outputs/figures/`, and the report to `reports/final_research_report.pdf`. In the included 2021–2025 holdout, the composite strategy recorded a **−10.75% annualized compound return** after modeled trading and borrowing costs.

To work interactively, run the four numbered notebooks in order.

## Project Structure

- `data/raw/` — Archived factor and price inputs, with a source manifest and stock download audit.
- `data/processed/` — Cleaned monthly factor and industry returns.
- `notebooks/` — Four notebooks covering regressions, signals, backtesting, and results, plus the research configuration.
- `notebooks/python script/` — Analysis, download, report generation, and strategy test scripts.
- `src/ffresearch/` — Reusable data, regression, signal, and backtesting code.
- `outputs/` — Regression and strategy tables, validation records, and charts.
- `reports/` — Research report in PDF format.
- `requirements.txt` — Python dependencies and version ranges.

## Known Issues

- Stage 2 uses a fixed sample of surviving stocks, which introduces survivorship bias. A historical stock universe with delisting returns would improve the test.
- The 2021–2025 holdout is retrospective. The backtest simplifies month-end execution, financing, and short availability.


## Credits

- Author: Sicheng Lu
- Data: Kenneth French Data Library (factors and industry returns) and Yahoo Finance (adjusted stock and SPY prices). Source details are recorded in `data/raw/`.

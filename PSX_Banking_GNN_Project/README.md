# PSX Banking Sector Risk Intelligence

A Streamlit dashboard for PSX banking-sector analysis, PyTorch Graph Convolutional Network (GCN) volatility forecasting, and Monte Carlo portfolio risk simulation.

## Included companies
ABL, AKBL, BAFL, BAHL, BOP, HBL, MCB, MEBL, NBP and UBL.

Bundled data period: **1 October 2025 to 30 October 2026** (271 observations per company in the supplied combined file).

## Features
- Combined and individual bank OHLCV CSV data
- CSV upload for a combined file or individual company files
- Historical price and volume exploration
- Cross-bank volatility and return-correlation analysis
- A two-layer **PyTorch GCN**: banks are graph nodes; return correlations define weighted edges
- Next-21-trading-session forward realized-volatility target
- Chronological out-of-sample testing and comparison with a trailing-volatility baseline
- Monte Carlo simulation of correlated portfolio returns, with VaR and CVaR
- CSV downloads for forecasts, scenarios, risk summaries and source data
- Explicit Light/Dark palette selector and responsive layouts

## Run locally
Python 3.10 or newer is recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a public GitHub repository and upload the contents of this project folder.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the main file path to `app.py`.
4. Deploy. Streamlit installs packages from `requirements.txt`.

## CSV upload format
The app accepts a combined CSV or one or more individual bank CSVs. Required columns:

`Date, Symbol, Open, High, Low, Close_Adjusted, Volume`

For individual files, `Symbol` may be omitted if the filename is the ticker (for example `UBL.csv`). Common aliases such as `Adjusted_Close`, `Adj_Close`, `Opening`, `Closing`, and `Vol` are normalized.

The source field `Close_Adjusted` is preserved. The app calculates returns and volatility from adjusted close. It does not assume Open/High/Low share the same adjustment basis.

## GCN method
- Nodes: selected banking companies
- Edges: absolute pairwise correlations of daily log returns
- Node features: daily log return, 5-day annualized volatility, 21-day annualized volatility, log-volume change
- Target: annualized realized volatility of the next 21 trading-session returns
- Model: two graph-convolution layers in PyTorch with ReLU and dropout
- Evaluation: chronological holdout, 21-date purge around split boundaries, MAE/RMSE and historical-volatility baseline

## Risk simulation
The Monte Carlo module simulates correlated daily returns for 21 trading sessions. It uses the GCN volatility forecast for each stock and the observed return correlation matrix. Portfolio weights are normalized automatically. VaR and CVaR are reported as currency losses for the entered portfolio value.

## Important limitations
- The dataset is historical and ends on 30 October 2026. Forecasts are as-of that date unless users upload newer data.
- One year is a relatively short training history for a GNN. Performance must be interpreted cautiously.
- The GCN predicts volatility, not future stock prices or guaranteed returns.
- The simulation uses a simplified zero-drift multivariate-normal return model; actual markets may have fat tails, jumps, changing correlations and liquidity effects.
- This is an academic prototype, not investment advice.

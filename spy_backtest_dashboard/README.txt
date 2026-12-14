SPY Drawdown Strategy Lab

Run locally:
1. Install Python 3.10+
2. Open a terminal in this folder
3. Type the following into terminal:
  python3 -m venv .venv
  source .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install -r requirements.txt
  streamlit run app_2.py

The app downloads SPY auto-adjusted historical prices from Yahoo Finance.
Adjusted prices incorporate distributions and splits, approximating a dividend-reinvested total-return series.
Optimisation is in-sample; use a holdout period / rolling validation before relying on results.

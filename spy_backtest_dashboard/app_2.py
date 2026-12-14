import itertools
import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

st.set_page_config(page_title="SPY Drawdown Strategy Lab", page_icon="📈", layout="wide")

st.title("SPY Drawdown Strategy Lab")
st.caption("Long-only drawdown exit / recovery re-entry backtester · Adjusted prices · Dividend reinvestment")

@st.cache_data(ttl=3600, show_spinner=False)
def load_data(start, end):
    raw = yf.download("SPY", start=start, end=end, auto_adjust=True, actions=False, progress=False)
    if raw.empty:
        raise ValueError("No SPY data returned. Check your connection or date range.")
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close = close.dropna().astype(float)
    close.name = "SPY adjusted close"
    return close

def performance(returns, years, rf=0.0):
    """Headline statistics for a daily return series (used for strategy and buy & hold)."""
    equity = (1.0 + returns).cumprod()
    dd = equity / equity.cummax() - 1.0
    cagr = equity.iloc[-1] ** (1.0 / years) - 1.0
    std = returns.std(ddof=1)
    rf_daily = (1.0 + rf) ** (1.0 / 252) - 1.0
    sharpe = (returns - rf_daily).mean() / std * np.sqrt(252) if std > 0 else np.nan
    max_dd = abs(float(dd.min()))
    return {
        "equity": equity, "drawdown": dd,
        "CAGR": cagr, "Sharpe": sharpe, "Max drawdown": max_dd,
        "CAGR / max DD": cagr / max_dd if max_dd > 0 else np.nan,
        "Annual volatility": std * np.sqrt(252),
        "Total return": equity.iloc[-1] - 1.0,
    }

def simulate(prices, exit_dd, reentry, rf=0.0, cost_bps=0.0):
    """Signals are formed at close t and the position earns returns from t to t+1."""
    p = prices.astype(float)
    n = len(p)
    pos = np.ones(n, dtype=float)
    state_in = True
    peak = float(p.iloc[0])
    trough = np.nan
    entries, exits = [], []
    for i in range(1, n):
        px = float(p.iloc[i])
        if state_in:
            peak = max(peak, px)
            if px <= peak * (1.0 - exit_dd):
                state_in = False
                trough = px
                pos[i] = 0.0
                exits.append(p.index[i])
            else:
                pos[i] = 1.0
        else:
            trough = min(trough, px)
            if px >= trough * (1.0 + reentry):
                state_in = True
                peak = px
                pos[i] = 1.0
                entries.append(p.index[i])
            else:
                pos[i] = 0.0

    # Position at close t earns the close-to-close return from t to t+1.
    daily_ret = p.pct_change().fillna(0.0)
    held_pos = pd.Series(pos, index=p.index).shift(1).fillna(1.0)
    turnover = held_pos.diff().abs().fillna(0.0)
    strat_ret = held_pos * daily_ret - turnover * (cost_bps / 10000.0)
    years = max((p.index[-1] - p.index[0]).days / 365.25, 1 / 365.25)

    strategy = performance(strat_ret, years, rf)
    buy_hold = performance(daily_ret, years, rf)
    buy_hold["Time invested"] = 1.0

    return {
        **strategy,
        "returns": strat_ret, "benchmark": buy_hold["equity"], "buy_hold": buy_hold,
        "position": held_pos, "entries": entries, "exits": exits,
        "Buy & hold CAGR": buy_hold["CAGR"],
        "Time invested": float(held_pos.mean()),
        "Trades (exits)": len(exits)
    }

def optimise(prices, exit_values, reentry_values, rf, cost_bps):
    rows = []
    for ex, re in itertools.product(exit_values, reentry_values):
        r = simulate(prices, ex, re, rf, cost_bps)
        rows.append({"Exit drawdown": ex, "Re-entry rebound": re,
                     "Sharpe": r["Sharpe"], "CAGR": r["CAGR"],
                     "Max drawdown": r["Max drawdown"],
                     "CAGR / max DD": r["CAGR / max DD"],
                     "Time invested": r["Time invested"]})
    return pd.DataFrame(rows)

def metric_row(stats):
    cols = st.columns(6)
    metrics = [
        ("CAGR", stats["CAGR"], "{:.2%}"),
        ("Sharpe ratio", stats["Sharpe"], "{:.2f}"),
        ("Maximum drawdown", -stats["Max drawdown"], "{:.2%}"),
        ("CAGR / max DD", stats["CAGR / max DD"], "{:.2f}"),
        ("Total return", stats["Total return"], "{:.1%}"),
        ("Time invested", stats["Time invested"], "{:.1%}")
    ]
    for col, (label, value, fmt) in zip(cols, metrics):
        col.metric(label, "—" if pd.isna(value) else fmt.format(value))

with st.sidebar:
    st.header("Backtest settings")
    start = st.date_input("Start date", value=pd.Timestamp("1993-01-29").date(),
                          min_value=pd.Timestamp("1993-01-29").date())
    end = st.date_input("End date", value=pd.Timestamp.today().date())
    st.divider()
    st.subheader("Strategy parameters")
    exit_pct = st.slider("Exit after drawdown from running high", 1, 30, 10, 1, format="%d%%")
    reentry_pct = st.slider("Re-enter after rebound from running low", 1, 30, 5, 1, format="%d%%")
    st.divider()
    st.subheader("Trading assumptions")
    rf_pct = st.number_input("Annual risk-free rate (%)", min_value=0.0, max_value=20.0,
                             value=0.0, step=0.25)
    cost_bps = st.number_input("Transaction cost (bps per position change)",
                               min_value=0.0, max_value=100.0, value=1.0, step=0.5)
    st.divider()
    st.subheader("Optimisation grid")
    exit_step = st.select_slider("Exit threshold step", options=[1, 2, 3, 5], value=1)
    re_step = st.select_slider("Re-entry threshold step", options=[1, 2, 3, 5], value=1)
    run_opt = st.button("Run parameter optimisation", type="primary", use_container_width=True)

if start >= end:
    st.error("Start date must be earlier than end date.")
    st.stop()

try:
    with st.spinner("Loading SPY adjusted-price history…"):
        prices = load_data(str(start), str(end + pd.Timedelta(days=1)))
except Exception as e:
    st.error(str(e))
    st.stop()

if len(prices) < 252:
    st.warning("The selected period contains less than one year of data; annualised statistics may be unstable.")

rf = rf_pct / 100.0
result = simulate(prices, exit_pct / 100, reentry_pct / 100, rf, cost_bps)
st.caption(f"Data: {prices.index[0].date()} to {prices.index[-1].date()} · "
           f"{len(prices):,} trading days · SPY auto-adjusted close (distributions reinvested)")

# Key metrics: strategy first, buy & hold directly underneath
st.markdown("**Drawdown strategy**")
metric_row(result)
st.markdown("**SPY buy & hold**")
metric_row(result["buy_hold"])

st.subheader("Portfolio growth")
fig = go.Figure()
fig.add_trace(go.Scatter(x=result["equity"].index, y=result["equity"],
                         name="Drawdown strategy", line=dict(width=2)))
fig.add_trace(go.Scatter(x=result["benchmark"].index, y=result["benchmark"],
                         name="SPY buy & hold", line=dict(width=1.5, dash="dot")))
fig.update_layout(height=430, yaxis_title="Growth of $1", hovermode="x unified",
                  legend=dict(orientation="h", y=1.08), margin=dict(l=10, r=10, t=35, b=10))
st.plotly_chart(fig, use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Drawdown")
    dd_fig = go.Figure()
    dd_fig.add_trace(go.Scatter(x=result["drawdown"].index,
                                y=result["drawdown"] * 100, name="Strategy drawdown",
                                fill="tozeroy"))
    dd_fig.update_layout(height=300, yaxis_title="Drawdown (%)", margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(dd_fig, use_container_width=True)
with right:
    st.subheader("Market exposure")
    pos = result["position"]
    pos_fig = go.Figure()
    pos_fig.add_trace(go.Scatter(x=pos.index, y=pos, name="Invested",
                                 line_shape="hv", fill="tozeroy"))
    pos_fig.update_layout(height=300, yaxis=dict(range=[-0.05,1.05], tickvals=[0,1],
                                                  ticktext=["Cash","SPY"]),
                          margin=dict(l=10,r=10,t=20,b=10))
    st.plotly_chart(pos_fig, use_container_width=True)

st.subheader("Strategy diagnostics")
d1, d2, d3, d4 = st.columns(4)
d1.metric("Annual volatility", f'{result["Annual volatility"]:.2%}')
d2.metric("Buy & hold CAGR", f'{result["Buy & hold CAGR"]:.2%}')
d3.metric("Exit events", f'{result["Trades (exits)"]:,}')
d4.metric("Re-entry events", f'{len(result["entries"]):,}')

trade_rows = []
for j, ex_date in enumerate(result["exits"]):
    next_entry = next((x for x in result["entries"] if x > ex_date), None)
    trade_rows.append({"Exit signal date": ex_date.date(),
                       "Next re-entry signal date": next_entry.date() if next_entry else "Still in cash"})
if trade_rows:
    with st.expander("Trade history"):
        st.dataframe(pd.DataFrame(trade_rows), use_container_width=True, hide_index=True)
else:
    st.info("No exit signals occurred with the selected parameters and date range.")

st.divider()
st.header("Parameter optimisation")
st.write("Grid-searches the full selected history. Results are in-sample and should not be treated as out-of-sample forecasts.")

if "opt_df" not in st.session_state:
    st.session_state.opt_df = None

if run_opt:
    ex_vals = np.arange(1, 30 + 0.001, exit_step) / 100
    re_vals = np.arange(1, 30 + 0.001, re_step) / 100
    with st.spinner(f"Testing {len(ex_vals) * len(re_vals):,} parameter combinations…"):
        st.session_state.opt_df = optimise(prices, ex_vals, re_vals, rf, cost_bps)

opt_df = st.session_state.opt_df
if opt_df is not None:
    valid_sharpe = opt_df.dropna(subset=["Sharpe"])
    valid_calmar = opt_df.dropna(subset=["CAGR / max DD"])
    if valid_sharpe.empty or valid_calmar.empty:
        st.warning("Could not calculate valid optimisation results for this sample.")
    else:
        best_s = valid_sharpe.loc[valid_sharpe["Sharpe"].idxmax()]
        best_c = valid_calmar.loc[valid_calmar["CAGR / max DD"].idxmax()]
        a, b = st.columns(2)
        with a:
            st.markdown("**Best Sharpe ratio**")
            st.metric("Sharpe", f'{best_s["Sharpe"]:.3f}')
            st.write(f'Exit: **{best_s["Exit drawdown"]:.0%}** · Re-entry: **{best_s["Re-entry rebound"]:.0%}**')
            st.write(f'CAGR {best_s["CAGR"]:.2%} · Max DD {best_s["Max drawdown"]:.2%}')
        with b:
            st.markdown("**Best CAGR / max drawdown**")
            st.metric("CAGR / max DD", f'{best_c["CAGR / max DD"]:.3f}')
            st.write(f'Exit: **{best_c["Exit drawdown"]:.0%}** · Re-entry: **{best_c["Re-entry rebound"]:.0%}**')
            st.write(f'CAGR {best_c["CAGR"]:.2%} · Max DD {best_c["Max drawdown"]:.2%}')

        heat_metric = st.selectbox("Heatmap objective", ["Sharpe", "CAGR / max DD", "CAGR", "Max drawdown"])
        pivot = opt_df.pivot(index="Re-entry rebound", columns="Exit drawdown", values=heat_metric)
        heat = go.Figure(data=go.Heatmap(
            z=pivot.values, x=[f"{x:.0%}" for x in pivot.columns],
            y=[f"{y:.0%}" for y in pivot.index], colorbar=dict(title=heat_metric),
            hovertemplate="Exit %{x}<br>Re-entry %{y}<br>Value %{z:.3f}<extra></extra>"
        ))
        heat.update_layout(height=520, xaxis_title="Exit drawdown threshold",
                           yaxis_title="Re-entry rebound threshold",
                           margin=dict(l=10,r=10,t=20,b=10))
        st.plotly_chart(heat, use_container_width=True)
        st.subheader("Top parameter combinations")
        st.dataframe(opt_df.sort_values("Sharpe", ascending=False).head(15).style.format({
            "Exit drawdown":"{:.0%}", "Re-entry rebound":"{:.0%}", "Sharpe":"{:.3f}",
            "CAGR":"{:.2%}", "Max drawdown":"{:.2%}", "CAGR / max DD":"{:.3f}",
            "Time invested":"{:.1%}"
        }), use_container_width=True, hide_index=True)
        st.download_button("Download all optimisation results (CSV)",
                           opt_df.to_csv(index=False).encode("utf-8"),
                           "spy_parameter_optimisation.csv", "text/csv")
else:
    st.info("Choose the grid resolution in the sidebar, then click **Run parameter optimisation**.")

with st.expander("Methodology and caveats"):
    st.markdown("""
    - **Dividend treatment:** Yahoo Finance `auto_adjust=True` adjusts historical SPY prices for distributions and splits. This approximates a total-return series with distributions reinvested.
    - **Signal timing:** Thresholds are evaluated using the closing price. A signal generated at close *t* changes exposure for the following close-to-close return period, which assumes the trade fills at that same close.
    - **State logic:** While invested, the reference high is the running maximum. While in cash, the reference low is the running minimum. The high resets on re-entry.
    - **Returns:** Daily strategy returns are the previous day's position multiplied by SPY's adjusted daily return, less turnover-based transaction costs.
    - **Sharpe:** Annualised using 252 trading days and the user-entered annual risk-free rate.
    - **CAGR / max DD:** CAGR divided by the absolute value of the strategy's maximum peak-to-trough drawdown.
    - **Buy & hold:** Same dates, price series and risk-free rate as the strategy, always invested, with no transaction costs.
    - **Limitations:** No tax, slippage beyond the fixed bps assumption, financing yield on cash, or market-impact model. Cash earns zero. Threshold optimisation on the full sample is in-sample and prone to overfitting; validate on a later holdout period and across rolling windows before drawing conclusions.
    """)

st.caption("Research tool only. Historical optimisation does not imply future performance.")

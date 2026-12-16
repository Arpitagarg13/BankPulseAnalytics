"""
As-Is report of each bank: price history, return statistics,
rolling volatility, GARCH(1,1) conditional volatility and fundamentals.
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.common import (BANK_COLORS, NEUTRAL, data_or_stop, download_csv, fmt_table, footer, header,
                            line_chart, name, rf_input, style, window_selector)
from utils.config import BANKS, EVENTS, MARKET_INDEX
from utils.data import bank_prices, simple_returns, slice_window
from utils.portfolio_engine import metrics_table

FUND_FILE = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "fundamentals.csv")


@st.cache_data(show_spinner="Estimating GARCH(1,1)…")
def garch_fit(returns: pd.Series, dist: str):
    from arch import arch_model
    res = arch_model(returns * 100, mean="Constant", vol="GARCH", p=1, q=1, dist=dist).fit(disp="off")
    p = res.params
    persistence = p["alpha[1]"] + p["beta[1]"]
    return {
        "params": p, "pvalues": res.pvalues, "aic": res.aic,
        "cond_vol": res.conditional_volatility * np.sqrt(252),
        "persistence": persistence,
        "long_run_vol": np.sqrt(p["omega"] / (1 - persistence) * 252) if persistence < 1 else np.nan,
        "half_life": np.log(0.5) / np.log(persistence) if 0 < persistence < 1 else np.nan,
    }


def render():
    header("🏦 Bank Overview — As-Is Report",
           "Price behaviour, risk profile and volatility dynamics of each bank.")
    close, volume = data_or_stop()

    c1, c2 = st.columns([3, 1])
    with c1:
        label, years = window_selector("ov_win")
    with c2:
        rf = rf_input("ov_rf")

    prices = slice_window(bank_prices(close), years)
    rets = simple_returns(prices)
    mkt = simple_returns(close[MARKET_INDEX].dropna()) if MARKET_INDEX in close else None

    # KPI row
    cols = st.columns(len(BANKS))
    for col, t in zip(cols, BANKS):
        chg = prices[t].iloc[-1] / prices[t].iloc[0] - 1
        col.metric(name(t), f"₹{prices[t].iloc[-1]:,.1f}", f"{chg:+.1%} over {label.lower()}")

    st.plotly_chart(line_chart(prices / prices.iloc[0] * 100,
                               "Growth of ₹100 invested (rebased)", "Value (₹)"), width="stretch")

    st.subheader("Risk & return profile")
    risk_tab = metrics_table(rets, rf, mkt)
    st.dataframe(fmt_table(risk_tab), width="stretch")
    download_csv(risk_tab, f"bank_risk_return_{label.split()[0]}.csv")
    with st.expander("How to read this table"):
        st.markdown(
            "- **Sharpe** = excess return per unit of total risk; **Sortino** uses downside risk only.\n"
            "- **VaR 95%**: on 1 day in 20 the stock is expected to lose *at least* this much; "
            "**CVaR/ES** is the average loss on those bad days.\n"
            "- **Beta > 1** → the bank moves more than the Nifty 50 (more cyclical).\n"
            "- **Excess kurtosis > 0** → fat tails: extreme moves are more frequent than a normal distribution implies.")

    st.subheader("Rolling 30-day annualised volatility")
    st.plotly_chart(line_chart(rets.rolling(30).std() * np.sqrt(252), "", "Volatility (%)", pct=True),
                    width="stretch")

    # --- Rolling beta & correlation ---
    st.subheader("Rolling 60-day beta and correlation")
    win = st.select_slider("Rolling window (trading days)", [30, 60, 90, 120], 60, key="ov_roll")
    rb1, rb2 = st.columns(2)
    if mkt is not None:
        joined = rets.join(mkt.rename("_mkt"), how="inner").dropna()   # same trading days only
        m = joined["_mkt"]
        betas = pd.DataFrame({t: joined[t].rolling(win).cov(m) / m.rolling(win).var() for t in rets})
        fig = line_chart(betas, f"Rolling {win}-day beta vs Nifty 50", "Beta")
        fig.add_hline(y=1, line=dict(color=NEUTRAL, dash="dash", width=1))
        rb1.plotly_chart(fig, width="stretch")
    pairs = [(a, b) for i, a in enumerate(rets.columns) for b in rets.columns[i + 1:]]
    avg_corr = sum(rets[a].rolling(win).corr(rets[b]) for a, b in pairs) / len(pairs)
    fig = go.Figure(go.Scatter(x=avg_corr.index, y=avg_corr, mode="lines", name="Average pairwise correlation",
                               line=dict(color="#6a4ce2", width=2), hovertemplate="%{y:.2f}"))
    for d, lab in EVENTS:
        if avg_corr.index.min() <= pd.Timestamp(d) <= avg_corr.index.max():
            fig.add_vline(x=pd.Timestamp(d), line=dict(color="rgba(128,128,128,0.4)", dash="dash"))
    fig.update_layout(title=f"Average {win}-day correlation among the 4 banks (dashed = events)")
    rb2.plotly_chart(style(fig, 420, "Correlation"), width="stretch")
    st.caption("Beta above 1 = the bank amplifies market moves. When correlation spikes (often around shocks), "
               "diversification across these banks gives less protection exactly when it is needed.")

    st.subheader("GARCH(1,1) volatility model")
    g1, g2 = st.columns([1, 1])
    bank = g1.selectbox("Bank", list(BANKS), format_func=name, key="ov_garch_bank")
    dist = g2.selectbox("Error distribution", ["normal", "t", "skewt"], index=1, key="ov_dist")
    g = garch_fit(rets[bank].dropna(), dist)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("α (ARCH)", f"{g['params']['alpha[1]']:.3f}")
    m2.metric("β (GARCH)", f"{g['params']['beta[1]']:.3f}")
    m3.metric("Persistence α+β", f"{g['persistence']:.3f}")
    m4.metric("Shock half-life", f"{g['half_life']:.1f} days" if np.isfinite(g["half_life"]) else "–")
    fig = go.Figure(go.Scatter(x=g["cond_vol"].index, y=g["cond_vol"], mode="lines",
                               line=dict(width=2, color=BANK_COLORS[bank]), name=name(bank),
                               hovertemplate="%{y:.1f}%"))
    fig.update_layout(title=f"{name(bank)} — conditional annualised volatility")
    st.plotly_chart(style(fig, y_title="Volatility (%)"), width="stretch")
    st.caption("Persistence close to 1 means volatility shocks die out slowly — risk regimes last.")

    st.subheader("Fundamentals FY17–FY26 (Bloomberg data collection)")
    if os.path.exists(FUND_FILE):
        fund = pd.read_csv(FUND_FILE)
        metrics = [c for c in fund.columns if c not in ("Bank", "Fiscal Year")]
        default = ["ROA (%)", "ROE (%)", "NIM (%)", "GNPA (%)", "NNPA (%)", "CRAR (%)"]
        f1, f2 = st.columns([1, 3])
        metric = f1.radio("Metric", metrics, index=metrics.index("ROA (%)"), key="ov_fund_metric")
        piv = fund.pivot(index="Fiscal Year", columns="Bank", values=metric)
        fig = go.Figure()
        name_to_ticker = {v: k for k, v in BANKS.items()}
        for b in piv.columns:
            fig.add_trace(go.Scatter(x=piv.index, y=piv[b], name=b, mode="lines+markers",
                                     line=dict(width=2, color=BANK_COLORS.get(name_to_ticker.get(b))),
                                     marker=dict(size=8)))
        fig.update_layout(title=f"{metric} — FY17 to FY26")
        f2.plotly_chart(style(fig, 420, metric), width="stretch")
        latest = fund[fund["Fiscal Year"] == fund["Fiscal Year"].max()].set_index("Bank")[
            [m for m in default if m in fund.columns] + ["Cost-to-Income (%)", "P/B (x)"]]
        st.markdown(f"**Latest year ({fund['Fiscal Year'].max()}) snapshot**")
        st.dataframe(latest.style.format(precision=2, na_rep="–"), width="stretch")
        download_csv(fund.set_index(["Bank", "Fiscal Year"]), "bank_fundamentals_FY17_FY26.csv",
                     "⬇️ Download full fundamentals (CSV)")
        st.caption("Source: Bloomberg Terminal (Division B compiled data). Kotak ratios rescaled from decimals to %; "
                   "Kotak stock volatility (constant placeholder) and ICICI FY22 LCR (508%, outlier) set to missing.")
        with st.expander("Full fundamentals table"):
            st.dataframe(fund, width="stretch")
    else:
        st.info("Add the bank fundamentals your group collected from Bloomberg as `data/fundamentals.csv` "
                "(columns: Bank, Fiscal Year, ROA, ROE, NIM, GNPA, NNPA, CRAR …) and they will appear here.")
    footer()

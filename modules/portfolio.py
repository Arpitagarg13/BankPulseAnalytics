"""
Portfolio optimisation of the 4-bank portfolio:
correlation, cumulative returns, drawdowns, random portfolios,
efficient frontier, min-risk / max-Sharpe / max-return portfolios,
risk contribution and economic-event analysis.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.common import (BANK_COLORS, NEUTRAL, data_or_stop, download_csv, fmt_table, footer, header,
                            line_chart, name, rf_input, style, window_selector)
from utils.config import BANKS, EVENTS, MARKET_INDEX
from utils.data import bank_prices, simple_returns, slice_window
from utils import portfolio_engine as pe


def render():
    header("📈 Portfolio Optimisation",
           "Markowitz mean–variance optimisation of Bandhan, ICICI, Kotak Mahindra and Axis Bank "
           "(long-only, fully invested).")
    close, _ = data_or_stop()

    # ============================================================
    # ########## MAKE CHANGES HERE: PORTFOLIO SETTINGS ##########
    # ============================================================
    c1, c2, c3 = st.columns([3, 1, 1])
    with c1:
        label, years = window_selector("pf_win")
    with c2:
        rf = rf_input("pf_rf")
    with c3:
        max_w = st.slider("Max weight per bank", 0.25, 1.0, 1.0, 0.05, key="pf_maxw",
                          help="Cap to force diversification")
    n_random = 5000
    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================

    prices = slice_window(bank_prices(close), years)
    rets = simple_returns(prices)
    tickers = list(rets.columns)
    mu, cov = rets.mean().values, rets.cov().values

    # --- Optimal portfolios ---
    w_min = pe.min_variance(mu, cov, max_w)
    w_sharpe = pe.max_sharpe(mu, cov, rf, max_w)
    target_vol = st.slider("Target volatility for the max-return portfolio (%)",
                           float(np.ceil(pe.port_stats(w_min, mu, cov, rf)[1] * 100)), 80.0,
                           float(np.ceil(pe.port_stats(w_min, mu, cov, rf)[1] * 100)) + 5, 0.5,
                           key="pf_tvol") / 100
    w_maxret = pe.max_return_for_risk(mu, cov, target_vol, max_w)
    w_eq = np.full(len(tickers), 1 / len(tickers))

    ports = {"Minimum Risk": w_min, "Maximum Sharpe": w_sharpe,
             f"Max Return (σ ≤ {target_vol:.0%})": w_maxret, "Equal Weight": w_eq}

    weights = pd.DataFrame(ports, index=[name(t) for t in tickers]).T * 100
    stats = pd.DataFrame({k: dict(zip(["Annual Return (%)", "Annual Volatility (%)", "Sharpe"],
                                      [x * (100 if i < 2 else 1) for i, x in enumerate(pe.port_stats(w, mu, cov, rf))]))
                          for k, w in ports.items()}).T

    st.subheader("Optimal portfolios")
    opt_table = pd.concat([weights.add_suffix(" weight (%)"), stats], axis=1)
    st.dataframe(opt_table.style.format(precision=2), width="stretch")
    download_csv(opt_table, f"optimal_portfolios_{label.split()[0]}.csv")

    # --- Build your own portfolio ---
    st.subheader("🧮 Build your own portfolio")
    st.caption("Set any weights (they are rescaled to add up to 100%) and compare with the optimised portfolios.")
    sc = st.columns(len(tickers))
    raw_w = np.array([sc[i].slider(name(t), 0, 100, 25, 5, key=f"pf_user_{t}") for i, t in enumerate(tickers)],
                     dtype=float)
    if raw_w.sum() == 0:
        st.warning("All weights are zero — set at least one bank above 0%.")
        w_user = w_eq
    else:
        w_user = raw_w / raw_w.sum()
    st.caption("Normalised weights: " + " · ".join(f"{name(t)} {w:.0%}" for t, w in zip(tickers, w_user)))
    compare = {"Your portfolio": w_user, "Minimum Risk": w_min, "Maximum Sharpe": w_sharpe}
    user_rets = pd.DataFrame({k: rets.values @ w for k, w in compare.items()}, index=rets.index)
    user_tab = pe.metrics_table(user_rets, rf)[["Annualised Return (%)", "Annualised Volatility (%)", "Sharpe Ratio",
                                                "Sortino Ratio", "Max Drawdown (%)", "Daily VaR 95% (%)",
                                                "Daily CVaR/ES 95% (%)"]]
    b1, b2 = st.columns([1, 1])
    with b1:
        r_u, v_u, s_u = pe.port_stats(w_user, mu, cov, rf)
        k1, k2, k3 = st.columns(3)
        k1.metric("Expected return", f"{r_u:.1%}", f"{r_u - pe.port_stats(w_sharpe, mu, cov, rf)[0]:+.1%} vs Max Sharpe")
        k2.metric("Volatility", f"{v_u:.1%}", f"{v_u - pe.port_stats(w_min, mu, cov, rf)[1]:+.1%} vs Min Risk",
                  delta_color="inverse")
        k3.metric("Sharpe ratio", f"{s_u:.2f}", f"{s_u - pe.port_stats(w_sharpe, mu, cov, rf)[2]:+.2f} vs Max Sharpe")
        st.dataframe(user_tab.style.format(precision=2), width="stretch")
        download_csv(user_tab, "your_portfolio_comparison.csv")
    with b2:
        uw = (1 + user_rets).cumprod()
        fig = go.Figure()
        for col, colr in zip(uw.columns, ["#6a4ce2", NEUTRAL, "#191919"]):
            fig.add_trace(go.Scatter(x=uw.index, y=uw[col], name=col, mode="lines",
                                     line=dict(color=colr, width=2.5 if col == "Your portfolio" else 1.5,
                                               dash=None if col == "Your portfolio" else "dot")))
        fig.update_layout(title="Growth of ₹1 — your portfolio vs optimised")
        st.plotly_chart(style(fig, 360, "Value of ₹1"), width="stretch")

    # --- Efficient frontier ---
    rand, _ = pe.random_portfolios(mu, cov, rf, n_random)
    ef = pe.efficient_frontier(mu, cov, 40, max_w)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=rand["Volatility"] * 100, y=rand["Return"] * 100, mode="markers",
                             marker=dict(size=4, color=rand["Sharpe"], colorscale="Blues", showscale=True,
                                         colorbar=dict(title="Sharpe")),
                             name="Random portfolios", hovertemplate="σ %{x:.1f}% · r %{y:.1f}%"))
    fig.add_trace(go.Scatter(x=ef["Volatility"] * 100, y=ef["Return"] * 100, mode="lines",
                             line=dict(color="#191919", width=2), name="Efficient frontier"))
    for t in tickers:
        i = tickers.index(t)
        fig.add_trace(go.Scatter(x=[np.sqrt(cov[i, i] * 252) * 100], y=[mu[i] * 252 * 100], mode="markers+text",
                                 text=[name(t)], textposition="top center",
                                 marker=dict(size=11, color=BANK_COLORS[t], line=dict(color="white", width=2)),
                                 name=name(t)))
    for k, sym in zip(["Minimum Risk", "Maximum Sharpe"], ["diamond", "star"]):
        r_, v_, _ = pe.port_stats(ports[k], mu, cov, rf)
        fig.add_trace(go.Scatter(x=[v_ * 100], y=[r_ * 100], mode="markers", name=k,
                                 marker=dict(symbol=sym, size=16, color="#191919", line=dict(color="white", width=2))))
    fig.update_layout(title="Risk–return space and efficient frontier", hovermode="closest")
    st.plotly_chart(style(fig, 520, "Annual return (%)", "Annual volatility (%)"), width="stretch")

    # --- Weights & risk contribution ---
    c1, c2 = st.columns(2)
    with c1:
        sel = st.selectbox("Portfolio", list(ports), index=1, key="pf_sel")
        w = ports[sel]
        rc = pe.risk_contribution(w, cov)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=[name(t) for t in tickers], y=w * 100, name="Capital weight",
                             marker_color=[BANK_COLORS[t] for t in tickers]))
        fig.add_trace(go.Bar(x=[name(t) for t in tickers], y=rc * 100, name="Risk contribution",
                             marker_color=NEUTRAL))
        fig.update_layout(title=f"{sel}: weight vs risk contribution", barmode="group", bargap=0.3)
        st.plotly_chart(style(fig, 380, "%"), width="stretch")
    with c2:
        corr = rets.corr().rename(index=name, columns=name)
        fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                                   colorscale="RdBu_r", text=corr.round(2).values, texttemplate="%{text}"))
        fig.update_layout(title="Correlation of daily returns")
        st.plotly_chart(style(fig, 380), width="stretch")
    st.caption("Lower correlation between banks = more diversification benefit. "
               "Private banks usually move together, so diversification inside one sector is limited.")

    # --- Backtest of the portfolios ---
    st.subheader("Historical performance of the portfolios (in-sample)")
    port_rets = pd.DataFrame({k: rets.values @ w for k, w in ports.items()}, index=rets.index)
    if MARKET_INDEX in close:
        port_rets["Nifty 50"] = simple_returns(close[MARKET_INDEX].dropna()).reindex(rets.index)
    wealth = (1 + port_rets.fillna(0)).cumprod()
    fig = go.Figure()
    for i, col in enumerate(wealth):
        fig.add_trace(go.Scatter(x=wealth.index, y=wealth[col], name=col, mode="lines",
                                 line=dict(width=2, dash="dot" if col == "Nifty 50" else None,
                                           color=["#191919", "#6a4ce2", "#ee7fac", NEUTRAL, "#008a17"][i % 5])))
    for d, lab in EVENTS:
        if wealth.index.min() <= pd.Timestamp(d) <= wealth.index.max():
            fig.add_vline(x=pd.Timestamp(d), line=dict(color="rgba(128,128,128,0.4)", dash="dash"))
    fig.update_layout(title="Growth of ₹1 (dashed lines = economic events)")
    st.plotly_chart(style(fig, 420, "Value of ₹1"), width="stretch")
    hist_tab = pe.metrics_table(port_rets.dropna(), rf)
    st.dataframe(hist_tab.style.format(precision=2), width="stretch")
    download_csv(hist_tab, f"portfolio_performance_{label.split()[0]}.csv")

    st.subheader("Drawdowns")
    st.plotly_chart(line_chart(pe.drawdown_series(rets), "", "Drawdown (%)", pct=True), width="stretch")

    # --- Event analysis ---
    st.subheader("Impact of economic events (cumulative return, ±5 trading days)")
    ev = pe.event_returns(pd.concat([rets, port_rets[["Maximum Sharpe", "Equal Weight"]]], axis=1), EVENTS, 5)
    if ev.empty:
        st.info("No events fall inside this window — choose 5 Years or Full sample.")
    else:
        st.dataframe(ev.rename(columns=name).style.format("{:+.2f}%").background_gradient(cmap="RdBu", vmin=-10, vmax=10),
                     width="stretch")
        download_csv(ev.rename(columns=name), "event_impact.csv")
    footer()

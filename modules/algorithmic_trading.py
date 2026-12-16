"""
Algorithmic trading for bank stocks: SMA 12/26 crossover, MACD, RSI,
volume-confirmed and combined strategies; backtest vs buy-and-hold for
each bank, best strategy per bank, and an algo-driven 4-bank portfolio.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from modules.common import (BANK_COLORS, NEUTRAL, data_or_stop, download_csv, footer, header, name,
                            rf_input, style, window_selector)
from utils.config import BANKS
from utils.data import slice_window
from utils import algo_engine as ae


def render():
    header("🤖 Algorithmic Trading",
           "Rule-based strategies on daily prices, backtested with no look-ahead "
           "(signal at today's close → position from tomorrow) and transaction costs.")
    close, volume = data_or_stop()

    # ============================================================
    # ########## MAKE CHANGES HERE: STRATEGY PARAMETERS ##########
    # ============================================================
    c1, c2 = st.columns([3, 1])
    with c1:
        label, years = window_selector("algo_win", "1 Year")
    with c2:
        rf = rf_input("algo_rf")
    with st.expander("Strategy parameters", expanded=False):
        p1, p2, p3, p4, p5, p6 = st.columns(6)
        fast = p1.number_input("Fast MA", 5, 50, 12)
        slow = p2.number_input("Slow MA", 10, 200, 26)
        signal = p3.number_input("MACD signal", 3, 20, 9)
        rsi_low = p4.number_input("RSI buy <", 10, 50, 30)
        rsi_high = p5.number_input("RSI sell >", 50, 90, 70)
        cost = p6.number_input("Cost per trade (bps)", 0.0, 100.0, 10.0, 1.0)
    params = dict(fast=int(fast), slow=int(slow), signal=int(signal), rsi_low=rsi_low, rsi_high=rsi_high)
    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================

    # Keep an extra warm-up period so indicators are ready at the window start
    px_all = close[list(BANKS)]
    start = slice_window(px_all.dropna(), years).index.min() if years else px_all.index.min()
    warm = px_all.index[max(0, px_all.index.searchsorted(start) - int(slow) - 5)]

    results, curves_all, best = {}, {}, {}
    for t in BANKS:
        px = close[t].loc[warm:].dropna()
        vol = volume[t].loc[warm:] if t in volume else None
        ind, pos, curves, table = ae.evaluate_all(px, vol, rf, cost, **params)
        # restrict evaluation to the chosen window
        curves = {k: v.loc[start:] for k, v in curves.items()}
        table = pd.DataFrame({k: ae.performance(v["strategy"], v["position"], rf) for k, v in curves.items()}).T
        bh = next(iter(curves.values()))
        table.loc["Buy & Hold (benchmark)"] = ae.performance(bh["ret"], pd.Series(1, index=bh.index), rf)
        results[t] = (ind.loc[start:], pos, curves, table)
        strat_only = table.drop("Buy & Hold (benchmark)")
        best[t] = strat_only["Sharpe Ratio"].idxmax()

    # --- Leaderboard ---
    st.subheader("Best strategy per bank (by Sharpe ratio)")
    board = []
    for t in BANKS:
        tab = results[t][3]
        b = tab.loc[best[t]]
        bh = tab.loc["Buy & Hold (benchmark)"]
        board.append({"Bank": name(t), "Best strategy": best[t],
                      "Strategy return (%)": b["Annualised Return (%)"], "Strategy Sharpe": b["Sharpe Ratio"],
                      "Strategy max DD (%)": b["Max Drawdown (%)"],
                      "Buy & Hold return (%)": bh["Annualised Return (%)"], "Buy & Hold Sharpe": bh["Sharpe Ratio"],
                      "Beats Buy & Hold?": "✅ Yes" if b["Sharpe Ratio"] > bh["Sharpe Ratio"] else "❌ No"})
    board_df = pd.DataFrame(board).set_index("Bank")
    st.dataframe(board_df.style.format(precision=2), width="stretch")
    download_csv(board_df, f"algo_leaderboard_{label.split()[0]}.csv")

    # --- Single bank deep dive ---
    st.subheader("Bank deep-dive")
    d1, d2 = st.columns(2)
    bank = d1.selectbox("Bank", list(BANKS), format_func=name, key="algo_bank")
    ind, pos, curves, table = results[bank]
    strat = d2.selectbox("Strategy", list(curves), index=list(curves).index(best[bank]), key="algo_strat")
    bt = curves[strat]

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.55, 0.22, 0.23], vertical_spacing=0.04,
                        subplot_titles=(f"{name(bank)} price, moving averages & signals", "MACD", "RSI"))
    fig.add_trace(go.Scatter(x=ind.index, y=ind["Close"], name="Close", line=dict(color=BANK_COLORS[bank], width=2)), 1, 1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["SMA_fast"], name=f"SMA {fast}", line=dict(color="#191919", width=1.5)), 1, 1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["SMA_slow"], name=f"SMA {slow}", line=dict(color=NEUTRAL, width=1.5, dash="dot")), 1, 1)
    # position changes the day after the signal -> shift back to the signal day
    sig = ae.signals_from_position(bt["position"]).shift(-1).fillna(False).astype(bool)
    px = ind["Close"].reindex(sig.index)
    buy, sell = sig["buy"].to_numpy(dtype=bool), sig["sell"].to_numpy(dtype=bool)
    fig.add_trace(go.Scatter(x=sig.index[buy], y=px.to_numpy()[buy], mode="markers", name="Buy",
                             marker=dict(symbol="triangle-up", size=11, color="#008a17", line=dict(color="white", width=1))), 1, 1)
    fig.add_trace(go.Scatter(x=sig.index[sell], y=px.to_numpy()[sell], mode="markers", name="Sell",
                             marker=dict(symbol="triangle-down", size=11, color="#ec4647", line=dict(color="white", width=1))), 1, 1)
    fig.add_trace(go.Bar(x=ind.index, y=ind["MACD_hist"], name="MACD hist", marker_color=NEUTRAL, showlegend=False), 2, 1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["MACD"], name="MACD", line=dict(color="#191919", width=1.5)), 2, 1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["MACD_signal"], name="Signal", line=dict(color="#f47230", width=1.5)), 2, 1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["RSI"], name="RSI", line=dict(color="#6a4ce2", width=1.5)), 3, 1)
    for lvl in (rsi_low, rsi_high):
        fig.add_hline(y=lvl, line=dict(color=NEUTRAL, dash="dash", width=1), row=3, col=1)
    st.plotly_chart(style(fig, 720), width="stretch")

    fig = go.Figure()
    for k, v in curves.items():
        fig.add_trace(go.Scatter(x=v.index, y=v["wealth"], name=k, mode="lines",
                                 line=dict(width=3 if k == strat else 1.3),
                                 opacity=1 if k == strat else 0.55))
    fig.add_trace(go.Scatter(x=bt.index, y=bt["bh_wealth"], name="Buy & Hold", mode="lines",
                             line=dict(color="#191919", width=2, dash="dot")))
    fig.update_layout(title=f"{name(bank)} — growth of ₹1 by strategy ({label})")
    st.plotly_chart(style(fig, 440, "Value of ₹1"), width="stretch")
    st.dataframe(table.style.format(precision=2).highlight_max(subset=["Sharpe Ratio"], color="#d6ecff"),
                 width="stretch")
    download_csv(table, f"algo_{name(bank).replace(' ', '_')}_strategies.csv")

    # --- Algo portfolio ---
    st.subheader("Algo portfolio — the 4 banks, each traded with its best strategy")
    st.caption("Equal capital in each bank; each sleeve follows that bank's best strategy "
               "(when a sleeve is flat, its capital sits in cash earning 0%).")
    sleeves = pd.DataFrame({t: results[t][2][best[t]]["strategy"] for t in BANKS}).fillna(0)
    bh_sleeves = pd.DataFrame({t: results[t][2][best[t]]["ret"] for t in BANKS}).fillna(0)
    algo_port = sleeves.mean(axis=1)
    bh_port = bh_sleeves.mean(axis=1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=algo_port.index, y=(1 + algo_port).cumprod(), name="Algo portfolio",
                             line=dict(color="#6a4ce2", width=2.5)))
    fig.add_trace(go.Scatter(x=bh_port.index, y=(1 + bh_port).cumprod(), name="Equal-weight buy & hold",
                             line=dict(color="#191919", width=2, dash="dot")))
    fig.update_layout(title="Algo portfolio vs passive equal-weight portfolio")
    st.plotly_chart(style(fig, 400, "Value of ₹1"), width="stretch")
    comp = pd.DataFrame({
        "Algo portfolio": ae.performance(algo_port, pd.Series(1, index=algo_port.index), rf),
        "Equal-weight buy & hold": ae.performance(bh_port, pd.Series(1, index=bh_port.index), rf),
    }).T.drop(columns=["Trades", "Time in Market (%)", "Win Rate (%)"])
    st.dataframe(comp.style.format(precision=2), width="stretch")
    download_csv(comp, "algo_portfolio_vs_buy_hold.csv")
    st.warning("The results above are in-sample: the best strategy is picked using the same data it is judged on. "
               "The out-of-sample test below removes that bias.")

    # --- Out-of-sample (walk-forward) test ---
    st.subheader("Out-of-sample test — choose on the past, judge on the future")
    st.caption("Step 1: pick each bank's strategy using ONLY the training period. "
               "Step 2: measure that same strategy on the later test period it has never seen.")
    split = st.date_input("Train / test split date", value=pd.Timestamp("2025-01-01"),
                          min_value=pd.Timestamp("2022-06-01"), max_value=close.index.max() - pd.Timedelta(days=90),
                          key="oos_split")
    oos_rows, oos_sleeves, oos_bh = [], {}, {}
    for t in BANKS:
        o = ae.out_of_sample(close[t].dropna(), volume[t] if t in volume else None, rf, split, cost, **params)
        c = o["chosen"]
        tr, te = o["train"], o["test"]
        bh = te.loc["Buy & Hold (benchmark)"]
        oos_rows.append({"Bank": name(t), "Strategy chosen on training data": c,
                         "Train Sharpe": tr.loc[c, "Sharpe Ratio"],
                         "Test Sharpe": te.loc[c, "Sharpe Ratio"],
                         "Test return (%)": te.loc[c, "Annualised Return (%)"],
                         "Test max DD (%)": te.loc[c, "Max Drawdown (%)"],
                         "Buy & Hold test Sharpe": bh["Sharpe Ratio"],
                         "Buy & Hold test return (%)": bh["Annualised Return (%)"],
                         "Beats Buy & Hold out of sample?": "✅ Yes" if te.loc[c, "Sharpe Ratio"] > bh["Sharpe Ratio"] else "❌ No",
                         "Best in hindsight": o["hindsight_best"]})
        oos_sleeves[t] = o["test_curves"][c]["strategy"]
        oos_bh[t] = o["test_curves"][c]["ret"]
    oos_df = pd.DataFrame(oos_rows).set_index("Bank")
    st.dataframe(oos_df.style.format(precision=2), width="stretch")
    download_csv(oos_df, "algo_out_of_sample.csv")

    oa = pd.DataFrame(oos_sleeves).fillna(0).mean(axis=1)
    ob = pd.DataFrame(oos_bh).fillna(0).mean(axis=1)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=oa.index, y=(1 + oa).cumprod(), name="Algo portfolio (out of sample)",
                             line=dict(color="#6a4ce2", width=2.5)))
    fig.add_trace(go.Scatter(x=ob.index, y=(1 + ob).cumprod(), name="Equal-weight buy & hold",
                             line=dict(color="#191919", width=2, dash="dot")))
    fig.update_layout(title=f"Test period from {pd.Timestamp(split):%d-%b-%Y}: growth of ₹1")
    st.plotly_chart(style(fig, 380, "Value of ₹1"), width="stretch")
    oos_comp = pd.DataFrame({
        "Algo portfolio (out of sample)": ae.performance(oa, pd.Series(1, index=oa.index), rf),
        "Equal-weight buy & hold": ae.performance(ob, pd.Series(1, index=ob.index), rf),
    }).T.drop(columns=["Trades", "Time in Market (%)", "Win Rate (%)"])
    st.dataframe(oos_comp.style.format(precision=2), width="stretch")
    wins = (oos_df["Beats Buy & Hold out of sample?"] == "✅ Yes").sum()
    st.info(f"**Out of sample, the rule chosen on past data beat buy-and-hold for {wins} of 4 banks.** "
            "Where the in-sample winner differs from the strategy that worked best in the test period, "
            "past performance did not persist — a key caution for anyone trading on backtests.")
    footer()

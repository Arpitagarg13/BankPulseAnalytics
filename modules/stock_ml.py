"""
ML Stock Predictor: can machine learning predict tomorrow's direction of
Bandhan, ICICI, Kotak and Axis Bank? Three models compared against a naive
benchmark, with a chronological train/test split and a trading backtest.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.common import (BANK_COLORS, NEUTRAL, data_or_stop, download_csv, footer, header,
                            name, rf_input, style)
from utils.config import BANKS
from utils import stock_ml_engine as sme

MODEL_COLORS = {"Logistic Regression": "#257de0", "Decision Tree": "#f47230", "Random Forest": "#00b894"}


@st.cache_data(show_spinner="Training models for all four banks…")
def run_all(close, volume, test_share, rf, cost):
    out = {}
    for t in BANKS:
        r = sme.run(close, volume, t, test_share, rf, cost)
        out[t] = {k: v for k, v in r.items() if k != "models"}
        out[t]["models"] = {m: {k: v for k, v in d.items() if k != "model"} for m, d in r["models"].items()}
    return out


def render():
    header("🔮 ML Stock Predictor",
           "Can machine learning predict whether each bank's share price will rise **tomorrow**? "
           "Logistic Regression, Decision Tree and Random Forest, tested on unseen recent data.")
    close, volume = data_or_stop()

    # ============================================================
    # ########## MAKE CHANGES HERE: ML SETTINGS ##########
    # ============================================================
    c1, c2, c3 = st.columns(3)
    test_share = c1.slider("Test period (share of most recent data)", 0.1, 0.4, 0.2, 0.05)
    rf = rf_input("sml_rf")
    cost = c3.number_input("Cost per trade (bps)", 0.0, 100.0, 10.0, 1.0, key="sml_cost")
    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================

    res = run_all(close, volume, test_share, rf, cost)
    any_r = next(iter(res.values()))
    st.caption(f"Training: {any_r['train_period'][0]:%d-%b-%Y} → {any_r['train_period'][1]:%d-%b-%Y} "
               f"({any_r['n_train']} days) · Test: {any_r['test_period'][0]:%d-%b-%Y} → "
               f"{any_r['test_period'][1]:%d-%b-%Y} ({any_r['n_test']} days). Chronological split — no shuffling, "
               "so the models never see the future.")

    with st.expander("Features used (all known at today's close)"):
        st.write(", ".join(sme.FEATURE_LABELS.values()))
        st.markdown("**Target:** 1 if tomorrow's return > 0, else 0. **Trading rule:** hold the stock tomorrow "
                    "if the model's P(up) ≥ 50%, otherwise stay in cash.")

    # --- Summary across banks ---
    st.subheader("1 · Do the models beat a coin toss?")
    rows = []
    for t, r in res.items():
        tab = r["table"]
        ml = tab.drop("Naive: always predict 'up'")
        best = ml["AUC"].astype(float).idxmax()
        rows.append({"Bank": name(t), "Best model (by AUC)": best,
                     "Test AUC": tab.loc[best, "AUC"], "Time-series CV AUC": tab.loc[best, "Time-series CV AUC"],
                     "Test accuracy": tab.loc[best, "Accuracy"],
                     "'Up' days in test": r["up_share_test"],
                     "ML strategy return (%)": tab.loc[best, "Strategy return (%)"],
                     "Buy & hold return (%)": tab.loc["Naive: always predict 'up'", "Strategy return (%)"],
                     "Verdict": "Weak edge" if tab.loc[best, "AUC"] >= 0.55 else "≈ Coin toss"})
    summary = pd.DataFrame(rows).set_index("Bank")
    st.dataframe(summary.style.format({c: "{:.3f}" for c in ["Test AUC", "Time-series CV AUC", "Test accuracy", "'Up' days in test"]}
                                      | {c: "{:.1f}" for c in ["ML strategy return (%)", "Buy & hold return (%)"]}),
                 width="stretch")
    download_csv(summary, "ml_stock_predictor_summary.csv")
    st.info("**How to read this:** an AUC of 0.50 means no better than random guessing. Daily stock direction is very "
            "hard to predict because prices quickly absorb public information (the *efficient market hypothesis*). "
            "An AUC that is high on the test set but near 0.50 in time-series cross-validation is likely luck, not skill.")

    # --- Deep dive ---
    st.subheader("2 · Bank deep-dive")
    bank = st.selectbox("Bank", list(BANKS), format_func=name, key="sml_bank")
    r = res[bank]
    st.dataframe(r["table"].drop(columns=["TP", "FN", "FP", "TN"], errors="ignore").style.format(precision=3)
                 .highlight_max(subset=["AUC"], color="#d6ecff"), width="stretch")
    download_csv(r["table"], f"ml_predictor_{name(bank).replace(' ', '_')}.csv")

    c1, c2 = st.columns(2)
    fig = go.Figure()
    for m, d in r["models"].items():
        fig.add_trace(go.Scatter(x=d["wealth"].index, y=d["wealth"], name=m, mode="lines",
                                 line=dict(color=MODEL_COLORS[m], width=2)))
    fig.add_trace(go.Scatter(x=r["bh_wealth"].index, y=r["bh_wealth"], name="Buy & hold", mode="lines",
                             line=dict(color="#191919", width=2, dash="dot")))
    fig.update_layout(title=f"{name(bank)} — ML trading rule on the test period (growth of ₹1)")
    c1.plotly_chart(style(fig, 400, "Value of ₹1"), width="stretch")

    imp = r["importance"].sort_values().tail(10)
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=BANK_COLORS[bank]))
    fig.update_layout(title="Random Forest — most useful features", hovermode="closest")
    c2.plotly_chart(style(fig, 400), width="stretch")

    # --- Tomorrow's call ---
    st.subheader("3 · Model view for the next trading day")
    st.caption(f"Based on features at the close of {r['latest_date']:%d-%b-%Y}.")
    cols = st.columns(3)
    for col, (m, d) in zip(cols, r["models"].items()):
        p = d["p_up_tomorrow"]
        col.metric(f"{m} — probability of a rise", f"{p:.0%}")
        if p >= 0.55:
            col.markdown(":green-background[▲ Bullish]")
        elif p <= 0.45:
            col.markdown(":red-background[▼ Bearish]")
        else:
            col.markdown(":gray-background[● Neutral (45–55%)]")
    st.warning("Given the near-random test AUCs above, treat these probabilities as weak signals, not forecasts.")

    st.subheader("4 · What this means for investors")
    st.markdown(
        "- **Short-term timing with ML adds little:** for most banks the models do not beat a coin toss out of sample, "
        "and after costs the ML trading rule usually trails buy-and-hold.\n"
        "- **Where ML does add value is risk assessment:** the German Credit models rank risky borrowers well "
        "(AUC ≈ 0.77), which is how banks protect asset quality. That matters more to a bank investor than "
        "next-day price calls.\n"
        "- **So:** choose *which* banks to own with fundamentals and portfolio optimisation, and use ML for "
        "credit-risk screening rather than daily trading.")
    footer()

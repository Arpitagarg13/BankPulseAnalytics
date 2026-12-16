"""
Investor advice: combines the portfolio, ARDL and algo-trading evidence
into a transparent scorecard and recommendation for each bank.
"""
import numpy as np
import pandas as pd
import streamlit as st

from modules.common import data_or_stop, download_csv, footer, header, name, rf_input
from utils.config import BANKS, MARKET_INDEX
from utils.data import bank_prices, simple_returns, slice_window
from utils import algo_engine as ae
from utils import portfolio_engine as pe

# ============================================================
# ########## MAKE CHANGES HERE: SCORECARD WEIGHTS ##########
# ============================================================
WEIGHTS = {
    "Sharpe (5Y)": 0.25,
    "Sharpe (1Y, momentum)": 0.20,
    "Max drawdown (5Y)": 0.15,
    "Volatility (5Y)": 0.15,
    "Max-Sharpe portfolio weight": 0.15,
    "Algo edge over buy & hold (1Y)": 0.10,
}
HIGHER_IS_BETTER = {"Sharpe (5Y)": True, "Sharpe (1Y, momentum)": True, "Max drawdown (5Y)": True,
                    "Volatility (5Y)": False, "Max-Sharpe portfolio weight": True,
                    "Algo edge over buy & hold (1Y)": True}
# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================


def render():
    header("💡 Investor Advice",
           "A transparent scorecard combining the portfolio, risk and algorithmic-trading evidence.")
    close, volume = data_or_stop()
    rf = rf_input("adv_rf")

    px = bank_prices(close)
    r5 = simple_returns(slice_window(px, 5))
    r1 = simple_returns(slice_window(px, 1))
    m5 = pe.metrics_table(r5, rf)
    m1 = pe.metrics_table(r1, rf)
    w_sharpe = pe.max_sharpe(r5.mean().values, r5.cov().values, rf)

    edge = {}
    for t in BANKS:
        _, _, _, tab = ae.evaluate_all(slice_window(close[t].dropna(), 1), volume.get(t), rf)
        edge[t] = tab.drop("Buy & Hold (benchmark)")["Sharpe Ratio"].max() - tab.loc["Buy & Hold (benchmark)", "Sharpe Ratio"]

    raw = pd.DataFrame({
        "Sharpe (5Y)": m5["Sharpe Ratio"],
        "Sharpe (1Y, momentum)": m1["Sharpe Ratio"],
        "Max drawdown (5Y)": m5["Max Drawdown (%)"],
        "Volatility (5Y)": m5["Annualised Volatility (%)"],
        "Max-Sharpe portfolio weight": pd.Series(w_sharpe * 100, index=r5.columns),
        "Algo edge over buy & hold (1Y)": pd.Series(edge),
    })
    # Rank-based scores 1..4 (4 = best) so different units are comparable
    scores = pd.DataFrame({c: raw[c].rank(ascending=HIGHER_IS_BETTER[c]) for c in raw})
    raw["Composite score (out of 4)"] = sum(scores[c] * w for c, w in WEIGHTS.items())
    raw = raw.sort_values("Composite score (out of 4)", ascending=False)

    st.subheader("Bank scorecard")
    st.dataframe(raw.rename(index=name).style.format(precision=2)
                 .background_gradient(subset=["Composite score (out of 4)"], cmap="Blues"),
                 width="stretch")
    download_csv(raw, "investor_scorecard.csv")
    st.caption("Each metric is ranked 1 (worst) to 4 (best) across the four banks, then weighted. "
               "Weights are editable in modules/investor_advice.py.")

    top, bottom = raw.index[0], raw.index[-1]
    st.subheader("Recommendation")
    stance = {0: "Overweight / Accumulate", 1: "Hold / Core position", 2: "Hold — selective", 3: "Underweight / Avoid for now"}
    rec = pd.DataFrame({"Stance": [stance[i] for i in range(len(raw))],
                        "Why": [f"Sharpe 5Y {raw.loc[t, 'Sharpe (5Y)']:.2f}, max DD {raw.loc[t, 'Max drawdown (5Y)']:.1f}%, "
                                f"vol {raw.loc[t, 'Volatility (5Y)']:.1f}%" for t in raw.index]},
                       index=[name(t) for t in raw.index])
    st.table(rec)

    st.markdown(f"""
**For a long-term investor:** the strongest risk-adjusted candidate is **{name(top)}**; **{name(bottom)}** ranks last on
this evidence. Rather than putting everything in one bank, use the **maximum-Sharpe weights**
({", ".join(f"{name(t)} {w:.0%}" for t, w in zip(r5.columns, w_sharpe) if w > 0.005)}) as the strategic allocation,
because all four are private banks and are highly correlated, so single-stock risk stays high.

**For an active trader:** apply the per-bank best strategy from the *Algorithmic Trading* page only where it beats
buy-and-hold on a risk-adjusted basis, and treat the edge with caution because it is measured in-sample.

**From the machine-learning side:** credit quality is what ultimately drives a bank's earnings and NPAs.
The German Credit models show that a Random Forest / Logistic Regression scorecard can rank risky borrowers well
(test AUC of roughly 0.75), and banks that invest in this kind of analytics-led underwriting should keep NPAs lower —
cross-check this with each bank's GNPA/NNPA trend in the Bloomberg fundamentals.

**Macro sensitivity (ARDL page):** use the long-run elasticities to judge exposure, e.g. a bank with a large
long-run elasticity to the Nifty 50 behaves like a high-beta play and suits investors with higher risk appetite.
""")
    st.info("Educational analysis based on historical data — not investment advice.")
    footer()

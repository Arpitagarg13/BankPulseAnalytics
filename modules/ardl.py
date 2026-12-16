"""
Short-run and long-run dependency of bank stock prices on economic factors:
ARDL with error-correction (bounds test), estimated separately on
1-year and 5-year data, plus the Koyck distributed-lag model and Granger causality.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.common import BANK_COLORS, data_or_stop, download_csv, footer, header, name, style
from utils.config import BANKS, FACTORS
from utils.data import aligned_factors, simple_returns, slice_window
from utils import ardl_engine as ae


@st.cache_data(show_spinner="Estimating ARDL models (lag selection by AIC)…")
def run_ardl(data: pd.DataFrame, bank: str, factors: tuple, years: int, maxlag: int, maxorder: int):
    d = np.log(slice_window(data, years))
    ardl_res, uecm_res = ae.fit_ardl(d[bank], d[list(factors)], maxlag, maxorder)
    s = ae.summarise_ardl(ardl_res, uecm_res, name(bank))
    s["ardl_summary"] = str(ardl_res.summary())
    s["uecm_summary"] = str(uecm_res.summary())
    s["n"] = int(ardl_res.nobs)
    return s


def render():
    header("⏳ ARDL — Short-Run & Long-Run Dependency",
           "Autoregressive Distributed Lag model of each bank's (log) price on market and macro "
           "factors, estimated on **1-year** and **5-year** daily data.")
    close, _ = data_or_stop()
    data = aligned_factors(close)

    # ============================================================
    # ########## MAKE CHANGES HERE: ARDL SETTINGS ##########
    # ============================================================
    c1, c2, c3, c4 = st.columns([1.3, 2.5, 0.8, 0.8])
    bank = c1.selectbox("Bank (dependent variable)", list(BANKS), format_func=name, key="ardl_bank")
    default_f = ["^NSEI", "INR=X", "BZ=F", "^INDIAVIX"]
    factors = c2.multiselect("Explanatory factors", list(FACTORS), default=default_f,
                             format_func=lambda f: FACTORS[f], key="ardl_f")
    maxlag = c3.number_input("Max lag of y", 1, 10, 4, key="ardl_p")
    maxorder = c4.number_input("Max lag of X", 1, 6, 3, key="ardl_q")
    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================
    if not factors:
        st.warning("Select at least one factor.")
        st.stop()
    st.caption("Nifty Bank is excluded by default: each of these banks is a constituent of the index, "
               "so using it as a regressor would be partly regressing a stock on itself.")

    with st.expander("Model specification", expanded=False):
        st.latex(r"\ln P_t = c + \sum_{i=1}^{p}\phi_i \ln P_{t-i} + \sum_{k}\sum_{j=0}^{q_k}\beta_{kj}\ln X_{k,t-j} + \varepsilon_t")
        st.latex(r"\Delta\ln P_t = c + \alpha\,(\ln P_{t-1} - \theta' \ln X_{t-1}) + \sum \gamma_i \Delta\ln P_{t-i} + \sum \delta_{kj}\Delta\ln X_{k,t-j} + \varepsilon_t")
        st.markdown("- **δ** (short-run): immediate elasticity of the bank price to a factor change.\n"
                    "- **θ** (long-run): equilibrium elasticity.\n"
                    "- **α** (speed of adjustment): must be negative and significant; "
                    "share of a deviation from equilibrium corrected each day.\n"
                    "- **Bounds test** (Pesaran–Shin–Smith, case 3): F above the I(1) bound ⇒ cointegration.")

    # --- Unit roots ---
    st.subheader("1 · Stationarity check (ADF)")
    adf = ae.adf_table(np.log(slice_window(data, 5)[[bank, *factors]]))
    adf.index = [name(i) if i in BANKS else FACTORS[i] for i in adf.index]
    st.dataframe(adf.style.format({c: "{:.3f}" for c in adf.columns if c != "Order of integration"}),
                 width="stretch")
    if (adf["Order of integration"] == "I(2)?").any():
        st.warning("A series looks I(2) — ARDL bounds testing is not valid for it; drop that factor.")
    else:
        st.success("All series are I(0) or I(1) → ARDL bounds testing is appropriate.")

    # --- 1Y vs 5Y ---
    st.subheader("2 · ARDL estimates: 1 year vs 5 years")
    res = {lab: run_ardl(data, bank, tuple(factors), yrs, int(maxlag), int(maxorder))
           for lab, yrs in [("1 Year", 1), ("5 Years", 5)]}

    summary = pd.DataFrame({
        lab: {"Observations": s["n"], "ARDL order (p, q…)": str(s["order"]), "AIC": round(s["aic"], 1),
              "Speed of adjustment α": round(s["ect"], 4), "α p-value": round(s["ect_p"], 4),
              "Half-life of deviation (days)": round(s["half_life"], 1) if np.isfinite(s["half_life"]) else "–",
              "Bounds F-stat": round(s["bounds_F"], 2),
              "5% critical I(0) / I(1)": f"{s['bounds_I0']:.2f} / {s['bounds_I1']:.2f}",
              "Conclusion": s["verdict"]}
        for lab, s in res.items()}).astype(str)
    st.dataframe(summary, width="stretch")
    download_csv(summary, f"ardl_summary_{name(bank).replace(' ', '_')}.csv")

    c1, c2 = st.columns(2)
    lr = pd.DataFrame({lab: s["long_run"] for lab, s in res.items()})
    lr.index = [FACTORS.get(i, i) for i in lr.index]
    fig = go.Figure()
    for lab, color in zip(lr.columns, ["#9ec5f0", BANK_COLORS[bank]]):
        fig.add_trace(go.Bar(x=lr.index, y=lr[lab], name=lab, marker_color=color))
    fig.update_layout(title="Long-run elasticities θ", barmode="group", bargap=0.3)
    c1.plotly_chart(style(fig, 360, "Elasticity"), width="stretch")

    sr = pd.concat({lab: s["short_run"] for lab, s in res.items()}, axis=1)
    sr.index = [i.replace("D.", "Δ ") for i in sr.index]
    for f, lab in FACTORS.items():
        sr.index = [i.replace(f, lab) for i in sr.index]
    c2.markdown("**Short-run coefficients δ (Δ log factor)**")
    c2.dataframe(sr.style.format(precision=4).map(
        lambda v: "font-weight:700" if isinstance(v, float) and v < 0.05 else "", subset=pd.IndexSlice[:, (slice(None), "p-value")]),
        width="stretch")
    c2.caption("Bold p-values < 0.05 are significant short-run effects.")

    st.info(
        f"**Interpretation for {name(bank)}:** "
        + " ".join(
            f"On {lab.lower()} data the model finds *{s['verdict'].lower()}* (F = {s['bounds_F']:.2f}); "
            f"α = {s['ect']:.3f}, i.e. about {abs(s['ect']) * 100:.1f}% of any gap from equilibrium closes each day."
            for lab, s in res.items())
        + " Compare the two windows: a relationship that holds over 5 years but not over 1 year (or vice versa) "
          "signals a structural change in what drives the stock.")

    for lab, s in res.items():
        with st.expander(f"Full regression output — {lab}"):
            st.text(s["ardl_summary"])
            st.text(s["uecm_summary"])

    # --- Koyck ---
    st.subheader("3 · Koyck distributed-lag model (λ, mean lag)")
    kc1, kc2 = st.columns([1, 3])
    kx = kc1.selectbox("Explanatory variable X", list(FACTORS), format_func=lambda f: FACTORS[f],
                       index=list(FACTORS).index("^NSEBANK"), key="koyck_x")
    kwin = kc1.radio("Window", ["1 Year", "5 Years"], index=1, key="koyck_win")
    d = np.log(slice_window(data, 1 if kwin == "1 Year" else 5))
    k = ae.koyck(d[bank], d[kx])
    kc1.metric("λ (decay)", f"{k['lambda']:.4f}")
    kc1.metric("Mean lag", f"{k['mean_lag']:.1f} days" if np.isfinite(k["mean_lag"]) else "–")
    kc1.metric("Median lag", f"{k['median_lag']:.1f} days" if np.isfinite(k["median_lag"]) else "–")
    kc1.metric("Long-run multiplier", f"{k['long_run_multiplier']:.3f}")
    fig = go.Figure(go.Bar(x=[f"t-{i}" for i in range(len(k["weights"]))], y=k["weights"],
                           marker_color=BANK_COLORS[bank]))
    fig.update_layout(title=f"Geometrically declining lag weights β₀·λᵏ  (β₀ = {k['b0']:.3f}, R² = {k['r2']:.3f}, DW = {k['dw']:.2f})")
    kc2.plotly_chart(style(fig, 360, "Weight"), width="stretch")
    kc2.caption("Koyck: yₜ = a(1−λ) + β₀xₜ + λyₜ₋₁. Mean lag = λ/(1−λ); median lag = −ln2/lnλ. "
                "A λ near 1 means past values of X keep influencing the price for a long time. "
                "Note: DW is biased towards 2 when a lagged dependent variable is included.")

    # --- Granger ---
    st.subheader("4 · Granger causality (daily returns, up to 5 lags)")
    rets = simple_returns(slice_window(data, 5))
    gt = ae.granger_table(rets[bank], rets[list(FACTORS)])
    gt.index = [FACTORS[i] for i in gt.index]
    st.dataframe(gt.style.format({"p-value": "{:.4f}"}), width="stretch")
    download_csv(gt, f"granger_{name(bank).replace(' ', '_')}.csv")
    st.caption("'Yes' means past factor returns help predict the bank's return beyond its own past.")
    footer()

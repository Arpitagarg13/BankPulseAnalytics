"""
German Credit Rating — Machine Learning module:
Logistic Regression vs Decision Tree vs Random Forest, with confusion matrices,
ROC/AUC, Youden-optimal cut-off, gain & lift, and interpretability.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.common import NEUTRAL, download_csv, footer, header, style
from utils import ml_engine as me

MODEL_COLORS = {"Logistic Regression": "#257de0", "Decision Tree": "#f47230", "Random Forest": "#00b894"}


@st.cache_resource(show_spinner="Training the three models…")
def train(test_size, seed, depth, trees, balanced):
    return me.run_comparison(test_size, seed, depth, trees, balanced)


def render():
    header("🧠 German Credit Rating — 3-Model Comparison",
           "Predicting **bad credit** (the risk event) with Logistic Regression, Decision Tree and Random Forest.")

    # ============================================================
    # ########## MAKE CHANGES HERE: MODEL SETTINGS ##########
    # ============================================================
    c1, c2, c3, c4, c5 = st.columns(5)
    test_size = c1.slider("Test share", 0.2, 0.4, 0.3, 0.05)
    depth = c2.slider("Tree max depth", 2, 10, 4)
    trees = c3.select_slider("RF trees", [100, 200, 300, 500, 800], 500)
    balanced = c4.toggle("Balance classes", True, help="class_weight='balanced' — bads are only 30% of data")
    seed = c5.number_input("Random seed", 0, 9999, 42)
    # ============================================================
    # ########## END CUSTOMIZATION ZONE ##########
    # ============================================================
    out = train(test_size, int(seed), depth, trees, balanced)

    # EDA
    st.subheader("1 · Exploratory data analysis")
    raw = out["raw"].copy()
    raw["Credit"] = np.where(raw[me.TARGET] == 0, "Bad", "Good")
    e1, e2, e3 = st.columns(3)
    e1.metric("Applicants", len(raw))
    e2.metric("Bad credit rate", f"{(raw['Credit'] == 'Bad').mean():.1%}")
    e3.metric("Features after dummy coding", out["X"].shape[1])
    v = st.selectbox("Bad-credit rate by", ["CHK_ACCT", "Credit History", "Balance in Savings A/C", "Employment",
                                            "Job", "Marital status", "Install_rate", "Num_Credits"])
    rate = raw.groupby(v)["Credit"].apply(lambda s: (s == "Bad").mean() * 100).sort_values()
    fig = go.Figure(go.Bar(x=rate.values, y=rate.index.astype(str), orientation="h", marker_color="#ec4647",
                           hovertemplate="%{x:.1f}%"))
    fig.add_vline(x=(raw["Credit"] == "Bad").mean() * 100, line=dict(dash="dash", color=NEUTRAL))
    fig.update_layout(title=f"% bad credit by {v} (dashed = overall rate)", hovermode="closest")
    st.plotly_chart(style(fig, 320, None, "% bad"), width="stretch")

    # Comparison
    st.subheader("2 · Model comparison on the hold-out test set")
    t1, t2 = st.tabs(["At Youden-optimal cut-off", "At 0.5 cut-off"])
    cols = ["Cut-off", "Accuracy", "Precision", "Sensitivity (Recall)", "Specificity", "F1", "AUC"]
    with t1:
        st.dataframe(out["table_youden"][cols + ["5-fold CV AUC"]].style.format(precision=3)
                     .highlight_max(subset=["AUC", "F1", "5-fold CV AUC"], color="#d6ecff"), width="stretch")
        st.caption("Youden's J = Sensitivity + Specificity − 1 is maximised to choose the cut-off.")
        download_csv(out["table_youden"], "german_credit_model_comparison.csv")
    with t2:
        st.dataframe(out["table_05"][cols].style.format(precision=3), width="stretch")

    best = out["table_youden"]["AUC"].astype(float).idxmax()
    st.success(f"**Recommended model: {best}** — highest AUC on unseen data "
               f"({out['table_youden'].loc[best, 'AUC']:.3f}), i.e. the best at ranking risky applicants above safe ones.")

    c1, c2 = st.columns(2)
    fig = go.Figure()
    for m, r in out["models"].items():
        fig.add_trace(go.Scatter(x=r["fpr"], y=r["tpr"], mode="lines", name=f"{m} (AUC {out['table_youden'].loc[m, 'AUC']:.3f})",
                                 line=dict(color=MODEL_COLORS[m], width=2)))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=NEUTRAL, dash="dash"), name="Random"))
    fig.update_layout(title="ROC curves", hovermode="closest")
    c1.plotly_chart(style(fig, 400, "Sensitivity (TPR)", "1 − Specificity (FPR)"), width="stretch")

    fig = go.Figure()
    for m, r in out["models"].items():
        g = r["gain"]
        fig.add_trace(go.Scatter(x=[0, *g["% of population"]], y=[0, *g["Cumulative % of bads captured (Gain)"]],
                                 mode="lines+markers", name=m, line=dict(color=MODEL_COLORS[m], width=2), marker=dict(size=8)))
    fig.add_trace(go.Scatter(x=[0, 100], y=[0, 100], mode="lines", line=dict(color=NEUTRAL, dash="dash"), name="Random"))
    fig.update_layout(title="Cumulative gain chart", hovermode="closest")
    c2.plotly_chart(style(fig, 400, "% of bad customers captured", "% of applicants (sorted by risk)"),
                    width="stretch")

    st.subheader("3 · Confusion matrices (Youden cut-off)")
    cc = st.columns(3)
    for col, m in zip(cc, out["models"]):
        r = out["table_youden"].loc[m]
        z = [[r["TN"], r["FP"]], [r["FN"], r["TP"]]]
        fig = go.Figure(go.Heatmap(z=z, x=["Pred Good", "Pred Bad"], y=["Actual Good", "Actual Bad"],
                                   text=z, texttemplate="%{text:.0f}", colorscale="Blues", showscale=False))
        fig.update_layout(title=m)
        col.plotly_chart(style(fig, 280), width="stretch")

    st.subheader("4 · Gain & lift table")
    gm = st.selectbox("Model", list(out["models"]), index=list(out["models"]).index(best), key="gain_m")
    st.dataframe(out["models"][gm]["gain"].style.format(precision=2), width="stretch")
    download_csv(out["models"][gm]["gain"], f"gain_lift_{gm.replace(' ', '_')}.csv")

    st.subheader("5 · What drives credit risk?")
    i1, i2 = st.columns(2)
    imp = out["rf_importance"].head(10)[::-1]
    fig = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=MODEL_COLORS["Random Forest"]))
    fig.update_layout(title="Random Forest — variable importance (top 10)", hovermode="closest")
    i1.plotly_chart(style(fig, 400), width="stretch")
    i2.markdown("**Logistic regression — top coefficients** (positive = raises probability of bad credit)")
    i2.dataframe(out["lr_coef"].head(10).style.format(precision=3), width="stretch")
    with st.expander("Decision tree business rules"):
        st.code(me.tree_rules(out, depth))
    footer()

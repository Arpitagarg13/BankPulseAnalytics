"""
Shared UI helpers: cached data loading, branding header/footer,
window selector, and a consistent Plotly look (one fixed colour per bank).
"""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from utils.config import (APP_NAME, BANKS, GROUP_NAME, MENTOR, RISK_FREE,
                          SCHOOL, UNIVERSITY, WINDOWS)
from utils.data import load_data

# ============================================================
# ########## MAKE CHANGES HERE: COLOURS ##########
# ============================================================
# Colour follows the bank, never its rank — same colour on every page.
BANK_COLORS = {
    "BANDHANBNK.NS": "#257de0",   # blue
    "ICICIBANK.NS": "#f47230",    # orange
    "KOTAKBANK.NS": "#00b894",    # aqua
    "AXISBANK.NS": "#f2a600",     # yellow
}
NEUTRAL = "#8a8a8a"
GOOD, BAD = "#008a17", "#ec4647"
# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================


def name(ticker: str) -> str:
    return BANKS.get(ticker, ticker)


@st.cache_data(ttl=3600, show_spinner="Fetching market data from Yahoo Finance…")
def get_data(prefer_live: bool = True):
    return load_data(prefer_live)


def data_or_stop():
    """Load data according to the sidebar toggle; stop the page cleanly on failure."""
    offline = st.session_state.get("offline_mode", False)
    try:
        close, volume, source = get_data(prefer_live=not offline)
    except Exception as exc:
        st.error(f"Data could not be loaded: {exc}")
        st.stop()
    st.caption(f"📡 Data source: {source}")
    return close, volume


def window_selector(key: str, default: str = "5 Years"):
    labels = list(WINDOWS)
    label = st.radio("Analysis window", labels, index=labels.index(default),
                     horizontal=True, key=key)
    return label, WINDOWS[label]


def rf_input(key: str):
    return st.number_input("Risk-free rate (annual, %)", 0.0, 15.0, RISK_FREE * 100, 0.25,
                           key=key, help="Approx. 91-day T-bill yield") / 100


def header(title: str, subtitle: str = ""):
    st.title(title)
    if subtitle:
        st.write(subtitle)


def style(fig: go.Figure, height: int = 420, y_title: str | None = None, x_title: str | None = None):
    fig.update_layout(
        height=height, margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified",
        # legend below the plot so it never collides with the title
        legend=dict(orientation="h", yanchor="top", y=-0.22 if x_title else -0.1, x=0),
        template="plotly_white",
    )
    fig.update_xaxes(showgrid=False, title=x_title)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.15)", title=y_title)
    return fig


def line_chart(df: pd.DataFrame, title: str, y_title: str, pct: bool = False):
    fig = go.Figure()
    for col in df:
        fig.add_trace(go.Scatter(
            x=df.index, y=df[col] * (100 if pct else 1), name=name(col), mode="lines",
            line=dict(width=2, color=BANK_COLORS.get(col)),
            hovertemplate="%{y:.2f}" + ("%" if pct else "")))
    fig.update_layout(title=title)
    return style(fig, y_title=y_title)


def download_csv(df: pd.DataFrame, filename: str, label: str = "⬇️ Download as CSV"):
    """Download button for any results table (bank tickers replaced by names)."""
    out = df.rename(index=lambda t: name(t) if isinstance(t, str) else t)
    st.download_button(label, out.to_csv().encode("utf-8"), file_name=filename,
                       mime="text/csv", key=f"dl_{filename}")


def fmt_table(df: pd.DataFrame, digits: int = 2):
    return df.rename(index=lambda t: name(t)).style.format(precision=digits, na_rep="–")


def footer():
    st.divider()
    st.caption(f"{APP_NAME} · {GROUP_NAME} · Mentor: {MENTOR} · {SCHOOL}. "
               "For educational purposes only — not investment advice.")

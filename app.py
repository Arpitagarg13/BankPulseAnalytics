import streamlit as st

from modules import (algorithmic_trading, ardl, bank_overview, credit_ml,
                     investor_advice, portfolio, stock_ml)
from modules.common import BANK_COLORS, footer, get_data
from utils.config import (APP_NAME, APP_TAGLINE, ASSIGNED_BANK, BANKS, COURSE, GITHUB_URL,
                          GROUP_MEMBERS, GROUP_NAME, MENTOR, SCHOOL, UNIVERSITY)


# ============================================================
# ########## MAKE CHANGES HERE: APPLICATION CONFIGURATION ##########
# ============================================================

st.set_page_config(
    page_title=f"{APP_NAME} | {GROUP_NAME} | NMIMS Bengaluru",
    page_icon="🏦",
    layout="wide"
)

# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================


st.sidebar.title(f"🏦 {APP_NAME}")
st.sidebar.caption(f"{GROUP_NAME} · {SCHOOL}")

# ============================================================
# ########## MAKE CHANGES HERE: PAGE NAVIGATION ##########
# ============================================================

pages = {
    "Home": None,
    "Bank Overview (As-Is)": bank_overview.render,
    "Portfolio Optimisation": portfolio.render,
    "ARDL — Short & Long Run": ardl.render,
    "Algorithmic Trading": algorithmic_trading.render,
    "ML Stock Predictor": stock_ml.render,
    "German Credit ML": credit_ml.render,
    "Investor Advice": investor_advice.render,
}

selected_page = st.sidebar.radio(
    "Navigate",
    list(pages.keys())
)

# ============================================================
# ########## END CUSTOMIZATION ZONE ##########
# ============================================================

st.sidebar.divider()
st.sidebar.toggle(
    "Offline mode (use saved data)", key="offline_mode",
    help="Skip the live Yahoo Finance download and use the CSV snapshot in /data."
)
if st.sidebar.button("🔄 Refresh market data"):
    st.cache_data.clear()
    st.rerun()
st.sidebar.divider()
st.sidebar.markdown(f"**Mentor:** {MENTOR}")
st.sidebar.markdown("**Team:**\n" + "\n".join(f"- {n} ({r})" for r, n in GROUP_MEMBERS))
st.sidebar.markdown(f"[GitHub repository]({GITHUB_URL})")


if selected_page == "Home":

    st.markdown(
        f"""
        <div style="padding:1.4rem 1.6rem;border-radius:14px;
                    background:linear-gradient(120deg,#0b2a4a 0%,#14508a 100%);color:white;">
          <div style="font-size:0.85rem;letter-spacing:.08em;opacity:.8;">{SCHOOL.upper()}</div>
          <div style="font-size:2.4rem;font-weight:700;margin:.2rem 0;">{APP_NAME}</div>
          <div style="font-size:1.1rem;opacity:.95;">{APP_TAGLINE}</div>
          <div style="margin-top:.8rem;font-size:.95rem;opacity:.9;">
            {COURSE} · {GROUP_NAME} · Mentor: <b>{MENTOR}</b>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")

    # ---------- Live market strip ----------
    try:
        _close, _, _src = get_data(prefer_live=not st.session_state.get("offline_mode", False))
        strip = {**BANKS, "^NSEI": "Nifty 50", "^NSEBANK": "Nifty Bank"}
        cols = st.columns(len(strip))
        for col, (tk, nm) in zip(cols, strip.items()):
            s = _close[tk].dropna() if tk in _close else None
            if s is None or len(s) < 2:
                continue
            chg = s.iloc[-1] / s.iloc[-2] - 1
            col.metric(nm, f"{'₹' if tk in BANKS else ''}{s.iloc[-1]:,.2f}", f"{chg:+.2%}")
        st.caption(f"Last close: {_close.index.max():%d %b %Y} · {_src}")
    except Exception:
        st.caption("Market strip unavailable right now — switch on Offline mode in the sidebar.")

    a, b = st.columns([2, 1])
    with a:
        st.subheader("Banks analysed")
        st.write(
            " · ".join(f"**{n}**" + (" *(assigned bank)*" if t == ASSIGNED_BANK else "") for t, n in BANKS.items())
        )
        st.write(
            "Daily prices from January 2021 to date (Yahoo Finance), with the Nifty 50, Nifty Bank, "
            "USD/INR, Brent crude and India VIX as market and macro factors."
        )
    with b:
        st.subheader("Team")
        st.dataframe(
            {"Roll No.": [r for r, _ in GROUP_MEMBERS], "Name": [n for _, n in GROUP_MEMBERS]},
            hide_index=True, width="stretch",
        )

    st.divider()
    st.subheader("Modules")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 🏦 Bank Overview")
        st.write("As-is report: risk, VaR/ES, rolling beta and correlation, GARCH and 10-year fundamentals.")
    with col2:
        st.markdown("### 📈 Portfolio")
        st.write("Optimal portfolios, efficient frontier, build-your-own portfolio and economic-event impact.")
    with col3:
        st.markdown("### ⏳ ARDL")
        st.write("Short-run and long-run dependency on macro factors, 1-year vs 5-year, with Koyck λ and Granger tests.")

    col4, col5, col6, col7 = st.columns(4)
    with col4:
        st.markdown("### 🤖 Algo Trading")
        st.write("SMA, MACD, RSI and volume strategies, a 4-bank algo portfolio and an out-of-sample test.")
    with col5:
        st.markdown("### 🔮 ML Predictor")
        st.write("Can ML predict tomorrow's direction of each bank? Three models vs a coin toss.")
    with col6:
        st.markdown("### 🧠 Credit ML")
        st.write("German Credit: Logistic Regression vs Decision Tree vs Random Forest.")
    with col7:
        st.markdown("### 💡 Investor Advice")
        st.write("A scorecard that turns all the evidence into a recommendation.")

    st.divider()
    st.info("Select a module from the sidebar to get started.")
    footer()

else:

    pages[selected_page]()

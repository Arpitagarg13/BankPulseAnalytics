# 🏦 BankPulse Analytics

**Banking Stocks Reliability in Trading — Application of Analytics**

Financial Analytics project · MBA Trimester V · **NMIMS Bengaluru**

| | |
|---|---|
| **Group** | Group 10 |
| **Mentor** | Dr. Neha Chhabra Roy |
| **Team** | Aarushi Chand (G002) · Preethi Jain (G038) · Arpita Garg (G012) · Sunayana K (G054) · Gayathri Prakash (G021) |
| **Banks** | **Bandhan Bank** (assigned) · ICICI Bank · Kotak Mahindra Bank · Axis Bank |
| **Live app** | https://bankpulseanalytics-nmims.streamlit.app/ |

Built on the class template [`JOS-RE/fin-app-tutorial`](https://github.com/JOS-RE/fin-app-tutorial) (Streamlit + Yahoo Finance).

---

## What the app does

| Module | What it covers |
|---|---|
| 🏠 **Home** | Live market strip (latest close and daily change for the 4 banks, Nifty 50 and Nifty Bank) |
| 🏦 **Bank Overview (As-Is)** | Rebased prices, annualised return/volatility, Sharpe, Sortino, VaR & CVaR (95%), beta vs Nifty 50, max drawdown, rolling volatility, **rolling beta and correlation**, GARCH(1,1), Bloomberg fundamentals FY17–FY26 |
| 📈 **Portfolio Optimisation** | Correlation, 5,000 random portfolios, efficient frontier, **minimum-risk**, **maximum-Sharpe** and **maximum-return (target-risk)** portfolios, risk contribution, **build-your-own portfolio** with live comparison, drawdowns, **economic-event impact** (Russia–Ukraine, RBI hikes/cuts, SVB, 2024 election) |
| ⏳ **ARDL — Short & Long Run** | ADF unit-root tests, **ARDL with AIC lag selection on 1-year and 5-year data**, error-correction form (short-run δ, long-run θ, speed of adjustment α), **Pesaran bounds test**, **Koyck distributed lag** (λ, mean & median lag), Granger causality |
| 🤖 **Algorithmic Trading** | SMA 12/26 crossover (long-flat & long-short), MACD, RSI mean-reversion, volume-confirmed SMA, combined strategy; no-look-ahead backtest with costs; best strategy per bank; **algo-driven 4-bank portfolio** vs buy-and-hold; **out-of-sample (walk-forward) test** |
| 🔮 **ML Stock Predictor** | Logistic Regression vs Decision Tree vs Random Forest predicting next-day direction of each bank; chronological train/test split, time-series CV, ML trading rule vs buy-and-hold, feature importance |
| 🧠 **German Credit ML** | Logistic Regression vs Decision Tree vs Random Forest: EDA, confusion matrices, sensitivity/specificity/F1, ROC-AUC, Youden cut-off, gain & lift, variable importance, tree rules |
| 💡 **Investor Advice** | Weighted scorecard combining portfolio, risk and algo evidence → recommendation per bank |

Every results table has a **Download as CSV** button.

Economic factors used: Nifty 50, Nifty Bank, USD/INR, Brent crude, India VIX (daily, Yahoo Finance).

## Repository structure

```
app.py                     ← Streamlit entry point (main file path for deployment)
modules/                   ← one file per app page (render() functions)
utils/
  config.py                ← ★ branding, banks, factors, events, risk-free rate — edit here
  data.py                  ← Yahoo Finance download + CSV fallback
  portfolio_engine.py      ← metrics, optimisation, frontier, event study
  ardl_engine.py           ← ADF, ARDL/UECM, bounds test, Koyck, Granger
  algo_engine.py           ← indicators, strategies, backtester
  ml_engine.py             ← German Credit 3-model pipeline
  stock_ml_engine.py       ← next-day direction predictor for the 4 banks
fetch_data.py              ← saves a data snapshot to data/ (backup for the viva)
data/                      ← prices.csv / volume.csv snapshot (+ optional fundamentals.csv)
ml/
  German_Credit_3_Model_Comparison.ipynb   ← full ML notebook with outputs
  german_credit.csv
class_work/                ← earlier class exercises (AAP algo, multi-ticker algo, auto-stock portfolio in R & Python)
data_collection/           ← Bloomberg bank-data collection templates
requirements.txt
```

## Run locally

```bash
pip install -r requirements.txt
python fetch_data.py        # download prices and save the backup snapshot in data/
streamlit run app.py
```

## Deploy (Streamlit Community Cloud)

1. Push this repository to GitHub (public).
2. Go to <https://share.streamlit.io> → **Create app** → **Deploy a public app from GitHub**.
3. Repository: `<your-username>/<this-repo>` · Branch: `main` · **Main file path: `app.py`**.
4. Choose a custom URL, e.g. `nmims-bankpulse-group10.streamlit.app`, and deploy.
5. Every `git push` to `main` updates the live app automatically.

> **Viva safety net:** run `python fetch_data.py` and commit `data/` so the app still works if Yahoo Finance is slow.
> The sidebar toggle **"Offline mode"** forces the app to use that snapshot.

## Methodology notes

- Returns: simple daily returns for portfolio/backtests; natural logs of price levels for ARDL (coefficients = elasticities).
- Annualisation with 252 trading days; risk-free rate default 6.5% (editable in the app).
- Backtests: signal at close *t* → position held on *t+1*; 10 bps cost per unit of turnover (editable).
- Optimisation: long-only, fully invested, SLSQP; optional maximum weight per bank.
- Best algo strategy and optimal weights are chosen **in-sample**, so they overstate live performance.

## References

- U. Dinesh Kumar (2022). *Business Analytics*, 2nd ed., Wiley.
- Brooks, C. (2019). *Introductory Econometrics for Finance*, 4th ed., Cambridge University Press.
- Gujarati, D. N., Porter, D. & Gunasekar, S. (2017). *Basic Econometrics*, 5th ed., McGraw Hill.
- Mohanty, P. (2023). *Financial Analytics*, Wiley.
- Pesaran, M. H., Shin, Y. & Smith, R. J. (2001). Bounds testing approaches to the analysis of level relationships. *Journal of Applied Econometrics*, 16(3), 289–326.
- Data: Yahoo Finance (via `yfinance`), Bloomberg Terminal, RBI DBIE.

*For educational purposes only — not investment advice.*

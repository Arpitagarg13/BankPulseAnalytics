"""
Dynamic econometric models for bank stock prices:
  * ADF unit-root tests (ARDL needs every series to be I(0) or I(1), never I(2))
  * ARDL(p, q1..qk) with AIC lag selection
  * Error-correction form (UECM) -> short-run effects, long-run coefficients,
    speed of adjustment, Pesaran-Shin-Smith bounds test for cointegration
  * Koyck distributed-lag model -> lambda, mean lag, median lag
  * Granger causality (factor returns -> bank returns)
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.ardl import ARDL, UECM, ardl_select_order
from statsmodels.tsa.stattools import adfuller, grangercausalitytests

warnings.filterwarnings("ignore")


def adf_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = {}
    for col in df:
        lvl = adfuller(df[col].dropna(), autolag="AIC")
        dif = adfuller(df[col].diff().dropna(), autolag="AIC")
        order = "I(0)" if lvl[1] < 0.05 else ("I(1)" if dif[1] < 0.05 else "I(2)?")
        rows[col] = {"ADF stat (level)": lvl[0], "p-value (level)": lvl[1],
                     "ADF stat (1st diff)": dif[0], "p-value (1st diff)": dif[1],
                     "Order of integration": order}
    return pd.DataFrame(rows).T


def fit_ardl(y: pd.Series, X: pd.DataFrame, maxlag: int = 4, maxorder: int = 3):
    """
    Select ARDL lag orders by AIC, then estimate the matching UECM.
    y and X should be in natural logs (coefficients are elasticities).
    """
    y = y.copy()
    X = X.copy()
    y.index = pd.RangeIndex(len(y))
    X.index = pd.RangeIndex(len(X))
    sel = ardl_select_order(y, maxlag, X, maxorder, ic="aic", trend="c")
    # The error-correction form needs at least one lag of y and of every regressor,
    # so AIC-selected orders of 0 are raised to 1.
    p = max(max(sel.ar_lags) if sel.ar_lags else 0, 1)
    dl = sel.dl_lags or {}
    order = {c: max(max(dl[c]) if dl.get(c) else 0, 1) for c in X.columns}
    model = ARDL(y, p, X, order, trend="c")
    ardl_res = model.fit()
    uecm_res = UECM.from_ardl(model).fit()
    return ardl_res, uecm_res


def summarise_ardl(ardl_res, uecm_res, bank_name: str) -> dict:
    """Pull the numbers the report needs out of the fitted models."""
    params, pvals = uecm_res.params, uecm_res.pvalues
    # UECM names the dependent variable "D.<y>"; its level lag is "<y>.L1"
    dep = str(getattr(uecm_res.model, "endog_names", "y"))
    dep = dep[2:] if dep.startswith("D.") else dep

    # Speed of adjustment: coefficient on y(t-1) in levels
    ect_name = f"{dep}.L1" if f"{dep}.L1" in params.index else params.index[1]
    ect = params[ect_name]

    # Long-run coefficients: -beta_x(t-1) / alpha_y(t-1)
    long_run = {}
    for p in params.index:
        if p.endswith(".L1") and p != ect_name and not p.startswith("D."):
            var = p[: -len(".L1")]
            long_run[var] = -params[p] / ect

    # Short-run: coefficients on differenced regressors
    short_run = pd.DataFrame({
        "Coefficient": params[[p for p in params.index if p.startswith("D.")]],
        "p-value": pvals[[p for p in params.index if p.startswith("D.")]],
    })

    try:
        bt = uecm_res.bounds_test(case=3)
        crit = bt.critical_values
        lower, upper = crit.loc[95.0, "lower"], crit.loc[95.0, "upper"]
        f_stat = bt.statistic
        if f_stat > upper:
            verdict = "Cointegrated — a long-run relationship exists"
        elif f_stat < lower:
            verdict = "No long-run relationship"
        else:
            verdict = "Inconclusive (between I(0) and I(1) bounds)"
    except Exception as exc:  # pragma: no cover
        f_stat, lower, upper, verdict = np.nan, np.nan, np.nan, f"Bounds test failed: {exc}"

    return {
        "bank": bank_name,
        "order": ardl_res.model.ardl_order,
        "aic": ardl_res.aic,
        "r2": getattr(uecm_res, "rsquared", np.nan),
        "ect": ect,
        "ect_p": pvals[ect_name],
        "half_life": np.log(0.5) / np.log(1 + ect) if -1 < ect < 0 else np.nan,
        "long_run": pd.Series(long_run, name="Long-run elasticity"),
        "short_run": short_run,
        "bounds_F": f_stat,
        "bounds_I0": lower,
        "bounds_I1": upper,
        "verdict": verdict,
    }


def koyck(y: pd.Series, x: pd.Series) -> dict:
    """
    Koyck model:  y_t = a(1-λ) + b0·x_t + λ·y_{t-1} + v_t
    λ = decay rate of the lag weights; mean lag = λ/(1-λ); median lag = -ln2 / lnλ.
    Long-run multiplier = b0 / (1-λ).
    """
    d = pd.DataFrame({"y": y, "x": x})
    d["y_1"] = d["y"].shift(1)
    d = d.dropna()
    res = sm.OLS(d["y"], sm.add_constant(d[["x", "y_1"]])).fit()
    lam, b0 = res.params["y_1"], res.params["x"]
    valid = 0 < lam < 1
    return {
        "lambda": lam,
        "b0": b0,
        "b0_p": res.pvalues["x"],
        "lambda_p": res.pvalues["y_1"],
        "mean_lag": lam / (1 - lam) if valid else np.nan,
        "median_lag": -np.log(2) / np.log(lam) if valid else np.nan,
        "long_run_multiplier": b0 / (1 - lam) if lam != 1 else np.nan,
        "r2": res.rsquared,
        "dw": sm.stats.durbin_watson(res.resid),
        "weights": pd.Series([b0 * lam ** k for k in range(11)], name="Lag weight"),
    }


def granger_table(bank_ret: pd.Series, factor_rets: pd.DataFrame, maxlag: int = 5) -> pd.DataFrame:
    """Min p-value (SSR F-test) across lags 1..maxlag: does factor Granger-cause bank?"""
    rows = {}
    for col in factor_rets:
        d = pd.concat([bank_ret, factor_rets[col]], axis=1).dropna()
        res = grangercausalitytests(d, maxlag=maxlag)
        pv = {lag: r[0]["ssr_ftest"][1] for lag, r in res.items()}
        best = min(pv, key=pv.get)
        rows[col] = {"Best lag": best, "p-value": pv[best],
                     "Granger-causes bank?": "Yes" if pv[best] < 0.05 else "No"}
    return pd.DataFrame(rows).T

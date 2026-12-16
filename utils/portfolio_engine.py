"""
Portfolio analytics: risk/return metrics, Markowitz optimisation
(minimum-risk, maximum-Sharpe, maximum-return-for-target-risk),
random portfolios, efficient frontier and event analysis.
Mirrors the PortfolioAnalytics (R) workflow from class, in Python.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import kurtosis, skew

from utils.config import TRADING_DAYS


# ----------------------------------------------------------------------------
# Single-asset / portfolio metrics
# ----------------------------------------------------------------------------
def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    return float((wealth / wealth.cummax() - 1).min())


def drawdown_series(returns: pd.DataFrame | pd.Series):
    wealth = (1 + returns).cumprod()
    return wealth / wealth.cummax() - 1


def metrics_table(returns: pd.DataFrame, rf: float, benchmark: pd.Series | None = None) -> pd.DataFrame:
    """Annualised performance & risk table (simple daily returns in)."""
    daily_rf = (1 + rf) ** (1 / TRADING_DAYS) - 1
    rows = {}
    for col in returns:
        r = returns[col].dropna()
        n = len(r)
        ann_ret = (1 + r).prod() ** (TRADING_DAYS / n) - 1
        ann_vol = r.std() * np.sqrt(TRADING_DAYS)
        excess = r - daily_rf
        downside = r[r < daily_rf] - daily_rf
        sharpe = excess.mean() / r.std() * np.sqrt(TRADING_DAYS)
        sortino = excess.mean() / np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS)
        var95 = r.quantile(0.05)
        cvar95 = r[r <= var95].mean()
        row = {
            "Annualised Return (%)": ann_ret * 100,
            "Annualised Volatility (%)": ann_vol * 100,
            "Sharpe Ratio": sharpe,
            "Sortino Ratio": sortino,
            "Max Drawdown (%)": max_drawdown(r) * 100,
            "Daily VaR 95% (%)": var95 * 100,
            "Daily CVaR/ES 95% (%)": cvar95 * 100,
            "Skewness": skew(r),
            "Excess Kurtosis": kurtosis(r),
        }
        if benchmark is not None:
            b = benchmark.reindex(r.index).dropna()
            rr = r.reindex(b.index)
            beta = np.cov(rr, b)[0, 1] / b.var()
            row["Beta vs Nifty 50"] = beta
            row["Treynor Ratio"] = (ann_ret - rf) / beta if beta else np.nan
        rows[col] = row
    return pd.DataFrame(rows).T


# ----------------------------------------------------------------------------
# Optimisation
# ----------------------------------------------------------------------------
def port_stats(w: np.ndarray, mu: np.ndarray, cov: np.ndarray, rf: float):
    """Annualised (return, volatility, Sharpe) for weights w."""
    ret = float(w @ mu) * TRADING_DAYS
    vol = float(np.sqrt(w @ cov @ w) * np.sqrt(TRADING_DAYS))
    return ret, vol, (ret - rf) / vol if vol > 0 else np.nan


def _solve(objective, n, extra_cons=(), max_weight=1.0):
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}, *extra_cons]   # full investment
    bounds = [(0.0, max_weight)] * n                                     # long only
    x0 = np.full(n, 1 / n)
    res = minimize(objective, x0, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def min_variance(mu, cov, max_weight=1.0):
    return _solve(lambda w: w @ cov @ w, len(mu), max_weight=max_weight)


def max_sharpe(mu, cov, rf, max_weight=1.0):
    return _solve(lambda w: -port_stats(w, mu, cov, rf)[2], len(mu), max_weight=max_weight)


def max_return_for_risk(mu, cov, target_vol, max_weight=1.0):
    """Maximise return subject to annual volatility <= target_vol."""
    cons = ({"type": "ineq",
             "fun": lambda w: target_vol - np.sqrt(w @ cov @ w) * np.sqrt(TRADING_DAYS)},)
    return _solve(lambda w: -(w @ mu), len(mu), extra_cons=cons, max_weight=max_weight)


def efficient_frontier(mu, cov, n_points=40, max_weight=1.0):
    """Minimum volatility for a grid of target returns."""
    w_min = min_variance(mu, cov, max_weight)
    r_min = float(w_min @ mu)
    r_max = float(np.max(mu)) if max_weight >= 1 else float(np.sort(mu)[::-1][: int(np.ceil(1 / max_weight))].mean())
    pts = []
    for target in np.linspace(r_min, r_max, n_points):
        cons = ({"type": "eq", "fun": lambda w, t=target: w @ mu - t},)
        w = _solve(lambda w: w @ cov @ w, len(mu), extra_cons=cons, max_weight=max_weight)
        pts.append((np.sqrt(w @ cov @ w) * np.sqrt(TRADING_DAYS), float(w @ mu) * TRADING_DAYS, *w))
    return pd.DataFrame(pts, columns=["Volatility", "Return", *range(len(mu))])


def random_portfolios(mu, cov, rf, n=5000, seed=42):
    """Replicates optimize_method='random' (full investment, long only)."""
    rng = np.random.default_rng(seed)
    w = rng.dirichlet(np.ones(len(mu)), size=n)
    rets = w @ mu * TRADING_DAYS
    vols = np.sqrt(np.einsum("ij,jk,ik->i", w, cov, w)) * np.sqrt(TRADING_DAYS)
    return pd.DataFrame({"Return": rets, "Volatility": vols, "Sharpe": (rets - rf) / vols}), w


def risk_contribution(w, cov):
    """Percentage contribution of each asset to portfolio variance."""
    port_var = w @ cov @ w
    return w * (cov @ w) / port_var


# ----------------------------------------------------------------------------
# Event analysis
# ----------------------------------------------------------------------------
def event_returns(returns: pd.DataFrame, events, window: int = 5) -> pd.DataFrame:
    """Cumulative return from t-window to t+window trading days around each event."""
    out = []
    idx = returns.index
    for d, label in events:
        d = pd.Timestamp(d)
        if d < idx.min() or d > idx.max():
            continue
        pos = idx.searchsorted(d)
        lo, hi = max(0, pos - window), min(len(idx) - 1, pos + window)
        cum = (1 + returns.iloc[lo:hi + 1]).prod() - 1
        out.append(pd.Series(cum * 100, name=f"{d:%d-%b-%Y} · {label}"))
    return pd.DataFrame(out)

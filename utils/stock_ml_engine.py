"""
Machine-learning direction predictor for bank stocks.
Predicts whether a bank's return TOMORROW is positive (1) or not (0) using
only information available at today's close, with three models:
Logistic Regression, Decision Tree and Random Forest.

Validation is strictly chronological (no shuffling): the model is trained on
the earlier part of the sample and tested on the most recent part, so the test
mimics real forecasting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import TimeSeriesSplit, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from utils.algo_engine import rsi
from utils.config import TRADING_DAYS

FEATURE_LABELS = {
    "ret_1": "Return today", "ret_2": "Return t-1", "ret_3": "Return t-2",
    "mom_5": "5-day momentum", "mom_20": "20-day momentum", "vol_20": "20-day volatility",
    "rsi_14": "RSI (14)", "macd_hist": "MACD histogram (% of price)", "sma_gap": "SMA12 / SMA26 gap",
    "volume_ratio": "Volume vs 20-day average", "nifty_ret": "Nifty 50 return",
    "vix_chg": "India VIX change", "vix_level": "India VIX level", "usdinr_ret": "USD/INR return",
    "brent_ret": "Brent crude return",
}


def build_features(close: pd.DataFrame, volume: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Feature matrix X (known at close t) and target y = 1 if return(t+1) > 0."""
    px = close[ticker].dropna()
    idx = px.index
    ret = px.pct_change()
    f = pd.DataFrame(index=idx)
    f["ret_1"] = ret
    f["ret_2"] = ret.shift(1)
    f["ret_3"] = ret.shift(2)
    f["mom_5"] = px.pct_change(5)
    f["mom_20"] = px.pct_change(20)
    f["vol_20"] = ret.rolling(20).std() * np.sqrt(TRADING_DAYS)
    f["rsi_14"] = rsi(px, 14)
    ema12, ema26 = px.ewm(span=12, adjust=False).mean(), px.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / px * 100
    f["sma_gap"] = px.rolling(12).mean() / px.rolling(26).mean() - 1
    if ticker in volume:
        v = volume[ticker].reindex(idx)
        f["volume_ratio"] = v / v.rolling(20).mean()

    def factor_ret(col):
        if col not in close:
            return None
        return close[col].ffill().reindex(idx, method="ffill").pct_change()

    for col, name in [("^NSEI", "nifty_ret"), ("INR=X", "usdinr_ret"), ("BZ=F", "brent_ret")]:
        s = factor_ret(col)
        if s is not None:
            f[name] = s
    if "^INDIAVIX" in close:
        vix = close["^INDIAVIX"].ffill().reindex(idx, method="ffill")
        f["vix_chg"] = vix.pct_change()
        f["vix_level"] = vix

    f["next_ret"] = ret.shift(-1)
    f["target"] = (f["next_ret"] > 0).astype(int)
    f = f.replace([np.inf, -np.inf], np.nan)
    # keep the last row (target unknown) separately for "tomorrow's" prediction
    return f


def models(seed=42):
    return {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5)),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, min_samples_leaf=40, random_state=seed),
        "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=6, min_samples_leaf=20,
                                                max_features="sqrt", random_state=seed, n_jobs=-1),
    }


def run(close: pd.DataFrame, volume: pd.DataFrame, ticker: str, test_share: float = 0.2,
        rf: float = 0.065, cost_bps: float = 10.0, seed: int = 42) -> dict:
    feats = build_features(close, volume, ticker)
    cols = [c for c in FEATURE_LABELS if c in feats]
    data = feats.dropna(subset=cols + ["next_ret"])
    latest_row = feats[cols].dropna().iloc[[-1]]           # today's features -> tomorrow's call

    split = int(len(data) * (1 - test_share))
    train, test = data.iloc[:split], data.iloc[split:]
    X_tr, y_tr, X_te, y_te = train[cols], train["target"], test[cols], test["target"]

    out = {"cols": cols, "train_period": (train.index[0], train.index[-1]),
           "test_period": (test.index[0], test.index[-1]), "n_train": len(train), "n_test": len(test),
           "up_share_test": y_te.mean(), "models": {}}
    rows = {}
    daily_rf = (1 + rf) ** (1 / TRADING_DAYS) - 1
    tscv = TimeSeriesSplit(n_splits=5)
    for name, m in models(seed).items():
        m.fit(X_tr, y_tr)
        prob = m.predict_proba(X_te)[:, 1]
        pred = (prob >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_te, pred, labels=[0, 1]).ravel()
        # Trading rule: hold the stock tomorrow if P(up) >= 0.5, else cash
        pos = pd.Series(pred, index=test.index)
        turnover = pos.diff().abs().fillna(pos.abs())
        strat = pos * test["next_ret"] - turnover * cost_bps / 1e4
        ann = (1 + strat).prod() ** (TRADING_DAYS / len(strat)) - 1
        sharpe = (strat - daily_rf).mean() / strat.std() * np.sqrt(TRADING_DAYS) if strat.std() > 0 else np.nan
        cv_auc = cross_val_score(models(seed)[name], data[cols], data["target"], cv=tscv, scoring="roc_auc").mean()
        rows[name] = {
            "Accuracy": accuracy_score(y_te, pred),
            "Precision (up)": precision_score(y_te, pred, zero_division=0),
            "Recall (up)": recall_score(y_te, pred, zero_division=0),
            "F1": f1_score(y_te, pred, zero_division=0),
            "AUC": roc_auc_score(y_te, prob),
            "Time-series CV AUC": cv_auc,
            "Strategy return (%)": ann * 100,
            "Strategy Sharpe": sharpe,
            "TP": tp, "FN": fn, "FP": fp, "TN": tn,
        }
        out["models"][name] = {
            "model": m, "prob": pd.Series(prob, index=test.index),
            "wealth": (1 + strat).cumprod(),
            "p_up_tomorrow": float(m.predict_proba(latest_row)[:, 1][0]),
        }
    bh = test["next_ret"]
    bh_ann = (1 + bh).prod() ** (TRADING_DAYS / len(bh)) - 1
    rows["Naive: always predict 'up'"] = {
        "Accuracy": y_te.mean(), "Precision (up)": y_te.mean(), "Recall (up)": 1.0,
        "F1": 2 * y_te.mean() / (1 + y_te.mean()), "AUC": 0.5, "Time-series CV AUC": np.nan,
        "Strategy return (%)": bh_ann * 100,
        "Strategy Sharpe": (bh - daily_rf).mean() / bh.std() * np.sqrt(TRADING_DAYS),
    }
    out["table"] = pd.DataFrame(rows).T
    out["bh_wealth"] = (1 + bh).cumprod()
    rf_model = out["models"]["Random Forest"]["model"]
    out["importance"] = pd.Series(rf_model.feature_importances_, index=cols).rename(index=FEATURE_LABELS)
    out["latest_date"] = latest_row.index[0]
    return out

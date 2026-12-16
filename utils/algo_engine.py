"""
Algorithmic trading: technical indicators, rule-based strategies,
lag-correct backtesting with transaction costs, and performance metrics.
Extends the class AAP 12/26 SMA crossover notebook to RSI, MACD and
volume-confirmed signals for bank stocks.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from utils.config import TRADING_DAYS


# ----------------------------------------------------------------------------
# Indicators
# ----------------------------------------------------------------------------
def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def indicators(close: pd.Series, volume: pd.Series | None, fast=12, slow=26, signal=9, rsi_n=14):
    df = pd.DataFrame({"Close": close})
    df["SMA_fast"] = close.rolling(fast).mean()
    df["SMA_slow"] = close.rolling(slow).mean()
    ema_f = close.ewm(span=fast, adjust=False).mean()
    ema_s = close.ewm(span=slow, adjust=False).mean()
    df["MACD"] = ema_f - ema_s
    df["MACD_signal"] = df["MACD"].ewm(span=signal, adjust=False).mean()
    df["MACD_hist"] = df["MACD"] - df["MACD_signal"]
    df["RSI"] = rsi(close, rsi_n)
    if volume is not None:
        df["Volume"] = volume.reindex(close.index)
        df["Vol_MA20"] = df["Volume"].rolling(20).mean()
    return df


# ----------------------------------------------------------------------------
# Strategies -> target position (1 = long, 0 = flat, -1 = short)
# ----------------------------------------------------------------------------
def _hold_state(entry: pd.Series, exit_: pd.Series) -> pd.Series:
    """Turn entry/exit event flags into a held long(1)/flat(0) position."""
    pos = pd.Series(np.nan, index=entry.index)
    pos[entry] = 1
    pos[exit_] = 0
    return pos.ffill().fillna(0)


def strategy_positions(ind: pd.DataFrame, rsi_low=30, rsi_high=70) -> dict[str, pd.Series]:
    up = ind["SMA_fast"] >= ind["SMA_slow"]
    macd_up = ind["MACD"] > ind["MACD_signal"]
    pos = {
        "SMA 12/26 Crossover (long/flat)": up.astype(int),
        "SMA 12/26 Crossover (long/short)": np.where(up, 1, -1),
        "MACD Signal Crossover": macd_up.astype(int),
        "RSI Mean Reversion": _hold_state(ind["RSI"] < rsi_low, ind["RSI"] > rsi_high),
    }
    if "Vol_MA20" in ind:
        vol_ok = ind["Volume"] > ind["Vol_MA20"]
        cross_up = up & ~up.shift(1, fill_value=False)
        cross_dn = ~up & up.shift(1, fill_value=False)
        pos["Volume-Confirmed SMA"] = _hold_state(cross_up & vol_ok, cross_dn)
    # Combined: long when trend (SMA) and momentum (MACD) agree and RSI not overbought
    pos["Combined (SMA + MACD + RSI filter)"] = (up & macd_up & (ind["RSI"] < rsi_high)).astype(int)
    return {k: pd.Series(v, index=ind.index).astype(float) for k, v in pos.items()}


# ----------------------------------------------------------------------------
# Backtest
# ----------------------------------------------------------------------------
def backtest(close: pd.Series, position: pd.Series, cost_bps: float = 10.0) -> pd.DataFrame:
    """
    Position decided at close t is held over day t+1 (no look-ahead).
    cost_bps charged on every unit change in position (brokerage + slippage).
    """
    ret = close.pct_change()
    lag_pos = position.shift(1).fillna(0)
    turnover = lag_pos.diff().abs().fillna(lag_pos.abs())
    strat = lag_pos * ret - turnover * cost_bps / 1e4
    out = pd.DataFrame({"ret": ret, "position": lag_pos, "strategy": strat}).dropna()
    out["wealth"] = (1 + out["strategy"]).cumprod()
    out["bh_wealth"] = (1 + out["ret"]).cumprod()
    return out


def performance(strat_ret: pd.Series, position: pd.Series, rf: float) -> dict:
    n = len(strat_ret)
    daily_rf = (1 + rf) ** (1 / TRADING_DAYS) - 1
    ann_ret = (1 + strat_ret).prod() ** (TRADING_DAYS / n) - 1
    vol = strat_ret.std() * np.sqrt(TRADING_DAYS)
    sharpe = (strat_ret - daily_rf).mean() / strat_ret.std() * np.sqrt(TRADING_DAYS) if strat_ret.std() > 0 else np.nan
    wealth = (1 + strat_ret).cumprod()
    mdd = (wealth / wealth.cummax() - 1).min()
    trades = int((position.diff().abs() > 0).sum())
    active = strat_ret[position != 0]
    return {
        "Annualised Return (%)": ann_ret * 100,
        "Annualised Volatility (%)": vol * 100,
        "Sharpe Ratio": sharpe,
        "Max Drawdown (%)": mdd * 100,
        "Calmar Ratio": ann_ret / abs(mdd) if mdd < 0 else np.nan,
        "Win Rate (%)": (active > 0).mean() * 100 if len(active) else np.nan,
        "Trades": trades,
        "Time in Market (%)": (position != 0).mean() * 100,
        "Final Value of ₹1": wealth.iloc[-1],
    }


def evaluate_all(close: pd.Series, volume: pd.Series | None, rf: float, cost_bps=10.0, **kw):
    ind = indicators(close, volume, **{k: v for k, v in kw.items() if k in ("fast", "slow", "signal", "rsi_n")})
    positions = strategy_positions(ind, **{k: v for k, v in kw.items() if k in ("rsi_low", "rsi_high")})
    # Drop indicator warm-up period so all strategies start on the same day
    start = ind["SMA_slow"].first_valid_index()
    results, curves = {}, {}
    for name, pos in positions.items():
        bt = backtest(close.loc[start:], pos.loc[start:], cost_bps)
        results[name] = performance(bt["strategy"], bt["position"], rf)
        curves[name] = bt
    bh = curves[next(iter(curves))]
    results["Buy & Hold (benchmark)"] = performance(bh["ret"], pd.Series(1, index=bh.index), rf)
    table = pd.DataFrame(results).T
    return ind.loc[start:], positions, curves, table


def out_of_sample(close: pd.Series, volume: pd.Series | None, rf: float, split_date,
                  cost_bps: float = 10.0, **kw):
    """
    Walk-forward test. Indicators only use past prices, so signals are computed
    once on the full series; performance is then measured separately on the
    training period (used to PICK the strategy) and the test period (unseen).
    """
    split_date = pd.Timestamp(split_date)
    ind = indicators(close, volume, **{k: v for k, v in kw.items() if k in ("fast", "slow", "signal", "rsi_n")})
    positions = strategy_positions(ind, **{k: v for k, v in kw.items() if k in ("rsi_low", "rsi_high")})
    start = ind["SMA_slow"].first_valid_index()
    train_perf, test_perf, test_curves = {}, {}, {}
    for nm, pos in positions.items():
        bt = backtest(close.loc[start:], pos.loc[start:], cost_bps)
        tr, te = bt.loc[:split_date - pd.Timedelta(days=1)], bt.loc[split_date:]
        if len(tr) < 30 or len(te) < 20:
            continue
        train_perf[nm] = performance(tr["strategy"], tr["position"], rf)
        test_perf[nm] = performance(te["strategy"], te["position"], rf)
        test_curves[nm] = te
    te = next(iter(test_curves.values()))
    tr_bh = backtest(close.loc[start:], pd.Series(1.0, index=close.loc[start:].index), 0).loc[:split_date - pd.Timedelta(days=1)]
    train_perf["Buy & Hold (benchmark)"] = performance(tr_bh["ret"], pd.Series(1, index=tr_bh.index), rf)
    test_perf["Buy & Hold (benchmark)"] = performance(te["ret"], pd.Series(1, index=te.index), rf)
    train_t, test_t = pd.DataFrame(train_perf).T, pd.DataFrame(test_perf).T
    chosen = train_t.drop("Buy & Hold (benchmark)")["Sharpe Ratio"].astype(float).idxmax()
    hindsight = test_t.drop("Buy & Hold (benchmark)")["Sharpe Ratio"].astype(float).idxmax()
    return {"train": train_t, "test": test_t, "chosen": chosen, "hindsight_best": hindsight,
            "test_curves": test_curves}


def signals_from_position(pos: pd.Series) -> pd.DataFrame:
    """Buy/Sell markers where the position changes."""
    chg = pos.diff().fillna(0)
    return pd.DataFrame({"buy": chg > 0, "sell": chg < 0})

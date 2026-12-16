"""
Data layer: downloads daily prices from Yahoo Finance and falls back to the
CSV snapshot committed in /data (created by fetch_data.py), so the app still
runs during the viva even if Yahoo Finance is slow or unreachable.
"""
from __future__ import annotations

import os
from datetime import date

import numpy as np
import pandas as pd

from utils.config import BANKS, FACTORS, START_DATE

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data")
PRICES_CSV = os.path.join(DATA_DIR, "prices.csv")
VOLUME_CSV = os.path.join(DATA_DIR, "volume.csv")
ALL_TICKERS = list(BANKS) + list(FACTORS)


def download_live(start: str = START_DATE, end: str | None = None):
    """Download adjusted close prices and volume for all banks and factors."""
    import yfinance as yf

    raw = yf.download(
        ALL_TICKERS, start=start, end=end, auto_adjust=True,
        progress=False, group_by="column", threads=True,
    )
    if raw is None or raw.empty:
        raise RuntimeError("Yahoo Finance returned no data.")
    close = raw["Close"].copy()
    volume = raw["Volume"].copy()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    volume.index = pd.to_datetime(volume.index).tz_localize(None)
    missing = [t for t in BANKS if t not in close or close[t].dropna().empty]
    if missing:
        raise RuntimeError(f"No data for: {missing}")
    return close, volume


def save_snapshot(close: pd.DataFrame, volume: pd.DataFrame) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    close.to_csv(PRICES_CSV)
    volume.to_csv(VOLUME_CSV)


def load_snapshot():
    close = pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True)
    volume = pd.read_csv(VOLUME_CSV, index_col=0, parse_dates=True)
    return close, volume


def load_data(prefer_live: bool = True):
    """
    Returns (close, volume, source_label).
    Order: live Yahoo Finance -> committed CSV snapshot.
    """
    if prefer_live:
        try:
            close, volume = download_live()
            return close, volume, f"Live · Yahoo Finance (as of {close.index.max():%d-%b-%Y})"
        except Exception as exc:  # network issue, rate limit, etc.
            live_error = str(exc)
    else:
        live_error = "live download skipped"
    if os.path.exists(PRICES_CSV):
        close, volume = load_snapshot()
        return close, volume, f"Saved snapshot · data/prices.csv (as of {close.index.max():%d-%b-%Y})"
    raise RuntimeError(
        "Could not download data and no snapshot found. "
        f"Run `python fetch_data.py` and commit data/. ({live_error})"
    )


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def bank_prices(close: pd.DataFrame) -> pd.DataFrame:
    """Bank closes only, NSE trading days (rows where all banks traded)."""
    return close[list(BANKS)].dropna(how="any")


def slice_window(df: pd.DataFrame, years: int | None) -> pd.DataFrame:
    """Keep the last `years` years of data (None = full sample)."""
    if years is None:
        return df
    end = df.index.max()
    return df.loc[df.index >= end - pd.DateOffset(years=years)]


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna(how="all")


def simple_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna(how="all")


def aligned_factors(close: pd.DataFrame) -> pd.DataFrame:
    """
    Banks + factors on NSE trading days. Factors trading on other calendars
    (Brent, USD/INR) are forward-filled to the NSE calendar.
    """
    banks = bank_prices(close)
    factors = close[[f for f in FACTORS if f in close]].reindex(banks.index.union(close.index)).ffill()
    out = banks.join(factors.reindex(banks.index))
    return out.dropna(how="any")

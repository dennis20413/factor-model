"""
data_loader.py
==============
Load a panel of stock prices (universe) from Yahoo! Finance, or generate a
synthetic universe in which a known factor genuinely predicts returns — so the
evaluation tools have real signal to detect.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def load_universe(tickers: list[str], start: str, end: str) -> pd.DataFrame:
    """Download close prices for a universe of stocks. Requires yfinance."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover
        raise ImportError("pip install yfinance to download live data") from exc

    raw = yf.download(tickers, start=start, end=end, progress=False)
    return raw["Close"].dropna(how="all")


def synthetic_universe(
    n_days: int = 800,
    n_stocks: int = 40,
    momentum_strength: float = 0.20,
    seed: int = 33,
) -> pd.DataFrame:
    """
    Build a synthetic stock universe where momentum carries real predictive
    power: each stock has a persistent latent quality that drives both its past
    and future drift, so a momentum factor should show a positive IC.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n_days)

    # Persistent per-stock "quality" that shifts very slowly over time.
    quality = rng.normal(0, 1, (n_days, n_stocks))
    for t in range(1, n_days):
        quality[t] = 0.999 * quality[t - 1] + np.sqrt(1 - 0.999**2) * rng.normal(0, 1, n_stocks)

    market = rng.normal(0.0003, 0.008, (n_days, 1))
    idio = rng.normal(0, 0.016, (n_days, n_stocks))

    # Drift increases with latent quality -> momentum predicts future returns.
    daily_ret = 0.0002 + momentum_strength / 252 * quality + market + idio
    prices = 100.0 * np.exp(np.cumsum(daily_ret, axis=0))

    cols = [f"STK_{i+1:02d}" for i in range(n_stocks)]
    return pd.DataFrame(prices, index=dates, columns=cols)

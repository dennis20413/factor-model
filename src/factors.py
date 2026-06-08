"""
factors.py
==========
Cross-sectional factor construction for a universe of stocks.

A "factor" is a stock characteristic believed to predict future returns. For
each date we compute a factor value per stock, then standardize cross-sectionally
(z-score) so factors are comparable and combinable.

Implemented factors (computable from price/volume alone):
  * momentum     - trailing 12-1 month return (skip most recent month)
  * volatility   - trailing realized volatility (low-vol anomaly -> negative tilt)
  * mean_reversion - short-term reversal (negative of last-month return)

These are standard academic/practitioner factors and require no fundamentals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def momentum(prices: pd.DataFrame, lookback: int = 252, skip: int = 21) -> pd.DataFrame:
    """
    12-1 momentum: cumulative return over `lookback` days, skipping the most
    recent `skip` days (to avoid short-term reversal contamination).
    """
    past = prices.shift(skip)
    return past / past.shift(lookback - skip) - 1.0


def volatility(prices: pd.DataFrame, window: int = 63) -> pd.DataFrame:
    """
    Trailing realized volatility. Higher vol -> typically lower risk-adjusted
    future return (low-volatility anomaly), so this is later given a negative
    tilt when combined.
    """
    daily = prices.pct_change()
    return daily.rolling(window).std()


def short_reversal(prices: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """Short-term reversal: recent winners tend to give back. Returns last-month
    return; combined with a negative sign downstream."""
    return prices / prices.shift(window) - 1.0


def zscore_cross_section(factor: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize each row (date) across stocks: subtract the cross-sectional mean,
    divide by the cross-sectional std. Makes factors comparable and combinable.
    """
    mean = factor.mean(axis=1)
    std = factor.std(axis=1)
    return factor.sub(mean, axis=0).div(std, axis=0)


def combine_factors(factor_scores: dict[str, pd.DataFrame], weights: dict[str, float]) -> pd.DataFrame:
    """
    Combine standardized factor scores into a single composite alpha score with
    the given (signed) weights. Negative weights apply the desired tilt
    (e.g., low-volatility -> negative weight on volatility).
    """
    composite = None
    for name, score in factor_scores.items():
        w = weights.get(name, 0.0)
        term = score * w
        composite = term if composite is None else composite.add(term, fill_value=0.0)
    return composite

"""
evaluation.py
=============
Tools to judge whether a factor actually predicts returns.

  * information_coefficient - cross-sectional rank correlation between the factor
    score on date t and the forward return to t+horizon. The standard measure of
    factor predictive power.

  * quantile_portfolios - sort stocks into quantiles by factor score each period
    and track the forward return of each bucket. A monotonic spread (top > bottom)
    is evidence the factor works.

  * long_short_return - return of a portfolio long the top quantile and short the
    bottom quantile.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def forward_returns(prices: pd.DataFrame, horizon: int = 21) -> pd.DataFrame:
    """Forward return from t to t+horizon for each stock."""
    return prices.shift(-horizon) / prices - 1.0


def information_coefficient(score: pd.DataFrame, fwd_ret: pd.DataFrame) -> pd.Series:
    """
    Per-date Spearman rank correlation between factor score and forward return.
    Returns a time series of ICs; its mean and IR (mean/std) summarize the
    factor's strength.
    """
    common_idx = score.index.intersection(fwd_ret.index)
    ics = {}
    for date in common_idx:
        s = score.loc[date]
        r = fwd_ret.loc[date]
        pair = pd.concat([s, r], axis=1).dropna()
        if len(pair) >= 5:
            ics[date] = pair.iloc[:, 0].corr(pair.iloc[:, 1], method="spearman")
    return pd.Series(ics).dropna()


def quantile_portfolios(score: pd.DataFrame, fwd_ret: pd.DataFrame, n_quantiles: int = 5) -> pd.DataFrame:
    """
    Each date, bucket stocks into `n_quantiles` by score; record the equal-weight
    mean forward return of each bucket. Returns a DataFrame (dates x quantiles).
    """
    common_idx = score.index.intersection(fwd_ret.index)
    rows = {}
    for date in common_idx:
        s = score.loc[date].dropna()
        r = fwd_ret.loc[date]
        if len(s) < n_quantiles:
            continue
        ranks = s.rank(method="first")
        buckets = pd.qcut(ranks, n_quantiles, labels=False, duplicates="drop")
        bucket_ret = {}
        for q in range(n_quantiles):
            members = s.index[buckets == q]
            vals = r.reindex(members).dropna()
            if len(vals):
                bucket_ret[f"Q{q+1}"] = vals.mean()
        if bucket_ret:
            rows[date] = bucket_ret
    return pd.DataFrame(rows).T.sort_index()


def long_short_return(quantile_df: pd.DataFrame) -> pd.Series:
    """Top-minus-bottom quantile return series."""
    cols = list(quantile_df.columns)
    if len(cols) < 2:
        return pd.Series(dtype=float)
    return (quantile_df[cols[-1]] - quantile_df[cols[0]]).dropna()


def summarize_ic(ic: pd.Series) -> dict:
    """Headline IC statistics."""
    if len(ic) == 0:
        return {"Mean IC": 0.0, "IC IR": 0.0, "Hit Rate": 0.0}
    mean_ic = float(ic.mean())
    ic_ir = float(ic.mean() / ic.std()) if ic.std() else 0.0
    hit = float((ic > 0).mean())
    return {"Mean IC": mean_ic, "IC IR": ic_ir, "Hit Rate": hit}

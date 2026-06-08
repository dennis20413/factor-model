"""
test_factor_model.py
====================
Validates factor standardization and that the evaluation tools detect a factor
known to carry signal in the synthetic universe.

Run:  python tests/test_factor_model.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np

from data_loader import synthetic_universe
from factors import momentum, zscore_cross_section
from evaluation import forward_returns, information_coefficient, quantile_portfolios, long_short_return


def test_zscore_is_standardized():
    """Cross-sectional z-scores should have ~0 mean and ~1 std each date."""
    prices = synthetic_universe(seed=33)
    z = zscore_cross_section(momentum(prices)).dropna(how="all")
    row = z.dropna(axis=1).iloc[-1]
    assert abs(row.mean()) < 1e-6
    assert abs(row.std() - 1.0) < 0.05


def test_momentum_has_positive_ic():
    """In the synthetic universe momentum predicts returns -> positive mean IC."""
    prices = synthetic_universe(seed=33, momentum_strength=0.20)
    score = zscore_cross_section(momentum(prices))
    fwd = forward_returns(prices, horizon=21)
    ic = information_coefficient(score, fwd)
    assert ic.mean() > 0.0


def test_quantile_spread_monotonic_ish():
    """Top quantile should outperform bottom quantile on average."""
    prices = synthetic_universe(seed=33, momentum_strength=0.20)
    score = zscore_cross_section(momentum(prices))
    fwd = forward_returns(prices, horizon=21)
    qp = quantile_portfolios(score, fwd, n_quantiles=5)
    ls = long_short_return(qp)
    assert ls.mean() > 0.0


if __name__ == "__main__":
    test_zscore_is_standardized()
    test_momentum_has_positive_ic()
    test_quantile_spread_monotonic_ish()
    print("All tests passed - factors standardized and signal detected.")

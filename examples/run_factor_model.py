"""
run_factor_model.py
===================
Build factors on a stock universe, evaluate predictive power (IC), inspect
quantile-portfolio spreads, and report a long-short factor return.

Usage:
    python run_factor_model.py                          # synthetic universe
    python run_factor_model.py --tickers AAPL MSFT ... --start 2019-01-01 --end 2024-12-31
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pandas as pd

from data_loader import load_universe, synthetic_universe
from factors import momentum, volatility, short_reversal, zscore_cross_section, combine_factors
from evaluation import (
    forward_returns, information_coefficient, quantile_portfolios,
    long_short_return, summarize_ic,
)


def main() -> None:
    p = argparse.ArgumentParser(description="Multi-factor stock model.")
    p.add_argument("--tickers", nargs="+", help="Universe tickers (requires yfinance).")
    p.add_argument("--start", default="2019-01-01")
    p.add_argument("--end", default="2024-12-31")
    p.add_argument("--horizon", type=int, default=21, help="Forward-return horizon (days).")
    p.add_argument("--quantiles", type=int, default=5)
    args = p.parse_args()

    if args.tickers:
        prices = load_universe(args.tickers, args.start, args.end)
    else:
        prices = synthetic_universe()

    # Build and standardize factors.
    raw_factors = {
        "Momentum": momentum(prices),
        "Volatility": volatility(prices),
        "Reversal": short_reversal(prices),
    }
    scores = {name: zscore_cross_section(f) for name, f in raw_factors.items()}

    fwd = forward_returns(prices, horizon=args.horizon)

    print(f"\nMulti-factor model — {prices.shape[1]} stocks, {prices.shape[0]} days, "
          f"{args.horizon}-day horizon\n")

    # Per-factor IC summary.
    print("Single-factor predictive power (Information Coefficient):")
    print(f"  {'Factor':<12}{'Mean IC':>10}{'IC IR':>10}{'Hit Rate':>10}")
    for name, score in scores.items():
        ic = information_coefficient(score, fwd)
        stats = summarize_ic(ic)
        print(f"  {name:<12}{stats['Mean IC']:>10.3f}{stats['IC IR']:>10.2f}"
              f"{stats['Hit Rate']:>9.0%}")

    # Composite alpha: long momentum, short (penalize) volatility, mild reversal.
    weights = {"Momentum": 1.0, "Volatility": -0.5, "Reversal": 0.3}
    composite = combine_factors(scores, weights)
    comp_ic = information_coefficient(composite, fwd)
    comp_stats = summarize_ic(comp_ic)
    print(f"\nComposite alpha  (weights {weights}):")
    print(f"  Mean IC {comp_stats['Mean IC']:.3f}  |  IC IR {comp_stats['IC IR']:.2f}"
          f"  |  Hit Rate {comp_stats['Hit Rate']:.0%}")

    # Quantile-portfolio spread on the composite.
    qp = quantile_portfolios(composite, fwd, n_quantiles=args.quantiles)
    ls = long_short_return(qp)
    print(f"\nComposite quantile mean forward returns (per {args.horizon}d):")
    print((qp.mean() * 100).round(2).to_string())
    if len(ls):
        ann = (1 + ls.mean()) ** (252 / args.horizon) - 1
        print(f"\nLong-short (top minus bottom) mean: {ls.mean()*100:.2f}% per period "
              f"(~{ann*100:.1f}% annualized, gross)")

    print("\nNote: illustrative; IC and spreads are in-sample and gross of costs.")


if __name__ == "__main__":
    main()

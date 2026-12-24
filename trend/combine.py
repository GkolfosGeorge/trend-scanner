"""Two-leg portfolios with monthly rebalancing (C1 = MR + Trend, C0 = MR + SPY)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def combine(a: pd.Series, b: pd.Series, weight_a: float = 0.5) -> pd.Series:
    """Weights are restored at the start of every month; only common months are used."""
    both = pd.concat([a, b], axis=1, join="inner").dropna()
    return weight_a * both.iloc[:, 0] + (1 - weight_a) * both.iloc[:, 1]


def sharpe_diff_ci(a: pd.Series, b: pd.Series, block: int = 6, n_boot: int = 5000,
                   seed: int = 0) -> tuple[float, float]:
    """95% circular block bootstrap interval of Sharpe(a) - Sharpe(b), paired months."""
    both = pd.concat([a, b], axis=1, join="inner").dropna().to_numpy()
    n = len(both)
    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n, size=(n_boot, int(np.ceil(n / block))))
    idx = ((starts[:, :, None] + np.arange(block)) % n).reshape(n_boot, -1)[:, :n]
    x, y = both[:, 0][idx], both[:, 1][idx]

    def sharpes(m):
        return m.mean(axis=1) / m.std(axis=1, ddof=1) * np.sqrt(12)

    lo, hi = np.percentile(sharpes(x) - sharpes(y), [2.5, 97.5])
    return float(lo), float(hi)

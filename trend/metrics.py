"""
Performance metrics, always from an equity curve (never from trades x sqrt(n)).

Sharpe, max drawdown and calendar CAGR follow backtest_metrics.py
compute_standard_metrics(), and the Deflated Sharpe follows experiments/dsr.py,
both of the MR repo at commit cddc503.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy.stats import norm

EULER_GAMMA = 0.5772156649015329


def monthly_returns(equity: pd.Series, points: pd.DatetimeIndex) -> pd.Series:
    """Returns between consecutive points (the MR review dates), labelled by the END point."""
    pts = points[(points >= equity.index[0]) & (points <= equity.index[-1])]
    values = equity.reindex(equity.index.union(pts)).ffill().loc[pts]
    return values.pct_change().dropna()


def sharpe(returns: pd.Series, periods: int = 12) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 2 or r.std() <= 0:
        return 0.0
    return float(r.mean() / r.std() * np.sqrt(periods))


def max_drawdown(returns: pd.Series) -> float:
    """Percent, negative. The curve starts at 1 before the first return."""
    curve = np.concatenate([[1.0], np.cumprod(1 + np.asarray(returns, dtype=float))])
    return float((curve / np.maximum.accumulate(curve) - 1).min() * 100)


def curve_drawdown(equity: pd.Series) -> float:
    return float((equity / equity.cummax() - 1).min() * 100)


def annual_return(returns: pd.Series) -> float:
    start = returns.index[0] - pd.offsets.MonthBegin(1)
    years = (returns.index[-1] - start).days / 365.25
    return float(((1 + returns).prod() ** (1 / years) - 1) * 100)


def summary(returns: pd.Series) -> dict:
    return {"annual_return": annual_return(returns), "sharpe": sharpe(returns),
            "max_drawdown": max_drawdown(returns), "months": int(len(returns))}


def monthly_moments(returns) -> tuple[float, float, float, int]:
    """(monthly Sharpe, skew, raw kurtosis, T)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    z = (r - r.mean()) / r.std(ddof=0)
    return r.mean() / r.std(ddof=1), float((z ** 3).mean()), float((z ** 4).mean()), len(r)


def deflated_sharpe(returns, n_trials: int, var_sr: float) -> float:
    """Probability that the true Sharpe is > 0 after n_trials (Bailey & Lopez de Prado)."""
    sr, skew, kurt, n = monthly_moments(returns)
    g = EULER_GAMMA
    sr0 = 0.0 if n_trials < 2 else math.sqrt(var_sr) * (
        (1 - g) * norm.ppf(1 - 1.0 / n_trials) + g * norm.ppf(1 - 1.0 / (n_trials * math.e)))
    denom = 1 - skew * sr + (kurt - 1) / 4.0 * sr ** 2
    if denom <= 0:
        return float("nan")
    return float(norm.cdf((sr - sr0) * math.sqrt(n - 1) / math.sqrt(denom)))

import numpy as np
import pandas as pd
import pytest

from trend.combine import combine, sharpe_diff_ci
from trend.metrics import deflated_sharpe, max_drawdown, monthly_returns, sharpe


def test_sharpe_comes_from_the_equity_curve():
    days = pd.bdate_range("2020-01-01", "2020-04-30")
    eq = pd.Series(np.linspace(100, 130, len(days)), days)
    points = pd.DatetimeIndex(["2020-01-02", "2020-02-03", "2020-03-02", "2020-04-01"])
    r = monthly_returns(eq, points)
    assert list(r.index) == list(points[1:])
    assert r.iloc[0] == pytest.approx(eq["2020-02-03"] / eq["2020-01-02"] - 1)
    assert sharpe(r) == pytest.approx(r.mean() / r.std() * np.sqrt(12))


def test_max_drawdown_counts_the_first_loss():
    assert max_drawdown(pd.Series([-0.10, 0.05])) == pytest.approx(-10.0)


def test_combine_rebalances_monthly_on_common_months():
    idx = pd.date_range("2020-01-01", periods=3, freq="MS")
    a = pd.Series([0.10, 0.0, 0.02], idx)
    b = pd.Series([0.0, 0.20], idx[:2])
    assert combine(a, b).tolist() == pytest.approx([0.05, 0.10])


def test_bootstrap_is_seeded_and_dsr_falls_with_more_trials():
    rng = np.random.default_rng(0)
    idx = pd.date_range("2015-01-01", periods=120, freq="MS")
    a, b = pd.Series(rng.normal(0.01, 0.04, 120), idx), pd.Series(rng.normal(0.008, 0.04, 120), idx)
    assert sharpe_diff_ci(a, b) == sharpe_diff_ci(a, b)
    lo, hi = sharpe_diff_ci(a, b)
    assert lo < sharpe(a) - sharpe(b) < hi
    assert deflated_sharpe(a, 100, 0.01) < deflated_sharpe(a, 6, 0.01) < deflated_sharpe(a, 1, 0.01)

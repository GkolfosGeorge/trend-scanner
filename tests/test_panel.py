"""Panel properties on small synthetic data (no MR repo needed)."""
from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest

from config_locked import CONFIG, ScoreConfig
from trend.panel import build_panel


def synthetic(n=420, names=8, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2018-01-01", periods=n)
    cols = [f"T{i}" for i in range(names)]
    drift = np.linspace(-0.001, 0.003, names)
    close = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(drift, 0.02, (n, names)), axis=0)), idx, cols)
    spread = close * rng.uniform(0.001, 0.03, (n, names))
    prices = {"Open": close.shift().fillna(close), "Close": close,
              "High": close + spread, "Low": close - spread,
              "Volume": pd.DataFrame(rng.lognormal(14, 0.6, (n, names)), idx, cols)}
    prices["High"] = np.maximum(prices["High"], prices["Open"])
    prices["Low"] = np.minimum(prices["Low"], prices["Open"])
    return prices, pd.DataFrame(True, idx, cols)


CHANGED = {
    "w_structure": 0.5, "w_momentum": 0.5, "w_rs": 0.5, "w_health": 0.5, "w_confirmation": 0.5,
    "sma_fast": 30, "sma_mid": 100, "sma_slow": 120, "slope_lookback_days": 60,
    "min_above_low_pct": 0.45, "max_below_high_pct": 0.12, "lookback_52w": 120,
    "mom_window_fast": 5, "mom_window_mid": 40, "mom_window_slow": 100,
    "rs_windows": (20, 40, 60, 80), "rs_weights": (0.1, 0.1, 0.1, 0.7),
    "atr_period": 5, "atr_pct_lookback": 60, "rsi_period": 5, "rsi_overbought_level": 55.0,
    "rsi_persistence_lookback": 2, "volume_surge": 1.1, "volume_period": 5,
}


@pytest.fixture(scope="module")
def base():
    prices, members = synthetic()
    return prices, members, build_panel(prices, members)


@pytest.mark.parametrize("name", [f.name for f in fields(ScoreConfig)])
def test_every_score_parameter_has_an_effect(base, name):
    prices, members, before = base
    after = build_panel(prices, members, replace(CONFIG.score, **{name: CHANGED[name]}))
    assert not before["score"].equals(after["score"]), f"{name} does not change the score"


def test_future_poisoning(base):
    prices, members, before = base
    cut = prices["Close"].index[330]
    rng = np.random.default_rng(7)
    poisoned = {}
    for f, df in prices.items():
        p = df.copy()
        p.loc[p.index > cut] = rng.uniform(1, 1000, p.loc[p.index > cut].shape)
        poisoned[f] = p
    after = build_panel(poisoned, members)
    for name in before.fields:
        pd.testing.assert_frame_equal(before[name].loc[:cut], after[name].loc[:cut], obj=name)
    assert not before["score"].loc[cut:].equals(after["score"].loc[cut:])   # negative control


def test_rs_rank_uses_only_members(base):
    prices, members, _ = base
    out = members.copy()
    out["T7"] = False
    panel = build_panel(prices, out)
    assert panel["rs_pct"]["T7"].isna().all()
    assert panel["rs_pct"].iloc[-1].max() == 99.0

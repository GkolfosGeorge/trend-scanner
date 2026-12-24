import numpy as np
import pandas as pd

from trend.market_state import market_state, state_before


def _series(values):
    return pd.Series(values, index=pd.bdate_range("2020-01-01", periods=len(values)), dtype=float)


def test_direction_and_participation():
    spy = _series(np.linspace(100, 200, 260))
    for rsp_drift, label in [(0.5, "NARROW"), (1.0, "MIXED"), (1.5, "BROAD")]:
        rsp = spy.copy()
        rsp.iloc[-1] = rsp.iloc[-61] * (spy.iloc[-1] / spy.iloc[-61] + {0.5: -0.04, 1.0: -0.01, 1.5: 0.01}[rsp_drift])
        last = market_state(spy, rsp).iloc[-1]
        assert last["direction"] == "UP" and last["participation"] == label


def test_down_and_warmup():
    spy = _series(np.linspace(200, 100, 260))
    s = market_state(spy, spy)
    assert s["direction"].iloc[-1] == "DOWN"
    assert pd.isna(s["direction"].iloc[198]) and pd.isna(s["participation"].iloc[59])


def test_state_before_excludes_the_day_itself():
    spy = _series(np.linspace(100, 200, 260))
    s = market_state(spy, spy)
    day = s.index[-1]
    assert state_before(s, day).name == s.index[-2]

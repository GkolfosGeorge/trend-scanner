"""Universe expansion: membership, no holdout, t02 unchanged, and (only if the data
gate lets an index through) no look-ahead in the NEW runs."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from config_locked import BACKTEST_START, DATA_END
from trend import data
from trend.engine import run_backtest
from trend.panel import build_panel
from trend.selection import strategy_features
from universe import universes
from universe.membership import on_date, yf_name
from universe.panel_data import index_mask, new_prices, sp500_mask
from universe.prices import membership
from universe.run import check_members

GRID = Path(os.environ.get("T02_TRADES", data.ROOT.parent / "trend_scanner" / "experiments" /
                           "output" / "grid" / "t02" / "trades.csv"))
T = pd.Timestamp("2021-06-30")
needs_new = pytest.mark.skipif(not universes.passed_indexes(),
                               reason="data gate failed: no backtest on NEW is allowed")


def test_quarter_end_counts_and_known_event():
    m = membership()
    for q in pd.date_range("2015-03-31", DATA_END, freq="QE"):
        assert 390 <= len(on_date(m[m["index"] == "SP400"], q)) <= 410, q
        assert 98 <= len(on_date(m[m["index"] == "NDX"], q)) <= 110, q
    smci = m[(m["index"] == "SP400") & (m.ticker == "SMCI")]
    assert smci.date_removed.tolist() == [pd.Timestamp("2024-03-18")]


def test_members_are_never_in_the_sp500():
    prices = new_prices()
    dates, tickers = prices["Close"].index, prices["Close"].columns
    members = index_mask("SP400", dates, tickers) | index_mask("NDX", dates, tickers)
    assert members.to_numpy().any()
    assert not (members & sp500_mask(dates, tickers)).to_numpy().any()


def test_ticker_cleaning():
    assert yf_name("BRK.B") == "BRK-B"
    assert yf_name("VSCO (now VSXY)[121]") == "VSCO"
    m = membership()
    assert not {"True", "False"} & set(m.ticker)


def test_base_reproduces_phase_2_t02():
    old = pd.read_csv(GRID, parse_dates=["entry_date", "exit_date"])
    new = universes.run("BASE", [], start=BACKTEST_START).trades
    new = new.reset_index(drop=True)
    for c in ("entry_date", "exit_date"):               # same dates, different time units
        old[c], new[c] = old[c].dt.as_unit("ns"), new[c].dt.as_unit("ns")
    pd.testing.assert_frame_equal(new, old, check_dtype=False, rtol=1e-9)


def test_dates_after_data_end_are_refused():
    prices = new_prices()
    assert prices["Close"].index.max() <= pd.Timestamp(DATA_END)
    assert membership().date_added.max() <= pd.Timestamp(DATA_END)
    with pytest.raises(ValueError):
        run_backtest(prices, None, None, None, None, "S1", "X2", end="2025-08-01")
    with pytest.raises(ValueError):
        data.truncate(prices["Close"], "2025-08-01")


def small_new():
    prices, members = universes.inputs("NEW", tuple(universes.passed_indexes()))
    cols = sorted(prices["Close"].columns)[::5]
    return {f: v[cols] for f, v in prices.items()}, members[cols]


def t02(prices, members):
    return run_backtest(prices, members, build_panel(prices, members), strategy_features(prices),
                        universes.spy_close(), universes.SELECTION, universes.EXIT, start=universes.START)


@needs_new
def test_future_prices_change_nothing_before_them():
    prices, members = small_new()
    res = t02(prices, members)
    rng = np.random.default_rng(1)
    changed = {}
    for f, v in prices.items():
        v = v.copy()
        after = v.index > T
        v.loc[after] = v.loc[after] * rng.uniform(0.5, 1.5, size=v.loc[after].shape)
        changed[f] = v
    other = t02(changed, members)
    a, b = res.fills[res.fills.date <= T], other.fills[other.fills.date <= T]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))
    check_members(res, members)

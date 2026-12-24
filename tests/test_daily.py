"""The morning report on synthetic data dated after the research period."""
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from tests.test_engine_properties import BASE, make_world
from trend.daily import build, is_review_session, last_complete_session, render, write_once
from trend.engine import run_backtest
from trend.panel import build_panel
from trend.selection import strategy_features


@pytest.fixture(scope="module")
def world():
    """The usual synthetic world, moved so that it ends on a Monday in 2028."""
    prices, members, spy = make_world()
    days = pd.bdate_range(end="2028-03-06", periods=len(spy))
    prices = {f: v.set_axis(days) for f, v in prices.items()}
    return prices, members.set_axis(days), spy.set_axis(days)


def report(world, start, cut=None):
    prices, members, spy = world
    if cut:
        prices = {f: v.iloc[:cut] for f, v in prices.items()}
        members, spy = members.iloc[:cut], spy.iloc[:cut]
    return build(prices, members, spy, spy, pd.Timestamp(start), BASE)


def test_paper_trades_and_render(world):
    out = report(world, "2027-01-04")
    assert out["paper"]["positions"] or out["paper"]["closed"]
    out["review_next"] = True
    market, hype = render(out)
    assert "ΕΙΔΟΣ ΑΓΟΡΑΣ" in market and "HYPE ALERTS" in hype and "Εικονικό" in hype


def test_a_later_day_does_not_change_earlier_paper_trades(world):
    """Includes a cut on a Monday: the engine must not treat it as the review day."""
    n = len(world[2])
    full = report(world, "2027-01-04")["paper"]
    for cut in (n - 5, n - 4, n - 1):
        part = report(world, "2027-01-04", cut)["paper"]
        last = str(world[2].index[cut - 1].date())
        done = [t for t in full["closed"] if t["exit"] <= last]
        assert part["closed"] == done
    monday = report(world, "2027-01-04")["paper"]
    assert not monday["bought"]          # the last day is a Monday


def test_forward_cannot_open_the_holdout(world):
    prices, members, spy = world
    with pytest.raises(ValueError):
        run_backtest(prices, members, build_panel(prices, members), strategy_features(prices, BASE), spy,
                     "S1", "X2", start="2025-07-01", end="2026-01-01", forward=True)


def test_review_session_and_last_close():
    days = pd.bdate_range("2028-02-01", "2028-03-06")
    assert is_review_session(days)                      # Monday -> Tuesday is the review
    assert not is_review_session(days[:-1])             # Friday -> Monday is not
    ny = ZoneInfo("America/New_York")
    assert last_complete_session(datetime(2028, 3, 7, 10, 0, tzinfo=ny)) == pd.Timestamp("2028-03-06")


def test_a_day_is_written_once(tmp_path):
    assert write_once(tmp_path, {"as_of": "2028-01-03"})
    assert not write_once(tmp_path, {"as_of": "2028-01-03"})

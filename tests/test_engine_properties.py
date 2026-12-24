"""Invariants, look-ahead and config sensitivity on synthetic data, full pipeline."""
from dataclasses import fields, replace

import numpy as np
import pandas as pd
import pytest

from config_locked import CONFIG
from tests.test_panel import synthetic
from trend.engine import review_days, run_backtest
from trend.market_state import market_state
from trend.panel import Panel, build_panel
from trend.selection import candidates, strategy_features

# tighter universe limits than the locked ones, so that they bind on 30 synthetic names
BASE = replace(CONFIG,
               universe=replace(CONFIG.universe, min_avg_volume=1_200_000.0),
               selection=replace(CONFIG.selection, s3_top_dollar_volume=15))
COMBOS = [(s, x) for s in ("S1", "S2", "S3") for x in ("X1", "X2")]


def make_world(seed=3):
    prices, members = synthetic(n=800, names=30, seed=seed)
    idx = prices["Close"].index
    t = np.arange(len(idx))
    spy = pd.Series(100 * np.exp(0.0004 * t + 0.08 * np.sin(t / 45)), idx)
    return prices, members, spy


def simulate(world, selection, exit_method, cfg=BASE, leak=0):
    prices, members, spy = world
    panel = build_panel(prices, members, cfg.score)
    feats = strategy_features(prices, cfg)
    if leak:                                 # negative control: read `leak` days ahead
        panel = Panel({k: v.shift(-leak) for k, v in panel.fields.items()})
    return run_backtest(prices, members, panel, feats, spy, selection, exit_method, cfg=cfg)


@pytest.fixture(scope="module")
def world():
    return make_world()


@pytest.fixture(scope="module", params=COMBOS, ids=["-".join(c) for c in COMBOS])
def combo(request, world):
    return request.param, simulate(world, *request.param)


def test_trades_happen(combo):
    assert len(combo[1].trades) > 10


def test_every_fill_inside_the_days_range(world, combo):
    prices = world[0]
    for f in combo[1].fills.itertuples():
        low, high = prices["Low"].at[f.date, f.ticker], prices["High"].at[f.date, f.ticker]
        assert low - 1e-9 <= f.raw_price <= high + 1e-9, f


def test_cash_equity_and_slots(world, combo):
    res = combo[1]
    eq = res.equity
    assert (eq.cash >= -1e-6).all()
    assert np.allclose(eq.equity, eq.cash + eq.positions_value)
    assert eq.n_positions.max() <= 10
    # positions_value rebuilt independently from the fills
    close = world[0]["Close"]
    qty = (res.fills.assign(q=np.where(res.fills.side == "buy", res.fills.shares, -res.fills.shares))
           .pivot_table(index="date", columns="ticker", values="q", aggfunc="sum")
           .reindex(eq.index).fillna(0).cumsum())
    value = (qty * close.ffill().loc[eq.index, qty.columns]).sum(axis=1)
    assert np.allclose(value, eq.positions_value, atol=1e-6)


def test_stop_never_moves_down_and_atr_is_frozen(combo):
    res = combo[1]
    for _, g in res.stops.groupby(["ticker", "entry_date"]):
        assert (np.diff(g.stop.to_numpy()) >= -1e-9).all()
        if combo[0][1] == "X2":
            assert g.stop.nunique() == 1


@pytest.mark.parametrize("cut", [350, 500, 650])
@pytest.mark.parametrize("selection,exit_method", [("S1", "X1"), ("S3", "X2")])
def test_future_poisoning(world, cut, selection, exit_method):
    prices, members, spy = world
    day = prices["Close"].index[cut]
    rng = np.random.default_rng(cut)

    def poison(frame, mask):
        out = frame.copy()
        out.loc[mask] = rng.uniform(1, 1000, out.loc[mask].shape)
        return out

    after = prices["Close"].index > day
    dirty = ({f: poison(df, after) for f, df in prices.items()}, members, poison(spy, after))
    clean_res, dirty_res = simulate(world, selection, exit_method), simulate(dirty, selection, exit_method)
    for name in ("fills", "stops"):
        a, b = getattr(clean_res, name), getattr(dirty_res, name)
        pd.testing.assert_frame_equal(a[a.date <= day].reset_index(drop=True),
                                      b[b.date <= day].reset_index(drop=True), obj=name)


def test_buys_do_not_depend_on_the_same_days_close(world):
    """Poison everything from day T except the Open of T: the Open-time decisions of T are unchanged."""
    prices, members, spy = world
    base = simulate(world, "S1", "X1")
    buy_days = sorted(set(base.fills[base.fills.side == "buy"].date))
    day = buy_days[len(buy_days) // 2]
    rng = np.random.default_rng(1)
    dirty = {f: df.copy() for f, df in prices.items()}
    for f, df in dirty.items():
        mask = df.index > day if f == "Open" else df.index >= day
        df.loc[mask] = rng.uniform(1, 1000, df.loc[mask].shape)
    res = simulate((dirty, members, spy), "S1", "X1")

    def buys(r):
        return r.fills[(r.fills.date == day) & (r.fills.side == "buy")].reset_index(drop=True)

    pd.testing.assert_frame_equal(buys(base), buys(res))


def test_poisoning_negative_control(world):
    """A leaky engine input must be caught by the same comparison."""
    prices, members, spy = world
    buys = simulate(world, "S1", "X1", leak=10).fills.query("side == 'buy'")
    buy_days = sorted(set(buys.date))
    day = buy_days[len(buy_days) // 2]       # a day on which the leaky run does decide something
    rng = np.random.default_rng(5)
    dirty = {f: df.copy() for f, df in prices.items()}
    for df in dirty.values():
        df.loc[df.index > day] = rng.uniform(1, 1000, df.loc[df.index > day].shape)
    a = simulate(world, "S1", "X1", leak=10).fills
    b = simulate((dirty, members, spy), "S1", "X1", leak=10).fills
    assert not a[a.date <= day].reset_index(drop=True).equals(b[b.date <= day].reset_index(drop=True))


def test_review_days_follow_the_holiday_rule():
    cal = pd.DatetimeIndex(["2024-01-01", "2024-01-02", "2024-01-03",   # normal week: Tue
                            "2024-01-08", "2024-01-10",                 # Tue closed: Wed
                            "2024-01-15"])                              # only Mon left
    assert sorted(review_days(cal, 1)) == list(pd.DatetimeIndex(["2024-01-02", "2024-01-10", "2024-01-15"]))


def test_ties_are_alphabetical(world):
    day = world[0]["Close"].index[400]
    names = world[0]["Close"].columns
    panel = Panel({"score": pd.DataFrame(8.0, [day], names), "close": pd.DataFrame(1.0, [day], names),
                   "n_days": pd.DataFrame(300, [day], names)})
    feats = {"avg_volume": pd.DataFrame(2e6, [day], names)}
    got = candidates("S1", panel, feats, day, pd.Series(True, names), BASE)
    assert got == sorted(names)


def test_missing_long_average_is_not_counted_as_down(world):
    spy = world[2]
    assert market_state(spy, spy)["direction"].iloc[:199].isna().all()


def test_recent_listing_gets_a_score_after_a_year():
    prices, members = synthetic()
    for df in prices.values():
        df.iloc[:100, 0] = np.nan
    score = build_panel(prices, members)["score"]["T0"]
    assert score.iloc[:100 + 251].isna().all() and score.iloc[100 + 251:].notna().all()


# ── every locked parameter has an effect ──────────────────────────────────────

CHANGES = {
    "universe": {"min_history_days": 500, "avg_volume_days": 3, "min_avg_volume": 2_000_000.0},
    "selection": {"s1_min_score": 7.8, "s2_min_rs_percentile": 90.0, "s2_above_low_mult": 2.0,
                  "s2_below_high_mult": 0.98, "s2_slope_days": 200, "s3_top_dollar_volume": 6,
                  "s3_dollar_volume_days": 3},
    "exits": {"atr_period": 3, "initial_stop_atr": 1.0, "chandelier_atr": 2.0, "structural_sma": 30},
    "portfolio": {"n_positions": 4, "initial_capital": 1_000.0, "review_weekday": 3,
                  "slippage_bps": 50.0, "commission_per_share": 0.5, "commission_min": 5.0,
                  "commission_max_pct": 0.0001, "cash_return": 0.05},
}
USED_BY = {"s1_min_score": ("S1", "X1"), "s3_top_dollar_volume": ("S3", "X1"),
           "s3_dollar_volume_days": ("S3", "X1"), "structural_sma": ("S1", "X2"),
           "chandelier_atr": ("S1", "X1")}
PARAMS = [(group, f.name) for group in CHANGES for f in fields(getattr(CONFIG, group))]


@pytest.mark.parametrize("group,name", PARAMS, ids=[n for _, n in PARAMS])
def test_every_parameter_has_an_effect(world, group, name):
    method = USED_BY.get(name, ("S2", "X1") if name.startswith("s2_") else ("S1", "X1"))
    changed = replace(BASE, **{group: replace(getattr(BASE, group), **{name: CHANGES[group][name]})})
    a = simulate(world, *method).equity.equity
    b = simulate(world, *method, cfg=changed).equity.equity
    assert not a.equals(b), f"{name} has no effect"


def test_market_parameters(world):
    spy = world[2]
    rsp = spy * (1 + 0.05 * np.sin(np.arange(len(spy)) / 20))
    base = market_state(spy, rsp)
    for name, value in [("trend_sma", 100), ("participation_days", 30),
                        ("narrow_below", -0.01), ("broad_above", 0.02)]:
        other = market_state(spy, rsp, replace(CONFIG.market, **{name: value}))
        assert not base.equals(other), name

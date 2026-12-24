"""
Hand-computed example: 3 stocks, 30 sessions, 2 positions, capital 10,000, no costs.
Calendar 2012-01-02 (Mon) .. 2012-02-10. Reviews on Tuesdays. Every bar is
O=C=100, H=101, L=99 unless listed. ATR = 2, so the initial stop is entry - 6 = 94
and the chandelier level is highest close - 8. Scores: A 8 (5 from Jan 9), B 7, C 7.

Jan 03  buy A and B (score at Jan 02): 10,000/2 = 5,000 each -> 50 shares each, cash 0
Jan 04  A closes 110 -> from Jan 05 its stop is 110 - 8 = 102
Jan 05  A: O 109, L 105: above the stop
Jan 06  A: O 103, L 101 <= 102 -> sold at 102            cash 5,100    pnl +100
Jan 09  B opens at 90, below its stop 94 -> sold at 90    cash 9,600    pnl -500
Jan 10  review: equity(t-1) 9,600 -> 4,800 each. A's score is now 5.
        B and C tie at 7 -> both bought: 48 shares each, cash 0
Jan 16  C closes 120 -> from Jan 17 its stop is 120 - 8 = 112
Jan 24  review day, no cash. C: O 115, L 111 <= 112 -> sold at 112      cash 5,376   pnl +576
Jan 31  SPY was below its SMA200 on Jan 30 -> no new entries
Feb 10  B still open at 100: equity 5,376 + 4,800 = 10,176  (= 10,000 + 100 - 500 + 576 + 0)
"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from config_locked import CONFIG
from trend.engine import run_backtest
from trend.panel import Panel

DAYS = pd.bdate_range("2012-01-02", periods=30)
NAMES = ["A", "B", "C"]
NO_COSTS = replace(CONFIG, portfolio=replace(CONFIG.portfolio, n_positions=2, slippage_bps=0.0,
                                             commission_per_share=0.0, commission_min=0.0))


def table(value):
    return pd.DataFrame(float(value), DAYS, NAMES)


def example():
    prices = {"Open": table(100), "High": table(101), "Low": table(99), "Close": table(100),
              "Volume": table(1e6)}

    def bar(day, ticker, o, h, l, c):
        for f, v in zip(("Open", "High", "Low", "Close"), (o, h, l, c)):
            prices[f].at[pd.Timestamp(day), ticker] = v

    bar("2012-01-04", "A", 100, 111, 99, 110)
    bar("2012-01-05", "A", 109, 110, 105, 106)
    bar("2012-01-06", "A", 103, 104, 101, 101)
    bar("2012-01-09", "B", 90, 91, 88, 89)
    bar("2012-01-16", "C", 100, 121, 99, 120)
    for day in DAYS[(DAYS > "2012-01-16") & (DAYS < "2012-01-24")]:
        bar(day, "C", 120, 121, 119, 120)
    bar("2012-01-24", "C", 115, 116, 111, 113)

    score = pd.DataFrame({"A": 8.0, "B": 7.0, "C": 7.0}, DAYS)
    score.loc["2012-01-09":, "A"] = 5.0
    panel = Panel({"score": score, "close": prices["Close"], "n_days": table(300)})
    feats = {"avg_volume": table(1e6), "exit_atr": table(2), "exit_sma": table(50),
             "dollar_volume": table(1e8), "sma_slow_prev": table(1)}

    spy_days = pd.bdate_range("2011-01-03", DAYS[-1])
    spy = pd.Series(np.linspace(100, 200, len(spy_days)), spy_days)
    spy.loc["2012-01-30":] = 50.0
    return prices, pd.DataFrame(True, DAYS, NAMES), panel, feats, spy


def run(exit_method="X1", cfg=NO_COSTS, edit=None):
    prices, members, panel, feats, spy = example()
    if edit:
        edit(prices, members, panel, feats)
    return run_backtest(prices, members, panel, feats, spy, "S1", exit_method, cfg=cfg)


def test_hand_example():
    res = run()
    got = [(t.ticker, t.entry_date, t.exit_date, t.entry_price, t.exit_price, t.shares, t.pnl,
            t.exit_reason) for t in res.trades.itertuples()]
    d = pd.Timestamp
    want = [
        ("A", d("2012-01-03"), d("2012-01-06"), 100, 102, 50, 100, "stop"),
        ("B", d("2012-01-03"), d("2012-01-09"), 100, 90, 50, -500, "stop_gap"),
        ("C", d("2012-01-10"), d("2012-01-24"), 100, 112, 48, 576, "stop"),
        ("B", d("2012-01-10"), pd.NaT, 100, 100, 48, 0, "open_at_end"),
    ]
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g[:2] == w[:2] and g[7] == w[7]
        assert (pd.isna(g[2]) and pd.isna(w[2])) or g[2] == w[2]
        assert g[3:7] == pytest.approx(w[3:7])
    assert res.equity["equity"].iloc[-1] == pytest.approx(10_176)


def test_structural_exit_at_open_only_on_review_day():
    def below(prices, members, panel, feats):
        feats["exit_sma"].loc["2012-01-03":, "A"] = 120.0   # close < SMA from then on

    res = run("X2", edit=below)
    first = res.trades[res.trades.ticker == "A"].iloc[0]
    # Jan 06 low 101 is above the frozen stop 94; next review is Jan 10, signal from Jan 09
    assert (first.exit_date, first.exit_reason, first.exit_price) == (pd.Timestamp("2012-01-10"), "below_sma", 100)


def test_signal_of_day_t_is_not_traded_on_day_t():
    def late(prices, members, panel, feats):
        panel["score"].loc[:, :] = 0.0
        panel["score"].loc["2012-01-10":, "A"] = 9.0

    res = run(edit=late)
    assert res.fills.iloc[0]["date"] == pd.Timestamp("2012-01-17")


def test_non_member_is_not_bought():
    def out(prices, members, panel, feats):
        members["A"] = False

    assert "A" not in set(run(edit=out).fills.ticker)


def test_size_is_equity_over_positions_not_cash_over_top_n():
    cfg = replace(NO_COSTS, portfolio=replace(NO_COSTS.portfolio, n_positions=5))

    def only_a(prices, members, panel, feats):
        members[["B", "C"]] = False
        panel["score"]["A"] = 8.0

    res = run(cfg=cfg, edit=only_a)
    buys = res.fills[res.fills.side == "buy"]
    assert len(buys) == 2
    equity = res.equity["equity"]
    second = buys.iloc[1]
    before = equity[equity.index < second.date].iloc[-1]
    assert second.shares * second.price == pytest.approx(before / 5)     # 20%, not 4%


def test_no_fixed_target():
    def rally(prices, members, panel, feats):
        ramp = np.linspace(100, 200, len(DAYS) - 1)
        for f, shift in (("Open", 0), ("Close", 0), ("High", 1), ("Low", -1)):
            prices[f].iloc[1:, 0] = ramp + shift

    a = run(edit=rally).trades.query("ticker == 'A'")
    assert list(a.exit_reason) == ["open_at_end"] and a.exit_price.iloc[0] == 200


def test_costs_are_applied():
    cfg = replace(NO_COSTS, portfolio=replace(CONFIG.portfolio, n_positions=2))
    res = run(cfg=cfg)
    buy = res.fills.iloc[0]
    assert buy.price == pytest.approx(100 * 1.0005) and buy.commission == pytest.approx(1.0)
    sell = res.fills[res.fills.side == "sell"].iloc[0]
    assert sell.price == pytest.approx(sell.raw_price * 0.9995)
    assert buy.shares * buy.price + buy.commission == pytest.approx(5_000)


def test_delisted_is_sold_at_last_close():
    def gone(prices, members, panel, feats):
        for f in prices:
            prices[f].loc["2012-01-19":, "B"] = np.nan

    last = run(edit=gone).trades.query("ticker == 'B'").iloc[-1]
    assert (last.exit_date, last.exit_reason, last.exit_price) == (pd.Timestamp("2012-01-18"), "delisted", 100)


def test_end_date_guard():
    prices, members, panel, feats, spy = example()
    with pytest.raises(ValueError):
        run_backtest(prices, members, panel, feats, spy, "S1", "X1", end="2025-08-01")

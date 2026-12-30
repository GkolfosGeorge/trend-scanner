"""Forward record on NEW: append-only, stopped stocks, S&P 500 excluded. No network."""
import hashlib

import numpy as np
import pandas as pd
import pytest

from universe import forward_new as F

DAYS = pd.bdate_range("2025-09-01", periods=420)
TICKERS = [f"T{i:02d}" for i in range(16)]
FIRST = 330                                             # position of the first run


def market() -> dict:
    rng = np.random.default_rng(5)
    names = TICKERS + ["BIG", "SPY", "RSP"]
    drift = np.r_[np.linspace(0.004, -0.001, len(TICKERS)), 0.003, 0.001, 0.001]
    step = drift + rng.normal(0, 0.012, (len(DAYS), len(names)))
    close = pd.DataFrame(50 * np.exp(np.cumsum(step, axis=0)), index=DAYS, columns=names)
    open_ = close.shift().fillna(close.iloc[0])
    return {"Open": open_, "High": np.maximum(open_, close) * 1.005, "Low": np.minimum(open_, close) * 0.995,
            "Close": close, "Volume": pd.DataFrame(2e6, index=DAYS, columns=names)}


SNAPSHOT = pd.DataFrame({"ticker": TICKERS + ["BIG"], "sp400": True, "ndx": False,
                         "sp500": [False] * len(TICKERS) + [True]})


def upto(data, i, drop=(), scale=1.0, stop_at=None):
    out = {f: v.iloc[: i + 1].copy() for f, v in data.items()}
    for f in out:
        for t in drop:
            out[f].loc[out[f].index > DAYS[stop_at], t] = np.nan
        if f != "Volume":
            out[f] *= scale
    return out


def run(log, data, days, **kw):
    reports = []
    for i in days:
        reports.append(F.step(log, upto(data, i, **kw), SNAPSHOT, {}))
    return reports


def digest(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob("*"))}


@pytest.fixture(scope="module")
def data():
    return market()


def test_first_day_trades_nothing_and_later_days_only_add(tmp_path, data):
    first = run(tmp_path, data, [FIRST])[0]
    assert first["start"] == str(DAYS[FIRST + 1].date()) and not first["positions"]
    before = digest(tmp_path / "prices")
    run(tmp_path, data, range(FIRST + 1, FIRST + 16))
    fills = pd.read_csv(tmp_path / "fills.csv")
    assert (fills.side == "buy").any()
    assert "BIG" not in set(fills.ticker)                       # in the S&P 500
    assert {k: v for k, v in digest(tmp_path / "prices").items() if k in before} == before
    head = (tmp_path / "equity.csv").read_bytes()
    run(tmp_path, data, range(FIRST + 16, FIRST + 20))
    assert (tmp_path / "equity.csv").read_bytes().startswith(head)
    assert run(tmp_path, data, [FIRST + 19])[0]["status"] == "already recorded"


def test_readjusted_history_changes_nothing_recorded(tmp_path, data):
    a, b = tmp_path / "a", tmp_path / "b"
    run(a, data, range(FIRST, FIRST + 20))
    run(b, data, range(FIRST, FIRST + 10))
    run(b, data, range(FIRST + 10, FIRST + 20), scale=0.5)       # e.g. a split after day 10
    x, y = pd.read_csv(a / "equity.csv"), pd.read_csv(b / "equity.csv")
    pd.testing.assert_frame_equal(x, y, rtol=1e-9)


def test_missed_days_give_the_same_fills_as_daily_runs(tmp_path, data):
    a, b = tmp_path / "a", tmp_path / "b"
    run(a, data, range(FIRST, FIRST + 20))
    run(b, data, [FIRST, FIRST + 19])
    cols = ["date", "ticker", "side", "raw_price", "shares"]
    pd.testing.assert_frame_equal(pd.read_csv(a / "fills.csv")[cols], pd.read_csv(b / "fills.csv")[cols],
                                  rtol=1e-9)


def test_a_stopped_stock_waits_then_closes_at_its_last_price(tmp_path, data):
    run(tmp_path, data, range(FIRST, FIRST + 10))
    held = pd.read_csv(tmp_path / "fills.csv").query("side == 'buy'").ticker.iloc[0]
    stop = FIRST + 9
    size = (tmp_path / "equity.csv").stat().st_size
    for i in range(stop + 1, stop + F.DEAD_AFTER):
        with pytest.raises(F.Waiting):
            run(tmp_path, data, [i], drop=[held], stop_at=stop)
    assert (tmp_path / "equity.csv").stat().st_size == size       # nothing written while waiting
    report = run(tmp_path, data, [stop + F.DEAD_AFTER], drop=[held], stop_at=stop)[0]
    assert report["dead"] == [held]
    sale = pd.read_csv(tmp_path / "fills.csv").query("side == 'sell' and ticker == @held").iloc[-1]
    assert sale.raw_price == pytest.approx(data["Close"].at[DAYS[stop], held])
    assert sale.date == str(DAYS[stop].date())
    run(tmp_path, data, [stop + F.DEAD_AFTER + 1], drop=[held], stop_at=stop)    # carries on


def test_membership_uses_the_previous_snapshot_and_drops_the_sp500():
    later = SNAPSHOT.assign(sp400=SNAPSHOT.ticker != "T00")
    dates = DAYS[:6]
    m = F.member_table({dates[1]: SNAPSHOT, dates[3]: later}, dates, ["T00", "T01", "BIG"])
    assert m["T00"].tolist() == [True, True, True, True, False, False]
    assert m["T01"].all() and not m["BIG"].any()


def test_equal_weight_is_the_mean_of_the_same_stocks():
    dates = pd.bdate_range("2026-01-28", periods=6)
    close = pd.DataFrame({"a": [10, 10, 11, 12, 12, 12.0], "b": [20, 20, 20, 18, 18, 18.0]}, index=dates)
    members = pd.DataFrame(True, index=dates, columns=["a", "b"])
    ew = F.equal_weight(close, members, dates[2], 1000.0)
    assert ew.iloc[0] == pytest.approx(1000 * (11 / 10 + 1) / 2)
    assert ew.iloc[1] == pytest.approx(1050 * (12 / 11 + 18 / 20) / 2)      # February: rebalanced
    assert ew.iloc[-1] == pytest.approx(ew.iloc[1])                          # flat after the February rebalance

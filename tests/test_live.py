import pandas as pd
import pytest

from tests.test_engine_properties import BASE, make_world
from trend.combined_report import latest_mr_scan, render
from trend.live_scan import scan, write_forward_log
from trend.panel import build_panel
from trend.selection import candidates, strategy_features


@pytest.fixture(scope="module")
def world():
    return make_world()


def test_live_uses_the_backtest_selection(world):
    prices, members, spy = world
    out = scan(prices, members, spy, spy, "S1", "X1", 10_000, cfg=BASE)
    day = prices["Close"].index[-1]
    expected = candidates("S1", build_panel(prices, members), strategy_features(prices, BASE),
                          day, members.loc[day], BASE) if out["direction"] == "UP" else []
    assert [e["ticker"] for e in out["entries"]] == expected


def test_forward_log_is_never_rewritten(tmp_path):
    write_forward_log({"as_of": "2026-01-02"}, tmp_path)
    with pytest.raises(FileExistsError):
        write_forward_log({"as_of": "2026-01-02"}, tmp_path)


def test_combined_report_flags_an_old_mr_scan(tmp_path):
    scans = tmp_path / "logs" / "scans"
    scans.mkdir(parents=True)
    pd.DataFrame({"ticker": ["AAA"], "composite_score": [8.0], "close": [10.0], "atr": [1.0],
                  "sector": ["Tech"]}).to_csv(scans / "2026-01-05_close.csv.gz", index=False)
    mr, day = latest_mr_scan(tmp_path)
    trend = {"as_of": "2026-01-12", "direction": "UP", "participation": "MIXED", "D": -0.01,
             "selection": "S1", "exit": "X1", "free_slots": 9, "open_positions": [], "to_sell": [],
             "entries": [{"ticker": "AAA", "rs": 90.0, "close": 10.0, "atr": 1.0, "stop": 7.0, "size": 1000.0}]}
    text = render(trend, mr, day)
    assert "ΠΡΟΣΟΧΗ" in text and "## Κοινά tickers\n\nAAA" in text
    assert "ΠΡΟΣΟΧΗ" not in render({**trend, "as_of": "2026-01-07"}, mr, day)

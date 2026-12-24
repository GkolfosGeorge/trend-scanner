"""Phase 2 evaluation logic on synthetic monthly series (no runs needed)."""
import numpy as np
import pandas as pd
import pytest

from experiments import evaluate, run_grid

IDX = pd.date_range("2011-01-01", "2025-07-01", freq="MS")[1:]


def fake_run(mean, seed, entries_per_year=20):
    ret = pd.Series(np.random.default_rng(seed).normal(mean, 0.02, len(IDX)), IDX)
    dates = [pd.Timestamp(y, m, 15) for y in range(2011, 2026) for m in range(1, 1 + min(entries_per_year, 12))]
    return {"ret": ret, "trades": pd.DataFrame({"entry_date": pd.to_datetime(dates), "pnl": 1.0})}


def test_walk_forward_uses_only_the_four_years_before_the_test_year():
    runs = {"t01": fake_run(0.02, 1), "t02": fake_run(0.0, 2)}
    runs["t02"]["ret"].loc["2020-01-01":] = 0.5          # spectacular, but only from 2020 on
    runs["t02"]["ret"].loc["2020-01-01"::2] = 0.4
    _, _, folds = evaluate.walk_forward(runs)
    chosen = {f["test_year"]: f["selected"] for f in folds}
    assert chosen[2015] == chosen[2020] == "t01" and chosen[2024] == "t02"


def test_tie_goes_to_smaller_drawdown_then_smaller_id():
    a, b = fake_run(0.01, 3), fake_run(0.01, 3)
    assert evaluate.select({"t02": a, "t01": b}, 2015)[0] == "t01"


def test_too_few_training_trades_is_not_eligible():
    runs = {"t01": fake_run(0.05, 1, entries_per_year=5), "t02": fake_run(0.0, 2)}
    assert evaluate.select(runs, 2015)[0] == "t02"


def test_gates_are_mechanical():
    rng = np.random.default_rng(0)
    mr = pd.Series(rng.normal(0.008, 0.04, len(IDX)), IDX)
    spy = pd.Series(rng.normal(0.008, 0.04, len(IDX)), IDX)
    trend = mr * 0 + pd.Series(rng.normal(0.02, 0.02, len(IDX)), IDX)
    state = pd.Series("MIXED", IDX)
    state.iloc[:20] = "NARROW"
    good = evaluate.gates(trend, mr, spy, state, 200, 0.001)
    assert good["A_pass"] and good["B_pass"]
    few = evaluate.gates(trend, mr, spy, state, 149, 0.001)
    assert not few["A_pass"] and not few["A"]["5_trades"]["pass"]


def test_grid_refuses_without_approval():
    with pytest.raises(SystemExit, match="approval"):
        run_grid.preflight(False)

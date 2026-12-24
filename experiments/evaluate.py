"""
Phase 2: walk-forward, C1/C0 and gates A and B, mechanically (section 6).

    python -m experiments.evaluate

Conventions, as in the MR repo's experiments/wf_eval.py (commit cddc503):
  * monthly points are the dates of the MR c01 equity curve;
  * a monthly return belongs to the calendar year of the date it ENDS on;
  * selection uses the Sharpe rounded to 0.01; the gates use unrounded values;
  * trades of a window = entries inside the window.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config_locked import COMBOS, DATA_END
from trend import data
from trend.combine import combine, sharpe_diff_ci
from trend.market_state import market_state, state_before
from trend.metrics import (curve_drawdown, deflated_sharpe, max_drawdown, monthly_returns,
                           sharpe, summary)

RUNS = data.ROOT / "experiments" / "output" / "grid"
OUT = data.ROOT / "experiments" / "output" / "phase2_result.json"
TEST_YEARS = range(2015, 2026)
TRAIN_YEARS, MIN_TRAIN_TRADES, TIE = 4, 30, 0.02
STATES = ["NARROW", "MIXED", "BROAD"]


def select(runs: dict, year: int) -> tuple[str, dict]:
    """Best training Sharpe (>= 30 entries); ties (< 0.02): smaller drawdown, then smaller id."""
    first, last = year - TRAIN_YEARS, year - 1
    rows = {}
    for cid, run in runs.items():
        entries = run["trades"]["entry_date"]
        n = int(((entries.dt.year >= first) & (entries.dt.year <= last)).sum())
        r = run["ret"][(run["ret"].index.year >= first) & (run["ret"].index.year <= last)]
        if n >= MIN_TRAIN_TRADES and len(r):
            rows[cid] = {"sharpe": round(sharpe(r), 2), "maxdd": round(max_drawdown(r), 2), "n": n}
    if not rows:
        raise RuntimeError(f"no combination has {MIN_TRAIN_TRADES} training trades before {year}. STOP.")
    best = max(v["sharpe"] for v in rows.values())
    tied = [c for c, v in rows.items() if best - v["sharpe"] < TIE]
    return min(tied, key=lambda c: (-rows[c]["maxdd"], c)), rows[min(tied, key=lambda c: (-rows[c]["maxdd"], c))]


def walk_forward(runs: dict) -> tuple[pd.Series, pd.DataFrame, list]:
    parts, trades, folds = [], [], []
    for year in TEST_YEARS:
        cid, train = select(runs, year)
        ret = runs[cid]["ret"]
        ret = ret[ret.index.year == year]
        t = runs[cid]["trades"]
        t = t[t["entry_date"].dt.year == year]
        parts.append(ret)
        trades.append(t.assign(combo=cid))
        folds.append({"test_year": year, "selected": cid, "train": train, "test_trades": len(t)})
    return pd.concat(parts), pd.concat(trades, ignore_index=True), folds


def gates(trend: pd.Series, mr: pd.Series, spy: pd.Series, state: pd.Series,
          n_trades: int, var_sr: float) -> dict:
    """All series: monthly returns on the same (end) dates. `state` is known before each month."""
    c1, c0 = combine(mr, trend), combine(mr, spy)
    narrow = state == "NARROW"
    dsr = deflated_sharpe(trend, len(COMBOS), var_sr)
    a = {
        "1_sharpe_c1_gt_c0": {"c1": sharpe(c1), "c0": sharpe(c0), "pass": bool(sharpe(c1) > sharpe(c0))},
        "2_maxdd_c1": {"value": max_drawdown(c1), "pass": bool(max_drawdown(c1) >= -25.0)},
        "3_narrow_trend_gt_mr": {
            "months": int(narrow.sum()), "trend": float(trend[narrow].mean()), "mr": float(mr[narrow].mean()),
            "pass": bool(narrow.any() and trend[narrow].mean() > mr[narrow].mean())},
        "4_dsr": {"value": dsr, "pass": bool(dsr >= 0.90)},
        "5_trades": {"value": n_trades, "pass": bool(n_trades >= 150)},
    }
    pass_a = all(g["pass"] for g in a.values())
    b = {"c1": sharpe(c1), "spy": sharpe(spy), "pass": bool(sharpe(c1) >= sharpe(spy))}
    return {"A": a, "A_pass": pass_a, "B": b, "B_pass": b["pass"]}


def load_runs(points: pd.DatetimeIndex) -> dict:
    runs = {}
    for cid in COMBOS:
        d = RUNS / cid
        if not (d / "DONE").exists():
            raise SystemExit(f"{cid} has not been run")
        eq = pd.read_csv(d / "equity.csv", index_col=0, parse_dates=True)
        runs[cid] = {
            "daily": eq, "ret": monthly_returns(eq["equity"], points),
            "trades": pd.read_csv(d / "trades.csv", parse_dates=["entry_date", "exit_date"]),
            "fills": pd.read_csv(d / "fills.csv", parse_dates=["date"]),
        }
    return runs


def stitch(runs: dict, folds: list, trend: pd.Series, points: pd.DatetimeIndex):
    """Daily returns, invested share and trading costs of the OOS curve, month by month."""
    chosen = {f["test_year"]: f["selected"] for f in folds}
    daily, invested, cost = [], [], []
    for end in trend.index:
        start = points[points.get_loc(end) - 1]
        run = runs[chosen[end.year]]
        eq = run["daily"]
        window = (eq.index > start) & (eq.index <= end)
        daily.append(eq["equity"].pct_change()[window])
        invested.append(eq["positions_value"][window] / eq["equity"][window])
        f = run["fills"]
        f = f[(f["date"] > start) & (f["date"] <= end)]
        paid = (f["commission"] + (f["price"] - f["raw_price"]).abs() * f["shares"]).sum()
        cost.append(paid / eq["equity"].loc[:start].iloc[-1])
    return pd.concat(daily), pd.concat(invested), pd.Series(cost, index=trend.index)


def main():
    points = data.load_mr_equity().index
    runs = load_runs(points)
    mr_all = data.load_mr_equity().pct_change().dropna()
    spy_close = data.load_index("SPY")["Close"]
    rsp_close = data.load_index("RSP")["Close"]

    trend, trades, folds = walk_forward(runs)
    idx = trend.index
    mr = mr_all.loc[idx]
    spy, rsp = (monthly_returns(s, points).loc[idx] for s in (spy_close, rsp_close))
    states = market_state(spy_close, rsp_close)
    state = pd.Series([state_before(states, points[points.get_loc(d) - 1])["participation"] for d in idx], idx)

    full_sr = [r["ret"].mean() / r["ret"].std() for r in runs.values()]
    result = gates(trend, mr, spy, state, len(trades), float(np.var(full_sr, ddof=1)))

    daily, invested, cost = stitch(runs, folds, trend, points)
    c1, c0 = combine(mr, trend), combine(mr, spy)
    series = {"MR": mr, "Trend": trend, "SPY": spy, "RSP": rsp, "C1": c1, "C0": c0}
    top10 = trades["pnl"].nlargest(10).sum()
    result.update({
        "data_end": DATA_END, "folds": folds,
        "summary": {k: summary(v) for k, v in series.items()},
        "by_year": {k: ((1 + v).groupby(v.index.year).prod() - 1).to_dict() for k, v in series.items()},
        "by_state_mean_month": {k: v.groupby(state).mean().to_dict() for k, v in series.items()},
        "state_months": state.value_counts().to_dict(),
        "sharpe_c1_minus_c0_ci95": sharpe_diff_ci(c1, c0),
        "corr_mr_trend": float(mr.corr(trend)),
        "top10_share_of_gross_profit": float(top10 / trades.loc[trades.pnl > 0, "pnl"].sum()),
        "top10_share_of_net_profit": float(top10 / trades["pnl"].sum()),
        "mean_invested": float(invested.mean()),
        "double_cost_estimate": {"trend": summary(trend - cost), "c1": summary(combine(mr, trend - cost))},
        "trend_daily_maxdd": curve_drawdown((1 + daily.fillna(0)).cumprod()),
        "full_period": {c: summary(r["ret"]) for c, r in runs.items()},
        "live_combo_test_2025": next(f["selected"] for f in folds if f["test_year"] == 2025),
    })
    OUT.write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({k: result[k] for k in ("A", "A_pass", "B", "B_pass")}, indent=1, default=float))


if __name__ == "__main__":
    main()

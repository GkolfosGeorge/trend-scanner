"""
Phase 0 checks on the data (no strategy results): 0.3, 0.5, 0.6.
Definitions are fixed in docs/lab_notebook.md.

    python -m experiments.phase0_checks
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from config_locked import BACKTEST_START
from trend import data
from trend.market_state import market_state, state_before

OUT = data.ROOT / "experiments" / "output" / "phase0_checks.json"
STATES = ["NARROW", "MIXED", "BROAD"]
N_BOOT, SEED = 5000, 0


def boot_ci(a: np.ndarray, b: np.ndarray | None = None) -> list[float]:
    """95% percentile bootstrap of mean(a), or of mean(a) - mean(b)."""
    rng = np.random.default_rng(SEED)
    stat = rng.choice(a, (N_BOOT, len(a))).mean(axis=1)
    if b is not None:
        stat = stat - rng.choice(b, (N_BOOT, len(b))).mean(axis=1)
    return [float(x) for x in np.percentile(stat, [2.5, 97.5])]


def cagr(returns: pd.Series, start, end) -> float:
    years = (end - start).days / 365.25
    return float((1 + returns).prod() ** (1 / years) - 1)


def main():
    spy = data.load_index("SPY")["Close"]
    rsp = data.load_index("RSP")["Close"]
    mr_spy = data.load_mr_spy()
    mr = data.load_mr_equity()
    dates = mr.index
    res = {}

    # 0.3 new SPY vs the SPY frozen by the MR repo
    both = pd.concat([spy.pct_change(), mr_spy.pct_change()], axis=1, join="inner").dropna()
    diff = (both.iloc[:, 0] - both.iloc[:, 1]).abs()
    res["spy_check"] = {
        "common_days": len(both), "max_abs_diff": float(diff.max()),
        "max_diff_date": str(diff.idxmax().date()), "days_above_1bp": int((diff > 1e-4).sum()),
        "correlation": float(both.corr().iloc[0, 1]),
        "mr_days_missing_in_new": int(len(mr_spy.index.difference(spy.index))),
    }

    # 0.5 equal weight of the available point-in-time members vs RSP
    prices = data.load_prices()
    membership = data.load_membership()
    close = prices["Close"]
    members = data.member_mask(membership, close.index, close.columns)
    filled = close.ffill()
    ew, rsp_r, coverage = [], [], []
    for d0, d1 in zip(dates[:-1], dates[1:]):
        held = close.columns[members.loc[d0] & close.loc[d0].notna()]
        ew.append(float((filled.loc[d1, held] / close.loc[d0, held] - 1).mean()))
        rsp_r.append(float(rsp.loc[d1] / rsp.loc[d0] - 1))
        listed = ((membership["date_added"] <= d0)
                  & (membership["date_removed"].isna() | (membership["date_removed"] >= d0)))
        coverage.append((d0, len(held), membership.loc[listed, "ticker"].nunique()))
    ew, rsp_r = pd.Series(ew, index=dates[1:]), pd.Series(rsp_r, index=dates[1:])
    cov = pd.DataFrame(coverage, columns=["date", "have", "members"]).set_index("date")
    share = cov["have"] / cov["members"]
    yearly = {}
    for year, idx in ew.groupby(ew.index.year).groups.items():
        e, r = float((1 + ew[idx]).prod() - 1), float((1 + rsp_r[idx]).prod() - 1)
        yearly[int(year)] = {"ew": e, "rsp": r, "diff": e - r}
    res["survivorship"] = {
        "months": len(ew), "ew_cagr": cagr(ew, dates[0], dates[-1]),
        "rsp_cagr": cagr(rsp_r, dates[0], dates[-1]), "yearly": yearly,
        "coverage_by_year": {int(y): float(v) for y, v in share.groupby(share.index.year).mean().items()},
    }

    # 0.6 MR - SPY by participation state, known before the month starts
    states = market_state(spy, rsp)
    rows = []
    for d0, d1 in zip(dates[:-1], dates[1:]):
        s = state_before(states, d0)
        rows.append({"month_start": d0, "state": s["participation"], "direction": s["direction"],
                     "mr": mr.loc[d1] / mr.loc[d0] - 1, "spy": spy.loc[d1] / spy.loc[d0] - 1,
                     "rsp": rsp.loc[d1] / rsp.loc[d0] - 1})
    m = pd.DataFrame(rows).set_index("month_start")
    assert m[["state", "direction"]].notna().all().all() and m.index[0] >= pd.Timestamp(BACKTEST_START)
    m["diff"] = m["mr"] - m["spy"]
    groups = {k: m.loc[m["state"] == k, "diff"].to_numpy() for k in STATES}
    groups["NOT_NARROW"] = m.loc[m["state"] != "NARROW", "diff"].to_numpy()
    res["hypothesis"] = {
        "months": len(m),
        "by_state": {k: {"n": len(v), "mean_diff": float(v.mean()), "ci95": boot_ci(v),
                         "mr_mean": float(m.loc[m["state"] == k, "mr"].mean()) if k in STATES else None,
                         "spy_mean": float(m.loc[m["state"] == k, "spy"].mean()) if k in STATES else None}
                     for k, v in groups.items()},
        "narrow_minus": {k: {"diff": float(groups["NARROW"].mean() - groups[k].mean()),
                             "ci95": boot_ci(groups["NARROW"], groups[k])}
                         for k in ("NOT_NARROW", "MIXED", "BROAD")},
        "state_by_year": {int(y): g["state"].value_counts().to_dict() for y, g in m.groupby(m.index.year)},
        "direction_counts": m["direction"].value_counts().to_dict(),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

"""
Stage 4: t02 once on each universe, then 200 random-selection runs on NEW.

    python -m universe.run

Refuses to run without the committed pre-registration. Finished pieces are kept,
so an interrupted job continues; a finished run is never repeated.
"""
from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd

import trend.engine
from config_locked import CONFIG
from trend import data
from universe import universes
from universe.membership import OUT

RUNS = OUT / "runs"
MARKER = "Universe expansion: pre-registration"
SEEDS = range(200)


def preflight():
    def git(*a):
        return subprocess.run(["git", *a], cwd=data.ROOT, capture_output=True, text=True,
                              encoding="utf-8", check=True).stdout
    if MARKER not in git("show", "HEAD:docs/lab_notebook.md"):
        raise SystemExit("No committed pre-registration in docs/lab_notebook.md.")
    if git("status", "--porcelain").strip():
        raise SystemExit("Uncommitted changes: the runs must correspond to a commit.")


def save(res, folder):
    folder.mkdir(parents=True, exist_ok=True)
    res.equity.to_csv(folder / "equity.csv")
    res.trades.to_csv(folder / "trades.csv", index=False)
    res.fills.to_csv(folder / "fills.csv", index=False)
    res.stops.to_csv(folder / "stops.csv", index=False)


def check_members(res, members):
    for f in res.fills[res.fills["side"] == "buy"].itertuples():
        if not members.loc[f.date, f.ticker]:
            raise RuntimeError(f"bought a non-member: {f.ticker} {f.date}")


def random_candidates(seed: int):
    """Same eligibility as the strategy (member, history, volume), random order, no score."""
    rng = np.random.default_rng(seed)

    def candidates(method, panel, feats, signal_day, members_today, cfg=CONFIG):
        close = panel["close"].loc[signal_day]
        ok = (members_today.reindex(close.index, fill_value=False).astype(bool)
              & close.notna()
              & (panel["n_days"].loc[signal_day] >= cfg.universe.min_history_days)
              & (feats["avg_volume"].loc[signal_day] >= cfg.universe.min_avg_volume))
        names = sorted(ok.index[np.asarray(ok, dtype=bool)])
        return [names[i] for i in rng.permutation(len(names))]
    return candidates


def main():
    preflight()
    indexes = universes.passed_indexes()
    if not indexes:
        raise SystemExit("The data gate failed for both indexes: no backtest.")
    for name in ("NEW", "BASE", "WIDE"):
        folder = RUNS / name
        if (folder / "DONE").exists():
            continue
        res = universes.run(name, indexes)
        check_members(res, universes.inputs(name, tuple(indexes))[1])
        save(res, folder)
        (folder / "DONE").write_text("ok")
        print(name, "done", flush=True)

    original = trend.engine.candidates          # engine.py is not edited: swapped in memory only
    try:
        for seed in SEEDS:
            path = RUNS / "placebo" / f"seed_{seed:03d}.csv"
            if path.exists():
                continue
            trend.engine.candidates = random_candidates(seed)
            res = universes.run("NEW", indexes)
            path.parent.mkdir(parents=True, exist_ok=True)
            res.equity[["equity"]].to_csv(path)
            if seed % 10 == 0:
                print("placebo", seed, flush=True)
    finally:
        trend.engine.candidates = original
    print("all done")


if __name__ == "__main__":
    main()

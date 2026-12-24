"""
Phase 2: the six pre-registered combinations, ONE run each.

    python -m experiments.run_grid --approved

Refuses to run without the explicit flag, without a committed pre-registration
entry in docs/lab_notebook.md, with uncommitted code, or if any run already exists.
"""
from __future__ import annotations

import argparse
import json
import subprocess

from config_locked import COMBOS
from experiments.check_determinism import hash_tables
from trend import data
from trend.engine import run_backtest
from trend.panel import build_panel
from trend.selection import strategy_features

RUNS = data.ROOT / "experiments" / "output" / "grid"
MARKER = "Φάση 2: pre-registration"


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=data.ROOT, capture_output=True, text=True,
                          encoding="utf-8", check=True).stdout


def preflight(approved: bool):
    if not approved:
        raise SystemExit("Phase 2 runs once. It needs George's approval: pass --approved.")
    if MARKER not in git("show", "HEAD:docs/lab_notebook.md"):
        raise SystemExit("No committed pre-registration entry in docs/lab_notebook.md.")
    if git("status", "--porcelain").strip():
        raise SystemExit("Uncommitted changes: the runs must correspond to a commit.")
    if RUNS.exists() and any(RUNS.iterdir()):
        raise SystemExit(f"{RUNS} is not empty: each combination runs exactly once.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--approved", action="store_true")
    preflight(ap.parse_args().approved)

    prices = data.load_prices()
    members = data.member_mask(data.load_membership(), prices["Close"].index, prices["Close"].columns)
    panel = build_panel(prices, members)
    feats = strategy_features(prices)
    spy = data.load_index("SPY")["Close"]
    commit = git("rev-parse", "HEAD").strip()

    # record what the runs actually read, to compare with check_determinism
    hashes = hash_tables({**panel.fields, **feats,
                          **{f"price_{k}": v for k, v in prices.items()}, "members": members})
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "input_hashes.txt").write_text("".join(f"{k} {v}\n" for k, v in hashes.items()))

    for cid, (selection, exit_method) in COMBOS.items():
        out = RUNS / cid
        out.mkdir(parents=True)
        res = run_backtest(prices, members, panel, feats, spy, selection, exit_method)
        res.equity.to_csv(out / "equity.csv")
        res.trades.to_csv(out / "trades.csv", index=False)
        res.fills.to_csv(out / "fills.csv", index=False)
        res.stops.to_csv(out / "stops.csv", index=False)
        (out / "DONE").write_text(json.dumps({"commit": commit, "selection": selection,
                                              "exit": exit_method}))
        print(cid, selection, exit_method, "done")   # no results here: see evaluate.py


if __name__ == "__main__":
    main()

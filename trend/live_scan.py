"""
Phase 4: daily scan. Calls the SAME functions as the backtest (selection,
exits, market state). It never sends an order anywhere.

Input data must be supplied by the caller: the frozen research files end on
2025-07-31, and no live download has been approved yet.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config_locked import CONFIG, Config
from trend.exits import Position, initial_stop, structural_exit, updated_stop
from trend.market_state import market_state
from trend.panel import build_panel
from trend.selection import candidates, strategy_features


def scan(prices: dict, members: pd.DataFrame, spy: pd.Series, rsp: pd.Series,
         selection: str, exit_method: str, equity: float,
         positions: list[Position] = (), cfg: Config = CONFIG) -> dict:
    """State after the last close in `prices`: what the next review would do."""
    panel = build_panel(prices, members, cfg.score)
    feats = strategy_features(prices, cfg)
    day = prices["Close"].index[-1]
    state = market_state(spy.loc[:day], rsp.loc[:day], cfg.market).iloc[-1]

    open_positions, to_sell = [], []
    for pos in positions:
        stop = updated_stop(exit_method, pos, cfg.exits)
        close = float(panel["close"].at[day, pos.ticker])
        below = structural_exit(exit_method, close, feats["exit_sma"].at[day, pos.ticker])
        open_positions.append({"ticker": pos.ticker, "stop": stop, "close": close})
        if below:
            to_sell.append({"ticker": pos.ticker, "reason": "close below SMA150"})

    entries = []
    if state["direction"] == "UP":
        held = {p.ticker for p in positions}
        for t in candidates(selection, panel, feats, day, members.loc[day], cfg):
            if t in held:
                continue
            price = float(panel["close"].at[day, t])
            atr = float(feats["exit_atr"].at[day, t])
            entries.append({"ticker": t, "rs": float(panel["rs_pct"].at[day, t]), "close": price,
                            "atr": atr, "stop": initial_stop(price, atr, cfg.exits),
                            "size": equity / cfg.portfolio.n_positions})
    return {"as_of": str(day.date()), "direction": state["direction"],
            "participation": state["participation"], "D": float(state["D"]),
            "selection": selection, "exit": exit_method,
            "free_slots": cfg.portfolio.n_positions - len(positions),
            "entries": entries, "open_positions": open_positions, "to_sell": to_sell}


def write_forward_log(result: dict, folder: Path) -> Path:
    """One file per signal date; an existing file is never rewritten."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{result['as_of']}.json"
    with open(path, "x", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    return path

"""
Daily simulation (section 5.1).

Order inside day t:
  1. At the Open: positions that gap through their stop, then (review day, X2)
     positions whose t-1 close is below SMA150.
  2. At the Open (review day, market UP at t-1): new entries, sized with
     equity(t-1) / n_positions, never more than the cash available now. Cash
     from stops hit later in the day is therefore not used today.
  3. Intraday: stops of everything held, today's entries included.
  4. At the Close: a ticker whose data ends today is sold; equity is marked.
A ticker sold at today's Open is not bought back the same day.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config_locked import BACKTEST_START, CONFIG, DATA_END, Config
from trend.exits import Position, initial_stop, stop_fill, structural_exit, updated_stop
from trend.market_state import market_state
from trend.panel import Panel
from trend.selection import candidates


def review_days(calendar: pd.DatetimeIndex, weekday: int = 1) -> set:
    """One session per ISO week: the weekday, else the next one that week, else the last earlier one."""
    weeks: dict = {}
    for day in calendar:
        weeks.setdefault(tuple(day.isocalendar()[:2]), []).append(day)
    chosen = set()
    for days in weeks.values():
        later = [d for d in days if d.weekday() >= weekday]
        chosen.add(min(later) if later else max(days))
    return chosen


def commission(shares: float, price: float, cfg: Config = CONFIG) -> float:
    p = cfg.portfolio
    value = abs(shares) * price
    fee = max(abs(shares) * p.commission_per_share, p.commission_min)
    return min(fee, value * p.commission_max_pct)


@dataclass
class Result:
    equity: pd.DataFrame     # date: equity, cash, positions_value, n_positions
    trades: pd.DataFrame
    fills: pd.DataFrame      # every execution: date, ticker, side, raw_price, price, shares, commission
    stops: pd.DataFrame      # stop in force: date, ticker, entry_date, stop


def run_backtest(prices: dict, members: pd.DataFrame, panel: Panel, feats: dict,
                 spy_close: pd.Series, selection: str, exit_method: str,
                 start: str = BACKTEST_START, end: str = DATA_END, cfg: Config = CONFIG,
                 forward: bool = False) -> Result:
    """forward=True: paper trading after the research period. It may pass DATA_END only if
    it also STARTS after it, so the holdout is never turned into a backtest."""
    paper = forward and pd.Timestamp(start) > pd.Timestamp(DATA_END)
    if pd.Timestamp(end) > pd.Timestamp(DATA_END) and not paper:
        raise ValueError(f"end_date {end} is after {DATA_END} (holdout).")

    calendar = prices["Close"].index
    tickers = prices["Close"].columns
    col = {t: i for i, t in enumerate(tickers)}
    O, H, L, C = (prices[f].to_numpy(dtype=float) for f in ("Open", "High", "Low", "Close"))
    atr_tbl = feats["exit_atr"].to_numpy(dtype=float)
    sma_tbl = feats["exit_sma"].to_numpy(dtype=float)
    last_bar = {t: prices["Close"][t].last_valid_index() for t in tickers}
    members = members.reindex(index=calendar, columns=tickers, fill_value=False)

    states = market_state(spy_close, spy_close, cfg.market)   # only the direction is used
    direction = states["direction"].reindex(calendar.union(states.index)).ffill()

    days = [i for i, d in enumerate(calendar)
            if pd.Timestamp(start) <= d <= pd.Timestamp(end) and i > 0]
    reviews = review_days(calendar[days[0]:days[-1] + 1], cfg.portfolio.review_weekday)
    if paper:   # the running week is incomplete: a Monday is not its review day (yet)
        week = calendar[days[-1]].isocalendar()[:2]
        reviews = {d for d in reviews
                   if d.weekday() >= cfg.portfolio.review_weekday or d.isocalendar()[:2] != week}
    slip = cfg.portfolio.slippage_bps / 10_000

    cash = cfg.portfolio.initial_capital
    equity_prev = cash
    held: dict[str, Position] = {}
    trades, fills, stops, curve = [], [], [], []

    def sell(pos: Position, day, raw: float, reason: str):
        nonlocal cash
        price = raw * (1 - slip)
        fee = commission(pos.shares, price, cfg)
        proceeds = pos.shares * price - fee
        cash += proceeds
        fills.append((day, pos.ticker, "sell", raw, price, pos.shares, fee))
        trades.append({"ticker": pos.ticker, "entry_date": pos.entry_date, "exit_date": day,
                       "entry_price": pos.entry_price, "exit_price": price, "shares": pos.shares,
                       "pnl": proceeds - pos.cost, "pnl_pct": (proceeds / pos.cost - 1) * 100,
                       "exit_reason": reason})
        del held[pos.ticker]

    for i in days:
        day, prev = calendar[i], calendar[i - 1]
        cash *= (1 + cfg.portfolio.cash_return) ** (1 / 252)
        review = day in reviews
        sold_today = set()

        # 1. exits known at the Open
        for t in sorted(held):
            pos, j = held[t], col[t]
            if np.isnan(O[i, j]):
                continue
            pos.stop = updated_stop(exit_method, pos, cfg.exits)
            if O[i, j] <= pos.stop:
                sell(pos, day, O[i, j], "stop_gap")
                sold_today.add(t)
            elif review and structural_exit(exit_method, C[i - 1, j], sma_tbl[i - 1, j]):
                sell(pos, day, O[i, j], "below_sma")
                sold_today.add(t)

        # 2. entries
        if review and direction.get(prev) == "UP":
            free = cfg.portfolio.n_positions - len(held)
            if free > 0:
                ranked = candidates(selection, panel, feats, prev, members.loc[day], cfg)
                for t in ranked:
                    if free == 0:
                        break
                    j = col[t]
                    if t in held or t in sold_today or np.isnan(O[i, j]) or np.isnan(atr_tbl[i - 1, j]):
                        continue
                    budget = min(equity_prev / cfg.portfolio.n_positions, cash)
                    price = O[i, j] * (1 + slip)
                    if budget <= 0:
                        break
                    shares = (budget - commission(budget / price, price, cfg)) / price
                    if shares <= 0:
                        break
                    fee = commission(shares, price, cfg)
                    cost = shares * price + fee
                    cash -= cost
                    stop = initial_stop(price, atr_tbl[i - 1, j], cfg.exits)
                    held[t] = Position(t, day, price, shares, atr_tbl[i - 1, j], stop, 0.0, cost, price)
                    fills.append((day, t, "buy", O[i, j], price, shares, fee))
                    free -= 1

        # 3. intraday stops, 4. close
        for t in sorted(held):
            pos, j = held[t], col[t]
            if np.isnan(C[i, j]):
                continue
            stops.append((day, t, pos.entry_date, pos.stop))
            fill = stop_fill(pos.stop, O[i, j], L[i, j])
            if fill is not None:
                sell(pos, day, fill, "stop")
                continue
            pos.high_close = max(pos.high_close, C[i, j])
            pos.last_price = C[i, j]
            if day == last_bar[t] and day < calendar[-1]:
                sell(pos, day, C[i, j], "delisted")

        value = sum(p.shares * p.last_price for p in held.values())
        equity_prev = cash + value
        curve.append((day, equity_prev, cash, value, len(held)))

    for t, pos in sorted(held.items()):      # still open: marked at the last close, no costs
        value = pos.shares * pos.last_price
        trades.append({"ticker": t, "entry_date": pos.entry_date, "exit_date": pd.NaT,
                       "entry_price": pos.entry_price, "exit_price": pos.last_price,
                       "shares": pos.shares, "pnl": value - pos.cost,
                       "pnl_pct": (value / pos.cost - 1) * 100, "exit_reason": "open_at_end"})

    cols = ["ticker", "entry_date", "exit_date", "entry_price", "exit_price", "shares",
            "pnl", "pnl_pct", "exit_reason"]
    return Result(
        equity=pd.DataFrame(curve, columns=["date", "equity", "cash", "positions_value",
                                            "n_positions"]).set_index("date"),
        trades=pd.DataFrame(trades, columns=cols),
        fills=pd.DataFrame(fills, columns=["date", "ticker", "side", "raw_price", "price",
                                           "shares", "commission"]),
        stops=pd.DataFrame(stops, columns=["date", "ticker", "entry_date", "stop"]),
    )

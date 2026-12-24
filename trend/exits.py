"""
X1 (chandelier) and X2 (structural), section 5.3. Pure functions, shared by the
backtest and the live scan.

No breakeven stop, no target, no holding-period limit.
"""
from __future__ import annotations

from dataclasses import dataclass

from config_locked import CONFIG, ExitConfig


@dataclass
class Position:
    ticker: str
    entry_date: object
    entry_price: float          # fill including slippage
    shares: float
    atr: float                  # ATR of t-1, frozen at entry
    stop: float
    high_close: float           # highest close since entry (updated after each day)
    cost: float                 # cash paid, commission included
    last_price: float = 0.0


def initial_stop(entry_price: float, atr: float, cfg: ExitConfig = CONFIG.exits) -> float:
    return entry_price - cfg.initial_stop_atr * atr


def updated_stop(method: str, pos: Position, cfg: ExitConfig = CONFIG.exits) -> float:
    """Stop for today, from closes up to yesterday. Never lower than the current one."""
    if method == "X1":
        if pos.high_close <= 0:            # entry day: no close since entry yet
            return pos.stop
        return max(pos.stop, pos.high_close - cfg.chandelier_atr * pos.atr)
    if method == "X2":
        return pos.stop
    raise ValueError(f"unknown exit method {method!r}")


def structural_exit(method: str, close_prev: float, sma_prev: float) -> bool:
    """X2 weekly rule: close of t-1 below SMA150 of t-1 (NaN never triggers)."""
    return method == "X2" and bool(close_prev < sma_prev)


def stop_fill(stop: float, day_open: float, day_low: float) -> float | None:
    """Fill price if the stop is hit today, else None. A gap below the stop fills at the Open."""
    if day_low <= stop:
        return min(stop, day_open)
    return None

"""
Two independent market axes (TREND_SCANNER_PROMPT.md, section 3.3).

Direction:      UP if SPY close > SMA200, else DOWN.
Participation:  D = 60-day return of RSP - 60-day return of SPY.
                NARROW if D < -3%, BROAD if D > 0, else MIXED.

The row of date t uses closes up to t. state_before(day) returns the last row
strictly before `day`, which is what a decision on `day` may use.
No regime detector of trading-shared-data and no multipliers.
"""
from __future__ import annotations

import pandas as pd

from config_locked import CONFIG, MarketStateConfig


def market_state(spy_close: pd.Series, rsp_close: pd.Series,
                 cfg: MarketStateConfig = CONFIG.market) -> pd.DataFrame:
    px = pd.concat({"spy": spy_close, "rsp": rsp_close}, axis=1, join="inner").dropna()
    sma = px["spy"].rolling(cfg.trend_sma).mean()
    d = (px["rsp"] / px["rsp"].shift(cfg.participation_days)
         - px["spy"] / px["spy"].shift(cfg.participation_days))

    direction = pd.Series("DOWN", index=px.index).where(px["spy"] <= sma, "UP").where(sma.notna())
    part = pd.Series("MIXED", index=px.index)
    part[d < cfg.narrow_below] = "NARROW"
    part[d > cfg.broad_above] = "BROAD"
    part = part.where(d.notna())
    return pd.DataFrame({"direction": direction, "participation": part, "D": d})


def state_before(states: pd.DataFrame, day) -> pd.Series:
    past = states.loc[states.index < pd.Timestamp(day)]
    if past.empty:
        raise ValueError(f"no market state before {day}")
    return past.iloc[-1]

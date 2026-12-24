"""
S1, S2, S3 (TREND_SCANNER_PROMPT.md, section 5.2).

Every table holds at row t values known at the close of t. candidates() takes
the SIGNAL day (t-1); the engine passes the membership of the decision day.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config_locked import CONFIG, Config
from trend.panel import Panel


def strategy_features(prices: dict, cfg: Config = CONFIG) -> dict:
    """
    Indicators needed by universe filter, selection and exits, computed on each
    ticker's own trading rows (same convention as the panel).
    """
    calendar, tickers = prices["Close"].index, prices["Close"].columns
    u, s, x = cfg.universe, cfg.selection, cfg.exits
    out: dict[str, dict] = {k: {} for k in ("avg_volume", "dollar_volume", "sma_slow_prev",
                                              "exit_atr", "exit_sma")}
    for t in tickers:
        df = pd.DataFrame({f: prices[f][t] for f in prices}).dropna(how="all")
        if df.empty:
            continue
        high, low, close, volume = df["High"], df["Low"], df["Close"], df["Volume"]
        prev = close.shift()
        tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
        out["avg_volume"][t] = volume.rolling(u.avg_volume_days).mean()
        out["dollar_volume"][t] = (close * volume).rolling(s.s3_dollar_volume_days).median()
        out["sma_slow_prev"][t] = close.rolling(cfg.score.sma_slow).mean().shift(s.s2_slope_days)
        out["exit_atr"][t] = tr.ewm(span=x.atr_period, adjust=False, min_periods=x.atr_period).mean()
        out["exit_sma"][t] = close.rolling(x.structural_sma).mean()
    return {k: pd.DataFrame(v).reindex(index=calendar, columns=tickers) for k, v in out.items()}


def candidates(method: str, panel: Panel, feats: dict, signal_day, members_today: pd.Series,
               cfg: Config = CONFIG) -> list[str]:
    """Ranked tickers for S1/S2/S3. Ties are broken alphabetically."""
    def row(name, table=None):
        return (table if table is not None else panel[name]).loc[signal_day]

    close = row("close")
    n_days = row("n_days")
    avg_volume = row(None, feats["avg_volume"])
    eligible = (members_today.reindex(close.index, fill_value=False).astype(bool)
                & close.notna()
                & (n_days >= cfg.universe.min_history_days)
                & (avg_volume >= cfg.universe.min_avg_volume))
    s = cfg.selection

    if method == "S1":
        key = row("score")
        chosen = eligible & (key >= s.s1_min_score)
    elif method in ("S2", "S3"):
        key = row("rs_pct")
        sma50, sma150, sma200 = row("sma50"), row("sma150"), row("sma200")
        chosen = (eligible
                  & (close > sma150) & (close > sma200)
                  & (sma150 > sma200)
                  & (sma200 > row(None, feats["sma_slow_prev"]))
                  & (sma50 > sma150) & (sma50 > sma200)
                  & (close > sma50)
                  & (close >= s.s2_above_low_mult * row("low_52w"))
                  & (close >= s.s2_below_high_mult * row("high_52w"))
                  & (key >= s.s2_min_rs_percentile))
        if method == "S3":
            dollar = row(None, feats["dollar_volume"])[eligible].dropna()
            ranked = sorted(dollar.index, key=lambda t: (-dollar[t], t))
            chosen = chosen & chosen.index.isin(ranked[: s.s3_top_dollar_volume])
    else:
        raise ValueError(f"unknown selection method {method!r}")

    names = chosen.index[np.asarray(chosen, dtype=bool)]
    return sorted(names, key=lambda t: (-key[t], t))

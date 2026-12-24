"""
Indicators and the S1 score for the whole universe, as date x ticker tables.

The value at row t uses prices up to and including the close of t. A decision
taken on day t must read row t-1 (the engine's job).

Parity with v1: each ticker is computed on its OWN trading rows (rows where all
of OHLCV is missing are dropped first), because v1 does
`data[ticker].dropna(how="all")` before every rolling window. The results are
then put back on the common calendar. Scoring thresholds are the ones of
legacy_v1/scorer_trend.py; the tunable ones come from ScoreConfig.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from config_locked import CONFIG, ScoreConfig


# ── graded score tables (vectorised versions of the v1 _score_* functions) ────

def _ladder(x: pd.Series, conditions, values, default, missing) -> np.ndarray:
    """First true condition wins; `missing` where x is NaN."""
    out = np.select(conditions, values, default=default).astype(float)
    out[np.isnan(x.to_numpy(dtype=float))] = missing
    return out


def _score_price_vs_ma(above200: pd.Series, above150: pd.Series) -> np.ndarray:
    c = (above200 + above150) / 2
    return _ladder(c, [c < -0.05, c < 0.0, c < 0.03, c < 0.08, c < 0.15],
                   [0.0, 2.0, 5.0, 7.5, 9.0], 10.0, 0.0)


def _score_ma_order(sma50, sma150, sma200) -> np.ndarray:
    passed = (sma50 > sma150).astype(int) + (sma150 > sma200).astype(int) + (sma50 > sma200).astype(int)
    out = np.array([0.0, 3.0, 6.0, 10.0])[passed.to_numpy()]
    out[(sma50.isna() | sma150.isna() | sma200.isna()).to_numpy()] = 0.0
    return out


def _score_slope(s: pd.Series) -> np.ndarray:
    return _ladder(s, [s <= -0.02, s <= 0.0, s <= 0.01, s <= 0.03], [0.0, 3.0, 6.0, 8.5], 10.0, 5.0)


def _score_low_distance(x: pd.Series, threshold: float) -> np.ndarray:
    return _ladder(x, [x < 0.10, x < 0.20, x < threshold, x < 0.50], [1.0, 4.0, 6.5, 9.0], 10.0, 0.0)


def _score_high_proximity(x: pd.Series, threshold: float) -> np.ndarray:
    return _ladder(x, [x <= 0.0, x < 0.10, x < threshold, x < 0.40], [10.0, 9.0, 7.0, 3.5], 1.0, 0.0)


def _score_roc(x: pd.Series) -> np.ndarray:
    return _ladder(x, [x <= -0.10, x <= -0.03, x <= 0.0, x <= 0.05, x <= 0.10, x <= 0.20],
                   [0.0, 2.0, 4.0, 6.0, 7.5, 9.0], 10.0, 5.0)


def _score_extension(x: pd.Series) -> np.ndarray:
    return _ladder(x, [x < 0.0, x < 0.03, x < 0.10, x < 0.18, x < 0.25],
                   [2.0, 5.0, 9.0, 7.0, 4.0], 1.5, 5.0)


def _score_atr_health(percentile_raw: pd.Series) -> np.ndarray:
    """Regime comes from the raw percentile, the >90 test from the rounded one (as v1)."""
    rounded = percentile_raw.round(1)
    return np.select(
        [percentile_raw < 25, (percentile_raw > 75) & (rounded > 90), percentile_raw > 75],
        [6.5, 1.5, 3.0], default=8.5,
    )


def _score_rsi_persistence(days: pd.Series) -> np.ndarray:
    return np.select([days <= 3, days <= 7, days <= 14], [9.0, 6.5, 3.5], default=1.0)


def _score_volume(ratio: pd.Series, surge: float) -> np.ndarray:
    return _ladder(ratio, [ratio >= 2.5, ratio >= surge, ratio >= 1.0, ratio >= 0.7],
                   [10.0, 8.0, 6.0, 4.0], 2.0, 5.0)


# ── per-ticker indicators ─────────────────────────────────────────────────────

def _indicators(df: pd.DataFrame, cfg: ScoreConfig) -> pd.DataFrame:
    """df: one ticker's OHLCV without the all-missing rows."""
    high, low, close, volume = df["High"], df["Low"], df["Close"], df["Volume"]

    sma50 = close.rolling(cfg.sma_fast).mean()
    sma150 = close.rolling(cfg.sma_mid).mean()
    sma200 = close.rolling(cfg.sma_slow).mean()

    low_52w = low.rolling(cfg.lookback_52w, min_periods=1).min()
    high_52w = high.rolling(cfg.lookback_52w, min_periods=1).max()

    prev = close.shift()
    tr = pd.concat([high - low, (high - prev).abs(), (low - prev).abs()], axis=1).max(axis=1)
    atr = tr.ewm(span=cfg.atr_period, adjust=False, min_periods=cfg.atr_period).mean()

    # ATR percentile: share of the last `lookback` ATR values strictly below today's
    window = atr.rolling(cfg.atr_pct_lookback, min_periods=20)
    count = window.count()
    atr_pct = ((window.rank(method="min") - 1) / count * 100).where(count >= 20, 50.0).fillna(50.0)

    delta = close.diff()
    gain = delta.clip(lower=0).ewm(com=cfg.rsi_period - 1, min_periods=cfg.rsi_period).mean()
    loss = (-delta.clip(upper=0)).ewm(com=cfg.rsi_period - 1, min_periods=cfg.rsi_period).mean()
    rsi = (100 - 100 / (1 + gain / loss.replace(0, np.nan))).fillna(50)

    over = rsi > cfg.rsi_overbought_level
    streak = over.astype(int).groupby((~over).cumsum()).cumsum()
    persist = streak.clip(upper=cfg.rsi_persistence_lookback)

    avg_vol = volume.rolling(cfg.volume_period).mean()
    vol_ratio = (volume / avg_vol).where(~(avg_vol.isna() | (avg_vol == 0)), 1.0)

    obv = (np.sign(delta).fillna(0) * volume).cumsum()
    obv_slope = obv - obv.shift(cfg.volume_period - 1)

    def roc(period):
        past = close.shift(period)
        return close / past.where(past != 0) - 1

    # RS raw score: v1 computes it on close.dropna(); missing windows re-normalise
    c = close.dropna()
    num, den = pd.Series(0.0, index=c.index), pd.Series(0.0, index=c.index)
    for n, w in zip(cfg.rs_windows, cfg.rs_weights):
        past = c.shift(n)
        r = c / past.where(past != 0) - 1
        num += (r * w).fillna(0.0)
        den += r.notna() * w
    rs_raw = (num / den.where(den > 0)).where(np.arange(len(c)) >= cfg.rs_windows[0] - 1)

    return pd.DataFrame({
        "close": close, "sma50": sma50, "sma150": sma150, "sma200": sma200,
        "sma200_slope": sma200.pct_change(cfg.slope_lookback_days, fill_method=None),
        "low_52w": low_52w, "high_52w": high_52w, "atr": atr, "atr_pct": atr_pct,
        "rsi": rsi, "rsi_persist": persist, "vol_ratio": vol_ratio, "obv_slope": obv_slope,
        "roc_fast": roc(cfg.mom_window_fast), "roc_mid": roc(cfg.mom_window_mid),
        "roc_slow": roc(cfg.mom_window_slow),
        "rs_raw": rs_raw.reindex(df.index),
        "n_days": np.arange(1, len(df) + 1),
    }, index=df.index)


def _layers(ind: pd.DataFrame, cfg: ScoreConfig) -> pd.DataFrame:
    """The four layers that need only the ticker's own history."""
    price = ind["close"]

    def pct_above(ref):
        return (price - ref) / ref.where(ref != 0)

    low, high = ind["low_52w"], ind["high_52w"]
    above_low = (price - low) / low.where(low != 0)
    below_high = (high - price) / high.where(high != 0)

    structure = (
        _score_price_vs_ma(pct_above(ind["sma200"]), pct_above(ind["sma150"])) * 0.30
        + _score_ma_order(ind["sma50"], ind["sma150"], ind["sma200"]) * 0.25
        + _score_slope(ind["sma200_slope"]) * 0.20
        + _score_low_distance(above_low, cfg.min_above_low_pct) * 0.10
        + _score_high_proximity(below_high, cfg.max_below_high_pct) * 0.15
    )
    momentum = (
        _score_roc(ind["roc_fast"]) * 0.30
        + _score_roc(ind["roc_mid"]) * 0.35
        + _score_roc(ind["roc_slow"]) * 0.35
    )
    health = (
        _score_extension(pct_above(ind["sma50"])) * 0.40
        + _score_atr_health(ind["atr_pct"]) * 0.30
        + _score_rsi_persistence(ind["rsi_persist"]) * 0.30
    )
    confirmation = (
        _score_volume(ind["vol_ratio"], cfg.volume_surge) * 0.65
        + np.where(ind["obv_slope"] > 0, 7.5, 3.0) * 0.35
    )
    return pd.DataFrame({
        "s_structure": np.round(structure, 2), "s_momentum": np.round(momentum, 2),
        "s_health": np.round(health, 2), "s_confirmation": np.round(confirmation, 2),
    }, index=ind.index)


# ── panel ─────────────────────────────────────────────────────────────────────

@dataclass
class Panel:
    fields: dict  # name -> DataFrame(date x ticker)

    def __getitem__(self, name: str) -> pd.DataFrame:
        return self.fields[name]


def build_panel(prices: dict, members: pd.DataFrame, cfg: ScoreConfig = CONFIG.score) -> Panel:
    """
    prices:  {Open, High, Low, Close, Volume: DataFrame(date x ticker)}
    members: boolean date x ticker point-in-time membership
    """
    calendar, tickers = prices["Close"].index, prices["Close"].columns
    columns: dict[str, dict] = {}

    for t in tickers:
        df = pd.DataFrame({f: prices[f][t] for f in prices}).dropna(how="all")
        if df.empty:
            continue
        ind = _indicators(df, cfg)
        for name, series in pd.concat([ind, _layers(ind, cfg)], axis=1).items():
            columns.setdefault(name, {})[t] = series

    fields = {
        name: pd.DataFrame(by_ticker).reindex(index=calendar, columns=tickers)
        for name, by_ticker in columns.items()
    }

    # Cross-sectional RS percentile among the members of each date. v1 ranks each
    # ticker's LAST available value, hence the forward fill.
    member = members.reindex(index=calendar, columns=tickers, fill_value=False)
    raw = fields["rs_raw"].ffill().where(member)
    pct = (raw.rank(axis=1, pct=True) * 98 + 1).round(1)
    fields["rs_pct"] = pct

    rs_score = (pct / 10.0).round(2).fillna(5.0)
    score = (
        fields["s_structure"] * cfg.w_structure
        + fields["s_momentum"] * cfg.w_momentum
        + rs_score * cfg.w_rs
        + fields["s_health"] * cfg.w_health
        + fields["s_confirmation"] * cfg.w_confirmation
    ).round(2).clip(upper=10.0)
    # v1 scores a ticker only with a full 52-week history
    fields["score"] = score.where(fields["n_days"] >= cfg.lookback_52w)
    return Panel(fields)

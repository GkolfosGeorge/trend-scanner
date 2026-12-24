# scorer_trend.py
"""
Trend-Following Scanner — Minervini Trend Template Style (100% Technical)
──────────────────────────────────────────────────────────────────────────
Sibling module to scorer_mr.py, opposite philosophy: buy strength, not weakness.

Architecture:
  5 LAYERS (fully weighted average, NO hard filter/veto logic):
    Structure     → Stage 2 uptrend foundation (Minervini criteria)
    Momentum      → rate of advance, short-term windows
    RS vs SPY     → IBD-style percentile rank against the ENTIRE universe
    Health        → penalty for overextended/parabolic setups
    Confirmation  → volume / OBV confirmation

  ⚠️ DELIBERATE DEVIATION from the original Minervini template:
  The original template is philosophically filter-first (fail Stage 2, you're
  excluded outright). Here it was an explicit design decision to make
  everything weighted, with no hard gates — same consistency philosophy as
  scorer_mr.py. A low Structure score is excluded implicitly via its weight
  (a soft gate), not via an if-statement veto. This should be documented
  explicitly in the README on publication (same 80%-standard as the MR repo).

  ⚠️ The RS layer does NOT require SPY data as input. The IBD-style
  methodology performs a cross-sectional percentile rank against the universe —
  SPY never enters the calculation directly, it only serves as a conceptual
  reference point (the universe's average RS Rating roughly tracks market
  performance).

  ⚠️ Regime filter (VIX + SPY + breadth, autonomous — regime_detector.py) is
  active FROM THE START in this script, unlike the MR scanner. It's applied
  as a MULTIPLIER on the composite score (weighted, not a hard filter) —
  same consistency philosophy.

  ⚠️ NO dependency on fundamentals — same deferral as the MR scanner, until
  enough historical fundamentals snapshots have accumulated.

Usage:
    from scorer_trend import compute_trend_scores, print_trend_report, to_dataframe

    scored = compute_trend_scores(
        data        = data,           # OHLCV MultiIndex DataFrame (full universe)
        sectors     = sectors,        # dict {ticker: sector} from sector_lookup.py
        regime      = "bull",         # optional — from regime_detector.py
        top_n       = 20,
    )
    print_trend_report(scored)

NOTE FOR THE BACKTESTER:
Every function here accepts an `as_of_idx` (default -1 = last row, i.e. live
scanner mode). backtester_trend.py is expected to call these SAME functions
passing a historical index — same consistency pattern as backtester v3 for
the MR scanner. The RS layer, in particular, should be refreshed at WEEKLY
checkpoints inside the backtest (not daily) — the universe rank doesn't need
daily precision, and the strategy only trades on Tuesdays anyway. This avoids
the performance issue we hit with the macro chart (many rolling.apply() calls).
"""

import pandas as pd
import numpy as np
from datetime import datetime
from typing import Optional

# ── Helpers from signals.py ───────────────────────────────────────────────────
# Only import the "composite" indicators (same pattern as scorer_mr.py) — the
# simple ones (SMA, ROC) are defined locally for self-containment.
try:
    from .signals import (
        _compute_rsi,
        _compute_atr,
        _compute_atr_percentile,
        _compute_obv,
        _sma_slope,
    )
except ImportError:
    from signals import (
        _compute_rsi,
        _compute_atr,
        _compute_atr_percentile,
        _compute_obv,
        _sma_slope,
    )


# ─────────────────────────────────────────────────────────────────────────────
# CONFIG — all overridable from the notebook's CONFIG cell via compute_trend_scores()
# ─────────────────────────────────────────────────────────────────────────────

# ── Layer weights (composite) ─────────────────────────────────────────────────
# Must sum to 1.0. These are INITIAL, indicative values — NO a priori weighting;
# the final ratio is found through backtesting (same philosophy as the MR scanner).
W_STRUCTURE    = 0.25
W_MOMENTUM     = 0.25
W_RS           = 0.25
W_HEALTH       = 0.15
W_CONFIRMATION = 0.10

# ── Structure (Stage 2 uptrend) — classic Minervini numbers, tunable ─────────
SMA_FAST             = 50
SMA_MID              = 150
SMA_SLOW             = 200
SLOPE_LOOKBACK_DAYS  = 20     # ~1 month, same as SMA_SLOPE_DAYS in signals.py
MIN_ABOVE_LOW_PCT    = 0.25   # ≥25% above the 52-week low
MAX_BELOW_HIGH_PCT   = 0.25   # within 25% of the 52-week high
LOOKBACK_52W         = 252

# Internal sub-weights within the Structure layer (sum to 1.0)
SW_PRICE_VS_MA    = 0.30
SW_MA_ORDER       = 0.25
SW_SLOPE          = 0.20
SW_LOW_DISTANCE   = 0.10
SW_HIGH_PROXIMITY = 0.15

# ── Momentum — short-term windows, "is the move alive right now" ────────────
MOM_WINDOW_FAST   = 10
MOM_WINDOW_MID    = 21
MOM_WINDOW_SLOW   = 63
# Internal sub-weights (sum to 1.0)
MW_FAST = 0.30
MW_MID  = 0.35
MW_SLOW = 0.35

# ── RS vs SPY (IBD-style, cross-sectional) — quarter-based windows ───────────
RS_WINDOW_Q1 = 63
RS_WINDOW_Q2 = 126
RS_WINDOW_Q3 = 189
RS_WINDOW_Q4 = 252
# IBD-convention weights: the most recent quarter carries the most weight
RSW_Q1 = 0.40
RSW_Q2 = 0.20
RSW_Q3 = 0.20
RSW_Q4 = 0.20

# ── Health / Sustainability ───────────────────────────────────────────────────
HEALTH_SMA_REF           = 50    # distance from SMA50 (extension)
ATR_PCT_LOOKBACK         = 252   # same as MR
RSI_OVERBOUGHT_LEVEL     = 70
RSI_PERSISTENCE_LOOKBACK = 20    # window over which we count consecutive days
# Internal sub-weights (sum to 1.0)
HW_EXTENSION   = 0.40
HW_ATR_PCT     = 0.30
HW_RSI_PERSIST = 0.30
# ── Roadmap (NOT implemented yet — phase 2) ──────────────────────────────────
# HW_PARABOLIC_SLOPE — comparing SMA50 slope now vs 20 days ago.

# ── Confirmation ───────────────────────────────────────────────────────────────
VOLUME_SURGE  = 1.5
VOLUME_PERIOD = 20
CW_VOLUME = 0.65
CW_OBV    = 0.35

# ── Regime filter (active from the start — unlike MR) ────────────────────────
# Multiplier applied to the composite score — weighted, NOT a hard filter.
REGIME_MULTIPLIERS = {
    "bull":    1.10,
    "neutral": 1.00,
    "bear":    0.85,
}

# ── Output ────────────────────────────────────────────────────────────────────
TOP_N          = 20
MAX_PER_SECTOR = 4
MIN_SCORE      = 5.5


# ─────────────────────────────────────────────────────────────────────────────
# LOCAL TECHNICAL HELPERS (self-contained, same pattern as scorer_mr.py)
# ─────────────────────────────────────────────────────────────────────────────

def _sma(close: pd.Series, period: int) -> pd.Series:
    return close.rolling(period).mean()


def _roc(close: pd.Series, period: int) -> float:
    """Rate of Change — % price change over the last `period` days."""
    if len(close) <= period:
        return np.nan
    past = close.iloc[-period - 1]
    now  = close.iloc[-1]
    if pd.isna(past) or past == 0:
        return np.nan
    return (now / past) - 1


def _roc_at(close: pd.Series, period: int, as_of_idx: int) -> float:
    """
    Same as _roc but point-in-time — used by the backtester.
    as_of_idx: a positive integer index into the series (not a negative offset).
    """
    if as_of_idx - period < 0:
        return np.nan
    past = close.iloc[as_of_idx - period]
    now  = close.iloc[as_of_idx]
    if pd.isna(past) or past == 0:
        return np.nan
    return (now / past) - 1


def _consecutive_overbought_days(rsi: pd.Series, threshold: float = 70.0, lookback: int = 20) -> int:
    """Counts how many consecutive days (walking backward from the end) RSI > threshold."""
    window = rsi.iloc[-lookback:]
    count = 0
    for val in window.iloc[::-1]:
        if pd.isna(val) or val <= threshold:
            break
        count += 1
    return count


def _volume_ratio(volume: pd.Series, period: int = 20) -> float:
    avg_vol = volume.rolling(period).mean().iloc[-1]
    cur_vol = volume.iloc[-1]
    if pd.isna(avg_vol) or avg_vol == 0:
        return 1.0
    return float(cur_vol / avg_vol)


def _obv_slope(obv: pd.Series, days: int = 20) -> float:
    if len(obv) <= days:
        return 0.0
    return float(obv.iloc[-1] - obv.iloc[-days])


# ─────────────────────────────────────────────────────────────────────────────
# SCORING FUNCTIONS — Structure (graded, 0-10, not binary)
# ─────────────────────────────────────────────────────────────────────────────

def _score_price_vs_ma(pct_above_200: float, pct_above_150: float) -> float:
    """
    How healthily price sits above SMA150/SMA200.
    Monotonic curve (NOT an inverted-U — that's the Health layer's job).
    Negative (below the MA) → low score. Healthy margin → high plateau.
    """
    if pd.isna(pct_above_200) or pd.isna(pct_above_150):
        return 0.0

    combined = (pct_above_200 + pct_above_150) / 2

    if combined < -0.05:
        return 0.0
    elif combined < 0.0:
        return 2.0
    elif combined < 0.03:
        return 5.0
    elif combined < 0.08:
        return 7.5
    elif combined < 0.15:
        return 9.0
    else:
        return 10.0   # plateau — more distance doesn't add more here


def _score_ma_order(sma50: float, sma150: float, sma200: float) -> float:
    """
    Correct sequential order SMA50 > SMA150 > SMA200 (Stage 2 signature).
    Graded partial credit — not all-or-nothing.
    """
    if any(pd.isna(x) for x in (sma50, sma150, sma200)):
        return 0.0

    checks = [sma50 > sma150, sma150 > sma200, sma50 > sma200]
    passed = sum(checks)

    if passed == 3:
        return 10.0
    elif passed == 2:
        return 6.0
    elif passed == 1:
        return 3.0
    else:
        return 0.0


def _score_slope(slope: float) -> float:
    """SMA200 slope (pct_change over SLOPE_LOOKBACK_DAYS) — should be rising."""
    if pd.isna(slope):
        return 5.0  # neutral if history is missing

    if slope <= -0.02:
        return 0.0
    elif slope <= 0.0:
        return 3.0
    elif slope <= 0.01:
        return 6.0
    elif slope <= 0.03:
        return 8.5
    else:
        return 10.0


def _score_low_distance(pct_above_low: float) -> float:
    """Distance from the 52-week low — Minervini threshold is 25%, graded around it."""
    if pd.isna(pct_above_low):
        return 0.0

    if pct_above_low < 0.10:
        return 1.0
    elif pct_above_low < 0.20:
        return 4.0
    elif pct_above_low < MIN_ABOVE_LOW_PCT:
        return 6.5
    elif pct_above_low < 0.50:
        return 9.0
    else:
        return 10.0


def _score_high_proximity(pct_below_high: float) -> float:
    """
    Distance from the 52-week high — Minervini threshold is within 25%.
    pct_below_high = 0 or negative → new high (excellent).
    """
    if pd.isna(pct_below_high):
        return 0.0

    if pct_below_high <= 0.0:
        return 10.0   # new 52-week high
    elif pct_below_high < 0.10:
        return 9.0
    elif pct_below_high < MAX_BELOW_HIGH_PCT:
        return 7.0
    elif pct_below_high < 0.40:
        return 3.5
    else:
        return 1.0


# ─────────────────────────────────────────────────────────────────────────────
# SCORING FUNCTIONS — Momentum
# ─────────────────────────────────────────────────────────────────────────────

def _score_roc(roc_val: float) -> float:
    """Generic graded ROC score — used for all 3 momentum windows."""
    if pd.isna(roc_val):
        return 5.0

    if roc_val <= -0.10:
        return 0.0
    elif roc_val <= -0.03:
        return 2.0
    elif roc_val <= 0.0:
        return 4.0
    elif roc_val <= 0.05:
        return 6.0
    elif roc_val <= 0.10:
        return 7.5
    elif roc_val <= 0.20:
        return 9.0
    else:
        return 10.0


# ─────────────────────────────────────────────────────────────────────────────
# RS vs SPY — universe-level, cross-sectional (IBD-style)
# ─────────────────────────────────────────────────────────────────────────────

def _compute_rs_raw_score(close: pd.Series, as_of_idx: Optional[int] = None) -> float:
    """
    Weighted ROC composite (raw, BEFORE the rank) — quarter-based IBD convention.
    as_of_idx=None → last day (live). Otherwise point-in-time (backtest).
    """
    idx = len(close) - 1 if as_of_idx is None else as_of_idx

    r1 = _roc_at(close, RS_WINDOW_Q1, idx)
    r2 = _roc_at(close, RS_WINDOW_Q2, idx)
    r3 = _roc_at(close, RS_WINDOW_Q3, idx)
    r4 = _roc_at(close, RS_WINDOW_Q4, idx)

    parts, weights = [], []
    for r, w in [(r1, RSW_Q1), (r2, RSW_Q2), (r3, RSW_Q3), (r4, RSW_Q4)]:
        if pd.notna(r):
            parts.append(r * w)
            weights.append(w)

    if not weights:
        return np.nan

    # Re-normalize if a window is missing (e.g. recent IPO, <252 days of history)
    return sum(parts) / sum(weights)


def compute_universe_rs_ranks(
    data: pd.DataFrame,
    tickers: list[str],
    as_of_idx: Optional[int] = None,
) -> dict[str, float]:
    """
    Computes IBD-style percentile rank (1-99) for every ticker in the universe,
    against the ENTIRE universe — NOT against SPY directly.

    Called ONCE per date (live: once · backtest: weekly checkpoints) — not
    per-ticker, because the rank needs the whole universe simultaneously.
    """
    raw_scores: dict[str, float] = {}

    for ticker in tickers:
        try:
            close = data[ticker]["Close"].dropna()
            if len(close) < RS_WINDOW_Q1:
                continue
            raw = _compute_rs_raw_score(close, as_of_idx)
            if pd.notna(raw):
                raw_scores[ticker] = raw
        except Exception:
            continue

    if not raw_scores:
        return {}

    series = pd.Series(raw_scores)
    # Percentile rank 1-99 (pandas rank(pct=True) gives 0-1 → scale to 1-99)
    pct_ranks = series.rank(pct=True) * 98 + 1

    return pct_ranks.round(1).to_dict()


def _score_rs_rank(percentile: float) -> float:
    """Converts percentile rank (1-99) into a 0-10 score — simple linear scaling."""
    if pd.isna(percentile):
        return 5.0
    return round(percentile / 10.0, 2)


# ─────────────────────────────────────────────────────────────────────────────
# SCORING FUNCTIONS — Health / Sustainability
# ─────────────────────────────────────────────────────────────────────────────

def _score_extension(pct_above_sma50: float) -> float:
    """
    Inverted-U: too close to SMA50 = hasn't really started yet.
    Healthy margin = good. Too far = overextended/parabolic risk.
    """
    if pd.isna(pct_above_sma50):
        return 5.0

    if pct_above_sma50 < 0.0:
        return 2.0    # below SMA50 — not in a healthy uptrend
    elif pct_above_sma50 < 0.03:
        return 5.0    # just getting started
    elif pct_above_sma50 < 0.10:
        return 9.0    # healthy trend — sweet spot
    elif pct_above_sma50 < 0.18:
        return 7.0    # still fine but starting to stretch
    elif pct_above_sma50 < 0.25:
        return 4.0    # elevated — increased pullback risk
    else:
        return 1.5    # overextended / possibly parabolic


def _score_atr_health(percentile: float, regime: str) -> float:
    """
    ATR percentile as a RISK signal, not an opportunity signal (unlike the MR
    scanner where expansion was a bullish/capitulation signal — here, in
    trend-following, expansion signals blow-off top risk instead).
    """
    if pd.isna(percentile):
        return 5.0

    if regime == "compression":
        return 6.5   # a squeeze, not bad but not ideal here either
    elif regime == "expansion":
        # How deep into expansion determines how low the score goes
        if percentile > 90:
            return 1.5
        return 3.0
    else:
        return 8.5   # normal range — a more sustainable grind-up trend


def _score_rsi_persistence(days: int) -> float:
    """Fewer consecutive overbought days = healthier momentum."""
    if days <= 3:
        return 9.0
    elif days <= 7:
        return 6.5
    elif days <= 14:
        return 3.5
    else:
        return 1.0


# ─────────────────────────────────────────────────────────────────────────────
# SCORING FUNCTIONS — Confirmation
# ─────────────────────────────────────────────────────────────────────────────

def _score_volume_surge(vol_ratio: float) -> float:
    if pd.isna(vol_ratio):
        return 5.0

    if vol_ratio >= 2.5:
        return 10.0
    elif vol_ratio >= VOLUME_SURGE:
        return 8.0
    elif vol_ratio >= 1.0:
        return 6.0
    elif vol_ratio >= 0.7:
        return 4.0
    else:
        return 2.0


def _score_obv(slope: float) -> float:
    return 7.5 if slope > 0 else 3.0


# ─────────────────────────────────────────────────────────────────────────────
# MAIN SCORING FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

def compute_trend_scores(
    data:           pd.DataFrame,
    sectors:        Optional[dict] = None,
    regime:         Optional[str]  = None,
    tickers:        Optional[list[str]] = None,
    top_n:          int   = TOP_N,
    max_per_sector: int   = MAX_PER_SECTOR,
    min_score:      float = MIN_SCORE,
    verbose:        bool  = False,
    # ── Layer weights — override from the CONFIG cell ─────────────────────────
    w_structure:    float = None,
    w_momentum:     float = None,
    w_rs:           float = None,
    w_health:       float = None,
    w_confirmation: float = None,
    # ── Structure params ───────────────────────────────────────────────────────
    sma_fast:              int   = None,
    sma_mid:               int   = None,
    sma_slow:              int   = None,
    slope_lookback_days:   int   = None,
    min_above_low_pct:     float = None,
    max_below_high_pct:    float = None,
    lookback_52w:          int   = None,
    # ── Momentum params ────────────────────────────────────────────────────────
    mom_window_fast: int = None,
    mom_window_mid:  int = None,
    mom_window_slow: int = None,
    # ── Health params ──────────────────────────────────────────────────────────
    atr_pct_lookback:          int   = None,
    rsi_overbought_level:      float = None,
    rsi_persistence_lookback:  int   = None,
    # ── Confirmation params ────────────────────────────────────────────────────
    volume_surge:   float = None,
    volume_period:  int   = None,
    # ── Regime ──────────────────────────────────────────────────────────────────
    regime_multipliers: dict = None,
) -> list[dict]:
    """
    Main scoring function — 100% technical, 5-layer weighted composite.

    IMPORTANT: the RS layer needs the whole universe, so it's computed in a
    SEPARATE first pass (compute_universe_rs_ranks) before the per-ticker loop.
    """

    # ── Fall back to module-level defaults ────────────────────────────────────
    _w_structure    = w_structure    if w_structure    is not None else W_STRUCTURE
    _w_momentum     = w_momentum     if w_momentum     is not None else W_MOMENTUM
    _w_rs           = w_rs           if w_rs           is not None else W_RS
    _w_health       = w_health       if w_health       is not None else W_HEALTH
    _w_confirmation = w_confirmation if w_confirmation is not None else W_CONFIRMATION

    _sma_fast  = sma_fast  if sma_fast  is not None else SMA_FAST
    _sma_mid   = sma_mid   if sma_mid   is not None else SMA_MID
    _sma_slow  = sma_slow  if sma_slow  is not None else SMA_SLOW
    _slope_lb  = slope_lookback_days if slope_lookback_days is not None else SLOPE_LOOKBACK_DAYS
    _min_above_low  = min_above_low_pct  if min_above_low_pct  is not None else MIN_ABOVE_LOW_PCT
    _max_below_high = max_below_high_pct if max_below_high_pct is not None else MAX_BELOW_HIGH_PCT
    _lookback_52w   = lookback_52w if lookback_52w is not None else LOOKBACK_52W

    _mom_fast = mom_window_fast if mom_window_fast is not None else MOM_WINDOW_FAST
    _mom_mid  = mom_window_mid  if mom_window_mid  is not None else MOM_WINDOW_MID
    _mom_slow = mom_window_slow if mom_window_slow is not None else MOM_WINDOW_SLOW

    _atr_lb          = atr_pct_lookback if atr_pct_lookback is not None else ATR_PCT_LOOKBACK
    _rsi_ob_level    = rsi_overbought_level if rsi_overbought_level is not None else RSI_OVERBOUGHT_LEVEL
    _rsi_persist_lb  = rsi_persistence_lookback if rsi_persistence_lookback is not None else RSI_PERSISTENCE_LOOKBACK

    _vol_surge  = volume_surge  if volume_surge  is not None else VOLUME_SURGE
    _vol_period = volume_period if volume_period is not None else VOLUME_PERIOD

    _regime_mult = regime_multipliers if regime_multipliers is not None else REGIME_MULTIPLIERS

    _sectors = sectors if sectors is not None else {}

    available = data.columns.get_level_values(0).unique().tolist()
    targets   = tickers if tickers else available

    # ── Step 1: universe-level RS ranks (once, not per-ticker) ───────────────
    rs_ranks = compute_universe_rs_ranks(data, targets)

    results: list[dict] = []
    filtered_out = {"no_data": 0}

    for ticker in targets:
        if ticker not in available:
            filtered_out["no_data"] += 1
            continue

        try:
            df = data[ticker].dropna(how="all")
            if len(df) < _lookback_52w:
                filtered_out["no_data"] += 1
                continue

            close  = df["Close"]
            high   = df["High"]
            low    = df["Low"]
            volume = df["Volume"]
            price  = close.iloc[-1]

            # ── Structure ───────────────────────────────────────────────────
            sma50  = _sma(close, _sma_fast).iloc[-1]
            sma150 = _sma(close, _sma_mid).iloc[-1]
            sma200 = _sma(close, _sma_slow).iloc[-1]

            pct_above_200 = (price - sma200) / sma200 if pd.notna(sma200) and sma200 != 0 else np.nan
            pct_above_150 = (price - sma150) / sma150 if pd.notna(sma150) and sma150 != 0 else np.nan

            sma200_series = _sma(close, _sma_slow)
            slope = _sma_slope(sma200_series, _slope_lb).iloc[-1]

            low_52w  = low.iloc[-_lookback_52w:].min()
            high_52w = high.iloc[-_lookback_52w:].max()
            pct_above_low  = (price - low_52w) / low_52w if low_52w else np.nan
            pct_below_high = (high_52w - price) / high_52w if high_52w else np.nan

            s_price_ma  = _score_price_vs_ma(pct_above_200, pct_above_150)
            s_ma_order  = _score_ma_order(sma50, sma150, sma200)
            s_slope     = _score_slope(slope)
            s_low_dist  = _score_low_distance(pct_above_low)
            s_high_prox = _score_high_proximity(pct_below_high)

            structure_score = round(
                s_price_ma  * SW_PRICE_VS_MA +
                s_ma_order  * SW_MA_ORDER +
                s_slope     * SW_SLOPE +
                s_low_dist  * SW_LOW_DISTANCE +
                s_high_prox * SW_HIGH_PROXIMITY,
                2
            )

            # ── Momentum ────────────────────────────────────────────────────
            roc_fast = _roc(close, _mom_fast)
            roc_mid  = _roc(close, _mom_mid)
            roc_slow = _roc(close, _mom_slow)

            s_roc_fast = _score_roc(roc_fast)
            s_roc_mid  = _score_roc(roc_mid)
            s_roc_slow = _score_roc(roc_slow)

            momentum_score = round(
                s_roc_fast * MW_FAST +
                s_roc_mid  * MW_MID +
                s_roc_slow * MW_SLOW,
                2
            )

            # ── RS vs SPY (universe rank, already computed) ──────────────────
            rs_percentile = rs_ranks.get(ticker, np.nan)
            rs_score = _score_rs_rank(rs_percentile)

            # ── Health ──────────────────────────────────────────────────────
            pct_above_sma50 = (price - sma50) / sma50 if pd.notna(sma50) and sma50 != 0 else np.nan
            atr_pct, atr_regime = _compute_atr_percentile(high, low, close, lookback=_atr_lb)
            rsi_series = _compute_rsi(close)
            persist_days = _consecutive_overbought_days(rsi_series, _rsi_ob_level, _rsi_persist_lb)

            s_extension   = _score_extension(pct_above_sma50)
            s_atr_health  = _score_atr_health(atr_pct, atr_regime)
            s_rsi_persist = _score_rsi_persistence(persist_days)

            health_score = round(
                s_extension   * HW_EXTENSION +
                s_atr_health  * HW_ATR_PCT +
                s_rsi_persist * HW_RSI_PERSIST,
                2
            )

            # ── Confirmation ────────────────────────────────────────────────
            vol_ratio = _volume_ratio(volume, _vol_period)
            obv = _compute_obv(close, volume)
            obv_slope_val = _obv_slope(obv, _vol_period)

            s_volume = _score_volume_surge(vol_ratio)
            s_obv = _score_obv(obv_slope_val)

            confirmation_score = round(
                s_volume * CW_VOLUME +
                s_obv    * CW_OBV,
                2
            )

            # ── Composite (weighted, no hard gates) ──────────────────────────
            composite = round(
                structure_score    * _w_structure +
                momentum_score     * _w_momentum +
                rs_score           * _w_rs +
                health_score       * _w_health +
                confirmation_score * _w_confirmation,
                2
            )

            # ── Regime multiplier (weighted adjustment, NOT a hard filter) ───
            regime_key = regime if regime in _regime_mult else "neutral"
            mult = _regime_mult.get(regime_key, 1.0)
            composite_final = round(min(10.0, composite * mult), 2)

            # ── Hard filter: min score (same pattern as the MR scanner) ──────
            if composite_final < min_score:
                continue

            # ── Setup label ───────────────────────────────────────────────────
            if composite_final >= 7.5:
                setup = "Strong"
            elif composite_final >= 6.0:
                setup = "Watchlist"
            else:
                setup = "Weak"

            # ── ATR-based levels (placeholder — tunable; trend-following often
            #     wants a wider trailing stop than mean-reversion) ─────────────
            atr_val = _compute_atr(high, low, close, period=14).iloc[-1]
            stop_loss  = round(price - 2.0 * atr_val, 2)
            target_1   = round(price + 2.0 * atr_val, 2)
            target_2   = round(price + 4.0 * atr_val, 2)
            entry_low  = round(price - 0.3 * atr_val, 2)
            entry_high = round(price + 0.5 * atr_val, 2)
            risk = price - stop_loss
            rr_ratio = round((target_2 - price) / risk, 2) if risk > 0 else None

            results.append({
                "ticker":          ticker,
                "composite_score": composite_final,
                "composite_raw":   composite,
                "regime_used":     regime_key,
                "regime_mult":     mult,
                "setup":           setup,
                "sector":          _sectors.get(ticker, "Unknown"),
                "price":           round(price, 2),
                "atr":             round(atr_val, 2) if pd.notna(atr_val) else None,
                # Layer scores
                "s_structure":     structure_score,
                "s_momentum":      momentum_score,
                "s_rs":            rs_score,
                "s_health":        health_score,
                "s_confirmation":  confirmation_score,
                # Structure breakdown
                "pct_above_sma200":   round(pct_above_200 * 100, 1) if pd.notna(pct_above_200) else None,
                "pct_above_sma150":   round(pct_above_150 * 100, 1) if pd.notna(pct_above_150) else None,
                "sma200_slope":       round(slope * 100, 2) if pd.notna(slope) else None,
                "pct_above_52w_low":  round(pct_above_low * 100, 1) if pd.notna(pct_above_low) else None,
                "pct_below_52w_high": round(pct_below_high * 100, 1) if pd.notna(pct_below_high) else None,
                # Momentum breakdown
                "roc_fast": round(roc_fast * 100, 1) if pd.notna(roc_fast) else None,
                "roc_mid":  round(roc_mid * 100, 1) if pd.notna(roc_mid) else None,
                "roc_slow": round(roc_slow * 100, 1) if pd.notna(roc_slow) else None,
                # RS
                "rs_percentile": rs_percentile,
                # Health breakdown
                "pct_above_sma50": round(pct_above_sma50 * 100, 1) if pd.notna(pct_above_sma50) else None,
                "atr_percentile":  atr_pct,
                "atr_regime":      atr_regime,
                "rsi_persist_days": persist_days,
                # Confirmation breakdown
                "vol_ratio": round(vol_ratio, 2),
                # Levels
                "entry_low":  entry_low,
                "entry_high": entry_high,
                "stop_loss":  stop_loss,
                "target_1":   target_1,
                "target_2":   target_2,
                "rr_ratio":   rr_ratio,
            })

        except Exception as e:
            if verbose:
                print(f"Warning: {ticker}: {e}")
            filtered_out["no_data"] += 1
            continue

    # ── Ranking ───────────────────────────────────────────────────────────────
    results.sort(key=lambda x: x["composite_score"], reverse=True)

    # ── Diversification ───────────────────────────────────────────────────────
    sector_counts: dict[str, int] = {}
    diversified = []
    for r in results:
        sector = r["sector"]
        count  = sector_counts.get(sector, 0)
        if count < max_per_sector:
            r["rank"] = len(diversified) + 1
            diversified.append(r)
            sector_counts[sector] = count + 1
        if len(diversified) >= top_n:
            break

    # ── Filter summary ────────────────────────────────────────────────────────
    total  = len(targets)
    passed = len(results)
    print(f"\n  TREND SCANNER — FILTER SUMMARY ({total} tickers)")
    print(f"  {'-'*40}")
    print(f"  No data / errors : {filtered_out['no_data']:>4}")
    print(f"  Score < {min_score:.1f}       : {total - filtered_out['no_data'] - passed:>4}")
    print(f"  {'-'*40}")
    print(f"  Passed           : {passed:>4}")
    print(f"  Final (diversif.): {len(diversified):>4}")

    return diversified


# ─────────────────────────────────────────────────────────────────────────────
# OUTPUT
# ─────────────────────────────────────────────────────────────────────────────

def to_dataframe(scored: list[dict]) -> pd.DataFrame:
    """Returns a DataFrame for display in the notebook."""
    rows = []
    for s in scored:
        rows.append({
            "Rank":     s["rank"],
            "Ticker":   s["ticker"],
            "Sector":   s["sector"],
            "Score":    s["composite_score"],
            "Setup":    s["setup"],
            "Regime":   f"{s['regime_used']} (x{s['regime_mult']})",
            # Layers
            "Structure": s["s_structure"],
            "Momentum":  s["s_momentum"],
            "RS":        s["s_rs"],
            "RS_Pctile": s["rs_percentile"],
            "Health":    s["s_health"],
            "Confirm":   s["s_confirmation"],
            # Key raw metrics
            "%>SMA200":     s["pct_above_sma200"],
            "SMA200_Slope%": s["sma200_slope"],
            "ROC63d%":      s["roc_slow"],
            "%>SMA50":      s["pct_above_sma50"],
            "ATR_Pct":      s["atr_percentile"],
            "RSI_OB_Days":  s["rsi_persist_days"],
            "Vol_Ratio":    s["vol_ratio"],
            # Levels
            "Price": s["price"],
            "ATR":   s["atr"],
            "Stop":  s["stop_loss"],
            "T2":    s["target_2"],
            "R/R":   s["rr_ratio"],
        })
    return pd.DataFrame(rows)


def print_trend_report(scored: list[dict]) -> None:
    """Terminal report — detailed table, same style as print_mr_report."""
    now = datetime.now().strftime("%d/%m/%Y %H:%M")

    print(f"\n{'='*72}")
    print(f"  TREND / HYPE SCANNER (Minervini Template) — TOP {len(scored)}")
    print(f"  {now}")
    print(f"{'='*72}\n")

    for s in scored:
        rr_str = f"{s['rr_ratio']:.1f}x" if s["rr_ratio"] else "N/A"

        print(
            f"#{s['rank']:<3} {s['ticker']:<6} "
            f"Score: {s['composite_score']:.1f}  {s['setup']}  "
            f"[regime: {s['regime_used']} x{s['regime_mult']}]"
        )
        print(
            f"     Structure={s['s_structure']:.1f}  "
            f"Momentum={s['s_momentum']:.1f}  "
            f"RS={s['s_rs']:.1f}({s['rs_percentile']})  "
            f"Health={s['s_health']:.1f}  "
            f"Confirm={s['s_confirmation']:.1f}"
        )
        print(
            f"     %>SMA200={s['pct_above_sma200']}%  "
            f"Slope={s['sma200_slope']}%  "
            f"ROC63d={s['roc_slow']}%  "
            f"%>SMA50={s['pct_above_sma50']}%  "
            f"ATR_Pct={s['atr_percentile']} ({s['atr_regime']})  "
            f"RSI_OB_days={s['rsi_persist_days']}"
        )
        print(
            f"     ${s['price']:.2f}  ATR=${s['atr']:.2f}  "
            f"Entry: ${s['entry_low']:.2f}-${s['entry_high']:.2f}  "
            f"Stop: ${s['stop_loss']:.2f}  "
            f"T2: ${s['target_2']:.2f}  "
            f"R/R: {rr_str}"
        )
        print(f"     {s['sector']}")
        print()

    # Sector distribution
    print(f"{'-'*72}")
    print(f"  SECTOR DISTRIBUTION:")
    sector_counts: dict[str, int] = {}
    for s in scored:
        sector_counts[s["sector"]] = sector_counts.get(s["sector"], 0) + 1
    for sector, count in sorted(sector_counts.items(), key=lambda x: -x[1]):
        bar = "#" * count
        print(f"    {sector:<35} {count}  {bar}")
    print(f"{'='*72}\n")

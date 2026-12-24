# backtester_trend.py
"""
Walk-forward backtester for the trend-following scanner (Minervini Trend
Template) — weekly review cadence, signal-based exits, 100% technical.

Architecture parity with the MR backtester (v3):
  - Calls the SAME low-level scoring helpers as the live scorer_trend.py,
    on a point-in-time slice of the data (no look-ahead). The backtest
    score-at-date matches exactly what the live scanner would produce on
    that same day.
  - Fully decoupled from Macro_analyzer.py / regime_bridge.py. The only
    regime layer is the autonomous regime_detector.py (VIX + SPY SMA200
    slope + market breadth) — no dependency on FRED/macro data.
  - No dependency on fundamentals data (same deferral as the MR repo).

Key differences from the MR backtester:
  - Review cadence is WEEKLY, not monthly (trend-following moves faster than
    mean-reversion, and the RS layer needs a weekly refresh anyway).
  - Regime is applied as a MULTIPLIER on the composite score (via
    scorer_trend.REGIME_MULTIPLIERS), not as a hard forced-exit rule. A
    weakening regime lowers the composite, which can trigger the ordinary
    score-deterioration exit — there is no separate bear-regime liquidation
    switch here (unlike the MR backtester's bear_regime_exit flag). This
    keeps the "everything weighted, no hard gates" philosophy consistent
    between the scorer and the backtester.
  - No separate SMA-break hard exit rule was added on purpose (see project
    discussion): the Structure layer already contains price-vs-SMA200/150
    information, so a deteriorating trend shows up in the composite score
    before the moving average technically breaks. Exits are handled by:
      1. ATR 3-phase stop (guard -> breakeven -> trailing) — safety net,
         reacts daily to sharp reversals.
      2. Weekly score-deterioration exit — reacts to the underlying trend
         weakening (Structure/Momentum/RS/Health/Confirmation all falling),
         which is typically earlier than a hard SMA break.
    If backtesting shows exits arriving too late (large giveback from peak
    before the position closes), a stricter Structure-only sub-threshold can
    be added later (still graded/weighted, not a hard SMA rule) — see roadmap
    note at the bottom of this file.

Usage:
    from backtester_trend import run_backtest_trend, print_backtest_report

    results = run_backtest_trend(
        data              = data,          # OHLCV MultiIndex DataFrame
        start_date        = "2021-01-01",
        end_date          = "2024-01-01",
        regime_detector   = regime_detector,  # optional, from regime_detector.py
    )
    print_backtest_report(results)
"""

import pandas as pd
import numpy as np
import yfinance as yf
import warnings
warnings.filterwarnings("ignore")

try:
    from .regime_detector import RegimeDetector
except ImportError:
    from regime_detector import RegimeDetector

# ── Trend scorer — reuse the SAME technical helpers as the live scanner ──────
try:
    from .scorer_trend import (
        _sma, _roc_at, _consecutive_overbought_days, _volume_ratio, _obv_slope,
        _score_price_vs_ma, _score_ma_order, _score_slope,
        _score_low_distance, _score_high_proximity,
        _score_roc,
        _compute_rs_raw_score, compute_universe_rs_ranks, _score_rs_rank,
        _score_extension, _score_atr_health, _score_rsi_persistence,
        _score_volume_surge, _score_obv,
        _compute_rsi, _compute_atr, _compute_atr_percentile, _compute_obv, _sma_slope,
        SMA_FAST, SMA_MID, SMA_SLOW, SLOPE_LOOKBACK_DAYS,
        MIN_ABOVE_LOW_PCT, MAX_BELOW_HIGH_PCT, LOOKBACK_52W,
        SW_PRICE_VS_MA, SW_MA_ORDER, SW_SLOPE, SW_LOW_DISTANCE, SW_HIGH_PROXIMITY,
        MOM_WINDOW_FAST, MOM_WINDOW_MID, MOM_WINDOW_SLOW,
        MW_FAST, MW_MID, MW_SLOW,
        ATR_PCT_LOOKBACK, RSI_OVERBOUGHT_LEVEL, RSI_PERSISTENCE_LOOKBACK,
        HW_EXTENSION, HW_ATR_PCT, HW_RSI_PERSIST,
        VOLUME_SURGE, VOLUME_PERIOD, CW_VOLUME, CW_OBV,
        W_STRUCTURE, W_MOMENTUM, W_RS, W_HEALTH, W_CONFIRMATION,
        REGIME_MULTIPLIERS,
    )
except ImportError:
    from scorer_trend import (
        _sma, _roc_at, _consecutive_overbought_days, _volume_ratio, _obv_slope,
        _score_price_vs_ma, _score_ma_order, _score_slope,
        _score_low_distance, _score_high_proximity,
        _score_roc,
        _compute_rs_raw_score, compute_universe_rs_ranks, _score_rs_rank,
        _score_extension, _score_atr_health, _score_rsi_persistence,
        _score_volume_surge, _score_obv,
        _compute_rsi, _compute_atr, _compute_atr_percentile, _compute_obv, _sma_slope,
        SMA_FAST, SMA_MID, SMA_SLOW, SLOPE_LOOKBACK_DAYS,
        MIN_ABOVE_LOW_PCT, MAX_BELOW_HIGH_PCT, LOOKBACK_52W,
        SW_PRICE_VS_MA, SW_MA_ORDER, SW_SLOPE, SW_LOW_DISTANCE, SW_HIGH_PROXIMITY,
        MOM_WINDOW_FAST, MOM_WINDOW_MID, MOM_WINDOW_SLOW,
        MW_FAST, MW_MID, MW_SLOW,
        ATR_PCT_LOOKBACK, RSI_OVERBOUGHT_LEVEL, RSI_PERSISTENCE_LOOKBACK,
        HW_EXTENSION, HW_ATR_PCT, HW_RSI_PERSIST,
        VOLUME_SURGE, VOLUME_PERIOD, CW_VOLUME, CW_OBV,
        W_STRUCTURE, W_MOMENTUM, W_RS, W_HEALTH, W_CONFIRMATION,
        REGIME_MULTIPLIERS,
    )


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _get_weekly_dates(
    start_date:   str,
    end_date:     str,
    data_index:   pd.DatetimeIndex,
    target_weekday: int = 1,   # 0=Monday, 1=Tuesday, ... matches the live demo
                                # portfolio's Tuesday trading cadence (avoids
                                # Monday gap opens).
) -> list[pd.Timestamp]:
    """
    One review date per calendar week, preferring `target_weekday`.
    If the target weekday isn't a trading day that week (holiday), falls
    back to the next available trading day within the same week.
    """
    start = pd.Timestamp(start_date)
    end   = pd.Timestamp(end_date)
    trading_days = data_index[(data_index >= start) & (data_index <= end)]

    weekly = []
    current_week = None
    week_candidate = None

    for day in trading_days:
        week_key = (day.isocalendar().year, day.isocalendar().week)
        if week_key != current_week:
            if week_candidate is not None:
                weekly.append(week_candidate)
            current_week = week_key
            week_candidate = day
        elif day.weekday() == target_weekday:
            week_candidate = day  # prefer the target weekday if seen later in the week
        elif week_candidate.weekday() != target_weekday and day.weekday() < week_candidate.weekday():
            pass  # keep the earliest seen day unless the target weekday shows up

    if week_candidate is not None:
        weekly.append(week_candidate)

    return weekly


def _compute_trend_score_at_date(
    df:           pd.DataFrame,
    date:         pd.Timestamp,
    rs_percentile: float,
    regime_name:  str = "neutral",
    weights:      dict | None = None,
) -> dict | None:
    """
    Point-in-time trend score — SAME formula as scorer_trend.compute_trend_scores(),
    for a single ticker/date, with no look-ahead (the dataframe is sliced to
    `date` before any calculation).

    `rs_percentile` is passed in because RS ranking needs the whole universe
    and is computed once per review date by the caller, not per ticker here.

    `weights` can contain both layer weights (w_structure, w_momentum, ...)
    and period/threshold overrides — same dict shape as passed to
    scorer_trend.compute_trend_scores(), so the CONFIG cell controls both the
    live scanner and the backtest.
    """
    w = weights or {}

    _sma_fast = w.get("sma_fast", SMA_FAST)
    _sma_mid  = w.get("sma_mid",  SMA_MID)
    _sma_slow = w.get("sma_slow", SMA_SLOW)
    _slope_lb = w.get("slope_lookback_days", SLOPE_LOOKBACK_DAYS)
    _lookback_52w = w.get("lookback_52w", LOOKBACK_52W)

    _mom_fast = w.get("mom_window_fast", MOM_WINDOW_FAST)
    _mom_mid  = w.get("mom_window_mid",  MOM_WINDOW_MID)
    _mom_slow = w.get("mom_window_slow", MOM_WINDOW_SLOW)

    _atr_lb         = w.get("atr_pct_lookback", ATR_PCT_LOOKBACK)
    _rsi_ob_level   = w.get("rsi_overbought_level", RSI_OVERBOUGHT_LEVEL)
    _rsi_persist_lb = w.get("rsi_persistence_lookback", RSI_PERSISTENCE_LOOKBACK)

    _vol_period = w.get("volume_period", VOLUME_PERIOD)

    _w_structure    = w.get("w_structure",    W_STRUCTURE)
    _w_momentum     = w.get("w_momentum",     W_MOMENTUM)
    _w_rs           = w.get("w_rs",           W_RS)
    _w_health       = w.get("w_health",       W_HEALTH)
    _w_confirmation = w.get("w_confirmation", W_CONFIRMATION)

    _regime_mult = w.get("regime_multipliers", REGIME_MULTIPLIERS)

    df_slice = df[df.index <= date]
    warmup = _lookback_52w + 5
    if len(df_slice) < warmup:
        return None

    close  = df_slice["Close"]
    high   = df_slice["High"]
    low    = df_slice["Low"]
    volume = df_slice["Volume"]

    price = close.iloc[-1]
    if price <= 0 or pd.isna(price):
        return None

    # ── Structure ───────────────────────────────────────────────────────────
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

    structure_score = round(
        _score_price_vs_ma(pct_above_200, pct_above_150) * SW_PRICE_VS_MA +
        _score_ma_order(sma50, sma150, sma200)            * SW_MA_ORDER +
        _score_slope(slope)                                * SW_SLOPE +
        _score_low_distance(pct_above_low)                 * SW_LOW_DISTANCE +
        _score_high_proximity(pct_below_high)              * SW_HIGH_PROXIMITY,
        2
    )

    # ── Momentum ────────────────────────────────────────────────────────────
    idx = len(close) - 1
    roc_fast = _roc_at(close, _mom_fast, idx)
    roc_mid  = _roc_at(close, _mom_mid,  idx)
    roc_slow = _roc_at(close, _mom_slow, idx)

    momentum_score = round(
        _score_roc(roc_fast) * MW_FAST +
        _score_roc(roc_mid)  * MW_MID +
        _score_roc(roc_slow) * MW_SLOW,
        2
    )

    # ── RS vs SPY (percentile already computed by the caller) ────────────────
    rs_score = _score_rs_rank(rs_percentile)

    # ── Health ──────────────────────────────────────────────────────────────
    pct_above_sma50 = (price - sma50) / sma50 if pd.notna(sma50) and sma50 != 0 else np.nan
    atr_pct, atr_regime = _compute_atr_percentile(high, low, close, lookback=_atr_lb)
    rsi_series = _compute_rsi(close)
    persist_days = _consecutive_overbought_days(rsi_series, _rsi_ob_level, _rsi_persist_lb)

    health_score = round(
        _score_extension(pct_above_sma50)          * HW_EXTENSION +
        _score_atr_health(atr_pct, atr_regime)      * HW_ATR_PCT +
        _score_rsi_persistence(persist_days)        * HW_RSI_PERSIST,
        2
    )

    # ── Confirmation ────────────────────────────────────────────────────────
    vol_ratio = _volume_ratio(volume, _vol_period)
    obv = _compute_obv(close, volume)
    obv_slope_val = _obv_slope(obv, _vol_period)

    confirmation_score = round(
        _score_volume_surge(vol_ratio) * CW_VOLUME +
        _score_obv(obv_slope_val)      * CW_OBV,
        2
    )

    # ── Composite (weighted, no hard gates) ───────────────────────────────────
    composite = round(
        structure_score    * _w_structure +
        momentum_score     * _w_momentum +
        rs_score           * _w_rs +
        health_score       * _w_health +
        confirmation_score * _w_confirmation,
        2
    )

    # ── Regime multiplier (weighted adjustment, not a hard filter) ───────────
    regime_key = regime_name if regime_name in _regime_mult else "neutral"
    mult = _regime_mult.get(regime_key, 1.0)
    composite_final = round(min(10.0, composite * mult), 2)

    atr_val = _compute_atr(high, low, close, period=14).iloc[-1]
    if pd.isna(atr_val) or atr_val <= 0:
        return None

    return {
        "signal_score": composite_final,
        "signal_score_raw": composite,
        "price":        round(price, 2),
        "atr":          round(atr_val, 2),
        "stop_loss":    round(price - 2.0 * atr_val, 2),
        "target_2":     round(price + 4.0 * atr_val, 2),
        "regime":       regime_key,
    }


def _check_exit_daily(
    pos:            dict,
    period_data:    pd.DataFrame,
    max_hold_days:  int,
    atr_trail_mult: float = 2.5,
) -> tuple:
    """
    3-phase stop logic — same design as the MR backtester's price-action exit,
    re-implemented locally (this repo stays independent of the MR repo's code,
    the MR backtester is used only as an architecture template, not imported).

    Phase 1 - Guard period (first guard_days):
        Only the hard floor = entry - hard_floor_atr x ATR is active.
        No trailing yet — gives the position room to develop.

    Phase 2 - Breakeven (after the guard period, if not yet profitable):
        Stop = entry price (lock breakeven, zero out downside risk).

    Phase 3 - ATR Trailing (only once close > entry + trail_trigger_atr x ATR):
        Stop = peak - atr_trail_mult x ATR(at entry).
        Lets winners run.

    Returns (exit_reason, exit_price, exit_date) or (None, None, None).
    """
    entry_price  = pos["entry_price"]
    atr_at_entry = pos.get("atr_at_entry") or (entry_price * 0.02)
    entry_date   = pos["entry_date"]
    peak_price   = pos.get("peak_price", entry_price)

    guard_days     = pos.get("guard_days", 15)
    hard_floor_atr = pos.get("hard_floor_atr", 3.0)
    trail_trigger  = pos.get("trail_trigger_atr", 1.0)

    hard_floor = entry_price - hard_floor_atr * atr_at_entry

    for day, row in period_data.iterrows():
        high_today  = row["High"]
        low_today   = row["Low"]
        close_today = row["Close"]
        days_held   = (day - entry_date).days

        if high_today > peak_price:
            peak_price = high_today
            pos["peak_price"] = peak_price

        trail_stop = peak_price - atr_trail_mult * atr_at_entry
        profit_trigger_price = entry_price + trail_trigger * atr_at_entry

        if days_held < guard_days:
            current_stop = hard_floor
            stop_phase   = "guard"
        elif peak_price >= profit_trigger_price:
            current_stop = max(trail_stop, entry_price)
            stop_phase   = "trail"
        else:
            current_stop = entry_price
            stop_phase   = "breakeven"

        if low_today <= current_stop:
            return f"stop_{stop_phase}", round(current_stop, 2), day

        if high_today >= pos["target_2"]:
            return "target_2", pos["target_2"], day

        if days_held >= max_hold_days:
            return "max_hold", close_today, day

    return None, None, None


def _make_trade_record(
    pos:        dict,
    ticker:     str,
    exit_date:  pd.Timestamp,
    exit_price: float,
    pnl:        float,
    pnl_pct:    float,
    reason:     str,
) -> dict:
    entry_date = pos["entry_date"]
    hold_days  = (exit_date - entry_date).days if hasattr(exit_date, "date") else 0
    return {
        "ticker":       ticker,
        "entry_date":   entry_date.date() if hasattr(entry_date, "date") else entry_date,
        "exit_date":    exit_date.date()  if hasattr(exit_date,  "date") else exit_date,
        "entry_price":  pos["entry_price"],
        "exit_price":   exit_price,
        "shares":       pos["shares"],
        "pnl":          round(pnl, 2),
        "pnl_pct":      round(pnl_pct, 2),
        "exit_reason":  reason,
        "signal_score": pos.get("signal_score", 0),
        "hold_days":    hold_days,
        "regime":       pos.get("regime", "neutral"),
    }


def _analyze_signal_reliability(trades_df: pd.DataFrame) -> dict:
    if trades_df.empty:
        return {}

    analysis = {}

    if "regime" in trades_df.columns:
        for regime in ["bull", "neutral", "bear"]:
            regime_trades = trades_df[trades_df["regime"] == regime]
            if len(regime_trades) == 0:
                continue
            wins  = (regime_trades["pnl_pct"] > 0).sum()
            total = len(regime_trades)
            analysis[f"regime_{regime}"] = {
                "n_trades": total,
                "win_rate": round(wins / total * 100, 1),
                "avg_pnl":  round(regime_trades["pnl_pct"].mean(), 2),
                "avg_win":  round(regime_trades[regime_trades["pnl_pct"] > 0]["pnl_pct"].mean(), 2) if wins > 0 else 0,
                "avg_loss": round(regime_trades[regime_trades["pnl_pct"] <= 0]["pnl_pct"].mean(), 2) if (total - wins) > 0 else 0,
            }

    if "signal_score" in trades_df.columns:
        bins   = [0, 6.0, 6.5, 7.0, 7.5, 10.0]
        labels = ["<6.0", "6.0-6.5", "6.5-7.0", "7.0-7.5", ">7.5"]
        tdf = trades_df.copy()
        tdf["score_bucket"] = pd.cut(tdf["signal_score"], bins=bins, labels=labels, right=True)
        for bucket in labels:
            bt = tdf[tdf["score_bucket"] == bucket]
            if len(bt) == 0:
                continue
            wins = (bt["pnl_pct"] > 0).sum()
            analysis[f"score_{bucket}"] = {
                "n_trades": len(bt),
                "win_rate": round(wins / len(bt) * 100, 1),
                "avg_pnl":  round(bt["pnl_pct"].mean(), 2),
            }

    if "exit_reason" in trades_df.columns:
        for reason in trades_df["exit_reason"].unique():
            rt = trades_df[trades_df["exit_reason"] == reason]
            analysis[f"exit_{reason}"] = {
                "n_trades": len(rt),
                "avg_pnl":  round(rt["pnl_pct"].mean(), 2),
                "avg_hold": round(rt["hold_days"].mean(), 1) if "hold_days" in rt.columns else None,
            }

    return analysis


# ─────────────────────────────────────────────────────────────────────────────
# MAIN FUNCTION — run_backtest_trend
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest_trend(
    data:              pd.DataFrame,
    start_date:        str   = "2021-01-01",
    end_date:          str   = None,
    initial_capital:   float = 10_000,

    # Regime — autonomous RegimeDetector (VIX+SPY+breadth), no macro dependency.
    # Used only to label the regime per date; the effect on scoring is a
    # composite multiplier (see scorer_trend.REGIME_MULTIPLIERS), not a hard
    # forced-exit rule.
    regime_detector:   "RegimeDetector | None" = None,

    # Position sizing
    top_n:             int   = 5,
    signal_threshold:  float = 6.5,
    max_hold_days:     int   = 365,

    # ATR 3-phase stop
    atr_trail_mult:    float = 2.5,
    guard_days:        int   = 15,
    hard_floor_atr:    float = 3.0,
    trail_trigger_atr: float = 1.0,

    # Weekly score-deterioration exit
    exit_score_threshold: float = 5.0,

    # Weekly review cadence
    target_weekday:    int = 1,   # 0=Monday, 1=Tuesday (default, matches live cadence)

    # Benchmark
    benchmark_ticker:  str   = "SPY",

    # Scorer weight overrides (dict) — forwarded to the point-in-time scorer
    scorer_weights:    dict  = None,
) -> dict:
    """
    Signal-based walk-forward backtest for the trend-following scanner.
    100% technical, no fundamentals, no macro dependency.

    Exit logic:
    ───────────
    each week -> re-score every open position
          if score < exit_score_threshold  -> close (signal deterioration)
          if stop/target/max_hold hit      -> close (price action)
          else                              -> HOLD, do nothing
        New positions open only if there is free capital + free slots.
    """
    if end_date is None:
        end_date = data.index[-1].strftime("%Y-%m-%d")

    use_regime = regime_detector is not None
    mode_label = "trend-v1-signal-exit"
    if use_regime:
        mode_label += "-regime"

    print(f"\nBacktesting: {start_date} -> {end_date}  [{mode_label}]")
    print(f"   Top {top_n} | Threshold: {signal_threshold} | Exit threshold: {exit_score_threshold}")
    print(f"   3-phase stop: guard={guard_days}d hard={hard_floor_atr}xATR trail={atr_trail_mult}xATR trigger=+{trail_trigger_atr}xATR")
    print(f"   Review cadence: weekly (target weekday={target_weekday})")

    available_tickers = data.columns.get_level_values(0).unique().tolist()
    weekly_dates = _get_weekly_dates(start_date, end_date, data.index, target_weekday)

    # ── Warm-up guard ──────────────────────────────────────────────────────────
    warmup_needed = LOOKBACK_52W + 5
    valid_dates = [d for d in weekly_dates if (data.index < d).sum() >= warmup_needed]
    skipped = len(weekly_dates) - len(valid_dates)
    if skipped:
        print(f"   Warning: {skipped} date(s) skipped (warm-up {warmup_needed} rows)")
    weekly_dates = valid_dates

    print(f"   Weekly review dates: {len(weekly_dates)}")
    print(f"   Universe: {len(available_tickers)} tickers\n")

    # ── Benchmark ──────────────────────────────────────────────────────────────
    benchmark_return = 0.0
    benchmark_series = None
    try:
        start_ts = pd.Timestamp(start_date)
        end_ts   = pd.Timestamp(end_date)
        bm_raw = yf.download(
            benchmark_ticker,
            start       = (start_ts - pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
            end         = (end_ts   + pd.Timedelta(days=10)).strftime("%Y-%m-%d"),
            progress    = False,
            auto_adjust = True,
        )
        if bm_raw is not None and not bm_raw.empty:
            if isinstance(bm_raw.columns, pd.MultiIndex):
                bm_raw.columns = bm_raw.columns.get_level_values(0)
            bm_raw.index = pd.to_datetime(bm_raw.index).tz_localize(None)
            bm_range = bm_raw[(bm_raw.index >= start_ts) & (bm_raw.index <= end_ts)]
            if len(bm_range) >= 2:
                bm_s = bm_range["Close"].iloc[0]
                bm_e = bm_range["Close"].iloc[-1]
                benchmark_return = round((bm_e - bm_s) / bm_s * 100, 2)
                # Normalized to the same initial capital, so it can be plotted
                # directly against the strategy's equity curve.
                benchmark_series = (bm_range["Close"] / bm_s) * initial_capital
                print(f"   {benchmark_ticker}: {bm_s:.2f} -> {bm_e:.2f}  ({benchmark_return:+.2f}%)\n")
    except Exception as e:
        print(f"   Warning: benchmark ({benchmark_ticker}) download failed: {e}\n")

    # ── State ──────────────────────────────────────────────────────────────────
    capital      = initial_capital
    portfolio    = {}
    equity_curve = []
    all_trades   = []
    last_review  = None

    # ── Weekly review loop ────────────────────────────────────────────────────
    for review_date in weekly_dates:

        regime_name = regime_detector.get_regime(review_date) if use_regime else "neutral"

        # ── 1. Intra-week stop/target check (daily price action) ─────────────
        period_start = last_review if last_review else pd.Timestamp(start_date)
        to_close_stops = []

        for ticker, pos in portfolio.items():
            if ticker not in available_tickers:
                to_close_stops.append((ticker, "delisted", review_date, pos["entry_price"]))
                continue

            ticker_df = data[ticker].dropna()
            period_data = ticker_df[
                (ticker_df.index > period_start) &
                (ticker_df.index <= review_date)
            ]
            if period_data.empty:
                continue

            reason, exit_price, exit_date = _check_exit_daily(
                pos, period_data,
                max_hold_days = pos.get("max_hold_days", max_hold_days),
                atr_trail_mult = atr_trail_mult,
            )
            if reason:
                to_close_stops.append((ticker, reason, exit_date, exit_price))

        for ticker, reason, exit_date, exit_price in to_close_stops:
            if ticker not in portfolio:
                continue
            pos = portfolio.pop(ticker)
            pnl = (exit_price - pos["entry_price"]) * pos["shares"]
            pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100
            capital += pos["shares"] * exit_price
            all_trades.append(_make_trade_record(pos, ticker, exit_date, exit_price, pnl, pnl_pct, reason))

        # ── 2. Universe-wide RS ranks for this review date (once, not per-ticker) ─
        data_sliced = data[data.index <= review_date]
        rs_ranks = compute_universe_rs_ranks(data_sliced, available_tickers)

        # ── 3. Weekly score-deterioration check on open positions ────────────
        to_close_signal = []

        for ticker, pos in portfolio.items():
            if ticker not in available_tickers:
                continue

            ticker_df = data[ticker].dropna()
            rs_pct = rs_ranks.get(ticker, np.nan)
            re_scored = _compute_trend_score_at_date(
                ticker_df, review_date, rs_pct,
                regime_name = regime_name,
                weights     = scorer_weights,
            )
            if re_scored is None:
                continue

            if re_scored["signal_score"] >= exit_score_threshold:
                if re_scored["atr"] > 0:
                    pos["atr_at_entry"] = re_scored["atr"]  # rolling ATR update
                continue

            avail = ticker_df[ticker_df.index <= review_date]
            exit_price = avail["Close"].iloc[-1] if not avail.empty else pos["entry_price"]
            to_close_signal.append((ticker, "score_deterioration", review_date, exit_price))

        for ticker, reason, exit_date, exit_price in to_close_signal:
            if ticker not in portfolio:
                continue
            pos = portfolio.pop(ticker)
            pnl = (exit_price - pos["entry_price"]) * pos["shares"]
            pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100
            capital += pos["shares"] * exit_price
            all_trades.append(_make_trade_record(pos, ticker, exit_date, exit_price, pnl, pnl_pct, reason))

        # ── 4. Scan universe for new opportunities ────────────────────────────
        slots_available = top_n - len(portfolio)
        n_new_opens = 0

        if slots_available > 0 and capital > 100:
            scored = []
            for ticker in available_tickers:
                if ticker in portfolio:
                    continue
                try:
                    ticker_df = data[ticker].dropna()
                    rs_pct = rs_ranks.get(ticker, np.nan)
                    result = _compute_trend_score_at_date(
                        ticker_df, review_date, rs_pct,
                        regime_name = regime_name,
                        weights     = scorer_weights,
                    )
                    if result and result["signal_score"] >= signal_threshold:
                        scored.append((ticker, result))
                except Exception:
                    continue

            scored.sort(key=lambda x: x[1]["signal_score"], reverse=True)
            candidates = scored[:slots_available]

            if candidates:
                per_slot_capital = capital / top_n
                for ticker, result in candidates:
                    entry_price = result["price"]
                    if entry_price <= 0 or np.isnan(entry_price):
                        continue

                    allocated = min(per_slot_capital, capital)
                    if allocated <= 0:
                        continue

                    shares = allocated / entry_price
                    capital -= shares * entry_price
                    n_new_opens += 1

                    portfolio[ticker] = {
                        "shares":            shares,
                        "entry_price":       entry_price,
                        "stop_loss":         result["stop_loss"],
                        "target_2":          result["target_2"],
                        "peak_price":        entry_price,
                        "atr_at_entry":      result["atr"],
                        "entry_date":        review_date,
                        "signal_score":      result["signal_score"],
                        "regime":            regime_name,
                        "max_hold_days":     max_hold_days,
                        "guard_days":        guard_days,
                        "hard_floor_atr":    hard_floor_atr,
                        "trail_trigger_atr": trail_trigger_atr,
                    }

        # ── 5. Equity snapshot ─────────────────────────────────────────────────
        invested_value = sum(
            pos["shares"] * (
                data[t].loc[review_date, "Close"]
                if t in available_tickers and review_date in data[t].index
                else pos["entry_price"]
            )
            for t, pos in portfolio.items()
        )
        port_value = capital + invested_value
        deployed_pct = (invested_value / port_value * 100) if port_value > 0 else 0.0

        equity_curve.append({
            "date":            review_date,
            "portfolio_value": port_value,
            "cash":            capital,
            "invested":        invested_value,
            "deployed_pct":    round(deployed_pct, 1),
            "regime":          regime_name,
            "n_positions":     len(portfolio),
            "n_new":           n_new_opens,
        })

        print(
            f"  {review_date.date()} [{regime_name:<8}] "
            f"open={len(portfolio)} new={n_new_opens} "
            f"cash=${capital:,.0f} invested=${invested_value:,.0f} "
            f"({deployed_pct:.0f}% deployed) total=${port_value:,.0f}"
        )

        last_review = review_date

    # ── 6. Close remaining positions at end_date ──────────────────────────────
    end_ts    = pd.Timestamp(end_date)
    last_date = data.index[data.index <= end_ts][-1] if (data.index <= end_ts).any() else data.index[-1]

    for ticker, pos in list(portfolio.items()):
        if ticker not in available_tickers:
            continue
        ticker_df = data[ticker].dropna()
        avail = ticker_df[ticker_df.index <= last_date]
        if avail.empty:
            continue
        exit_price = avail["Close"].iloc[-1]
        pnl = (exit_price - pos["entry_price"]) * pos["shares"]
        pnl_pct = (exit_price - pos["entry_price"]) / pos["entry_price"] * 100
        capital += pos["shares"] * exit_price
        all_trades.append(
            _make_trade_record(pos, ticker, last_date, exit_price, pnl, pnl_pct, "end_of_backtest")
        )

    # ── Metrics ────────────────────────────────────────────────────────────────
    trades_df = pd.DataFrame(all_trades)
    equity_df = pd.DataFrame(equity_curve).set_index("date")

    total_return  = (capital - initial_capital) / initial_capital * 100
    n_years       = (pd.Timestamp(end_date) - pd.Timestamp(start_date)).days / 365.25
    annual_return = ((capital / initial_capital) ** (1 / n_years) - 1) * 100 if n_years > 0 else 0

    wins   = trades_df[trades_df["pnl_pct"] > 0]  if len(trades_df) > 0 else pd.DataFrame()
    losses = trades_df[trades_df["pnl_pct"] <= 0] if len(trades_df) > 0 else pd.DataFrame()
    win_rate = len(wins) / len(trades_df) * 100 if len(trades_df) > 0 else 0
    avg_win  = wins["pnl_pct"].mean()   if len(wins)   > 0 else 0
    avg_loss = losses["pnl_pct"].mean() if len(losses) > 0 else 0
    profit_factor = (
        (len(wins) * avg_win) / abs(len(losses) * avg_loss)
        if len(losses) > 0 and avg_loss != 0 else 0
    )

    equity_vals  = equity_df["portfolio_value"]
    rolling_max  = equity_vals.cummax()
    drawdowns    = (equity_vals - rolling_max) / rolling_max * 100
    max_drawdown = drawdowns.min() if not drawdowns.empty else 0

    avg_deployed_pct = equity_df["deployed_pct"].mean() if "deployed_pct" in equity_df.columns else 0.0

    sharpe = 0
    if len(trades_df) > 1:
        returns = trades_df["pnl_pct"] / 100
        sharpe = (returns.mean() / returns.std()) * np.sqrt(52) if returns.std() > 0 else 0

    reliability = _analyze_signal_reliability(trades_df)

    return {
        "summary": {
            "version":          "trend-v1",
            "start_date":       start_date,
            "end_date":         end_date,
            "mode":             mode_label,
            "initial_capital":  initial_capital,
            "final_capital":    round(capital, 2),
            "total_return":     round(total_return, 2),
            "annual_return":    round(annual_return, 2),
            "benchmark_ticker": benchmark_ticker,
            "benchmark_return": round(benchmark_return, 2),
            "outperformance":   round(total_return - benchmark_return, 2),
            "n_trades":         len(trades_df),
            "win_rate":         round(win_rate, 2),
            "avg_win":          round(avg_win, 2),
            "avg_loss":         round(avg_loss, 2),
            "profit_factor":    round(profit_factor, 2),
            "max_drawdown":     round(max_drawdown, 2),
            "sharpe_ratio":     round(sharpe, 2),
            "avg_deployed_pct": round(avg_deployed_pct, 1),
            "exit_score_threshold": exit_score_threshold,
            "atr_trail_mult":       atr_trail_mult,
            "guard_days":           guard_days,
            "hard_floor_atr":       hard_floor_atr,
            "trail_trigger_atr":    trail_trigger_atr,
        },
        "trades":      trades_df,
        "equity":      equity_df,
        "benchmark":   benchmark_series,
        "reliability": reliability,
    }


# ─────────────────────────────────────────────────────────────────────────────
# PRETTY PRINT
# ─────────────────────────────────────────────────────────────────────────────

def print_backtest_report(results: dict) -> None:
    s = results["summary"]
    t = results["trades"]
    r = results.get("reliability", {})

    bm  = s.get("benchmark_ticker", "Benchmark")
    pad = max(1, 10 - len(bm))

    print(f"\n{'='*60}")
    print(f"  TREND BACKTEST RESULTS  [{s.get('mode','').upper()}]")
    print(f"  {s['start_date']} -> {s['end_date']}")
    print(f"  3-phase stop: guard={s.get('guard_days')}d | "
          f"hard={s.get('hard_floor_atr')}xATR | "
          f"trail={s.get('atr_trail_mult')}xATR (trigger=+{s.get('trail_trigger_atr')}xATR)")
    print(f"  Exit score threshold: {s.get('exit_score_threshold')}")
    print(f"{'='*60}")

    print(f"\n  PERFORMANCE")
    print(f"    Initial capital:   ${s['initial_capital']:>10,.2f}")
    print(f"    Final capital:     ${s['final_capital']:>10,.2f}")
    print(f"    Total return:      {s['total_return']:>+10.2f}%")
    print(f"    Annual return:     {s['annual_return']:>+10.2f}%")
    print(f"    {bm} return:{' '*pad}{s['benchmark_return']:>+10.2f}%")
    print(f"    Outperformance:    {s['outperformance']:>+10.2f}%")

    print(f"\n  TRADE STATS")
    print(f"    Total trades:      {s['n_trades']:>10}")
    print(f"    Win rate:          {s['win_rate']:>10.1f}%")
    print(f"    Avg win:           {s['avg_win']:>+10.2f}%")
    print(f"    Avg loss:          {s['avg_loss']:>+10.2f}%")
    print(f"    Profit factor:     {s['profit_factor']:>10.2f}")

    print(f"\n  RISK")
    print(f"    Max drawdown:      {s['max_drawdown']:>+10.2f}%")
    print(f"    Sharpe ratio:      {s['sharpe_ratio']:>10.2f}")
    print(f"    Avg deployed:      {s.get('avg_deployed_pct', 0):>10.1f}%  (rest held as cash)")

    if len(t) > 0:
        print(f"\n  EXIT REASONS")
        for reason, count in t["exit_reason"].value_counts().items():
            avg = t[t["exit_reason"] == reason]["pnl_pct"].mean()
            print(f"    {reason:<28} {count:>4}  ({count/len(t)*100:.1f}%)  avg: {avg:+.1f}%")

    if "hold_days" in t.columns and len(t) > 0:
        print(f"\n  HOLD TIME")
        print(f"    Avg hold:          {t['hold_days'].mean():>10.1f} days")
        print(f"    Median hold:       {t['hold_days'].median():>10.1f} days")
        print(f"    Max hold:          {t['hold_days'].max():>10.1f} days")

    if len(t) > 0 and "regime" in t.columns:
        print(f"\n  PERFORMANCE BY REGIME")
        print(f"    {'Regime':<12} {'Trades':>6} {'Win%':>6} {'AvgPnL':>8} {'AvgWin':>8} {'AvgLoss':>9}")
        print(f"    {'-'*55}")
        for regime in ["bull", "neutral", "bear"]:
            key = f"regime_{regime}"
            if key not in r:
                continue
            d = r[key]
            print(
                f"    {regime:<12} {d['n_trades']:>6} {d['win_rate']:>5.1f}%"
                f" {d['avg_pnl']:>+8.2f}% {d['avg_win']:>+8.2f}% {d['avg_loss']:>+9.2f}%"
            )

    score_keys = [k for k in r if k.startswith("score_")]
    if score_keys:
        print(f"\n  SIGNAL SCORE RELIABILITY")
        print(f"    {'Score bucket':<12} {'Trades':>6} {'Win%':>6} {'AvgPnL':>8}")
        print(f"    {'-'*38}")
        for key in score_keys:
            bucket = key.replace("score_", "")
            d = r[key]
            print(f"    {bucket:<12} {d['n_trades']:>6} {d['win_rate']:>5.1f}% {d['avg_pnl']:>+8.2f}%")

    if len(t) > 0:
        cols = ["ticker", "entry_date", "exit_date", "pnl_pct", "hold_days", "exit_reason", "regime"]
        cols = [c for c in cols if c in t.columns]
        print(f"\n  BEST TRADES")
        print(t.nlargest(5, "pnl_pct")[cols].to_string(index=False))
        print(f"\n  WORST TRADES")
        print(t.nsmallest(5, "pnl_pct")[cols].to_string(index=False))

    print(f"\n{'='*60}\n")


# ─────────────────────────────────────────────────────────────────────────────
# ROADMAP NOTE
# ─────────────────────────────────────────────────────────────────────────────
# If backtesting shows exits arriving too late relative to the price peak
# (large giveback before score_deterioration or the ATR trail closes the
# position), consider adding a stricter Structure-only sub-threshold as an
# additional, still-weighted exit condition — NOT a hard SMA-break rule.
# This was discussed and deliberately deferred until real backtest results
# are available to justify it.

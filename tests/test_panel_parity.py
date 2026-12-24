"""
Phase 0.4 parity: 200 random (ticker, date) pairs, seed 0. The v2 panel must
equal the legacy_v1 functions run on data that ends on that date, regime
"neutral". Tolerances: indicators 1e-6, score 0.01.
"""
import sys

import numpy as np
import pandas as pd
import pytest

from trend.data import ROOT

sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "legacy_v1"))
import scorer_trend as v1  # noqa: E402
import signals as v1s      # noqa: E402


def _pairs(prices, members, n=200):
    close = prices["Close"]
    history = close.notna().cumsum()
    ok = members & close.notna() & (history >= 252)
    ok.loc[ok.index < "2011-01-01"] = False
    rows, cols = np.nonzero(ok.to_numpy())
    pick = np.random.default_rng(0).choice(len(rows), size=n, replace=False)
    return [(close.columns[cols[i]], close.index[rows[i]]) for i in pick]


def _legacy_values(df):
    """df: one ticker, rows up to the date. Raw indicator values from v1 code."""
    high, low, close, volume = df["High"], df["Low"], df["Close"], df["Volume"]
    sma200 = v1._sma(close, 200)
    rsi = v1s._compute_rsi(close)
    pct, _ = v1s._compute_atr_percentile(high, low, close, lookback=252)
    return {
        "sma50": v1._sma(close, 50).iloc[-1], "sma150": v1._sma(close, 150).iloc[-1],
        "sma200": sma200.iloc[-1], "sma200_slope": v1s._sma_slope(sma200, 20).iloc[-1],
        "low_52w": low.iloc[-252:].min(), "high_52w": high.iloc[-252:].max(),
        "atr": v1s._compute_atr(high, low, close, 14).iloc[-1], "atr_pct": pct,
        "rsi": rsi.iloc[-1], "rsi_persist": v1._consecutive_overbought_days(rsi, 70, 20),
        "vol_ratio": v1._volume_ratio(volume, 20),
        "obv_slope": v1._obv_slope(v1s._compute_obv(close, volume), 20),
        "roc_fast": v1._roc(close, 10), "roc_mid": v1._roc(close, 21), "roc_slow": v1._roc(close, 63),
        "rs_raw": v1._compute_rs_raw_score(close.dropna()),
    }


def test_parity_with_v1(prices, members, panel, monkeypatch):
    original_ranks = v1.compute_universe_rs_ranks
    errors = []
    for ticker, date in _pairs(prices, members):
        universe = [t for t in members.columns[members.loc[date]]]
        sliced = pd.concat({t: pd.DataFrame({f: prices[f][t].loc[:date] for f in prices})
                            for t in universe}, axis=1)
        ranks = original_ranks(sliced, universe)          # v1 RS over the members of that date
        monkeypatch.setattr(v1, "compute_universe_rs_ranks", lambda *a, **k: ranks)
        scored = v1.compute_trend_scores(sliced, tickers=[ticker], regime="neutral",
                                         min_score=-1.0, top_n=1, max_per_sector=1)
        assert len(scored) == 1, (ticker, date)

        expected = _legacy_values(sliced[ticker].dropna(how="all"))
        for name, want in expected.items():
            got = panel[name].at[date, ticker]
            if name == "atr_pct":
                got = round(got, 1)
            if not np.isclose(got, want, rtol=0, atol=1e-6, equal_nan=True):
                errors.append((ticker, date.date(), name, got, want))
        for name, want, tol in [("rs_pct", ranks[ticker], 1e-6),
                                ("score", scored[0]["composite_score"], 0.01)]:
            got = panel[name].at[date, ticker]
            if not abs(got - want) <= tol + 1e-9:
                errors.append((ticker, date.date(), name, got, want))
    assert not errors, f"{len(errors)} mismatches, first: {errors[:10]}"

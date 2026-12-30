"""
Stage 2: the data gate, decided before any backtest.
    python -m universe.gate
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from trend import data
from universe.membership import END, OUT
from universe.panel_data import index_mask, new_prices, sp500_mask
from universe.prices import membership

FROM = pd.Timestamp("2016-01-01")
BENCH = {"NDX": "QQEW", "SP400": "EWMC"}          # equal-weight ETFs named by the prompt
COVERAGE_TOTAL, COVERAGE_YEAR, MAX_BIAS = 0.85, 0.75, 2.5


def bad_data(close: pd.DataFrame) -> tuple[list, list]:
    """(all moves beyond +100% / -60%, tickers where such a move is undone within 5 days)."""
    moves, broken = [], set()
    for t in close.columns:
        s = close[t].dropna()
        r = s.pct_change()
        for day in r.index[(r > 1.0) | (r < -0.6)]:
            i = s.index.get_loc(day)
            before = s.iloc[i - 1]
            undone = bool((abs(s.iloc[i + 1: i + 6] / before - 1) < 0.2).any())
            moves.append({"ticker": t, "date": str(day.date()), "return": float(r[day]), "undone": undone})
            if undone:
                broken.add(t)
    return moves, sorted(broken)


def coverage(index: str, calendar: pd.DatetimeIndex, close: pd.DataFrame) -> dict:
    m = membership()
    tickers = sorted(set(m.loc[m["index"] == index, "ticker"]))
    days = calendar[(calendar >= FROM) & (calendar <= END)]
    mask = index_mask(index, days, tickers)
    priced = close.reindex(index=days, columns=tickers).notna() & mask
    by_year = priced.groupby(days.year).sum().sum(axis=1) / mask.groupby(days.year).sum().sum(axis=1)
    missing = (mask & ~priced).sum()
    return {"total": float(priced.values.sum() / mask.values.sum()),
            "by_year": {int(y): float(v) for y, v in by_year.items()},
            "mean_members": float(mask.sum(axis=1).mean()),
            "missing": {t: int(n) for t, n in missing[missing > 0].sort_values(ascending=False).items()}}


def equal_weight(close: pd.DataFrame, member: pd.DataFrame) -> pd.Series:
    """Monthly rebalanced equal weight of the members that have a price."""
    ends = close.index.to_series().groupby([close.index.year, close.index.month]).last()
    last = close.ffill()
    out = {}
    for a, b in zip(ends.iloc[:-1], ends.iloc[1:]):
        names = member.columns[member.loc[a].to_numpy() & close.loc[a].notna().to_numpy()]
        out[b] = float((last.loc[b, names] / close.loc[a, names] - 1).mean())
    return pd.Series(out)


def annual(r: pd.Series) -> float:
    return float(((1 + r).prod() ** (12 / len(r)) - 1) * 100)


def survivorship(index: str, calendar, close, etf: pd.Series | None) -> dict:
    m = membership()
    tickers = sorted(set(m.loc[m["index"] == index, "ticker"]))
    days = calendar[(calendar >= "2015-12-31") & (calendar <= END)]
    # the whole index, S&P 500 members included: that is what the ETF holds
    member = index_mask(index, days, tickers) | (sp500_mask(days, tickers) & _listed(index, days, tickers))
    ew = equal_weight(close.reindex(index=days, columns=tickers), member)
    out = {"equal_weight_annual": annual(ew), "months": len(ew)}
    if etf is not None and len(etf):
        b = etf.reindex(days, method="ffill").reindex(ew.index.union([days[0]])).pct_change().dropna()
        out["etf_annual"] = annual(b.reindex(ew.index).dropna())
        out["difference"] = out["equal_weight_annual"] - out["etf_annual"]
    return out


def _listed(index, dates, tickers) -> pd.DataFrame:
    """In the index that day, whether or not also in the S&P 500."""
    m = membership()
    mask = pd.DataFrame(False, index=dates, columns=list(tickers))
    for r in m[m["index"] == index].itertuples(index=False):
        on = dates >= r.date_added
        if pd.notna(r.date_removed):
            on &= dates < r.date_removed
        mask.loc[on, r.ticker] = True
    return mask


def etfs() -> dict:
    path = OUT / "etfs.parquet"
    if not path.exists():
        import yfinance as yf
        px = yf.download(["QQEW", "IJH", "MDY", "QQQ"], start="2015-01-01",
                         end=str((END + pd.Timedelta(days=1)).date()), auto_adjust=True, progress=False)["Close"]
        px.index = pd.to_datetime(px.index).tz_localize(None)
        data.truncate(px).to_parquet(path)
    px = data.truncate(pd.read_parquet(path))
    return {c: px[c].dropna() for c in px.columns}


def main():
    px = new_prices()
    moves, broken = bad_data(px["Close"].loc["2015-01-01":])
    excluded_path = OUT / "excluded.json"
    manual = json.loads(excluded_path.read_text()) if excluded_path.exists() else {}
    close = px["Close"].drop(columns=sorted(set(broken) | set(manual)), errors="ignore")
    calendar, e = close.index, etfs()
    result = {"excluded_bad_data": broken, "excluded_reused": manual, "large_moves": moves, "indexes": {}}
    for index in ("SP400", "NDX"):
        cov = coverage(index, calendar, close)
        bias = survivorship(index, calendar, close, e.get(BENCH[index]))
        ok_cov = cov["total"] >= COVERAGE_TOTAL and min(cov["by_year"].values()) >= COVERAGE_YEAR
        ok_bias = "difference" in bias and bias["difference"] <= MAX_BIAS
        result["indexes"][index] = {"coverage": cov, "survivorship": bias, "coverage_ok": bool(ok_cov),
                                    "bias_ok": bool(ok_bias), "passes": bool(ok_cov and ok_bias)}
        if index == "SP400":
            result["indexes"][index]["info_vs_IJH"] = survivorship(index, calendar, close, e["IJH"])
            result["indexes"][index]["info_vs_MDY"] = survivorship(index, calendar, close, e["MDY"])
    result["passed"] = [k for k, v in result["indexes"].items() if v["passes"]]
    (OUT / "gate.json").write_text(json.dumps(result, indent=1))
    for k, v in result["indexes"].items():
        c, b = v["coverage"], v["survivorship"]
        print(k, f"coverage {c['total']:.1%} min year {min(c['by_year'].values()):.1%} members {c['mean_members']:.0f}",
              {y: round(x, 2) for y, x in c["by_year"].items()})
        print(k, "survivorship", b, "coverage_ok", v["coverage_ok"], "bias_ok", v["bias_ok"])
        for n in ("info_vs_IJH", "info_vs_MDY"):
            if n in v:
                print(k, n, v[n])
        print(k, "most missing", list(c["missing"].items())[:12])
    print("passed:", result["passed"], "| large moves", len(moves), "| undone (excluded)", broken)


if __name__ == "__main__":
    main()

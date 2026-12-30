"""
Stage 2 traps: is the price history under a ticker the same company as the member?

Flags (a) tickers the index tables give to two different company names and
(b) downloaded tickers whose prices start after the index entry or have a gap of
more than 10 sessions while a member. Flagged downloads are compared with the
company name yfinance reports.

    python -m universe.identity      (writes data/universe/identity.json)
"""
from __future__ import annotations

import json

import pandas as pd

from universe.membership import OUT, RAW, company, yf_name
from universe.prices import membership, mr_prices
from universe.panel_data import new_prices


def table_names() -> dict:
    t = pd.read_html(RAW / "sp400.html")
    names: dict = {}
    for tick, name in zip(t[0]["Symbol"], t[0]["Security"]):
        names.setdefault(yf_name(tick), []).append(("today", str(name)))
    ch = t[1]
    ch.columns = ["date", "add", "add_name", "rem", "rem_name", "reason"]
    for r in ch.itertuples():
        for tick, name in ((r.add, r.add_name), (r.rem, r.rem_name)):
            if pd.notna(tick):
                names.setdefault(yf_name(tick), []).append((str(r.date).split("[")[0], str(name)))
    return names


def same_company(a: str, b: str) -> bool:
    x, y = set(company(a).split()), set(company(b).split())
    return bool(x and y) and (bool(x & y) or company(a).replace(" ", "")[:6] == company(b).replace(" ", "")[:6])


def main():
    import yfinance as yf

    names, m = table_names(), membership()
    two = {t: v for t, v in names.items()
           if t in set(m["ticker"]) and len({company(n) for _, n in v}) > 1
           and not all(same_company(v[0][1], n) for _, n in v)}
    close = new_prices()["Close"]
    downloaded = set(close.columns) - set(mr_prices()["Close"].dropna(axis=1, how="all").columns)
    flagged = {}
    for t in sorted(downloaded):
        s = close[t].dropna()
        for r in m[m["ticker"] == t].itertuples():
            a = max(r.date_added, pd.Timestamp("2015-01-01"))
            b = r.date_removed if pd.notna(r.date_removed) else close.index[-1]
            inside = close.loc[a:b, t]
            if inside.notna().sum() == 0:
                continue
            first = inside.first_valid_index()
            late = first > a + pd.Timedelta(days=10)
            gaps = inside.loc[first:inside.last_valid_index()].isna()
            gap = int(gaps.astype(int).groupby((~gaps).cumsum()).sum().max())
            if late or gap > 10:
                flagged[t] = {"member_from": str(a.date()), "prices_from": str(s.index[0].date()),
                              "first_in_spell": str(first.date()), "gap_sessions": gap}
    cache_path = RAW / "yf_names.json"
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    for t in sorted(downloaded):
        if t not in cache:
            try:
                info = yf.Ticker(t).info
                cache[t] = info.get("longName") or info.get("shortName") or ""
            except Exception:                      # an unknown name stays unknown
                cache[t] = ""
            cache_path.write_text(json.dumps(cache))
    report = {"two_names": two, "flagged": {}}
    for t in sorted(t for t in downloaded if t in flagged or t in two or t in names):
        index_names = sorted({n for _, n in names.get(t, [])})
        report["flagged"][t] = {**flagged.get(t, {}), "yfinance": cache.get(t, ""), "index_names": index_names,
                                "name_matches": any(same_company(cache.get(t, ""), n) for n in index_names)}
    (OUT / "identity.json").write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print("two names:", {t: sorted({n for _, n in v}) for t, v in two.items()})
    print("price-pattern flags", sorted(flagged), "| names checked", len(report["flagged"]))
    for t, v in report["flagged"].items():
        if not v["name_matches"]:
            print(" NO MATCH", t, v.get("member_from"), v.get("prices_from"), v.get("gap_sessions"), "|",
                  v["yfinance"], "|", v["index_names"])


if __name__ == "__main__":
    main()

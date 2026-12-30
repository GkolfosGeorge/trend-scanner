"""
Stage 1: point-in-time membership of the S&P MidCap 400 and the Nasdaq 100.

S&P 400: today's Wikipedia list, walked back through its change table (option 3
of the prompt; options 1 and 2 are not reachable, see docs/universe/DECISIONS.md).
Nasdaq 100: the yearly files of github.com/jmccarrell/n100tickers.
Membership interval: date_added inclusive, date_removed exclusive.

    python -m universe.membership
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
import yaml

from config_locked import DATA_END
from trend import data

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data" / "universe" / "raw", ROOT / "data" / "universe"
FROM, END = pd.Timestamp("2015-01-01"), pd.Timestamp(DATA_END)


def yf_name(ticker: str) -> str:
    t = re.sub(r"\s*(\(now.*|\[.*)$", "", str(ticker).strip()).replace(".", "-")
    return {"UA/UAA": "UAA", "UAA/UA": "UAA"}.get(t, t)


# Spells the walk-back gets wrong because a ticker passed to another company. "~old" has no
# price history under any ticker, so it counts as missing.
REUSED = [("VAL~old", "2015-01-01", "2017-06-02"),      # Valspar, later Valaris
          ("COHR~old", "2017-03-20", "2022-07-05"),     # Coherent Inc., ticker passed to II-VI
          ("CZR~old", "2019-02-04", "2020-07-24")]      # old Caesars; CZR history is Eldorado's


def fix_reused(m: pd.DataFrame) -> pd.DataFrame:
    czr = (m["index"] == "SP400") & (m["ticker"] == "CZR")
    m.loc[czr, "date_added"] = pd.Timestamp("2018-08-20")         # Eldorado Resorts joined
    rows = pd.DataFrame([{"index": "SP400", "ticker": t, "date_added": pd.Timestamp(a),
                          "date_removed": pd.Timestamp(b), "source": "manual_reused_ticker"} for t, a, b in REUSED])
    return pd.concat([m, rows], ignore_index=True)


def company(name) -> str:
    """Company name without legal suffixes: how a renamed ticker is recognised."""
    words = re.sub(r"[^a-z0-9 ]", "", str(name).lower().replace("&", " and ")).split()
    drop = {"inc", "incorporated", "corp", "corporation", "co", "company", "companies", "ltd", "limited", "plc",
            "holdings", "holding", "group", "the", "class", "a", "enterprises"}
    return " ".join(w for w in words if w not in drop)


def sp400() -> tuple[pd.DataFrame, dict]:
    tables = pd.read_html(RAW / "sp400.html")
    current = {yf_name(t) for t in tables[0]["Symbol"]}
    names = {yf_name(t): company(n) for t, n in zip(tables[0]["Symbol"], tables[0]["Security"])}
    ch = tables[1].copy()
    ch.columns = ["date", "add", "add_name", "rem", "rem_name", "reason"]
    ch["d"] = pd.to_datetime(ch["date"].astype(str).str.replace(r"\[.*", "", regex=True).str.strip(),
                             errors="coerce")
    if ch["d"].isna().any():
        raise RuntimeError(f"undated change rows: {ch.loc[ch.d.isna(), 'date'].tolist()}")
    members, ends, rows = set(current), {}, []
    r = pd.read_csv(OUT / "renames.csv")
    renames = dict(zip(r.loc[r.verified, "old"], r.loc[r.verified, "new"]))
    problems = {"added_not_in_list": [], "removed_already_in_list": [], "renamed": []}
    for day, group in sorted(ch.groupby("d"), reverse=True):
        for t, name in zip(group["add"], group["add_name"]):     # walking back: an addition disappears
            if pd.isna(t):
                continue
            t = yf_name(t)
            if t not in members:                                  # renamed since: find it by company name
                same = [m for m in members if names.get(m) == company(name)]
                if not same and renames.get(t) in members:
                    same = [renames[t]]
                if len(same) == 1:
                    problems["renamed"].append((t, same[0], str(name), str(day.date())))
                    members.discard(same[0])
                    rows.append((t, day, ends.pop(same[0], pd.NaT)))   # the old ticker carries the spell
                else:
                    problems["added_not_in_list"].append((t, str(day.date())))
                continue
            members.discard(t)
            rows.append((t, day, ends.pop(t, pd.NaT)))
        for t, name in zip(group["rem"], group["rem_name"]):       # and a removal comes back
            if pd.isna(t):
                continue
            t = yf_name(t)
            names[t] = company(name)
            if t in members:
                problems["removed_already_in_list"].append((t, str(day.date())))
            else:
                members.add(t)
                ends[t] = day
    first = ch["d"].min()
    rows += [(t, first, ends.get(t, pd.NaT)) for t in members]     # members before the table starts
    out = pd.DataFrame(rows, columns=["ticker", "date_added", "date_removed"])
    out["index"], out["source"] = "SP400", "wikipedia_changes"
    return out, {k: v for k, v in problems.items()}


def nasdaq100() -> tuple[pd.DataFrame, dict]:
    folder = RAW / "n100tickers" / "src" / "nasdaq_100_ticker_history"
    rows, open_since, problems = [], {}, []
    for year in range(2015, END.year + 1):
        # BaseLoader: every value stays a string (safe_load reads the ticker ON as True)
        doc = yaml.load((folder / f"n100-ticker-changes-{year}.yaml").read_text(encoding="utf-8"),
                        Loader=yaml.BaseLoader)
        jan1 = pd.Timestamp(year, 1, 1)
        start = {yf_name(t) for t in doc["tickers_on_Jan_1"]}
        for t in list(open_since):
            if t not in start:
                problems.append(("gone_between_years", t, year))
                rows.append((t, open_since.pop(t), jan1))
        for t in start:
            open_since.setdefault(t, jan1)
        for key, ops in sorted((doc.get("changes") or {}).items()):
            day = pd.Timestamp(str(key))
            if day > END:
                break
            for t in map(yf_name, ops.get("difference", [])):
                if t in open_since:
                    rows.append((t, open_since.pop(t), day))
            for t in map(yf_name, ops.get("union", [])):
                open_since.setdefault(t, day)
    rows += [(t, d, pd.NaT) for t, d in open_since.items()]
    out = pd.DataFrame(rows, columns=["ticker", "date_added", "date_removed"])
    out["index"], out["source"] = "NDX", "jmccarrell/n100tickers"
    return out, {"notes": problems}


def clip(m: pd.DataFrame) -> pd.DataFrame:
    m = m[(m["date_added"] <= END) & ~(m["date_removed"] <= FROM)].copy()
    m.loc[m["date_removed"] > END, "date_removed"] = pd.NaT
    return m[["index", "ticker", "date_added", "date_removed", "source"]].sort_values(
        ["index", "ticker", "date_added"]).reset_index(drop=True)


def outside_sp500(m: pd.DataFrame) -> tuple[pd.DataFrame, list]:
    """A stock cannot be in the S&P 400 while it is in the S&P 500: cut those stretches."""
    sp = data.load_membership()
    sp["ticker"] = sp["ticker"].map(yf_name)
    day = pd.Timedelta(days=1)
    rows, cut = [], []
    for r in m.itertuples(index=False):
        spans = [(r.date_added, r.date_removed)]
        if r.index_name == "SP400":
            for x in sp[sp["ticker"] == r.ticker].itertuples():
                a = x.date_added
                b = x.date_removed + day if pd.notna(x.date_removed) else pd.Timestamp.max
                out = []
                for s0, s1 in spans:
                    e = s1 if pd.notna(s1) else pd.Timestamp.max
                    if b <= s0 or a >= e:
                        out.append((s0, s1))
                        continue
                    cut.append((r.ticker, str(max(a, s0).date())))
                    if a > s0:
                        out.append((s0, a))
                    if b < e:
                        out.append((b, s1))
                spans = out
        rows += [(r.index_name, r.ticker, s0, s1, r.source) for s0, s1 in spans]
    return pd.DataFrame(rows, columns=["index", "ticker", "date_added", "date_removed", "source"]), cut


def on_date(m: pd.DataFrame, day) -> set:
    day = pd.Timestamp(day)
    return set(m.loc[(m["date_added"] <= day) & ~(m["date_removed"] <= day), "ticker"])


def sp500_on(day) -> set:
    m = data.load_membership()            # MR table: both ends inclusive
    day = pd.Timestamp(day)
    rows = m[(m["date_added"] <= day) & ~(m["date_removed"] < day)]
    return {yf_name(t) for t in rows["ticker"]}


def main():
    a, pa = sp400()
    b, pb = nasdaq100()
    both = pd.concat([a, b], ignore_index=True).rename(columns={"index": "index_name"})
    both, overlap = outside_sp500(both)
    m = clip(fix_reused(both))
    m.to_parquet(OUT / "membership_new.parquet")
    checks = {"cut_because_in_sp500": overlap, "sp400_problems": pa, "ndx_problems": pb, "quarters": []}
    for q in pd.date_range("2015-03-31", DATA_END, freq="QE"):
        s4, nq = on_date(m[m["index"] == "SP400"], q), on_date(m[m["index"] == "NDX"], q)
        checks["quarters"].append({"date": str(q.date()), "sp400": len(s4), "ndx": len(nq),
                                   "sp400_also_sp500": sorted(s4 & sp500_on(q))})
    s4 = m[(m["index"] == "SP400") & (m["ticker"] == "SMCI")]
    checks["smci"] = s4[["date_added", "date_removed"]].astype(str).values.tolist()
    (OUT / "stage1_checks.json").write_text(json.dumps(checks, indent=1, default=str))
    bad4 = [(x["date"], x["sp400"]) for x in checks["quarters"] if not 390 <= x["sp400"] <= 410]
    badn = [(x["date"], x["ndx"]) for x in checks["quarters"] if not 98 <= x["ndx"] <= 110]
    both = {t for x in checks["quarters"] for t in x["sp400_also_sp500"]}
    print("rows", m["index"].value_counts().to_dict(), "tickers", m.groupby("index").ticker.nunique().to_dict())
    print("sp400 quarters outside 390-410:", bad4)
    print("ndx quarters outside 98-110:", badn)
    print("sp400 also sp500 at a quarter end:", sorted(both))
    print("problems sp400:", {k: (len(v), v[:6]) for k, v in pa.items()}, "ndx:", pb["notes"][:6], len(pb["notes"]))
    print("renamed", len(pa["renamed"]), pa["renamed"][:8])
    print("still unmatched", pa["added_not_in_list"])
    print("sp400 counts", [(x["date"][:7], x["sp400"]) for x in checks["quarters"]][::4])
    print("cut for sp500 overlap:", len(overlap), sorted({t for t, _ in overlap})[:20])
    print("SMCI in sp400:", checks["smci"])


if __name__ == "__main__":
    main()

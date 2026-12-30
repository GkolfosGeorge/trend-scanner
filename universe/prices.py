"""
Stage 2: daily prices of every ticker that was ever a member of NEW.

Tickers of the MR snapshot come from it; the rest from yfinance, asked only up
to DATA_END, saved in chunks so an interrupted run continues.

    python -m universe.prices
"""
from __future__ import annotations

import hashlib
import json
import time

import pandas as pd

from trend import data
from universe.membership import END, OUT, yf_name

START = "2014-01-01"
FIELDS = ("Open", "High", "Low", "Close", "Volume")


def aliases() -> dict:
    """old ticker -> ticker the price history lives under (same company)."""
    r = pd.read_csv(OUT / "renames.csv")
    out = dict(zip(r.loc[r.verified, "old"], r.loc[r.verified, "new"]))
    for old, new, *_ in json.loads((OUT / "stage1_checks.json").read_text())["sp400_problems"]["renamed"]:
        out[old] = new
    return out


def membership() -> pd.DataFrame:
    m = pd.read_parquet(OUT / "membership_new.parquet")
    a = aliases()
    weight_watchers = a.pop("WTW", "WW")        # on the S&P 400 only; on the Nasdaq WTW is Willis
    sp400 = m["index"] == "SP400"
    m["ticker"] = [weight_watchers if s and t == "WTW" else a.get(t, t) for t, s in zip(m["ticker"], sp400)]
    return m


def mr_prices() -> dict:
    px = data.load_prices()
    for f in FIELDS:
        px[f].columns = [yf_name(t) for t in px[f].columns]
    return {f: px[f].loc[START:] for f in FIELDS}


def main():
    import yfinance as yf

    have = set(mr_prices()["Close"].dropna(axis=1, how="all").columns)
    wanted = sorted(t for t in set(membership()["ticker"]) - have if not t.endswith("~old"))
    folder = OUT / "raw" / "prices"
    folder.mkdir(parents=True, exist_ok=True)
    print(f"{len(wanted)} tickers to download, {len(set(membership()['ticker']) & have)} from the MR snapshot",
          flush=True)
    def fetch(names, path):
        raw = yf.download(names, start=START, end=str((END + pd.Timedelta(days=1)).date()),
                          auto_adjust=True, progress=False, group_by="ticker", threads=True)
        raw.index = pd.to_datetime(raw.index).tz_localize(None)
        raw.loc[raw.index <= END].to_parquet(path)
        print(path.stem, "done", flush=True)
        time.sleep(2)

    asked = set()
    for p in sorted(folder.glob("chunk_*.parquet")):
        asked |= set(pd.read_parquet(p).columns.get_level_values(0))
    rest = [t for t in wanted if t not in asked]        # first run: everything; later: only new names
    start = len(list(folder.glob("chunk_*.parquet")))
    for i in range(0, len(rest), 50):
        fetch(rest[i:i + 50], folder / f"chunk_{start + i // 50:03d}.parquet")

    frames = [pd.read_parquet(p) for p in sorted(folder.glob("chunk_*.parquet"))]
    new = pd.concat(frames, axis=1).sort_index()
    new = new.loc[:, ~new.columns.duplicated()]
    path = OUT / "prices_new.parquet"
    new.to_parquet(path)
    got = new.xs("Close", axis=1, level=1).notna().any()
    (OUT / "prices_manifest.json").write_text(json.dumps(
        {"sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "wanted": len(wanted), "with_data": int(got.sum()),
         "without_data": sorted(set(wanted) - set(got[got].index))}, indent=1))
    print("with data", int(got.sum()), "of", len(wanted))


if __name__ == "__main__":
    main()

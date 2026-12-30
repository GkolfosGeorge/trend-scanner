"""Prices and membership masks of the three universes: NEW, BASE, WIDE."""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from trend import data
from universe.membership import OUT, yf_name
from universe.prices import FIELDS, aliases, membership, mr_prices


def new_prices() -> dict:
    """NEW tickers: from the MR snapshot where it has them, else the frozen download."""
    path = OUT / "prices_new.parquet"
    if hashlib.sha256(path.read_bytes()).hexdigest() != json.loads((OUT / "prices_manifest.json").read_text())["sha256"]:
        raise RuntimeError("prices_new.parquet does not match its manifest. STOP.")
    raw = data.truncate(pd.read_parquet(path))
    mr = mr_prices()
    have = set(mr["Close"].dropna(axis=1, how="all").columns)
    wanted = set(membership()["ticker"])
    calendar = mr["Close"].index
    out = {}
    for f in FIELDS:
        down = raw.xs(f, axis=1, level=1).reindex(calendar)
        down = down[[t for t in down.columns if t in wanted and t not in have]]
        out[f] = pd.concat([mr[f][sorted(wanted & have)], down], axis=1).astype(float)
    empty = out["Close"].columns[out["Close"].isna().all()]
    return {f: out[f].drop(columns=empty) for f in FIELDS}


def sp500_mask(dates: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    m = data.load_membership()
    m["ticker"] = m["ticker"].map(yf_name)
    renamed = m.assign(ticker=m["ticker"].map(aliases()))        # FB in the MR table is META here
    m = pd.concat([m, renamed.dropna(subset=["ticker"])], ignore_index=True)
    return data.member_mask(m, dates, tickers)


def index_mask(index: str, dates: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    """Members of the index that day who are NOT in the S&P 500 that day."""
    m = membership()
    mask = pd.DataFrame(False, index=dates, columns=list(tickers))
    for r in m[m["index"] == index].itertuples(index=False):
        if r.ticker in mask.columns:
            on = dates >= r.date_added
            if pd.notna(r.date_removed):
                on &= dates < r.date_removed
            mask.loc[on, r.ticker] = True
    return mask & ~sp500_mask(dates, tickers)

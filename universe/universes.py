"""The inputs of one t02 run on NEW, BASE or WIDE. Rules come from trend/ unchanged."""
from __future__ import annotations

import json
from functools import lru_cache

import pandas as pd

from trend import data
from trend.engine import run_backtest
from trend.panel import build_panel
from trend.selection import strategy_features
from universe.membership import OUT, yf_name
from universe.panel_data import index_mask, new_prices
from universe.prices import FIELDS, membership

START = "2016-01-01"
SELECTION, EXIT = "S1", "X2"          # t02, the only combination that is run


def passed_indexes() -> list:
    return json.loads((OUT / "gate.json").read_text())["passed"]


def excluded() -> set:
    g = json.loads((OUT / "gate.json").read_text())
    return set(g["excluded_bad_data"]) | set(g["excluded_reused"])


def new_members(dates, tickers, indexes) -> pd.DataFrame:
    mask = pd.DataFrame(False, index=dates, columns=list(tickers))
    for index in indexes:
        mask |= index_mask(index, dates, tickers)
    return mask


@lru_cache(maxsize=None)
def inputs(name: str, indexes: tuple) -> tuple:
    """(prices, members) of a universe."""
    if name == "BASE":                                   # exactly what Phase 2 read
        prices = data.load_prices()
        members = data.member_mask(data.load_membership(), prices["Close"].index, prices["Close"].columns)
        return prices, members
    m = membership()
    wanted = set(m.loc[m["index"].isin(indexes), "ticker"]) - excluded()
    new = new_prices()
    cols = sorted(wanted & set(new["Close"].columns))
    if name == "NEW":
        prices = {f: new[f][cols] for f in FIELDS}
        return prices, new_members(prices["Close"].index, cols, indexes)
    if name != "WIDE":
        raise ValueError(name)
    base, base_members = inputs("BASE", indexes)
    base = {f: base[f].rename(columns=yf_name) for f in FIELDS}
    base_members = base_members.rename(columns=yf_name)
    extra = [t for t in cols if t not in base["Close"].columns]
    prices = {f: pd.concat([base[f], new[f][extra].reindex(base[f].index)], axis=1) for f in FIELDS}
    calendar, tickers = prices["Close"].index, prices["Close"].columns
    members = base_members.reindex(columns=tickers, fill_value=False).astype(bool)
    in_new = new_members(calendar, cols, indexes).reindex(columns=tickers, fill_value=False).astype(bool)
    return prices, members | in_new


@lru_cache(maxsize=None)
def features(name: str, indexes: tuple) -> tuple:
    """(panel, strategy features); RS percentile ranks within the universe."""
    prices, members = inputs(name, indexes)
    return build_panel(prices, members), strategy_features(prices)


def spy_close() -> pd.Series:
    return data.load_index("SPY")["Close"]


def run(name: str, indexes, start: str = START):
    indexes = tuple(indexes)
    prices, members = inputs(name, indexes)
    panel, feats = features(name, indexes)
    return run_backtest(prices, members, panel, feats, spy_close(), SELECTION, EXIT, start=start)

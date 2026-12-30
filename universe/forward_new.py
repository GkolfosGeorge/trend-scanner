"""
Forward record of t02 on today's NEW: S&P 400 and Nasdaq 100 minus S&P 500.
Paper only, never an order. Rules, config and engine are those of the existing
paper portfolio (trend/daily.py); nothing of them is changed here.

    python -m universe.forward_new                      records into logs/forward_new/
    python -m universe.forward_new --dry-run            downloads and reports, writes nothing

Everything on disk is append-only:
    membership/<day>.csv   index membership as seen on that day
    prices/<day>.parquet   exactly the rows the portfolio read, added by that run
    fills.csv equity.csv dead.csv   only new lines at the end
    reports/<day>.json     one per session
A stored price is never replaced. When the provider re-adjusts history for a
split or a dividend, new rows are chain-linked to the stored scale.
"""
from __future__ import annotations

import argparse
import io
import json
import re
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from config_locked import CONFIG, Config
from trend.daily import INDEXES, download, is_review_session, last_complete_session, market_type
from trend.data import FIELDS
from trend.engine import run_backtest
from trend.panel import build_panel
from trend.selection import candidates, strategy_features

LOG = Path(__file__).resolve().parents[1] / "logs" / "forward_new"
DEAD_AFTER = 5          # sessions without a bar: the stock has stopped trading
MIN_COVERAGE = 0.90
COUNTS = {"SP400": (390, 410), "NDX": (98, 110), "SP500": (498, 510)}
WIKI = {"SP400": "https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
        "SP500": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"}
NDX_RAW = ("https://raw.githubusercontent.com/jmccarrell/n100tickers/main/src/nasdaq_100_ticker_history/"
           "n100-ticker-changes-{}.yaml")


class Waiting(RuntimeError):
    """A held stock has no bar yet: nothing is written until it returns or is dead."""


def yf_name(ticker) -> str:
    return re.sub(r"\s*(\(now.*|\[.*)$", "", str(ticker).strip()).replace(".", "-")


def fetch(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "research-script/1.0"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return r.read().decode("utf-8")


def ndx_today(day: pd.Timestamp) -> tuple[set, int]:
    for year in (day.year, day.year - 1):          # the new year's file appears a little late
        try:
            doc = yaml.load(fetch(NDX_RAW.format(year)), Loader=yaml.BaseLoader)
        except urllib.error.HTTPError as e:
            if e.code == 404:
                continue
            raise
        names = set(doc["tickers_on_Jan_1"])
        for key, ops in sorted((doc.get("changes") or {}).items()):
            if pd.Timestamp(str(key)) <= day:
                names = (names - set(ops.get("difference", []))) | set(ops.get("union", []))
        return {yf_name(t) for t in names}, year
    raise RuntimeError("no Nasdaq-100 file for this or last year. STOP.")


def todays_lists(day: pd.Timestamp) -> tuple[pd.DataFrame, dict]:
    lists = {k: {yf_name(t) for t in pd.read_html(io.StringIO(fetch(u)))[0]["Symbol"]} for k, u in WIKI.items()}
    lists["NDX"], year = ndx_today(day)
    for name, (low, high) in COUNTS.items():
        if not low <= len(lists[name]) <= high:
            raise RuntimeError(f"{name}: {len(lists[name])} members, expected {low}-{high}. STOP.")
    rows = [{"ticker": t, "sp400": t in lists["SP400"], "ndx": t in lists["NDX"], "sp500": t in lists["SP500"]}
            for t in sorted(lists["SP400"] | lists["NDX"] | lists["SP500"])]
    return pd.DataFrame(rows), {"ndx_file_year": year, **{k: len(v) for k, v in lists.items()}}


def new_names(snapshot: pd.DataFrame) -> list:
    return sorted(snapshot.loc[(snapshot.sp400 | snapshot.ndx) & ~snapshot.sp500, "ticker"])


def read_prices(log: Path) -> pd.DataFrame:
    parts = [pd.read_parquet(p) for p in sorted((log / "prices").glob("*.parquet"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["date", "ticker", *FIELDS])


def wide(long: pd.DataFrame) -> dict:
    return {f: long.pivot(index="date", columns="ticker", values=f).sort_index().astype(float) for f in FIELDS}


def extend(stored: pd.DataFrame, fresh: dict, dead: set) -> pd.DataFrame:
    """The rows to add: new dates for known tickers (chain-linked), whole history for new ones."""
    long = pd.concat({f: fresh[f].stack() for f in FIELDS}, axis=1).dropna(how="all")
    long.index.names = ["date", "ticker"]
    long = long.reset_index()
    if stored.empty:
        return long
    last_day = stored["date"].max()
    known = set(stored["ticker"])
    add = [long[~long["ticker"].isin(known)]]
    old = stored.dropna(subset=["Close"]).sort_values("date").groupby("ticker").tail(1).set_index("ticker")
    for t, group in long[long["ticker"].isin(known - dead) & (long["date"] > last_day)].groupby("ticker"):
        day = old.at[t, "date"]
        same = long[(long["ticker"] == t) & (long["date"] == day)]
        if same.empty or not same["Close"].iloc[0] > 0:
            continue                                   # cannot be linked: treated as missing
        price = old.at[t, "Close"] / same["Close"].iloc[0]
        volume = old.at[t, "Volume"] / same["Volume"].iloc[0] if same["Volume"].iloc[0] > 0 else 1.0
        group = group.copy()
        group[["Open", "High", "Low", "Close"]] *= price
        group["Volume"] *= volume
        add.append(group)
    return pd.concat(add, ignore_index=True)


def member_table(snapshots: dict, dates: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    """Row d uses the latest snapshot taken before d (the first one for earlier dates)."""
    days = sorted(snapshots)
    mask = pd.DataFrame(False, index=dates, columns=list(tickers))
    for n, day in enumerate(days):
        on = np.ones(len(dates), dtype=bool) if n == 0 else dates > day
        if n + 1 < len(days):
            on &= dates <= days[n + 1]
        mask.loc[on] = mask.columns.isin(new_names(snapshots[day]))
    return mask


def equal_weight(close: pd.DataFrame, members: pd.DataFrame, start: pd.Timestamp, capital: float) -> pd.Series:
    """Equal weight of the NEW members that have a price, rebalanced monthly, from the close before start."""
    before = close.index[close.index < start]
    anchor, value, names, base = before[-1], capital, None, None
    filled, out = close.ffill(), {}
    previous = anchor
    for day in close.index[close.index >= start]:
        if names is None or day.month != previous.month:
            anchor = previous
            value = out.get(anchor, capital)
            names = members.columns[members.loc[day].to_numpy() & close.loc[anchor].notna().to_numpy()]
            base = close.loc[anchor, names]
        out[day] = value * float((filled.loc[day, names] / base).mean())
        previous = day
    return pd.Series(out, dtype=float)


def append(path: Path, frame: pd.DataFrame) -> None:
    if len(frame):
        frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def read_csv(path: Path, columns: list) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["date"]) if path.exists() else pd.DataFrame(columns=columns)


FILL_COLUMNS = ["date", "ticker", "side", "raw_price", "price", "shares", "commission", "recorded_on"]


def step(log: Path, fresh: dict, snapshot: pd.DataFrame, info: dict, cfg: Config = CONFIG,
         dry_run: bool = False) -> dict:
    """One run. `fresh` = {field: DataFrame} of everything downloaded today, SPY and RSP included."""
    spy_new = fresh["Close"]["SPY"].dropna()
    day = spy_new.index[-1]
    f = cfg.forward
    stored = read_prices(log)
    dead_file = read_csv(log / "dead.csv", ["date", "ticker", "last_bar"])
    dead = set(dead_file["ticker"])
    start_file = log / "FORWARD_START"
    start = (pd.Timestamp(start_file.read_text().strip()) if start_file.exists()
             else day + pd.offsets.BDay(1))
    if len(stored) and day <= stored["date"].max():
        return {"as_of": str(day.date()), "status": "already recorded"}

    today = new_names(snapshot)
    have = fresh["Close"].reindex(columns=today).loc[day].notna().mean()
    if have < MIN_COVERAGE:
        raise RuntimeError(f"only {have:.0%} of NEW has a price for {day.date()}. STOP.")

    added = extend(stored, fresh, dead)
    long = pd.concat([stored, added], ignore_index=True) if len(stored) else added
    prices = wide(long)
    calendar = prices["Close"]["SPY"].dropna().index

    gone = {}                                   # stocks with no bar for DEAD_AFTER sessions
    for t in prices["Close"].columns:
        if t not in dead and t not in INDEXES:
            last = prices["Close"][t].last_valid_index()
            if last is not None and int((calendar > last).sum()) >= DEAD_AFTER:
                gone[t] = last

    spy, rsp = (prices["Close"][t].loc[calendar] for t in INDEXES)
    stocks = {k: v.drop(columns=list(INDEXES)).reindex(calendar) for k, v in prices.items()}
    snapshots = {pd.Timestamp(p.stem): pd.read_csv(p) for p in sorted((log / "membership").glob("*.csv"))}
    snapshots[day] = snapshot
    members = member_table(snapshots, calendar, stocks["Close"].columns)
    panel = build_panel(stocks, members, cfg.score)
    feats = strategy_features(stocks, cfg)

    fills = pd.DataFrame(columns=FILL_COLUMNS)
    equity = pd.DataFrame(columns=["date", "equity", "cash", "positions_value", "n_positions", "equal_weight"])
    positions, closed = [], 0
    if day >= start:
        res = run_backtest(stocks, members, panel, feats, spy, f.selection, f.exit_method,
                           start=str(start.date()), end=str(day.date()), cfg=cfg, forward=True)
        for t in res.trades.loc[res.trades.exit_reason == "delisted", "ticker"]:
            if t not in dead and t not in gone:
                raise Waiting(f"{t} is held and has no recent bar: waiting (dead after {DEAD_AFTER} sessions)")
        fills = res.fills.assign(recorded_on=day)
        old = read_csv(log / "fills.csv", FILL_COLUMNS)
        key = ["date", "ticker", "side"]
        merged = old.merge(fills, on=key, how="left", suffixes=("", "_new"))
        if len(merged) and (merged["shares_new"].isna().any()
                            or not np.allclose(merged["shares"].astype(float), merged["shares_new"].astype(float),
                                               rtol=1e-9)):
            raise RuntimeError("the rerun does not reproduce the recorded fills. STOP, nothing written.")
        fills = fills.merge(old[key], on=key, how="left", indicator=True)
        fills = fills[fills["_merge"] == "left_only"][FILL_COLUMNS]
        eq = res.equity.reset_index()
        bench = equal_weight(stocks["Close"], members, start, cfg.portfolio.initial_capital)
        eq["equal_weight"] = eq["date"].map(bench)
        seen = read_csv(log / "equity.csv", list(equity.columns))
        equity = eq[~eq["date"].isin(seen["date"])][list(equity.columns)]
        stops = res.stops[res.stops["date"] == day].set_index("ticker")["stop"]
        open_ = res.trades[res.trades.exit_reason == "open_at_end"]
        positions = [{"ticker": r.ticker, "entry": str(r.entry_date.date()), "entry_price": float(r.entry_price),
                      "close": float(r.exit_price), "stop": float(stops.get(r.ticker, np.nan)),
                      "pnl_pct": float(r.pnl_pct)} for r in open_.itertuples()]
        closed = int((res.trades.exit_reason != "open_at_end").sum())

    held = {p["ticker"] for p in positions}
    market = market_type(spy, rsp, cfg)
    queue = [] if market["direction"] != "UP" else [
        t for t in candidates(f.selection, panel, feats, day, members.loc[day] & members.columns.isin(today), cfg)
        if t not in held]
    total = equity if len(equity) else read_csv(log / "equity.csv", list(equity.columns))
    report = {"as_of": str(day.date()), "status": "dry run" if dry_run else "recorded", "start": str(start.date()),
              "market": market, "lists": info, "members_new": len(today), "coverage": float(have),
              "positions": positions, "closed_trades": closed, "next_review_buys": queue[: cfg.portfolio.n_positions
                                                                                         - len(held)],
              "review_is_next_session": bool(is_review_session(calendar, cfg)),
              "equity": float(total["equity"].iloc[-1]) if len(total) else cfg.portfolio.initial_capital,
              "equal_weight": float(total["equal_weight"].iloc[-1]) if len(total) else cfg.portfolio.initial_capital,
              "dead": sorted(gone), "rows_added": int(len(added))}
    if dry_run:
        return report

    for sub in ("membership", "prices", "reports"):
        (log / sub).mkdir(parents=True, exist_ok=True)
    name = str(day.date())
    with open(log / "membership" / f"{name}.csv", "x", encoding="utf-8", newline="") as fh:
        snapshot.to_csv(fh, index=False)
    with open(log / "prices" / f"{name}.parquet", "xb") as fh:
        added.to_parquet(fh, compression="zstd", index=False)
    if not start_file.exists():
        with open(start_file, "x") as fh:
            fh.write(str(start.date()))
    append(log / "dead.csv", pd.DataFrame([{"date": day, "ticker": t, "last_bar": d} for t, d in gone.items()]))
    append(log / "fills.csv", fills)
    append(log / "equity.csv", equity)
    with open(log / "reports" / f"{name}.json", "x", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, default=float)
    return report


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", type=Path, default=LOG)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    day = last_complete_session()
    snapshot, info = todays_lists(day)
    stored = read_prices(a.log)
    dead = set(read_csv(a.log / "dead.csv", ["date", "ticker", "last_bar"])["ticker"])
    # everything ever recorded stays in the download: a position outlives its index membership
    tickers = sorted((set(new_names(snapshot)) | set(stored["ticker"])) - dead - set(INDEXES))
    fresh = download(tickers + list(INDEXES), CONFIG.forward.history_years)
    try:
        report = step(a.log, fresh, snapshot, info, dry_run=a.dry_run)
    except Waiting as e:
        print(e)
        return
    print(json.dumps(report, indent=1, ensure_ascii=False, default=float))


if __name__ == "__main__":
    main()

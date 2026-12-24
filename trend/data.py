"""
Read-only access to the frozen inputs.

Every file is checked against its sha256 before it is read, and every time
series is truncated at DATA_END immediately afterwards: the MR snapshot runs
past the holdout start, and nothing downstream may ever see those rows.

Nothing here writes to the MR repo, and the MR repo is never put on sys.path.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import pandas as pd

from config_locked import DATA_END

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "tests" / "golden" / "manifest.json"
FROZEN_DIR = ROOT / "experiments" / "output" / "frozen"
FIELDS = ("Open", "High", "Low", "Close", "Volume")


def mr_repo() -> Path:
    value = os.environ.get("MR_REPO_PATH")
    if not value:
        raise RuntimeError("Set MR_REPO_PATH to the (read-only) mean-reversion repo.")
    return Path(value)


def manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(path: Path, expected: str) -> Path:
    actual = sha256_of(path)
    if actual != expected:
        raise RuntimeError(f"sha256 mismatch for {path}: {actual} != {expected}. STOP.")
    return path


def truncate(frame, end: str = DATA_END):
    """Drop every row after `end`. `end` itself may never exceed DATA_END."""
    if pd.Timestamp(end) > pd.Timestamp(DATA_END):
        raise ValueError(f"end_date {end} is after {DATA_END} (holdout).")
    return frame.loc[frame.index <= pd.Timestamp(end)]


def _mr_file(key: str) -> Path:
    entry = manifest()["mr"][key]
    return verify(mr_repo() / entry["path"], entry["sha256"])


def load_prices() -> dict[str, pd.DataFrame]:
    """{field: DataFrame(date x ticker)} from the MR snapshot, truncated."""
    raw = truncate(pd.read_parquet(_mr_file("data")))
    out = {}
    for f in FIELDS:
        wide = raw.xs(f, axis=1, level=1).astype(float)
        wide.columns.name = None
        out[f] = wide
    return out


def load_membership() -> pd.DataFrame:
    """Point-in-time membership; additions after DATA_END are dropped."""
    m = pd.read_parquet(_mr_file("membership"))
    end = pd.Timestamp(DATA_END)
    m = m[m["date_added"] <= end].copy()
    m.loc[m["date_removed"] > end, "date_removed"] = pd.NaT
    return m.reset_index(drop=True)


def member_mask(membership: pd.DataFrame, dates: pd.DatetimeIndex, tickers) -> pd.DataFrame:
    """Boolean date x ticker: member on that date (both ends inclusive, as in MR)."""
    mask = pd.DataFrame(False, index=dates, columns=list(tickers))
    for row in membership.itertuples(index=False):
        if row.ticker not in mask.columns:
            continue
        end = row.date_removed if pd.notna(row.date_removed) else dates[-1]
        mask.loc[(dates >= row.date_added) & (dates <= end), row.ticker] = True
    return mask


def load_mr_equity() -> pd.Series:
    """Monthly equity curve of the MR baseline (walk-forward run c01)."""
    eq = pd.read_csv(_mr_file("mr_equity"), index_col=0, parse_dates=True)
    return truncate(eq["portfolio_value"])


def load_mr_spy() -> pd.Series:
    s = pd.read_parquet(_mr_file("spy"))["SPY_close"]
    s.index = pd.to_datetime(s.index)
    return truncate(s)


def load_index(name: str) -> pd.DataFrame:
    """SPY (OHLC) or RSP (Close), frozen by experiments/freeze.py."""
    entry = manifest()["index"][name]
    return truncate(pd.read_parquet(verify(FROZEN_DIR / entry["file"], entry["sha256"])))

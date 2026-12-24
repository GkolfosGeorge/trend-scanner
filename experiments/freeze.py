"""
Download SPY (OHLC) and RSP (Close) ONCE and freeze them (Phase 0, step 0.3).

    python -m experiments.freeze

Refuses to run if the frozen files are already recorded in the manifest.
"""
from __future__ import annotations

import json

import pandas as pd
import yfinance as yf

from config_locked import DATA_END
from trend.data import FROZEN_DIR, MANIFEST_PATH, manifest, sha256_of

START = "2009-01-01"
WANTED = {"SPY": ["Open", "High", "Low", "Close"], "RSP": ["Close"]}


def main():
    man = manifest()
    if man.get("index"):
        raise SystemExit("Index files are already frozen; they are never downloaded again.")
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    end_exclusive = (pd.Timestamp(DATA_END) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")

    man["index"] = {}
    for symbol, cols in WANTED.items():
        raw = yf.download(symbol, start=START, end=end_exclusive, auto_adjust=True,
                          progress=False, multi_level_index=False)
        frame = raw[cols].dropna()
        frame.index = pd.to_datetime(frame.index).tz_localize(None)
        if frame.empty or frame.index[-1] != pd.Timestamp(DATA_END) or frame.index[0].year != 2009:
            raise SystemExit(f"{symbol}: unexpected range, nothing recorded")
        path = FROZEN_DIR / f"{symbol.lower()}_{'ohlc' if len(cols) > 1 else 'close'}_frozen.parquet"
        if path.exists():
            raise SystemExit(f"{path} exists but is not in the manifest; look before deleting")
        frame.to_parquet(path)
        man["index"][symbol] = {
            "file": path.name, "sha256": sha256_of(path), "columns": cols,
            "rows": len(frame), "first": str(frame.index[0].date()),
            "last": str(frame.index[-1].date()), "source": "yfinance auto_adjust",
        }
    MANIFEST_PATH.write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(man["index"], indent=2))


if __name__ == "__main__":
    main()

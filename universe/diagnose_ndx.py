"""
Diagnostic only, AFTER the gate verdict: would ticker renames that stage 2 missed
change the Nasdaq 100 coverage? Changes no frozen file and no verdict.

    python -m universe.diagnose_ndx
"""
import json

import pandas as pd
import yfinance as yf

from universe.gate import coverage
from universe.membership import END, OUT
from universe.panel_data import new_prices

# every Nasdaq 100 ticker still missing that the company survived under another symbol
RENAMES = {"LMCA": "FWONA", "LMCK": "FWONK", "QVCA": "QVCGA", "QRTEA": "QVCGA"}


def main():
    close = new_prices()["Close"].drop(columns=list(json.loads((OUT / "excluded.json").read_text())), errors="ignore")
    before = coverage("NDX", close.index, close)
    px = yf.download(sorted(set(RENAMES.values())), start="2014-01-01", end=str((END + pd.Timedelta(days=1)).date()),
                     auto_adjust=True, progress=False)["Close"]
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px = px.loc[:END].reindex(close.index)
    found = {}
    for old, new in RENAMES.items():
        if new in px and px[new].notna().any():
            close = close.drop(columns=old, errors="ignore").assign(**{old: px[new]})
            found[old] = (new, str(px[new].first_valid_index().date()))
    after = coverage("NDX", close.index, close)
    out = {"found": found, "missing_before": before["missing"], "before": {k: before[k] for k in ("total", "by_year")},
           "after": {k: after[k] for k in ("total", "by_year")}}
    (OUT / "diagnose_ndx.json").write_text(json.dumps(out, indent=1))
    print("found", found)
    for k in ("before", "after"):
        print(k, f"total {out[k]['total']:.1%}", {y: f"{v:.1%}" for y, v in out[k]["by_year"].items()})
    print("missing", before["missing"])


if __name__ == "__main__":
    main()

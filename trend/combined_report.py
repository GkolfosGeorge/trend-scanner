"""
Phase 4: one report for both legs. Reads the newest MR scan log (read-only)
and puts it next to a trend scan result from live_scan.scan().
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

MAX_AGE_SESSIONS = 3
MR_COLUMNS = ["ticker", "composite_score", "close", "atr", "sector"]


def latest_mr_scan(mr_repo: Path) -> tuple[pd.DataFrame, pd.Timestamp]:
    files = sorted((mr_repo / "logs" / "scans").glob("*_close.csv.gz"))
    if not files:
        raise FileNotFoundError(f"no MR scan log under {mr_repo / 'logs' / 'scans'}")
    day = pd.Timestamp(files[-1].name.split("_")[0])
    return pd.read_csv(files[-1]), day


def render(trend: dict, mr: pd.DataFrame, mr_day: pd.Timestamp, top: int = 10) -> str:
    age = len(pd.bdate_range(mr_day, pd.Timestamp(trend["as_of"]))) - 1
    lines = [f"# Κοινή αναφορά {trend['as_of']}", ""]
    if age > MAX_AGE_SESSIONS:
        lines += [f"> **ΠΡΟΣΟΧΗ: το scan του MR είναι παλιό ({mr_day.date()}, {age} εργάσιμες πριν).**", ""]
    lines += [f"Αγορά: **{trend['direction']} / {trend['participation']}** (D = {trend['D']:+.1%})",
              "Βάρη σκελών: MR 50% · Trend 50%", "",
              f"## Υποψήφιες MR ({mr_day.date()})", "", "| Ticker | Score | Κλείσιμο | Κλάδος |", "|---|---|---|---|"]
    mr_top = mr[MR_COLUMNS].head(top)
    lines += [f"| {r.ticker} | {r.composite_score:.2f} | {r.close:.2f} | {r.sector} |" for r in mr_top.itertuples()]
    lines += ["", f"## Υποψήφιες Trend ({trend['selection']}, {trend['exit']})", ""]
    if trend["direction"] != "UP":
        lines.append("Καμία νέα είσοδος: η αγορά δεν είναι `UP`.")
    else:
        lines += [f"Ελεύθερες θέσεις: {trend['free_slots']}", "",
                  "| Ticker | RS | Κλείσιμο | ATR | Αρχικό stop | Μέγεθος |", "|---|---|---|---|---|---|"]
        lines += [f"| {e['ticker']} | {e['rs']:.1f} | {e['close']:.2f} | {e['atr']:.2f} | {e['stop']:.2f} "
                  f"| {e['size']:.0f} |" for e in trend["entries"][:top]]
    common = sorted(set(mr_top["ticker"]) & {e["ticker"] for e in trend["entries"][:top]})
    lines += ["", "## Κοινά tickers", "", ", ".join(common) or "κανένα",
              "", "## Ανοιχτές θέσεις trend (forward log)", ""]
    lines += [f"- {p['ticker']}: κλείσιμο {p['close']:.2f}, stop {p['stop']:.2f}"
              for p in trend["open_positions"]] or ["καμία"]
    lines += ["", "## Προς πώληση", ""]
    lines += [f"- {s['ticker']}: {s['reason']}" for s in trend["to_sell"]] or ["τίποτα"]
    return "\n".join(lines) + "\n"

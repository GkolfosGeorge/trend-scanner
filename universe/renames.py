"""
Ticker changes the company names of the change table cannot connect. Each row is
used only if the Wikipedia article of the successor mentions the old name.

    python -m universe.renames      (writes data/universe/renames.csv)
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "universe" / "renames.csv"

# old ticker, new ticker, article of the successor, old name that must appear in it
CANDIDATES = [
    ("PSTG", "P", "Pure Storage", "Everpure"), ("CHK", "EXE", "Expand Energy", "Chesapeake Energy"),
    ("ELY", "MODG", "Topgolf Callaway Brands", "Callaway Golf"), ("HFC", "DINO", "HF Sinclair", "HollyFrontier"),
    ("BRKS", "AZTA", "Azenta", "Brooks Automation"), ("ADS", "BFH", "Bread Financial", "Alliance Data"),
    ("IIVI", "COHR", "Coherent Corp.", "II-VI"), ("CFX", "ENOV", "Enovis", "Colfax"),
    ("ERI", "CZR", "Caesars Entertainment (2020)", "Eldorado Resorts"),
    ("WTW", "WW", "WW International", "Weight Watchers"), ("APY", "CHX", "ChampionX", "Apergy"),
    ("SGMS", "LNW", "Light & Wonder", "Scientific Games"), ("INCR", "SYNH", "Syneos Health", "INC Research"),
    ("ESV", "VAL", "Valaris Limited", "Ensco"), ("JCOM", "ZD", "Ziff Davis", "j2 Global"),
    ("OZRK", "OZK", "Bank OZK", "Bank of the Ozarks"), ("CSAL", "UNIT", "Uniti Group", "Communications Sales"),
    ("WYND", "TNL", "Travel + Leisure Co.", "Wyndham Destinations"), ("POL", "AVNT", "Avient", "PolyOne"),
    ("JDSU", "VIAV", "Viavi Solutions", "JDS Uniphase"), ("SAI", "LDOS", "Leidos", "SAIC"),
    ("DV", "ATGE", "Adtalem Global Education", "DeVry"), ("TPX", "SGI", "Somnigroup International", "Tempur"),
    ("WXS", "WEX", "WEX Inc.", "Wright Express"), ("FII", "FHI", "Federated Hermes", "Federated Investors"),
    ("HYH", "AVNS", "Avanos Medical", "Halyard"),
    ("FB", "META", "Meta Platforms", "Facebook"), ("PCLN", "BKNG", "Booking Holdings", "Priceline"),
    ("CTRP", "TCOM", "Trip.com Group", "Ctrip"), ("SYMC", "GEN", "Gen Digital", "Symantec"),
    ("NLOK", "GEN", "Gen Digital", "NortonLifeLock"), ("WLTW", "WTW", "WTW (company)", "Willis Towers Watson"),
    ("SQ", "XYZ", "Block, Inc.", "Square"), ("ABC", "COR", "Cencora", "AmerisourceBergen"),
    ("KLT", "EVRG", "Evergy", "Great Plains Energy"),
]


def article(title: str) -> str:
    """Cached on disk; waits and retries when Wikipedia rate-limits."""
    cache = OUT.parent / "raw" / "articles" / (urllib.parse.quote(title, safe="") + ".txt")
    if cache.exists():
        return cache.read_text(encoding="utf-8")
    url = ("https://en.wikipedia.org/w/api.php?action=query&prop=extracts&explaintext=1&redirects=1&format=json"
           "&titles=" + urllib.parse.quote(title))
    req = urllib.request.Request(url, headers={"User-Agent": "research-script/1.0"})
    for wait in (5, 20, 45, 90, 180):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                pages = json.load(r)["query"]["pages"]
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise
            continue
        text = " ".join(p.get("extract", "") for p in pages.values())
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(text, encoding="utf-8")
        return text
    return ""


def main():
    rows = []
    for old, new, title, old_name in CANDIDATES:
        ok = old_name.lower() in article(title).lower()
        rows.append({"old": old, "new": new, "verified": ok,
                     "source": "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_")),
                     "evidence": old_name})
    pd.DataFrame(rows).to_csv(OUT, index=False)
    print("verified", sum(r["verified"] for r in rows), "of", len(rows),
          "not:", [r["old"] for r in rows if not r["verified"]])


if __name__ == "__main__":
    main()

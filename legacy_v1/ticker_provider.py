import pandas as pd
import requests
import json
import time
from pathlib import Path


SOURCES = {
    # ── US ──────────────────────────────────────────────────
    "sp500": {
        "url": "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
        "table_index": 0,
        "column": "Symbol",
        "suffix": None,
    },
    "nasdaq100": {
        "url": "https://en.wikipedia.org/wiki/Nasdaq-100",
        "column": "Ticker",
        "suffix": None,
    },
    "dow30": {
        "url": "https://en.wikipedia.org/wiki/Dow_Jones_Industrial_Average",
        "column": "Symbol",
        "suffix": None,
    },
    "russell2000": {
        "url": "https://en.wikipedia.org/wiki/Russell_2000_Index",
        "column": "Symbol",
        "suffix": None,
        "note": "Partial list — Wikipedia δεν έχει πλήρη Russell 2000",
    },

    # ── Europe ──────────────────────────────────────────────
    "dax40": {
        "url": "https://en.wikipedia.org/wiki/DAX",
        "column": "Ticker",
        "suffix": ".DE",
    },
    "cac40": {
        "url": "https://en.wikipedia.org/wiki/CAC_40",
        "column": "Ticker",
        "suffix": ".PA",
    },
    "eurostoxx50": {
        "url": "https://en.wikipedia.org/wiki/Euro_Stoxx_50",
        "column": "Ticker",
        "suffix": None,   # mixed exchanges → future mapping layer
    },
    "ftse100": {
        "url": "https://en.wikipedia.org/wiki/FTSE_100_Index",
        "column": "EPIC",
        "suffix": ".L",
    },
    "aex25": {
        "url": "https://en.wikipedia.org/wiki/AEX_index",
        "column": "Symbol",
        "suffix": ".AS",
    },
    "ftse_mib": {
        "url": "https://en.wikipedia.org/wiki/FTSE_MIB",
        "column": "Ticker",
        "suffix": ".MI",
    },
    "ibex35": {
        "url": "https://en.wikipedia.org/wiki/IBEX_35",
        "column": "Ticker",
        "suffix": ".MC",
    },
}

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/91.0.4472.124 Safari/537.36"
    )
}


# ─────────────────────────────────────────────────────────────
# helpers
# ─────────────────────────────────────────────────────────────

def _scrape_tickers(index_name: str) -> list[str]:
    cfg = SOURCES[index_name]

    # retry + timeout (χειρουργικό upgrade)
    response = None
    for _ in range(3):
        try:
            response = requests.get(cfg["url"], headers=HEADERS, timeout=10)
            if response.status_code == 200:
                break
        except requests.RequestException:
            time.sleep(1)

    if response is None or response.status_code != 200:
        raise ConnectionError(f"Αποτυχία σύνδεσης: {index_name}")

    tables = pd.read_html(response.text)

    if "table_index" in cfg:
        table = tables[cfg["table_index"]]
    else:
        table = next((t for t in tables if cfg["column"] in t.columns), None)
        if table is None:
            raise ValueError(f"Δεν βρέθηκε column '{cfg['column']}'")

    col = cfg["column"]

    tickers = table[col].dropna().astype(str).str.strip().tolist()

    # FIX: φιλτράρουμε γραμμές που δεν είναι valid tickers
    # (αριθμοί, footnotes "[1]", κενά strings, πολύ μεγάλα strings)
    import re
    tickers = [
        t for t in tickers
        if t and not t.isdigit() and not re.match(r"^\[?\d+\]?$", t) and len(t) <= 15
    ]

    cleaned = []
    suffix = cfg.get("suffix")

    for t in tickers:
        # FIX: πριν το `t.split("-")[0]` έσπαζε tickers όπως BRK-B → BRK.
        # Κόβουμε μόνο trailing dot-suffixes (π.χ. "ASML.AS" → "ASML").
        # Τα dashes είναι μέρος του ticker για US (BRK-B) και δεν αφαιρούνται.
        base = t.split(".")[0].strip()
        if not base:
            continue

        # eurostoxx hook (future-proof)
        if index_name == "eurostoxx50":
            cleaned.append(base)
            continue

        if suffix:
            cleaned.append(base + suffix)
        else:
            # US tickers: αντικαθιστούμε dots με dashes (yfinance convention)
            cleaned.append(base.replace(".", "-"))

    # deterministic ordering
    return sorted(set(cleaned))


# ─────────────────────────────────────────────────────────────
# public API
# ─────────────────────────────────────────────────────────────

def get_tickers(
    index_name: str = "sp500",
    folder_path: str = "cache",   # <-- parameterized (NOT ../cache)
    max_age_hours: int = 168,
) -> list[str]:

    if index_name not in SOURCES:
        raise ValueError(
            f"Άγνωστος δείκτης: {index_name}. "
            f"Διαθέσιμοι: {list(SOURCES.keys())}"
        )

    folder = Path(folder_path)
    folder.mkdir(parents=True, exist_ok=True)

    cache_path = folder / f"tickers_{index_name}.json"

    # ── cache read (safe) ───────────────────────────────
    if cache_path.exists():
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600
        if age_hours < max_age_hours:
            try:
                data = json.loads(cache_path.read_text())
                return data.get("tickers", [])
            except Exception:
                print("⚠️ Corrupt cache → re-scraping")

    # ── scrape ──────────────────────────────────────────
    print(f"🔄 Scraping {index_name} tickers...")

    try:
        tickers = _scrape_tickers(index_name)
    except Exception as e:
        print(f"❌ Scraping error: {e}")
        if cache_path.exists():
            print("📂 fallback to old cache")
            try:
                return json.loads(cache_path.read_text()).get("tickers", [])
            except Exception:
                print("⚠️ Corrupt cache — δεν υπάρχει fallback.")
        raise

    cache = {
        "index": index_name,
        "tickers": tickers,
        "scraped_at": time.time(),
        "scraped_at_human": time.strftime("%Y-%m-%d %H:%M:%S"),
        "count": len(tickers),
    }

    cache_path.write_text(json.dumps(cache, indent=2))

    print(f"✅ {len(tickers)} tickers saved → {cache_path}")

    return tickers


def get_custom_tickers(tickers: list[str]) -> list[str]:
    print(f"📋 Custom ticker list: {len(tickers)} tickers.")
    return tickers
# 01_data_loader.py

import yfinance as yf
import pandas as pd
import numpy as np
import json
import time
from pathlib import Path


# ── Default config — override από notebook ───────────────────────────────────

DEFAULT_MAX_AGE_HOURS = 24
DEFAULT_MIN_HISTORY_DAYS = 252

DEFAULT_AUTO_ADJUST = True
DEFAULT_REPAIR = True
DEFAULT_THREADS = True

DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_SLEEP = 2

DEFAULT_DROP_ALL_NAN_ROWS = True
DEFAULT_REMOVE_INVALID_CLOSE = True
DEFAULT_REMOVE_ZERO_VOLUME = False

DEFAULT_TIMEZONE_NORMALIZE = True


# ── Cache helpers ─────────────────────────────────────────────────────────────

def is_file_stale(
    file_path: Path,
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
) -> bool:

    if not file_path.exists():
        return True

    age_hours = (time.time() - file_path.stat().st_mtime) / 3600
    return age_hours > max_age_hours


def is_cache_valid(
    file_path: Path,
    meta_path: Path,
    tickers: list[str],
    period: str,
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
) -> bool:

    if not file_path.exists() or not meta_path.exists():
        return False

    if is_file_stale(file_path, max_age_hours):
        return False

    try:
        meta = json.loads(meta_path.read_text())
    except Exception:
        return False

    cached_set    = set(meta.get("tickers", []))
    requested_set = set(tickers)

    # Cache είναι valid αν καλύπτει την ουσιαστική πλειοψηφία των requested tickers.
    # Χρησιμοποιούμε tolerance 10%: το cleaning αφαιρεί tickers με ανεπαρκές ιστορικό,
    # οπότε cached < requested είναι φυσιολογικό.
    # FIX: το strict subset (requested ⊆ cached) απέτυχε γιατί το cache έχει
    # π.χ. 476 tickers ενώ το scraping επιστρέφει 503 — διαφορά λόγω cleaning.
    overlap     = len(requested_set & cached_set)
    total       = len(requested_set)
    tickers_ok  = overlap >= total * 0.90   # τουλάχιστον 90% coverage

    period_ok = meta.get("period") == period

    return tickers_ok and period_ok


# ── Cleaning ──────────────────────────────────────────────────────────────────

def align_and_clean(
    data: pd.DataFrame,
    min_history_days: int = DEFAULT_MIN_HISTORY_DAYS,
    drop_all_nan_rows: bool = DEFAULT_DROP_ALL_NAN_ROWS,
    remove_invalid_close: bool = DEFAULT_REMOVE_INVALID_CLOSE,
    remove_zero_volume: bool = DEFAULT_REMOVE_ZERO_VOLUME,
    timezone_normalize: bool = DEFAULT_TIMEZONE_NORMALIZE,
) -> pd.DataFrame:

    """
    Καθαρισμός OHLCV χωρίς synthetic candles.

    IMPORTANT:
    Δεν γίνεται forward-fill στα OHLCV δεδομένα.
    """

    if data.empty:
        return data

    # ── Timezone normalization ───────────────────────────────────────────────
    if timezone_normalize:
        try:
            if data.index.tz is not None:
                # tz-aware index → κάνε convert σε UTC πρώτα, μετά αφαίρεσε tz
                # FIX: tz_localize(None) σε ήδη tz-aware index κάνει crash·
                #      πρέπει πρώτα tz_convert('UTC') και μετά tz_localize(None)
                data.index = data.index.tz_convert("UTC").tz_localize(None)
            else:
                # ήδη naive — τίποτα να κάνουμε
                data.index = pd.to_datetime(data.index)
        except Exception:
            pass

    # ── Ταξινόμηση ───────────────────────────────────────────────────────────
    data = data.sort_index()

    # ── Remove fully empty rows ──────────────────────────────────────────────
    if drop_all_nan_rows:
        data = data.dropna(axis=0, how="all")

    tickers = data.columns.get_level_values(0).unique()

    cleaned = {}

    for ticker in tickers:

        try:
            tdf = data[ticker].copy()

            # ── Close integrity ──────────────────────────────────────────────
            if "Close" not in tdf.columns:
                continue

            tdf = tdf[tdf["Close"].notna()]

            if remove_invalid_close:
                tdf = tdf[tdf["Close"] > 0]

            # ── Optional volume filtering ───────────────────────────────────
            if remove_zero_volume and "Volume" in tdf.columns:
                tdf = tdf[tdf["Volume"] > 0]

            # ── Remove suspicious OHLC rows ─────────────────────────────────
            if {"Open", "High", "Low", "Close"}.issubset(tdf.columns):

                tdf = tdf[
                    (tdf["High"] >= tdf["Low"]) &
                    (tdf["High"] >= tdf["Close"]) &
                    (tdf["High"] >= tdf["Open"]) &
                    (tdf["Low"]  <= tdf["Close"]) &
                    (tdf["Low"]  <= tdf["Open"])
                ]

            # ── Minimum history filter ──────────────────────────────────────
            if len(tdf) < min_history_days:
                continue

            cleaned[ticker] = tdf

        except Exception as e:
            print(f"⚠️ Cleaning failed for {ticker}: {e}")

    if not cleaned:
        return pd.DataFrame()

    result = pd.concat(cleaned, axis=1)

    return result.sort_index()


# ── Download ──────────────────────────────────────────────────────────────────

def download_sp500_data(
    tickers: list[str],
    period: str = "5y",
    folder_path: str = "data",
    universe_name: str = "sp500",

    # Cache
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,

    # Cleaning
    min_history_days: int = DEFAULT_MIN_HISTORY_DAYS,
    drop_all_nan_rows: bool = DEFAULT_DROP_ALL_NAN_ROWS,
    remove_invalid_close: bool = DEFAULT_REMOVE_INVALID_CLOSE,
    remove_zero_volume: bool = DEFAULT_REMOVE_ZERO_VOLUME,
    timezone_normalize: bool = DEFAULT_TIMEZONE_NORMALIZE,

    # yfinance
    auto_adjust: bool = DEFAULT_AUTO_ADJUST,
    repair: bool = DEFAULT_REPAIR,
    threads: bool = DEFAULT_THREADS,

    # Retry
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_sleep: int = DEFAULT_RETRY_SLEEP,

) -> pd.DataFrame | None:

    """
    Κατεβάζει OHLCV δεδομένα και τα αποθηκεύει σε Parquet.

    Improvements:
    - strict cache validation
    - no synthetic candles
    - ticker-level cleaning
    - timezone normalization
    - retry logic
    - universe-specific cache files
    """

    folder = Path(folder_path)
    folder.mkdir(parents=True, exist_ok=True)

    # ✅ Universe-specific filenames
    safe_period = period.replace(" ", "_")

    file_path = folder / f"{universe_name}_{safe_period}.parquet"
    meta_path = folder / f"{universe_name}_{safe_period}_meta.json"

    # ── Cache load ───────────────────────────────────────────────────────────
    if is_cache_valid(
        file_path=file_path,
        meta_path=meta_path,
        tickers=tickers,
        period=period,
        max_age_hours=max_age_hours,
    ):
        print(f"📂 Φρέσκα δεδομένα βρέθηκαν ({universe_name}) — φόρτωση από δίσκο.")

        try:
            return pd.read_parquet(file_path)

        except Exception as e:
            print(f"⚠️ Failed reading cache: {e}")

    # ── Download ─────────────────────────────────────────────────────────────
    print(f"🔄 Κατέβασμα δεδομένων ({universe_name}) από yfinance...")

    data = None

    for attempt in range(1, max_retries + 1):

        try:
            data = yf.download(
                tickers=tickers,
                period=period,
                group_by="ticker",
                auto_adjust=auto_adjust,
                repair=repair,
                threads=threads,
                progress=False,
            )

            if data is not None and not data.empty:
                break

        except Exception as e:
            print(f"⚠️ Attempt {attempt}/{max_retries}: {e}")

        # FIX: το sleep πρέπει να τρέχει και μετά από exception, όχι μόνο
        # μετά από αποτυχημένο download χωρίς exception
        if attempt < max_retries:
            time.sleep(retry_sleep)

    # ── Download failed ──────────────────────────────────────────────────────
    if data is None or data.empty:

        print("❌ Download failed — προσπάθεια φόρτωσης local cache.")

        return load_local_data(
            folder_path=folder_path,
            universe_name=universe_name,
            period=period,
        )

    # ── Normalize columns ────────────────────────────────────────────────────
    if not isinstance(data.columns, pd.MultiIndex):
        if len(tickers) == 1:
            # Single ticker: yfinance επιστρέφει flat columns → wrap σε MultiIndex
            data.columns = pd.MultiIndex.from_product([[tickers[0]], data.columns])
        else:
            # Πολλαπλά tickers με flat columns — απρόβλεπτη κατάσταση, abort
            # FIX: πριν αυτό αγνοούνταν σιωπηλά και το pipeline έσπαγε αργότερα
            print("❌ Unexpected flat columns για πολλαπλά tickers — re-download.")
            return load_local_data(folder_path=folder_path, universe_name=universe_name, period=period)

    # ── Detect missing tickers ───────────────────────────────────────────────
    downloaded_tickers = set(
        data.columns.get_level_values(0).unique()
    )

    missing = set(tickers) - downloaded_tickers

    if missing:
        print(f"⚠️ Δεν κατέβηκαν {len(missing)} tickers:")
        print(sorted(missing))

    # ── Broken ticker filtering ──────────────────────────────────────────────
    valid_tickers = []

    for ticker in downloaded_tickers:

        try:

            if "Close" not in data[ticker]:
                continue

            nan_ratio = data[ticker]["Close"].isna().mean()

            if nan_ratio < 0.10:
                valid_tickers.append(ticker)

        except Exception:
            continue

    removed = downloaded_tickers - set(valid_tickers)

    if removed:
        print(f"⚠️ Αφαιρέθηκαν {len(removed)} broken tickers:")
        print(sorted(removed))

    if not valid_tickers:
        print("❌ Δεν υπάρχουν valid tickers.")
        return None

    # ── Keep valid tickers only ──────────────────────────────────────────────
    data = data[sorted(valid_tickers)]

    # ── Cleaning ─────────────────────────────────────────────────────────────
    print("🧹 Cleaning dataset...")

    data = align_and_clean(
        data=data,
        min_history_days=min_history_days,
        drop_all_nan_rows=drop_all_nan_rows,
        remove_invalid_close=remove_invalid_close,
        remove_zero_volume=remove_zero_volume,
        timezone_normalize=timezone_normalize,
    )

    if data.empty:
        print("❌ Dataset empty after cleaning.")
        return None

    final_tickers = data.columns.get_level_values(0).unique()

    print(
        f"✅ Clean dataset: "
        f"{len(data)} trading days, "
        f"{len(final_tickers)} tickers."
    )

    # ── Save parquet ─────────────────────────────────────────────────────────
    data.to_parquet(file_path)

    print(f"✅ Αποθηκεύτηκε:")
    print(file_path)

    # ── Metadata ─────────────────────────────────────────────────────────────
    meta = {
        "universe_name": universe_name,
        "tickers": sorted(final_tickers.tolist()),
        "period": period,
        "rows": int(len(data)),
        "downloaded_at": time.time(),
        "downloaded_at_human": time.strftime("%Y-%m-%d %H:%M:%S"),

        # Cleaning settings
        "min_history_days": min_history_days,
        "auto_adjust": auto_adjust,
        "timezone_normalize": timezone_normalize,
    }

    meta_path.write_text(json.dumps(meta, indent=2))

    print(f"✅ Metadata:")
    print(meta_path)

    return data


# ── Local loading ─────────────────────────────────────────────────────────────

def load_local_data(
    folder_path: str = "data",
    universe_name: str = "sp500",
    period: str = "5y",
) -> pd.DataFrame | None:

    safe_period = period.replace(" ", "_")

    file_path = Path(folder_path) / f"{universe_name}_{safe_period}.parquet"

    if file_path.exists():

        print("📂 Φόρτωση τοπικών δεδομένων.")

        try:
            return pd.read_parquet(file_path)

        except Exception as e:
            print(f"⚠️ Failed loading local parquet: {e}")

    print("⚠️ Δεν βρέθηκαν τοπικά δεδομένα.")

    return None


# ── Single ticker helper ─────────────────────────────────────────────────────

def get_ticker_data(
    data: pd.DataFrame,
    ticker: str,
) -> pd.DataFrame | None:

    if data is None or data.empty:
        return None

    available = data.columns.get_level_values(0).unique()

    if ticker not in available:

        print(f"⚠️ {ticker} δεν βρέθηκε στα δεδομένα.")

        return None

    tdf = data[ticker].copy()

    return tdf.dropna(how="all")
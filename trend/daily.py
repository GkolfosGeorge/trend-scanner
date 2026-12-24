"""
Phase 4: the hype sections of the one daily mail (sent by the MR repo): market
type, trend candidates and the trend paper portfolio. It never sends anything.

    python -m trend.daily --mr-repo <path> --log <folder> --out <folder>

The MR repo is only read (S&P 500 membership). Downloaded prices are used for
the live report and the paper trading alone; no research run sees them.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config_locked import CONFIG, DATA_END, Config
from trend.data import FIELDS, member_mask
from trend.engine import review_days, run_backtest
from trend.market_state import market_state
from trend.panel import build_panel
from trend.selection import candidates, strategy_features

INDEXES = ("SPY", "RSP")
MIN_COVERAGE = 0.90


def last_complete_session(now: datetime | None = None) -> pd.Timestamp:
    """Latest date whose 16:00 New York close has passed: a bar after it is partial."""
    ny = (now or datetime.now(ZoneInfo("America/New_York"))).astimezone(ZoneInfo("America/New_York"))
    day = ny.date() if ny.time() >= time(16, 30) else ny.date() - timedelta(days=1)
    return pd.Timestamp(day)


def current_members(mr_repo: Path) -> pd.DataFrame:
    m = pd.read_csv(mr_repo / "data" / "sp500_membership.csv", parse_dates=["date_added", "date_removed"])
    m["ticker"] = m["ticker"].str.replace(".", "-", regex=False)
    return m


def download(tickers: list[str], years: int) -> dict:
    """{field: DataFrame(date x ticker)}, split/dividend adjusted, complete sessions only."""
    import yfinance as yf

    raw = yf.download(tickers, period=f"{years}y", auto_adjust=True, progress=False,
                      group_by="column", threads=True)
    if raw.empty:
        raise RuntimeError("yfinance returned nothing. STOP.")
    last = last_complete_session()
    out = {}
    for f in FIELDS:
        wide = raw[f].astype(float)
        wide.index = pd.to_datetime(wide.index).tz_localize(None)
        wide.columns.name = None
        out[f] = wide.loc[wide.index <= last]
    return out


def split_indexes(prices: dict) -> tuple[dict, pd.Series, pd.Series]:
    spy, rsp = (prices["Close"][t].dropna() for t in INDEXES)
    stocks = {f: prices[f].drop(columns=list(INDEXES)).reindex(spy.index) for f in prices}
    return stocks, spy, rsp


def market_type(spy: pd.Series, rsp: pd.Series, cfg: Config = CONFIG) -> dict:
    s = market_state(spy, rsp, cfg.market).iloc[-1]
    vol = float(spy.pct_change().rolling(cfg.forward.vol_window).std().iloc[-1] * np.sqrt(252))
    return {"direction": s["direction"], "participation": s["participation"], "D": float(s["D"]),
            "volatility": vol, "calm": bool(vol < cfg.forward.calm_below)}


def build(prices: dict, members: pd.DataFrame, spy: pd.Series, rsp: pd.Series,
          forward_start: pd.Timestamp, cfg: Config = CONFIG) -> dict:
    """Everything the mail says about the trend leg, from closes up to the last row."""
    f = cfg.forward
    day = prices["Close"].index[-1]
    panel = build_panel(prices, members, cfg.score)
    feats = strategy_features(prices, cfg)
    close = panel["close"].loc[day]

    score = panel["score"].loc[day][members.loc[day]].dropna()
    ranked = sorted(score.index, key=lambda t: (-score[t], t))[: f.top_scores]
    passing = set(candidates(f.selection, panel, feats, day, members.loc[day], cfg))
    scores = [{"ticker": t, "score": float(score[t]), "rs": float(panel["rs_pct"].at[day, t]),
               "close": float(close[t]), "atr": float(feats["exit_atr"].at[day, t]),
               "passes": t in passing} for t in ranked]

    paper = {"start": str(forward_start.date()), "positions": [], "closed": [], "bought": [], "sold": [],
             "equity": cfg.portfolio.initial_capital, "return": 0.0, "spy_return": 0.0}
    if day >= forward_start and forward_start > pd.Timestamp(DATA_END):
        res = run_backtest(prices, members, panel, feats, spy, f.selection, f.exit_method,
                           start=str(forward_start.date()), end=str(day.date()), cfg=cfg, forward=True)
        stops = res.stops[res.stops["date"] == day].set_index("ticker")["stop"]
        for row in res.trades.itertuples():
            if row.exit_reason != "open_at_end":
                paper["closed"].append({"ticker": row.ticker, "entry": str(row.entry_date.date()),
                                        "exit": str(row.exit_date.date()), "pnl_pct": float(row.pnl_pct)})
                continue
            below = bool(close[row.ticker] < feats["exit_sma"].at[day, row.ticker])
            paper["positions"].append({"ticker": row.ticker, "entry": str(row.entry_date.date()),
                                       "entry_price": float(row.entry_price), "close": float(close[row.ticker]),
                                       "stop": float(stops[row.ticker]), "pnl_pct": float(row.pnl_pct),
                                       "below_sma": below})
        today = res.fills[res.fills["date"] == day]
        paper["bought"] = sorted(today.loc[today["side"] == "buy", "ticker"])
        paper["sold"] = sorted(today.loc[today["side"] == "sell", "ticker"])
        paper["equity"] = float(res.equity["equity"].iloc[-1])
        paper["return"] = paper["equity"] / cfg.portfolio.initial_capital - 1
        base = spy[spy.index < forward_start]
        if len(base):
            paper["spy_return"] = float(spy.iloc[-1] / base.iloc[-1] - 1)

    market = market_type(spy, rsp, cfg)
    held = {x["ticker"] for x in paper["positions"]}
    free = cfg.portfolio.n_positions - len(held)
    queue = [] if market["direction"] != "UP" else [
        t for t in candidates(f.selection, panel, feats, day, members.loc[day], cfg) if t not in held]
    paper["queue"] = queue[:free]     # what the next weekly review would buy
    return {"as_of": str(day.date()), "market": market, "scores": scores, "paper": paper}


def is_review_session(calendar: pd.DatetimeIndex, cfg: Config = CONFIG) -> bool:
    """Is the session after the last one the weekly review (normally Tuesday)?"""
    following = calendar[-1] + pd.offsets.BDay(1)
    week = following + pd.offsets.BDay(0)
    days = calendar.append(pd.date_range(week, week + pd.Timedelta(days=4 - week.weekday()), freq="B"))
    return following in review_days(days, cfg.portfolio.review_weekday)


def render(report: dict) -> tuple[str, str]:
    """(market block for the top of the MR mail, hype section for its middle)."""
    m, p = report["market"], report["paper"]
    width = {"NARROW": "ΣΤΕΝΗ (λίγες μετοχές τραβούν τον δείκτη)", "MIXED": "ΜΕΙΚΤΗ",
             "BROAD": "ΠΛΑΤΙΑ (ανεβαίνουν πολλές)"}[m["participation"]]
    market = ["═" * 50, f"ΕΙΔΟΣ ΑΓΟΡΑΣ (κλείσιμο {report['as_of']})", "═" * 50,
              f"Τάση: {'ΑΝΟΔΙΚΗ' if m['direction'] == 'UP' else 'ΠΤΩΤΙΚΗ'} (SPY σε σχέση με τον μέσο 200 ημερών)",
              f"Εύρος: {width}, D = {m['D']:+.1%}",
              f"Ηρεμία: {'ΗΡΕΜΗ' if m['calm'] else 'ΟΧΙ ΗΡΕΜΗ'} (μεταβλητότητα SPY {m['volatility']:.0%})",
              "Υπόθεση υπό παρακολούθηση (όχι αποδεδειγμένη): "
              + ("ήρεμη και ανοδική αγορά, ευνοεί το hype." if m["calm"] and m["direction"] == "UP"
                 else "οι συνθήκες δεν είναι αυτές που ευνόησαν το hype."), ""]

    passing = [s for s in report["scores"] if s["passes"]]
    lines = ["═" * 50, f"HYPE ALERTS (score >= {CONFIG.selection.s1_min_score}, οι {len(report['scores'])} "
             "πρώτες το πολύ)", "Δεν πέρασε το backtest: παρακολούθηση, όχι σήμα αγοράς.", "═" * 50]
    lines += [f"{s['ticker']:<6} Score: {s['score']:4.1f}  RS {s['rs']:3.0f}  Price: ${s['close']:.2f}  "
              f"ATR: ${s['atr']:.2f}  Stop: ${s['close'] - CONFIG.exits.initial_stop_atr * s['atr']:.2f}"
              for s in passing] or ["Καμία μετοχή δεν περνά το όριο σήμερα."]

    lines += ["", f"── Εικονικό χαρτοφυλάκιο hype από {p['start']} ──",
              f"Αξία {p['equity']:,.0f} ({p['return']:+.1%}) · SPY στο ίδιο διάστημα {p['spy_return']:+.1%}"]
    if p["bought"] or p["sold"]:
        lines.append(f"Τελευταία συνεδρίαση: αγορές {', '.join(p['bought']) or '-'} · "
                     f"πωλήσεις {', '.join(p['sold']) or '-'}")
    lines += [f"{x['ticker']:<6} αγορά {x['entry']} στα {x['entry_price']:.2f}, τώρα {x['close']:.2f} "
              f"({x['pnl_pct']:+.1f}%), stop {x['stop']:.2f}"
              + (" — κάτω από τον μέσο 150: πωλείται στο εβδομαδιαίο review" if x["below_sma"] else "")
              for x in p["positions"]] or ["Καμία ανοιχτή θέση."]
    lines.append(f"Κλειστά trades: {len(p['closed'])}")
    if report.get("review_next"):
        lines.append(f"Εικονικές αγορές στο σημερινό άνοιγμα: {', '.join(p['queue']) or 'καμία'}")
    return "\n".join(market) + "\n", "\n".join(lines) + "\n"


def forward_start(log: Path, as_of: pd.Timestamp) -> pd.Timestamp:
    """Written once, on the first run: paper trading starts with the next session."""
    path = log / "FORWARD_START"
    if not path.exists():
        log.mkdir(parents=True, exist_ok=True)
        path.write_text(str((as_of + pd.offsets.BDay(1)).date()), encoding="utf-8")
    return pd.Timestamp(path.read_text(encoding="utf-8").strip())


def write_once(log: Path, report: dict) -> bool:
    """What was said on a day is never rewritten."""
    log.mkdir(parents=True, exist_ok=True)
    try:
        with open(log / f"{report['as_of']}.json", "x", encoding="utf-8") as f:
            json.dump(report, f, indent=1, default=float)
        return True
    except FileExistsError:
        return False


def main(argv=None) -> None:
    args = argparse.ArgumentParser()
    args.add_argument("--mr-repo", type=Path, required=True)
    args.add_argument("--log", type=Path, required=True)
    args.add_argument("--out", type=Path, required=True, help="folder for market.txt and hype.txt")
    a = args.parse_args(argv)

    membership = current_members(a.mr_repo)
    today = last_complete_session()
    active = membership[membership["date_removed"].isna() | (membership["date_removed"] > today)]
    # former members stay downloadable while a paper position may still hold them
    recent = membership[membership["date_removed"] > pd.Timestamp(DATA_END)]
    tickers = sorted(set(active["ticker"]) | set(recent["ticker"]))
    raw = download(tickers + list(INDEXES), CONFIG.forward.history_years)
    prices, spy, rsp = split_indexes(raw)

    have = prices["Close"].iloc[-1].reindex(sorted(set(active["ticker"]))).notna().mean()
    if have < MIN_COVERAGE:
        raise RuntimeError(f"only {have:.0%} of members have a price for {spy.index[-1].date()}. STOP.")
    members = member_mask(membership, prices["Close"].index, prices["Close"].columns)

    report = build(prices, members, spy, rsp, forward_start(a.log, spy.index[-1]))
    report["review_next"] = is_review_session(prices["Close"].index)
    market, hype = render(report)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "market.txt").write_text(market, encoding="utf-8")
    (a.out / "hype.txt").write_text(hype, encoding="utf-8")
    print(market + hype)
    write_once(a.log, {**report, "coverage": have})


if __name__ == "__main__":
    main()

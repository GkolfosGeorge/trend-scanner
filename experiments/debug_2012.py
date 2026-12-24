"""
Debug run on 2012 only: proves that the pipeline runs on real data.
Prints NO returns, equity or PnL.

    python -m experiments.debug_2012
"""
import time

from config_locked import COMBOS, CONFIG
from trend import data
from trend.engine import run_backtest
from trend.panel import build_panel
from trend.selection import strategy_features


def main():
    t0 = time.time()
    prices = data.load_prices()
    members = data.member_mask(data.load_membership(), prices["Close"].index, prices["Close"].columns)
    panel = build_panel(prices, members)
    feats = strategy_features(prices)
    spy = data.load_index("SPY")["Close"]
    print(f"indicators: {time.time() - t0:.0f} s")
    for cid, (selection, exit_method) in COMBOS.items():
        t1 = time.time()
        res = run_backtest(prices, members, panel, feats, spy, selection, exit_method,
                           start="2012-01-01", end="2012-12-31")
        buys = res.fills[res.fills.side == "buy"]
        small = int((buys.shares * buys.price < 0.5 * CONFIG.portfolio.initial_capital
                     / CONFIG.portfolio.n_positions).sum())
        outside = sum(not (prices["Low"].at[f.date, f.ticker] - 1e-9 <= f.raw_price
                           <= prices["High"].at[f.date, f.ticker] + 1e-9) for f in res.fills.itertuples())
        print(cid, selection, exit_method, f"{time.time() - t1:.1f} s | buys {len(buys)} (small {small})",
              f"| exits {res.trades.exit_reason.value_counts().to_dict()}",
              f"| max positions {res.equity.n_positions.max()} | min cash {res.equity.cash.min():.2f}",
              f"| fills outside range {outside}")


if __name__ == "__main__":
    main()

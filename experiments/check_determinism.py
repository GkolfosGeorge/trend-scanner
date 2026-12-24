"""
Same inputs must give bit-identical indicators. Prints one hash per table, for
two builds in the same process. Run it twice and compare the outputs too.

    python -m experiments.check_determinism
"""
import hashlib

import numpy as np

from trend import data
from trend.panel import build_panel
from trend.selection import strategy_features


def table_hashes() -> dict:
    prices = data.load_prices()
    members = data.member_mask(data.load_membership(), prices["Close"].index, prices["Close"].columns)
    tables = {**build_panel(prices, members).fields, **strategy_features(prices),
              **{f"price_{k}": v for k, v in prices.items()}, "members": members}
    return hash_tables(tables)


def hash_tables(tables: dict) -> dict:
    return {name: hashlib.sha256(np.ascontiguousarray(t.to_numpy(dtype=float)).tobytes()).hexdigest()[:16]
            for name, t in sorted(tables.items())}


def main():
    first, second = table_hashes(), table_hashes()
    if first != second:
        print("NOT DETERMINISTIC")
    for name in first:
        print(name, first[name], "OK" if first[name] == second[name] else "DIFFERS " + second[name])


if __name__ == "__main__":
    main()

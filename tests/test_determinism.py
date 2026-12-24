import hashlib

import numpy as np
import pandas as pd

import trend  # noqa: F401  (sets the pandas option)


def test_numexpr_is_off():
    assert pd.get_option("compute.use_numexpr") is False


def test_large_table_ranking_is_repeatable():
    rng = np.random.default_rng(0)
    values = pd.DataFrame(rng.normal(size=(16_000, 650)))
    mask = pd.DataFrame(rng.random((16_000, 650)) > 0.4)

    def run():
        out = (values.where(mask).rank(axis=1, pct=True) * 98 + 1).round(1)
        return hashlib.sha256(np.ascontiguousarray(out.to_numpy()).tobytes()).hexdigest()

    assert len({run() for _ in range(8)}) == 1

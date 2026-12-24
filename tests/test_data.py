import pandas as pd
import pytest

from trend import data


def test_sha256_mismatch_stops(tmp_path):
    f = tmp_path / "x.bin"
    f.write_bytes(b"changed")
    with pytest.raises(RuntimeError, match="sha256 mismatch"):
        data.verify(f, "0" * 64)


def test_truncate_cuts_holdout_rows():
    idx = pd.DatetimeIndex(["2025-07-31", "2025-08-01", "2026-10-26"])
    assert list(data.truncate(pd.Series(1.0, index=idx)).index) == [idx[0]]


def test_end_date_after_holdout_raises():
    s = pd.Series(1.0, index=pd.DatetimeIndex(["2025-07-31"]))
    with pytest.raises(ValueError):
        data.truncate(s, "2025-08-01")


def test_loaders_never_return_holdout(prices):
    end = pd.Timestamp("2025-07-31")
    assert prices["Close"].index.max() == end
    assert data.load_index("SPY").index.max() == end
    assert data.load_index("RSP").index.max() == end
    assert data.load_mr_equity().index.max() <= end
    assert data.load_mr_spy().index.max() <= end
    m = data.load_membership()
    assert m["date_added"].max() <= end and not (m["date_removed"] > end).any()


def test_dashed_tickers_and_recent_listings_present(prices):
    assert {"BRK-B", "BF-B"} <= set(prices["Close"].columns)
    first = prices["Close"].apply(pd.Series.first_valid_index)
    assert (first >= pd.Timestamp("2020-06-01")).any()


def test_member_mask_is_point_in_time():
    dates = pd.date_range("2020-01-01", periods=6)
    m = pd.DataFrame({"ticker": ["A"], "date_added": [dates[1]], "date_removed": [dates[3]]})
    assert data.member_mask(m, dates, ["A"])["A"].tolist() == [False, True, True, True, False, False]

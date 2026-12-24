"""Shared fixtures. Tests on real data need MR_REPO_PATH and the frozen index files."""
import pytest

from trend import data
from trend.panel import build_panel


@pytest.fixture(scope="session")
def prices():
    return data.load_prices()


@pytest.fixture(scope="session")
def members(prices):
    return data.member_mask(data.load_membership(), prices["Close"].index, prices["Close"].columns)


@pytest.fixture(scope="session")
def panel(prices, members):
    return build_panel(prices, members)

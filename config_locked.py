"""
Single source of truth for every parameter (TREND_SCANNER_PROMPT.md, section 5).

Frozen dataclasses: a parameter cannot be changed in place. Tests build variants
with dataclasses.replace() to prove that each parameter actually has an effect.
The S1 defaults are the legacy_v1/scorer_trend.py values.
"""
from __future__ import annotations

from dataclasses import dataclass, field

DATA_END = "2025-07-31"          # no research run may see anything after this date
BACKTEST_START = "2011-01-01"


@dataclass(frozen=True)
class ScoreConfig:
    """S1 composite score (v1 `weighted` scorer, without the regime multiplier)."""
    # layer weights
    w_structure: float = 0.25
    w_momentum: float = 0.25
    w_rs: float = 0.25
    w_health: float = 0.15
    w_confirmation: float = 0.10
    # structure
    sma_fast: int = 50
    sma_mid: int = 150
    sma_slow: int = 200
    slope_lookback_days: int = 20
    min_above_low_pct: float = 0.25
    max_below_high_pct: float = 0.25
    lookback_52w: int = 252
    # momentum
    mom_window_fast: int = 10
    mom_window_mid: int = 21
    mom_window_slow: int = 63
    # relative strength (returns over 63/126/189/252 days)
    rs_windows: tuple = (63, 126, 189, 252)
    rs_weights: tuple = (0.40, 0.20, 0.20, 0.20)
    # health
    atr_period: int = 14
    atr_pct_lookback: int = 252
    rsi_period: int = 14
    rsi_overbought_level: float = 70.0
    rsi_persistence_lookback: int = 20
    # confirmation
    volume_surge: float = 1.5
    volume_period: int = 20


@dataclass(frozen=True)
class UniverseConfig:
    min_history_days: int = 252
    avg_volume_days: int = 20
    min_avg_volume: float = 500_000.0


@dataclass(frozen=True)
class SelectionConfig:
    s1_min_score: float = 6.5
    s2_min_rs_percentile: float = 70.0
    s2_above_low_mult: float = 1.25
    s2_below_high_mult: float = 0.75
    s2_slope_days: int = 20
    s3_top_dollar_volume: int = 100
    s3_dollar_volume_days: int = 63


@dataclass(frozen=True)
class ExitConfig:
    atr_period: int = 14
    initial_stop_atr: float = 3.0
    chandelier_atr: float = 4.0       # X1
    structural_sma: int = 150         # X2


@dataclass(frozen=True)
class PortfolioConfig:
    n_positions: int = 10
    initial_capital: float = 10_000.0
    review_weekday: int = 1           # Tuesday
    slippage_bps: float = 5.0         # per side
    commission_per_share: float = 0.005
    commission_min: float = 1.0
    commission_max_pct: float = 0.01
    cash_return: float = 0.0


@dataclass(frozen=True)
class MarketStateConfig:
    trend_sma: int = 200              # SPY close > SMA200 -> UP
    participation_days: int = 60      # D = RSP return - SPY return
    narrow_below: float = -0.03
    broad_above: float = 0.0


@dataclass(frozen=True)
class ForwardConfig:
    """
    Daily report and paper trading (Phase 4). The "calm market" hypothesis was found
    after seeing the 2015-2025 results; it is fixed here BEFORE any forward day, and
    is only reported: it never changes a paper trade.
    """
    selection: str = "S1"             # t02, the combination of the 2025 test fold
    exit_method: str = "X2"
    vol_window: int = 60
    calm_below: float = 0.12          # annualised SPY volatility
    top_scores: int = 15
    history_years: int = 3


@dataclass(frozen=True)
class Config:
    score: ScoreConfig = field(default_factory=ScoreConfig)
    universe: UniverseConfig = field(default_factory=UniverseConfig)
    selection: SelectionConfig = field(default_factory=SelectionConfig)
    exits: ExitConfig = field(default_factory=ExitConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    market: MarketStateConfig = field(default_factory=MarketStateConfig)
    forward: ForwardConfig = field(default_factory=ForwardConfig)


CONFIG = Config()

# The six pre-registered combinations, in the order of section 5.3.
COMBOS = {
    "t01": ("S1", "X1"), "t02": ("S1", "X2"),
    "t03": ("S2", "X1"), "t04": ("S2", "X2"),
    "t05": ("S3", "X1"), "t06": ("S3", "X2"),
}

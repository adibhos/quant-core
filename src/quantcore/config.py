"""Typed pipeline configuration.

All tunable behaviour lives in ``config/pipeline.yaml`` so that a research run is
fully described by (code version, config file, raw data snapshot). Dataclasses give
us defaults, type hints and immutability without an extra dependency.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml


@dataclass(frozen=True)
class CleaningConfig:
    """Thresholds used by :mod:`quantcore.data.cleaning`."""

    # Only gaps of at most this many consecutive sessions are forward-filled.
    # Longer gaps stay NaN: inventing a week of flat prices would fake low volatility
    # and distort spread statistics.
    max_ffill_sessions: int = 3
    # Trailing window (sessions) for the robust return-scale estimate.
    outlier_window: int = 63
    # Robust z-score (median/MAD) above which a return is "extreme".
    outlier_z: float = 10.0
    # Extreme moves smaller than this absolute log return are ignored (stops quiet,
    # low-volatility names from being flagged for ordinary 3% days).
    outlier_min_abs_return: float = 0.10
    # A spike is a bad tick if the next return gives back at least this fraction of it.
    reversal_fraction: float = 0.7
    # Run length of unchanged price with zero volume that counts as stale.
    stale_run_sessions: int = 5
    # Relative tolerance when matching a price jump to a split ratio (unconfirmed suspects).
    split_tolerance: float = 0.02
    # When the vendor reports a split of k that day, a fall of ~1/k means history was not
    # adjusted. The stock's own move that day may be up to this much (log), capped at half
    # of log(k) so a correctly adjusted series can never match.
    split_max_move: float = 0.15
    # Whole-history coverage below this is reported as a warning only. Exclusion is decided
    # point-in-time (FilterConfig.min_window_coverage and the strategy's own window checks):
    # dropping a symbol for *all* dates because of a bad patch would use future information.
    min_coverage: float = 0.97
    # Day-to-day change in adj_close/close allowed without a dividend or split (validation V10).
    adjustment_tolerance: float = 1e-4


@dataclass(frozen=True)
class FilterConfig:
    """Point-in-time tradability filters used when building research panels."""

    min_price: float = 10.0
    min_median_dollar_volume: float = 50_000_000.0
    liquidity_window: int = 63
    # Sessions of clean history required before a name is eligible.
    min_history_sessions: int = 252
    # Fraction of the trailing liquidity window that must hold real (non-filled) prices.
    min_window_coverage: float = 0.95


@dataclass(frozen=True)
class IBKRConfig:
    host: str = "127.0.0.1"
    port: int = 7497  # 7497 = TWS paper, 7496 = TWS live, 4002/4001 = IB Gateway
    client_id: int = 17  # keep distinct from the live bot's client id
    # IBKR's hard limit of 60 requests / 10 min applies to bars of 30 s or less; daily bars
    # are only soft-throttled. 2 requests per symbol -> ~650 symbols in ~45 min at this rate.
    # Lower it if TWS reports pacing violations (error 162).
    max_requests_per_window: int = 300
    window_seconds: float = 600.0
    request_timeout: float = 120.0
    # Multiply IB bar volume by this. Verify against a second source for your API version.
    volume_multiplier: float = 1.0


@dataclass(frozen=True)
class CostConfig:
    """IBKR US-equity cost model. Verify current rates at interactivebrokers.com/pricing."""

    plan: str = "tiered"                # tiered | fixed
    tiered_per_share: float = 0.0035
    tiered_min: float = 0.35
    fixed_per_share: float = 0.005
    fixed_min: float = 1.00
    max_pct_of_value: float = 0.01
    exchange_per_share: float = 0.0030  # tiered only; removing liquidity, varies by venue
    clearing_per_share: float = 0.0002  # tiered only
    finra_taf_per_share: float = 0.000166  # sells only
    finra_taf_max: float = 8.30
    sec_fee_rate: float = 0.0000278     # sells only, x trade value
    slippage_bps: float = 2.0           # per side, on top of half the bid-ask spread
    borrow_rate_annual: float = 0.0025  # general-collateral default; hard-to-borrow names cost far more
    # Bid-ask spread assumed per order (daily OHLC estimators proved unreliable for large caps,
    # docs/methodology.md D-03). Replace with live IBKR quotes when trading.
    assumed_spread_bps: float = 3.0
    # "flat": every name pays assumed_spread_bps. "liquidity": the spread widens for thinner names,
    # assumed_spread_bps x sqrt(spread_reference_dollar_volume / 63-day median $ volume), between
    # 1x and spread_max_multiple x (D-33).
    spread_model: str = "flat"
    spread_reference_dollar_volume: float = 50_000_000.0
    spread_max_multiple: float = 5.0

    def __post_init__(self) -> None:
        if self.spread_model not in ("flat", "liquidity"):
            raise ValueError(f"costs.spread_model must be flat or liquidity, not {self.spread_model!r}")


@dataclass(frozen=True)
class RiskConfig:
    """Limits enforced by ``risk.manager`` (docs/methodology.md D-24..D-27). All % are of strategy equity
    (the daily loss: of the previous close's equity; before v0.4.1, of starting capital)."""

    # Sizing (D-16)
    target_pair_daily_vol: float = 0.002     # each pair sized to this daily P&L stdev
    max_pair_gross_pct: float = 0.10         # both legs together
    max_adv_pct: float = 0.01                # each leg <= 1% of 63-day median $ volume (can exit in a day)
    # Exposure
    max_gross_leverage: float = 2.0
    max_net_exposure_pct: float = 0.10       # dollar neutrality
    # Tail risk (D-17): limits on the *proposed* book, checked before every trade
    var_confidence: float = 0.99
    var_window: int = 500                    # sessions of history for historical simulation
    max_var_pct_of_capital: float = 0.02
    es_confidence: float = 0.975
    max_es_pct_of_capital: float = 0.03
    var_derisk_multiple: float = 1.5         # current book above this x limit -> scale whole book down
    max_stress_loss_pct: float = 0.10        # worst historical stress window replayed on the proposed book
    # Loss limits
    pair_loss_limit_pct: float = 0.01        # close a pair that has lost this much since entry
    daily_loss_reduce_pct: float = 0.02      # -> REDUCE (no new entries)
    drawdown_reduce_pct: float = 0.05        # from high-water mark -> REDUCE
    drawdown_flatten_pct: float = 0.10       # -> FLATTEN, latched until a human resets
    # Flat this long while in drawdown -> high-water mark resets to current equity (avoids a REDUCE deadlock)
    drawdown_rebase_sessions: int = 21
    # Operational
    on_strategy_error: str = "halt"          # halt | flatten
    max_orders_per_bar: int = 60             # more means a runaway loop -> HALT
    max_order_pct_of_capital: float = 0.10   # fat-finger guard -> HALT
    max_missing_price_sessions: int = 3      # a held leg with no genuine price this long -> close the pair
    max_rejections_per_day: int = 5          # live: broker rejections -> HALT
    min_excess_liquidity_pct: float = 0.10   # live: IBKR excess liquidity / net liq -> REDUCE below
    flatten_excess_liquidity_pct: float = 0.05  # -> FLATTEN below (IBKR auto-liquidates at 0)
    backtest_reset_after_sessions: int = 21  # backtest only: simulate a human reset after a latched stop


@dataclass(frozen=True)
class BacktestConfig:
    """Walk-forward backtest (``quantcore backtest``). Strategy and risk settings come from their own sections."""

    # First trading session. Strategies need their own lookback before it, and eligibility needs
    # ``filters.min_history_sessions``, so start well after the data ``start``.
    start: str = "2012-01-03"
    end: str | None = None                   # None = last session in the store
    capital: float = 1_000_000.0
    # Orders decided at the close of t are filled at the open of t+1 ("next_open") or, more
    # conservatively for daily data, the close of t+1 ("next_close"). Never at the close of t.
    # "limit": a limit order at the signal close (+/- limit_offset_bps) that rests through the next
    # session and is repriced toward the market each session it does not fill (see engine/backtest.py).
    fill: str = "next_open"
    max_fill_delay: int = 5                  # sessions an unfillable order (no price) is retried
    # -- limit orders (fill = "limit") --
    limit_offset_bps: float = 0.0            # >0 = willing to pay above (buy) / sell below the signal close
    limit_step_bps: float = 10.0             # reprice toward the market by this much per unfilled session
    limit_max_reprices: int = 3              # then: limit_on_expiry
    limit_on_expiry: str = "market"          # market (cross at the next open) | cancel
    # A resting limit counts as filled only if the day's range trades *through* it by this much:
    # touching the price does not mean the queue reached the order.
    limit_through_bps: float = 2.0
    # Orders whose reason contains any of these always go to market (risk exits must not wait).
    limit_market_reasons: tuple[str, ...] = ("flatten", "risk", "stop")
    # Interest on positive cash, accrued Act/360 over the nights between sessions at the rate known on
    # the previous session. A constant annual rate, or a CSV of daily annual rates in percent (first
    # column a date, second the rate, "." = missing; FRED's DTB3 export works as is), which wins if set.
    # Off by default. Short-sale proceeds count as cash here, so leave it off for long/short books.
    cash_rate_annual: float = 0.0
    cash_rate_file: str | None = None
    benchmark: str = "SPY"
    indices: tuple[str, ...] = ("sp500",)   # membership used for point-in-time eligibility; () = no index filter
    group_by: str = "sector"                 # security_master column passed to strategies as the economic group
    out_dir: Path = Path("reports")


@dataclass(frozen=True)
class PipelineConfig:
    store_root: Path = Path("data_store")
    source: str = "yahoo"
    start: str = "2010-01-01"
    end: str | None = None  # None = last completed session
    calendar: str = "XNYS"
    indices: tuple[str, ...] = ("sp500", "nasdaq100")
    # Always ingested regardless of index membership (benchmarks / hedges).
    extra_symbols: tuple[str, ...] = ("SPY", "QQQ")
    cleaning: CleaningConfig = field(default_factory=CleaningConfig)
    filters: FilterConfig = field(default_factory=FilterConfig)
    ibkr: IBKRConfig = field(default_factory=IBKRConfig)
    costs: CostConfig = field(default_factory=CostConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)


def _build(cls: type, data: dict[str, Any] | None) -> Any:
    """Recursively build a (frozen) dataclass from a plain dict, rejecting unknown keys."""
    data = dict(data or {})
    known = {f.name: f for f in fields(cls)}
    unknown = set(data) - set(known)
    if unknown:
        raise ValueError(f"Unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for name, value in data.items():
        f = known[name]
        default = f.default_factory() if callable(f.default_factory) else f.default  # type: ignore[misc]
        if is_dataclass(default):
            kwargs[name] = _build(type(default), value)
        elif isinstance(default, tuple):
            kwargs[name] = tuple(value)
        elif isinstance(default, Path):
            kwargs[name] = Path(value)
        else:
            kwargs[name] = value
    return cls(**kwargs)


def load_config(path: str | Path | None = None, cls: type = PipelineConfig) -> Any:
    """Load a config from YAML. Missing file/keys fall back to defaults.

    Strategies extend the core config by subclassing :class:`PipelineConfig` with their own
    sections (``class PairsConfig(PipelineConfig): formation: FormationConfig = ...``) and pass
    the subclass as ``cls``; every core component accepts the subclass unchanged.
    """
    if path is None:
        return cls()
    path = Path(path)
    with path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    return _build(cls, raw)

"""Validation and cleaning of daily bars.

Design principles
-----------------
1. **Never mutate raw data.** Cleaning reads the raw layer and writes a new layer;
   every change is reproducible from config.
2. **Flag first, fix only the unambiguous.** Each row carries boolean flags so the
   research code can decide (e.g. exclude a day with a suspected split from a
   formation window) instead of the cleaner silently deciding for it.
3. **No look-ahead in anything a strategy could act on.** Outlier scales use
   trailing windows only. The one exception is bad-tick detection, which looks one
   bar ahead to see whether a spike reverses; this repairs *vendor errors* in
   history (a print that never really happened), not signals, and is documented
   in the QC report.
4. **Measure everything.** Every symbol gets a :class:`QualityReport`; the pipeline
   writes them to ``reference/quality_report.parquet`` so data issues are auditable.

Output columns (clean layer)
----------------------------
open, high, low, close, adj_close, volume, dividend, split_ratio  (as raw, repaired)
adj_open, adj_high, adj_low   OHLC scaled by adj_close / close
log_return                    log(adj_close).diff()
dollar_volume                 close * volume
flag_filled                   row was missing and forward-filled
flag_bad_tick                 spike-and-revert print replaced by fill
flag_large_move               extreme, persistent, market-relative move (kept: real
                              news such as earnings; a likely pair-breaking event)
flag_split_suspect            jump matching a split ratio in adjusted prices
flag_ohlc_repaired            high/low widened to contain open/close
flag_stale                    unchanged price on zero volume for a run of sessions
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from quantcore.config import CleaningConfig

from .schema import PRICE_COLUMNS, RAW_COLUMNS

# Forward splits (2:1, 3:2, ...) and reverse splits appear as these price ratios.
_SPLIT_FACTORS = (2.0, 3.0, 4.0, 5.0, 8.0, 10.0, 20.0, 1.5)
FLAG_COLUMNS = ("flag_filled", "flag_bad_tick", "flag_large_move", "flag_split_suspect",
                "flag_ohlc_repaired", "flag_stale")


@dataclass
class QualityReport:
    symbol: str
    first_date: pd.Timestamp | None = None
    last_date: pd.Timestamp | None = None
    expected_sessions: int = 0
    observed_sessions: int = 0
    duplicates: int = 0
    off_calendar: int = 0
    nonpositive_prices: int = 0
    ohlc_repaired: int = 0
    bad_ticks: int = 0
    large_moves: int = 0
    split_suspects: int = 0
    filled: int = 0
    missing_after_fill: int = 0
    stale: int = 0
    coverage: float = 0.0
    passed: bool = False
    issues: list[str] = field(default_factory=list)
    # Set by the validation ladder (pipeline.clean_symbol)
    status: str = ""                                         # ok | repaired | quarantined
    repairs: list[str] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        for key in ("issues", "repairs", "violations"):
            d[key] = "; ".join(getattr(self, key))
        return d


# -- helpers ------------------------------------------------------------------------------
def run_lengths(mask: pd.Series) -> pd.Series:
    """Length of the run of True values each True element belongs to (0 where False)."""
    m = mask.to_numpy(dtype=bool)
    if m.size == 0:
        return pd.Series([], index=mask.index, dtype="int64")
    run_id = np.cumsum(np.r_[True, m[1:] != m[:-1]])
    sizes = pd.Series(run_id).map(pd.Series(run_id).value_counts()).to_numpy()
    return pd.Series(np.where(m, sizes, 0), index=mask.index)


def robust_zscore(returns: pd.Series, window: int) -> pd.Series:
    """Return divided by a *trailing* median/MAD scale (current point excluded).

    MAD is robust to the very outliers we want to detect, unlike a standard
    deviation which they inflate.
    """
    past = returns.shift(1)
    min_periods = max(10, window // 3)
    med = past.rolling(window, min_periods=min_periods).median()
    mad = (past - med).abs().rolling(window, min_periods=min_periods).median()
    scale = (1.4826 * mad).clip(lower=1e-4)
    return (returns - med) / scale


def unadjusted_split(prices: pd.Series, split_ratio: pd.Series, max_move: float) -> pd.Series:
    """Days the vendor reports a split of k and ``prices`` falls by ~1/k: history was not adjusted."""
    k = split_ratio.where(split_ratio != 1.0)
    dist = (np.log(prices / prices.shift(1)) + np.log(k)).abs()
    limit = np.minimum(max_move, 0.5 * np.log(k).abs())
    return (dist <= limit).fillna(False).astype(bool)


def _matches_split(ratio: pd.Series, tol: float) -> pd.Series:
    hit = pd.Series(False, index=ratio.index)
    for k in _SPLIT_FACTORS:
        for target in (k, 1.0 / k):
            hit |= ((ratio - target).abs() / target) <= tol
    return hit


# -- main entry point ---------------------------------------------------------------------
def clean_daily_bars(raw: pd.DataFrame, sessions: pd.DatetimeIndex, config: CleaningConfig,
                     symbol: str = "", market: pd.Series | None = None) -> tuple[pd.DataFrame, QualityReport]:
    """Clean one symbol's raw bars. ``sessions`` must cover the raw date range.

    ``market`` is an optional market price index (see ``pipeline.market_proxy``); when
    given, outliers are judged on market-relative returns.
    """
    report = QualityReport(symbol=symbol)
    df = raw.loc[:, list(RAW_COLUMNS)].copy()

    # 1. Structural: duplicates, ordering, non-session dates -------------------------------
    df = df.sort_index(kind="stable")
    dup = df.index.duplicated(keep="last")
    report.duplicates = int(dup.sum())
    df = df[~dup]
    on_cal = df.index.isin(sessions)
    report.off_calendar = int((~on_cal).sum())
    df = df[on_cal]

    # 2. Impossible values -> missing --------------------------------------------------------
    price_cols = list(PRICE_COLUMNS)
    nonpos = (df[price_cols] <= 0).any(axis=1)
    report.nonpositive_prices = int(nonpos.sum())
    df.loc[nonpos, price_cols] = np.nan
    df.loc[df["volume"] < 0, "volume"] = np.nan
    valid = df["close"].notna() & df["adj_close"].notna()
    df = df[valid]

    if df.empty:
        report.issues.append("no valid observations")
        return _empty_clean(), report

    # 3. OHLC consistency --------------------------------------------------------------------
    ohlc = df[["open", "high", "low", "close"]]
    true_high = ohlc.max(axis=1)
    true_low = ohlc.min(axis=1)
    repaired = (df["high"] < true_high) | (df["low"] > true_low)
    df["high"] = true_high
    df["low"] = true_low
    df["open"] = df["open"].fillna(df["close"])
    report.ohlc_repaired = int(repaired.sum())

    # 4. Bad ticks vs. real large moves (on the adjusted series) -----------------------------
    # Detection runs on returns in excess of the market so that market-wide events
    # (e.g. the March 2020 crash-and-rebound days) are not mistaken for bad prints.
    log_px = np.log(df["adj_close"])
    ret = log_px.diff()
    if market is not None:
        market_ret = np.log(market.reindex(df.index)).diff()
        ret = ret - market_ret.fillna(0.0)
    z = robust_zscore(ret, config.outlier_window)
    extreme = (z.abs() > config.outlier_z) & (ret.abs() >= config.outlier_min_abs_return)
    next_ret = ret.shift(-1)
    reverts = (np.sign(next_ret) == -np.sign(ret)) & (next_ret.abs() >= config.reversal_fraction * ret.abs())
    bad_tick = extreme & reverts
    # The bar after a bad tick carries the reverting return; it is not news either.
    after_tick = bad_tick.shift(1, fill_value=False).astype(bool)
    # The large-move flag must be known at the close of its own day: whether the move reverts tomorrow
    # is not, so every extreme day is flagged (a bad tick too: at that close it looks like news).
    # ``after_tick`` only uses today's return and yesterday's, so it is known today as well.
    large_move = extreme & ~after_tick
    report.bad_ticks = int(bad_tick.sum())

    # 5. Split-adjustment failures: an adjusted series should never jump by a split ratio.
    ratio = df["adj_close"] / df["adj_close"].shift(1)
    split_suspect = _matches_split(ratio, config.split_tolerance) & ~bad_tick & ~after_tick
    # Confirmed if the vendor's own split column reports a split that day and the price fell
    # by that ratio. Unconfirmed suspects are usually real +-50% news moves (AMD 2016-04-22,
    # DG 2024-08-29), so they stay flagged as large moves for the signal layer.
    confirmed = (unadjusted_split(df["adj_close"], df["split_ratio"], config.split_max_move)
                 | unadjusted_split(df["close"], df["split_ratio"], config.split_max_move))
    split_suspect |= confirmed
    report.split_suspects = int(split_suspect.sum())
    report.large_moves = int((large_move & ~confirmed).sum())

    observed_index = df.index
    df.loc[bad_tick, price_cols] = np.nan

    # 6. Calendar alignment and gap filling --------------------------------------------------
    span = sessions[(sessions >= observed_index.min()) & (sessions <= observed_index.max())]
    df = df.reindex(span)
    report.first_date, report.last_date = span.min(), span.max()
    report.expected_sessions = len(span)

    missing = df["adj_close"].isna()
    gap_len = run_lengths(missing)
    fillable = missing & (gap_len <= config.max_ffill_sessions)
    for col in ("close", "adj_close"):
        df[col] = df[col].where(~fillable, df[col].ffill())
    fillable &= df["adj_close"].notna()  # a gap at the very start cannot be filled
    for col in ("open", "high", "low"):
        df.loc[fillable, col] = df.loc[fillable, "close"]
    df.loc[fillable, "volume"] = 0.0
    df["dividend"] = df["dividend"].fillna(0.0)
    df["split_ratio"] = df["split_ratio"].fillna(1.0)
    report.filled = int(fillable.sum())
    report.missing_after_fill = int(df["adj_close"].isna().sum())

    # 7. Stale prices ------------------------------------------------------------------------
    unchanged = (df["adj_close"].diff() == 0) & (df["volume"].fillna(0) == 0) & ~fillable
    stale = run_lengths(unchanged) >= config.stale_run_sessions
    report.stale = int(stale.sum())

    # 8. Derived columns ---------------------------------------------------------------------
    factor = df["adj_close"] / df["close"]
    df["adj_open"] = df["open"] * factor
    df["adj_high"] = df["high"] * factor
    df["adj_low"] = df["low"] * factor
    df["log_return"] = np.log(df["adj_close"]).diff()
    df["dollar_volume"] = df["close"] * df["volume"]

    def _aligned(s: pd.Series) -> pd.Series:
        return s.reindex(span, fill_value=False).astype(bool)

    df["flag_filled"] = fillable.astype(bool)
    df["flag_bad_tick"] = _aligned(bad_tick)
    df["flag_large_move"] = _aligned(large_move & ~confirmed)
    df["flag_split_suspect"] = _aligned(split_suspect)
    df["flag_ohlc_repaired"] = _aligned(repaired)
    df["flag_stale"] = stale.astype(bool)
    df.index.name = "date"

    # 9. Verdict -----------------------------------------------------------------------------
    genuine = df["adj_close"].notna() & ~df["flag_filled"] & ~df["flag_stale"]
    report.observed_sessions = int(genuine.sum())
    report.coverage = report.observed_sessions / max(report.expected_sessions, 1)
    if report.coverage < config.min_coverage:
        report.issues.append(f"coverage {report.coverage:.1%} < {config.min_coverage:.0%} (warning)")
    if confirmed.any():
        report.issues.append(f"{int(confirmed.sum())} unadjusted split(s) confirmed by vendor split column")
    elif report.split_suspects:
        report.issues.append(f"{report.split_suspects} split-like jump(s): review")
    if report.duplicates:
        report.issues.append(f"{report.duplicates} duplicate dates")
    if report.missing_after_fill:
        report.issues.append(f"{report.missing_after_fill} sessions in gaps > {config.max_ffill_sessions}")
    report.passed = not confirmed.any()
    return df, report


def _empty_clean() -> pd.DataFrame:
    cols = [*RAW_COLUMNS, "adj_open", "adj_high", "adj_low", "log_return", "dollar_volume"]
    df = pd.DataFrame({c: pd.Series(dtype="float64") for c in cols},
                      index=pd.DatetimeIndex([], name="date"))
    for flag in FLAG_COLUMNS:
        df[flag] = pd.Series(dtype=bool)
    return df

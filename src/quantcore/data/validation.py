"""Post-cleaning validation: check the finished clean frame against every cleaning rule.

The cleaner *applies* rules; this module independently *verifies* the result, so a
cleaning bug or a vendor problem the cleaner was not built for cannot slip into
research silently. Each check has an ID that the QC report and the docs refer to.

Two kinds of violation
----------------------
``invariant``  A guarantee the cleaner itself makes (calendar, schema, OHLC, fills,
               derived columns). If one fails, the cleaner has a bug: there is no
               sensible "more aggressive" fix, so the symbol is quarantined and the
               error is logged loudly.
``data``       A vendor problem with a known, verifiable repair (unadjusted split,
               broken dividend adjustment). ``repair.py`` fixes the *raw* input and the
               cleaner runs again; anything still failing is quarantined.

Rules (docs/data_pipeline.md, "Validation"):
  V01 index        unique, sorted, on the exchange calendar, no missing sessions in span
  V02 schema       expected columns and dtypes
  V03 values       prices > 0 and finite, volume >= 0
  V04 OHLC         high/low contain open/close (raw and adjusted)
  V05 gaps         every remaining gap is longer than max_ffill_sessions
  V06 fills        filled rows repeat the previous price with zero volume
  V07 derived      log_return, dollar_volume, adj OHLC consistent with prices
  V08 stale        every stale run is flagged
  V09 split        no jump matching the vendor's own split ratio (unadjusted split)   [data]
  V10 adjustment   adj_close/close <= 1 and changes only on dividend or split days    [data]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantcore.config import CleaningConfig

from .cleaning import FLAG_COLUMNS, run_lengths, unadjusted_split
from .schema import PRICE_COLUMNS, RAW_COLUMNS

DERIVED_COLUMNS = ("adj_open", "adj_high", "adj_low", "log_return", "dollar_volume")
CLEAN_COLUMNS = (*RAW_COLUMNS, *DERIVED_COLUMNS, *FLAG_COLUMNS)
_REL_TOL = 1e-6


@dataclass(frozen=True)
class Violation:
    rule: str                     # e.g. "V09 split"
    kind: str                     # "invariant" | "data"
    rows: int
    first: pd.Timestamp | None
    detail: str = ""

    def __str__(self) -> str:
        when = f" from {self.first.date()}" if self.first is not None else ""
        return f"{self.rule}: {self.rows} row(s){when}{' - ' + self.detail if self.detail else ''}"


class DataValidationError(Exception):
    """Raised by :func:`assert_valid` when a clean frame breaks one or more rules."""

    def __init__(self, symbol: str, violations: list[Violation]):
        self.symbol = symbol
        self.violations = violations
        super().__init__(f"{symbol}: " + "; ".join(str(v) for v in violations))

    @property
    def only_data(self) -> bool:
        return all(v.kind == "data" for v in self.violations)


def _violation(rule: str, kind: str, mask: pd.Series, detail: str = "") -> Violation | None:
    mask = mask.fillna(False).astype(bool)
    if not mask.any():
        return None
    return Violation(rule, kind, int(mask.sum()), mask.index[mask.to_numpy()][0], detail)


def _close(a: pd.Series, b: pd.Series) -> pd.Series:
    """True where a and b agree (both NaN counts as agreement)."""
    both_nan = a.isna() & b.isna()
    return both_nan | ((a - b).abs() <= _REL_TOL * b.abs().clip(lower=1e-12))


def adjustment_breaks(df: pd.DataFrame, tol: float) -> pd.Series:
    """Days where the dividend-adjustment factor adj_close/close moves without a dividend or split."""
    factor = df["adj_close"] / df["close"]
    step = (factor / factor.shift(1) - 1.0).abs()
    event = (df["dividend"] > 0) | (df["split_ratio"] != 1.0)
    return ((step > tol) & ~event) | (factor > 1.0 + tol)


def validate_clean(df: pd.DataFrame, sessions: pd.DatetimeIndex, cfg: CleaningConfig) -> list[Violation]:
    """Return every rule the clean frame breaks (empty list = valid)."""
    out: list[Violation | None] = []
    if df.empty:
        return [Violation("V01 index", "invariant", 0, None, "no rows")]

    # V01 index ---------------------------------------------------------------------------
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.name != "date":
        return [Violation("V01 index", "invariant", len(df), None, "index is not a DatetimeIndex named 'date'")]
    detail = []
    if not idx.is_unique:
        detail.append("duplicate dates")
    if not idx.is_monotonic_increasing:
        detail.append("unsorted")
    off = ~idx.isin(sessions)
    if off.any():
        detail.append(f"{int(off.sum())} off-calendar")
    span = sessions[(sessions >= idx.min()) & (sessions <= idx.max())]
    if len(span) != len(idx.unique()):
        detail.append(f"{len(span) - len(idx.unique())} sessions missing from the index")
    if detail:
        out.append(Violation("V01 index", "invariant", len(df), idx.min(), ", ".join(detail)))

    # V02 schema --------------------------------------------------------------------------
    missing = [c for c in CLEAN_COLUMNS if c not in df.columns]
    wrong = [c for c in (*RAW_COLUMNS, *DERIVED_COLUMNS) if c in df.columns and df[c].dtype != np.float64]
    wrong += [c for c in FLAG_COLUMNS if c in df.columns and df[c].dtype != bool]
    if missing or wrong:
        out.append(Violation("V02 schema", "invariant", len(df), None,
                             f"missing {missing}, wrong dtype {wrong}".replace("missing [], ", "")))
        return [v for v in out if v is not None]  # later checks need the columns

    # V03 values --------------------------------------------------------------------------
    prices = df[list(PRICE_COLUMNS)]
    bad = (prices.le(0) | np.isinf(prices)).any(axis=1) | df["volume"].lt(0)
    out.append(_violation("V03 values", "invariant", bad, "non-positive or infinite price, or negative volume"))

    # V04 OHLC containment ----------------------------------------------------------------
    eps = 1e-9
    for prefix in ("", "adj_"):
        o, h, low, c = (df[f"{prefix}{k}"] for k in ("open", "high", "low", "close"))
        broken = (h < np.maximum(o, c) * (1 - eps)) | (low > np.minimum(o, c) * (1 + eps))
        out.append(_violation("V04 OHLC", "invariant", broken, f"{prefix or 'raw '}high/low do not contain open/close"))

    # V05 gaps ----------------------------------------------------------------------------
    miss = df["adj_close"].isna()
    short_gap = miss & (run_lengths(miss) <= cfg.max_ffill_sessions)
    out.append(_violation("V05 gaps", "invariant", short_gap, f"gap of <= {cfg.max_ffill_sessions} left unfilled"))
    out.append(_violation("V05 gaps", "invariant", df["close"].isna() != miss,
                          "close and adj_close missing on different rows"))

    # V06 fills ---------------------------------------------------------------------------
    filled = df["flag_filled"]
    not_repeat = filled & ~_close(df["adj_close"], df["adj_close"].shift(1))
    out.append(_violation("V06 fills", "invariant", not_repeat | (filled & (df["volume"] != 0)),
                          "filled row is not previous price with zero volume"))
    out.append(_violation("V06 fills", "invariant", df["flag_bad_tick"] & ~filled & df["adj_close"].notna(),
                          "bad tick kept its original price"))

    # V07 derived -------------------------------------------------------------------------
    lr = np.log(df["adj_close"]).diff()
    out.append(_violation("V07 derived", "invariant", ~_close(df["log_return"], lr),
                          "log_return != diff(log adj_close)"))
    out.append(_violation("V07 derived", "invariant", ~_close(df["dollar_volume"], df["close"] * df["volume"]),
                          "dollar_volume != close * volume"))
    factor = df["adj_close"] / df["close"]
    out.append(_violation("V07 derived", "invariant", ~_close(df["adj_open"], df["open"] * factor),
                          "adj_open != open * adj_close / close"))

    # V08 stale ---------------------------------------------------------------------------
    unchanged = (df["adj_close"].diff() == 0) & (df["volume"].fillna(0) == 0) & ~filled
    long_run = run_lengths(unchanged) >= cfg.stale_run_sessions
    out.append(_violation("V08 stale", "invariant", long_run & ~df["flag_stale"], "stale run not flagged"))

    # V09 / V10 data problems with a known repair ------------------------------------------
    for col in ("close", "adj_close"):
        out.append(_violation("V09 split", "data", unadjusted_split(df[col], df["split_ratio"], cfg.split_max_move),
                              f"{col} drops by the vendor's split ratio: split not applied"))
    out.append(_violation("V10 adjustment", "data", adjustment_breaks(df, cfg.adjustment_tolerance),
                          "adj_close/close changes without a dividend or split"))
    return [v for v in out if v is not None]


def assert_valid(df: pd.DataFrame, sessions: pd.DatetimeIndex, cfg: CleaningConfig, symbol: str = "") -> None:
    """Raise :class:`DataValidationError` if ``df`` breaks any rule."""
    violations = validate_clean(df, sessions, cfg)
    if violations:
        raise DataValidationError(symbol, violations)

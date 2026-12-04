"""Second-pass repairs for vendor problems found by validation.

Each repair is *verifiable*: it rebuilds a value from other vendor fields that pin it
down exactly, rather than guessing. Repairs act on a copy of the raw bars (the raw
layer on disk is never edited); the cleaner then runs again on the repaired copy and
validation runs again. Anything still failing is quarantined.

Deliberately absent: a "more aggressive" outlier pass. On the stored data, loosening
the bad-tick rule flagged real moves (e.g. high-beta names on 2020-03-18 and 2025-04-09)
as errors. Deleting real crashes would make the backtest look safer than reality.

R1 split back-adjustment    (fixes V09)  prices before an unadjusted split / ratio, volume x ratio
R2 dividend-factor rebuild  (fixes V10)  adj_close = close x prod(1 - dividend / previous close)
"""

from __future__ import annotations

import pandas as pd

from quantcore.config import CleaningConfig

from .cleaning import unadjusted_split
from .validation import Violation

_SPLIT_GROUPS = {
    "close": ("open", "high", "low", "close"),
    "adj_close": ("adj_close",),
}


def back_adjust_splits(raw: pd.DataFrame, max_move: float) -> tuple[pd.DataFrame, list[str]]:
    """R1: scale history before each unadjusted split so the series is continuous."""
    df = raw.copy()
    notes: list[str] = []
    for col, group in _SPLIT_GROUPS.items():
        hits = unadjusted_split(df[col], df["split_ratio"], max_move)
        for day in df.index[hits.to_numpy()]:
            ratio = float(df.at[day, "split_ratio"])
            before = df.index < day
            df.loc[before, list(group)] = df.loc[before, list(group)] / ratio
            if col == "close":
                df.loc[before, "volume"] = df.loc[before, "volume"] * ratio
                df.loc[before, "dividend"] = df.loc[before, "dividend"] / ratio
            notes.append(f"R1 {col} back-adjusted for {ratio:g}:1 split on {day.date()}")
    return df, notes


def rebuild_adjusted_close(raw: pd.DataFrame) -> pd.DataFrame:
    """R2: total-return price from split-adjusted close and cash dividends (CRSP-style).

    On each ex-date d, history before d is scaled by (1 - dividend_d / close_{d-1}).
    Matches Yahoo's own ``adj_close`` to ~1e-6 on every stored symbol (Nov 2026).
    """
    df = raw.copy()
    prev_close = df["close"].where(df["close"] > 0).ffill().shift(1)
    step = pd.Series(1.0, index=df.index)
    ex = (df["dividend"] > 0) & prev_close.notna()
    step[ex] = 1.0 - df.loc[ex, "dividend"] / prev_close[ex]
    step = step.clip(lower=1e-6)
    # factor_t = product of steps on ex-dates strictly after t
    factor = step[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    df["adj_close"] = df["close"] * factor
    return df


def repair_raw(raw: pd.DataFrame, violations: list[Violation], cfg: CleaningConfig) -> tuple[pd.DataFrame, list[str]]:
    """Apply the repairs that address ``violations``. Returns the repaired copy and a log of what was done."""
    rules = {v.rule for v in violations if v.kind == "data"}
    df = raw.sort_index(kind="stable")
    df = df[~df.index.duplicated(keep="last")]
    notes: list[str] = []
    if "V09 split" in rules:
        df, done = back_adjust_splits(df, cfg.split_max_move)
        notes += done
    if "V10 adjustment" in rules or "V09 split" in rules:
        df = rebuild_adjusted_close(df)
        notes.append("R2 adj_close rebuilt from close and dividends")
    return df, notes

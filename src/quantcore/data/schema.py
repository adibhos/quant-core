"""Canonical daily-bar schema shared by every data source.

Raw layer (one row per session, index ``date``):

==========  ===============================================================
open..close As-traded prices adjusted for splits only. Yahoo and IBKR both
            deliver daily bars this way, so ``close`` is what you would have
            seen on the tape after any later splits.
adj_close   Split- *and* dividend-adjusted close (total-return series). Use for
            returns, correlations and spreads.
volume      Shares traded (float, NaN when unknown).
dividend    Cash dividend with ex-date on this session (0 if none / unknown).
split_ratio Split ratio effective this session (1.0 if none / unknown).
==========  ===============================================================

Symbology: the canonical symbol is the index provider's ticker with ``.`` for share
classes (``BRK.B``). Each vendor gets its own spelling via :func:`to_vendor_symbol`.
"""

from __future__ import annotations

import pandas as pd

PRICE_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "adj_close")
RAW_COLUMNS: tuple[str, ...] = (*PRICE_COLUMNS, "volume", "dividend", "split_ratio")
INDEX_NAME = "date"


class SchemaError(ValueError):
    """Raised when a frame cannot be conformed to the canonical schema."""


def empty_raw_frame() -> pd.DataFrame:
    idx = pd.DatetimeIndex([], name=INDEX_NAME)
    return pd.DataFrame({c: pd.Series(dtype="float64") for c in RAW_COLUMNS}, index=idx)


def conform_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce a vendor frame (already renamed to canonical names) to the raw schema.

    * index -> tz-naive, midnight-normalised ``DatetimeIndex`` named ``date``
    * required columns present, optional ones defaulted, all float64
    * extra columns dropped, rows sorted by date

    Duplicates are *kept*: deciding what to do with them is a cleaning decision and
    the raw layer must record exactly what the vendor sent.
    """
    if df is None or df.empty:
        return empty_raw_frame()

    out = df.copy()
    idx = pd.DatetimeIndex(pd.to_datetime(out.index))
    if idx.tz is not None:
        # Daily bars are stamped at the exchange-local session date; keep that date.
        idx = idx.tz_localize(None)
    out.index = idx.normalize().rename(INDEX_NAME)

    required = ("open", "high", "low", "close", "volume")
    missing = [c for c in required if c not in out.columns]
    if missing:
        raise SchemaError(f"missing required columns {missing}")
    if "adj_close" not in out.columns:
        out["adj_close"] = out["close"]
    if "dividend" not in out.columns:
        out["dividend"] = 0.0
    if "split_ratio" not in out.columns:
        out["split_ratio"] = 1.0

    out = out[list(RAW_COLUMNS)].apply(pd.to_numeric, errors="coerce").astype("float64")
    out["dividend"] = out["dividend"].fillna(0.0)
    # Vendors use 0 for "no split"; canonical form is a multiplicative ratio of 1.
    out["split_ratio"] = out["split_ratio"].where(out["split_ratio"] > 0, 1.0)
    return out.sort_index(kind="stable")


def to_vendor_symbol(symbol: str, vendor: str) -> str:
    """Translate a canonical ticker (``BRK.B``) into a vendor's spelling."""
    symbol = symbol.strip().upper()
    if vendor == "yahoo":
        return symbol.replace(".", "-")
    if vendor == "ibkr":
        return symbol.replace(".", " ")
    return symbol


def normalize_symbol(symbol: str) -> str:
    """Canonicalise tickers coming from index lists (``BRK-B``/``BRK/B`` -> ``BRK.B``)."""
    return symbol.strip().upper().replace("-", ".").replace("/", ".")

"""A minimal, separate path for long daily *index level* histories (e.g. ^GSPC from 1928).

Index series do not fit the stock pipeline: before the 1960s Yahoo's ^GSPC has open = high = low =
close and zero volume, so the stock cleaner would flag every day as stale and the validator's volume
and OHLC rules mean nothing. Weakening those rules for stocks is not acceptable, so index levels get
their own small path with rules that make sense for a close-only series:

    I01 index      dates strictly increasing, no duplicates, tz-naive, normalised to midnight
    I02 values     every close finite and > 0
    I03 gaps       no gap between consecutive observations longer than ``max_gap_days`` calendar days
                   (exchange closures such as March 1933 or September 2001 are listed in ``known_gaps``)
    I04 spikes     a daily log move beyond ``max_abs_log_move`` that the next day gives back by at least
                   ``reversal_fraction`` is a suspected bad tick (genuine crashes do not reverse in a day),
                   unless its date is listed in ``known_moves`` after checking it against another source

Validation never edits data: it returns the violations, and :func:`load_index` refuses a series that has
any. The raw download is stored in ``<store_root>/index/<symbol>.parquet`` (git-ignored with the rest of
``data_store``) with the download time, so a study is reproducible from the stored file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

KNOWN_GAPS = {                       # (first missing date, last missing date): reason
    ("1933-03-04", "1933-03-14"): "US bank holiday",
    ("2001-09-11", "2001-09-16"): "September 11 closure",
}
KNOWN_MOVES: dict[str, str] = {}     # date: reason, for checked genuine one-day reversals (none so far)


@dataclass(frozen=True)
class IndexRules:
    max_gap_days: int = 6                     # calendar days between observations (long weekends + 1)
    max_abs_log_move: float = 0.08
    reversal_fraction: float = 0.7
    known_gaps: dict = field(default_factory=lambda: dict(KNOWN_GAPS))
    known_moves: dict = field(default_factory=lambda: dict(KNOWN_MOVES))


def validate_index(close: pd.Series, rules: IndexRules | None = None) -> pd.DataFrame:
    """Rule violations of a close-only index series (empty frame = clean)."""
    rules = rules or IndexRules()
    rows: list[dict] = []
    idx = close.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is not None or (idx != idx.normalize()).any():
        rows.append({"rule": "I01 index", "date": None, "detail": "index must be tz-naive dates at midnight"})
        return pd.DataFrame(rows, columns=["rule", "date", "detail"])
    if not idx.is_monotonic_increasing or idx.has_duplicates:
        rows.append({"rule": "I01 index", "date": None, "detail": "dates not strictly increasing"})
    v = close.to_numpy(float)
    for d in idx[~(np.isfinite(v) & (v > 0))]:
        rows.append({"rule": "I02 values", "date": d, "detail": "non-finite or non-positive close"})
    gaps = pd.Series(idx[1:] - idx[:-1], index=idx[1:]).dt.days
    allowed = [(pd.Timestamp(a), pd.Timestamp(b)) for a, b in rules.known_gaps]
    for d, g in gaps[gaps > rules.max_gap_days].items():
        prev = idx[idx.get_loc(d) - 1]
        if not any(prev < a and b < d for a, b in allowed):
            rows.append({"rule": "I03 gaps", "date": d, "detail": f"{g} calendar days since {prev.date()}"})
    with np.errstate(divide="ignore", invalid="ignore"):
        moves = pd.Series(np.log(v), index=idx).diff()
    nxt = moves.shift(-1)
    big = moves.abs() > rules.max_abs_log_move
    reversed_ = (np.sign(nxt) == -np.sign(moves)) & (nxt.abs() >= rules.reversal_fraction * moves.abs())
    spike = big & reversed_
    known = {pd.Timestamp(k) for k in rules.known_moves}
    for d in moves.index[spike.to_numpy()]:
        if d not in known:
            rows.append({"rule": "I04 spikes", "date": d,
                         "detail": f"log move {moves[d]:+.3f} reversed {nxt[d]:+.3f} the next day"})
    return pd.DataFrame(rows, columns=["rule", "date", "detail"])


def index_path(store_root: str | Path, symbol: str) -> Path:
    safe = symbol.replace("^", "_").replace("/", "_")
    return Path(store_root) / "index" / f"{safe}.parquet"


def download_index(symbol: str, start: str, end: str | None = None) -> pd.Series:
    """Daily closes from Yahoo (network). Index levels: price only, no dividends."""
    import yfinance as yf

    df = yf.Ticker(symbol).history(start=start, end=end, interval="1d", auto_adjust=False, actions=False,
                                   raise_errors=True)
    if df is None or df.empty:
        raise RuntimeError(f"yahoo returned no data for {symbol}")
    close = df["Close"].astype(float)
    close.index = pd.DatetimeIndex(close.index).tz_localize(None).normalize()
    close.name = "close"
    return close[~close.index.duplicated(keep="last")].sort_index()


def save_index(store_root: str | Path, symbol: str, close: pd.Series, source: str = "yahoo") -> Path:
    path = index_path(store_root, symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = close.rename("close").to_frame()
    df.attrs = {}
    df["source"] = source
    df["downloaded"] = pd.Timestamp.now(tz="UTC").tz_localize(None).floor("s")
    df.to_parquet(path)
    return path


def load_index(store_root: str | Path, symbol: str, rules: IndexRules | None = None,
               start: str | None = None, end: str | None = None) -> pd.Series:
    """Stored closes, validated; raises ValueError listing the violations if any rule fails."""
    path = index_path(store_root, symbol)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: download it first (download_index + save_index)")
    close = pd.read_parquet(path)["close"]
    report = validate_index(close, rules)
    if len(report):
        raise ValueError(f"{symbol} fails index validation:\n{report.to_string(index=False)}")
    return close.loc[slice(start, end)]

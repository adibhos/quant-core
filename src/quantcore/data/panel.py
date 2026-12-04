"""Wide (dates x symbols) research panels with a point-in-time eligibility mask.

This is the hand-off to the analysis layer: pair selection asks
"which names were tradable on date t?" and gets an answer that uses only
information available at the close of t-1.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

from quantcore.config import FilterConfig

from .store import DataStore
from .universe import membership_mask

log = logging.getLogger(__name__)


@dataclass
class PricePanel:
    adj_close: pd.DataFrame          # total-return prices (for spreads / correlations)
    close: pd.DataFrame              # split-adjusted traded prices (for sizing / costs)
    adj_high: pd.DataFrame           # adjusted highs / lows (range-based volatility; not used by formation)
    adj_low: pd.DataFrame
    log_returns: pd.DataFrame        # only between two consecutive genuine prices, else NaN
    dollar_volume: pd.DataFrame
    genuine: pd.DataFrame            # True where the price is a real observation (not filled/bad)
    eligible: pd.DataFrame           # point-in-time tradability (lagged one session)
    large_move: pd.DataFrame         # cleaner's idiosyncratic large-move flag (pair-breaking events)
    # Used by the backtester only (fills at the next open, dividend cash). Optional so that
    # research panels and test fixtures can omit them.
    open: pd.DataFrame | None = None         # split-adjusted traded open
    dividend: pd.DataFrame | None = None     # cash dividend per share, on the ex-date

    def genuine_prices(self) -> pd.DataFrame:
        """adj_close with filled, bad-tick and stale prices removed: the input for statistics."""
        return self.adj_close.where(self.genuine)

    def eligible_on(self, date: str | pd.Timestamp) -> list[str]:
        row = self.eligible.loc[pd.Timestamp(date)]
        return row.index[row.to_numpy(dtype=bool)].tolist()

    def window(self, start: str | pd.Timestamp, end: str | pd.Timestamp) -> PricePanel:
        sl = slice(pd.Timestamp(start), pd.Timestamp(end))
        return PricePanel(**{k: None if getattr(self, k) is None else getattr(self, k).loc[sl]
                             for k in self.__dataclass_fields__})


def compute_eligibility(close: pd.DataFrame, dollar_volume: pd.DataFrame, genuine: pd.DataFrame,
                        filters: FilterConfig, membership: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tradability mask using only data up to the previous close.

    A symbol is eligible on day t if, as of t-1:
      * it was an index member (when ``membership`` is supplied),
      * it had at least ``min_history_sessions`` genuine observations,
      * its trailing median dollar volume >= ``min_median_dollar_volume``,
      * its last close >= ``min_price`` (avoids penny-stock microstructure),
      * enough of the trailing window holds genuine prices.
    """
    w = filters.liquidity_window
    history = genuine.cumsum()
    med_dv = dollar_volume.where(genuine).rolling(w, min_periods=w // 2).median()
    coverage = genuine.rolling(w, min_periods=1).mean()
    ok = (
        (history >= filters.min_history_sessions)
        & (med_dv >= filters.min_median_dollar_volume)
        & (close >= filters.min_price)
        & (coverage >= filters.min_window_coverage)
    )
    if membership is not None:
        # Membership is known at the open, so it is applied *after* the lag below.
        mem = membership.reindex(index=ok.index, columns=ok.columns, fill_value=False).astype(bool)
    ok = ok.shift(1, fill_value=False).astype(bool)
    return ok & mem if membership is not None else ok


def _usable_symbols(store: DataStore, symbols: list[str]) -> list[str]:
    """Drop quarantined symbols and symbols whose clean layer is older than their raw data."""
    manifest = store.read_manifest()
    clean = manifest[manifest["layer"] == "clean"].set_index("symbol")
    raw = manifest[manifest["layer"] == "raw"]
    bad = set(clean.index[clean["status"].isin(["quarantined", "failed", "qc_failed"])])
    if bad & set(symbols):
        log.info("excluding %d quarantined symbols (see `quantcore report`)", len(bad & set(symbols)))
    stale = set()
    for _, r in raw.iterrows():
        sym = r["symbol"]
        if sym not in clean.index or clean.at[sym, "source"] != r["source"]:
            continue
        if r["written_at"] > clean.at[sym, "written_at"]:
            stale.add(sym)
    if stale & set(symbols):
        log.warning("excluding %d symbols whose raw data is newer than the clean layer: run `clean` (e.g. %s)",
                    len(stale & set(symbols)), sorted(stale & set(symbols))[:5])
    return [s for s in symbols if s not in bad and s not in stale]


def load_panel(store: DataStore, symbols: list[str], filters: FilterConfig,
               start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None,
               intervals: pd.DataFrame | None = None, indices: tuple[str, ...] | None = None,
               exclude_failed_qc: bool = True) -> PricePanel:
    """Assemble a panel from the clean layer.

    ``intervals`` (``reference/universe_intervals``) restricts eligibility to dates on which
    a symbol was a member of ``indices``; pass None to skip the membership check
    (survivorship-biased, acceptable only for smoke tests).
    Symbols without clean data, or (by default) whose QC failed, are skipped and logged.
    """
    if exclude_failed_qc:
        symbols = _usable_symbols(store, symbols)
    frames: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        df = store.read_clean(sym)
        if df is None or df.empty:
            continue
        frames[sym] = df
    if not frames:
        raise ValueError("no clean data found for the requested symbols; run `quantcore clean` first")
    missing = sorted(set(symbols) - set(frames))
    if missing:
        log.info("%d symbols have no clean data (e.g. %s)", len(missing), missing[:5])

    def wide(col: str) -> pd.DataFrame:
        out = pd.DataFrame({s: f[col] for s, f in frames.items()}).sort_index()
        out.columns.name = "symbol"
        return out.loc[start:end]  # type: ignore[misc]

    adj_close, close = wide("adj_close"), wide("close")

    def flag(col: str) -> pd.DataFrame:
        return wide(col).astype("boolean").fillna(False).astype(bool)

    genuine = adj_close.notna() & ~(flag("flag_filled") | flag("flag_bad_tick") | flag("flag_stale"))
    dollar_volume = wide("dollar_volume")
    # Statistics use genuine-to-genuine returns only. A filled day would add a fake 0% return
    # (understating volatility) and the day after a fill a multi-day return (overstating it).
    # Filled prices stay in ``adj_close`` for marking positions to market.
    log_returns = np.log(adj_close.where(genuine)).diff()
    membership = None
    if intervals is not None:
        membership = membership_mask(intervals, adj_close.index, list(adj_close.columns), indices)
    eligible = compute_eligibility(close, dollar_volume, genuine, filters, membership)
    return PricePanel(adj_close=adj_close, close=close, adj_high=wide("adj_high"), adj_low=wide("adj_low"),
                      log_returns=log_returns, dollar_volume=dollar_volume, genuine=genuine,
                      eligible=eligible, large_move=flag("flag_large_move"), open=wide("open"),
                      dividend=wide("dividend").fillna(0.0))

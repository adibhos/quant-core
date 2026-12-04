"""The contract between a strategy and the engines that run it.

    engine (backtest or live)                       strategy
    ---------------------------                     -----------------------------
    builds MarketSnapshot(as_of) ─────────────────► on_bar(snapshot, book)
                                                    returns StrategyOutput (targets)
    risk manager reviews targets ◄──────────────────
    turns approved targets into orders, executes
    tells the strategy what risk changed ─────────► on_risk(decision)

Rules every strategy follows, so backtest and live run identical code:

1. **Data is pushed in, never pulled.** A strategy receives a :class:`MarketSnapshot`;
   it never calls a vendor, the broker, the clock or the file system.
2. **It can only see the past.** Every snapshot accessor truncates at ``as_of``, so
   look-ahead is impossible by construction rather than by discipline.
3. **It outputs targets, not orders, and the book is the record of holdings.** The
   strategy keeps *intent* (signal state); the shares it holds come from :class:`BookView`,
   because the risk manager may have resized or refused what it asked for.
   A target says "hold +300 KO / -260 PEP", not "buy 300 KO". Targets are idempotent:
   after a crash or a rejected order the engine just diffs the target against the real
   book again. Orders, fills and retries are the engine's job.
4. **Every position belongs to a tag** (strategy, position id), so one strategy, or one
   pair, can be liquidated without touching anything else.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantcore.data.panel import PricePanel


@dataclass(frozen=True)
class MarketSnapshot:
    """Everything known at the close of ``as_of``. Accessors never return later data."""

    as_of: pd.Timestamp
    panel: PricePanel
    groups: pd.Series                       # symbol -> economic group (backtest.group_by)
    allow_new_entries: bool = True          # False while risk is at REDUCE or above

    def history(self, sessions: int | None = None) -> PricePanel:
        dates = self.panel.adj_close.index
        end = dates.searchsorted(self.as_of, side="right")
        start = 0 if sessions is None else max(0, end - sessions)
        return self.panel.window(dates[start], dates[end - 1])

    def _row(self, frame: pd.DataFrame, symbols: list[str]) -> pd.Series:
        if self.as_of not in frame.index:
            return pd.Series(np.nan, index=symbols)
        return frame.loc[self.as_of].reindex(symbols)

    def close(self, symbols: list[str]) -> pd.Series:
        """Traded (split-adjusted) close: for sizing and valuation."""
        return self._row(self.panel.close, symbols)

    def genuine_log_price(self, symbols: list[str]) -> pd.Series:
        """Log total-return price, NaN unless today's price is a genuine observation."""
        price = self._row(self.panel.adj_close, symbols)
        genuine = self._row(self.panel.genuine, symbols).fillna(False).astype(bool)
        return np.log(price.where(genuine))      # one row, not the whole panel, per session

    def large_move(self, symbols: list[str]) -> pd.Series:
        return self._row(self.panel.large_move, symbols).fillna(False).astype(bool)

    def median_dollar_volume(self, symbols: list[str], sessions: int = 63) -> pd.Series:
        dv = self.history(sessions).dollar_volume.reindex(columns=symbols)
        return dv.median()


@dataclass(frozen=True)
class PositionTarget:
    """Desired holding for one tagged position (a pair, or a single name)."""

    position_id: str                        # e.g. "KO/PEP" or "SPY"
    shares: dict[str, float]                # symbol -> target shares (signed); {} or zeros = flat
    event: str = ""                         # why it changed (enter, exit, stop, rebalance, ...)


@dataclass
class StrategyOutput:
    as_of: pd.Timestamp
    targets: list[PositionTarget]
    diagnostics: pd.DataFrame = field(default_factory=pd.DataFrame)  # per-position z, beta, ...


@dataclass(frozen=True)
class BookView:
    """What the strategy may know about its own book (read-only)."""

    capital: float                          # equity allocated to this strategy
    positions: dict[str, dict[str, float]]  # position_id -> {symbol: shares}


class Strategy(ABC):
    name: str = "strategy"

    @abstractmethod
    def on_bar(self, snapshot: MarketSnapshot, book: BookView) -> StrategyOutput:
        """Called once per session after the close.

        Return a target for every position the strategy wants to open, change or keep.
        A position with no target is left exactly as it is (never closed by omission).
        """

    @abstractmethod
    def on_risk(self, closed: set[str], rejected: set[str]) -> None:
        """Risk management force-closed ``closed`` and refused the new entries in ``rejected``.

        The strategy must bring its internal state in line (e.g. mark those pairs flat), so
        it does not keep believing it holds a position the engine never opened.
        """

    def state(self) -> dict:
        """Serializable state for restarts and audit (optional)."""
        return {}

    def formation_log(self) -> pd.DataFrame:
        """One row per re-fit (pair formation, model re-estimation, ...) with an ``as_of`` column.

        The backtester stores it as ``BacktestResult.formations``. Optional: empty by default.
        """
        return pd.DataFrame()

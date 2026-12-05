"""Position ledger for one strategy: tagged positions, cash, mark-to-market and P&L.

Every share belongs to a ``position_id`` (a pair), so the engine can report P&L per pair
and liquidate one pair, or the whole strategy, without touching anything else. In live
trading the same tag goes into IBKR's ``orderRef`` so broker fills map back to it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantcore.strategies.base import BookView


@dataclass
class Portfolio:
    capital: float
    cash: float = field(init=False)
    positions: dict[str, dict[str, float]] = field(default_factory=dict)
    position_cash: dict[str, float] = field(default_factory=dict)   # cash flows since the position opened
    prices: dict[str, float] = field(default_factory=dict)          # last valuation price per symbol
    equity_curve: list[tuple[pd.Timestamp, float]] = field(default_factory=list)
    fees_paid: float = 0.0

    def __post_init__(self) -> None:
        self.cash = self.capital

    # -- trading -----------------------------------------------------------------------------
    def apply_fill(self, position_id: str, symbol: str, shares: float, price: float, cost: float = 0.0) -> None:
        legs = self.positions.setdefault(position_id, {})
        legs[symbol] = legs.get(symbol, 0.0) + shares
        flow = -shares * price - cost
        self.cash += flow
        self.fees_paid += cost
        self.position_cash[position_id] = self.position_cash.get(position_id, 0.0) + flow
        self.prices[symbol] = price
        if all(abs(q) < 1e-9 for q in legs.values()):
            del self.positions[position_id]
            self.position_cash.pop(position_id, None)

    def apply_cash(self, position_id: str, amount: float) -> None:
        """A cash flow that is not a trade: dividends received or paid, short-borrow fees."""
        self.cash += amount
        if position_id in self.positions:
            self.position_cash[position_id] = self.position_cash.get(position_id, 0.0) + amount

    # -- valuation ---------------------------------------------------------------------------
    def mark(self, as_of: pd.Timestamp, prices: pd.Series) -> float:
        """Value the book at ``prices`` (missing prices keep their last value) and record equity."""
        for sym, px in prices.items():
            if pd.notna(px) and px > 0:
                self.prices[str(sym)] = float(px)
        eq = self.equity()
        if self.equity_curve and self.equity_curve[-1][0] == as_of:
            self.equity_curve[-1] = (as_of, eq)
        else:
            self.equity_curve.append((as_of, eq))
        return eq

    def holdings(self) -> dict[str, float]:
        """Net shares per symbol across all positions."""
        out: dict[str, float] = {}
        for legs in self.positions.values():
            for sym, q in legs.items():
                out[sym] = out.get(sym, 0.0) + q
        return out

    def exposures(self, positions: dict[str, dict[str, float]] | None = None) -> pd.Series:
        """Signed $ exposure per symbol, of the current book or of hypothetical ``positions``."""
        positions = self.positions if positions is None else positions
        out: dict[str, float] = {}
        for legs in positions.values():
            for sym, q in legs.items():
                out[sym] = out.get(sym, 0.0) + q * self.prices.get(sym, np.nan)
        return pd.Series(out, dtype=float)

    def equity(self) -> float:
        return float(self.cash + self.exposures().sum())

    def position_pnl(self, position_id: str) -> float:
        legs = self.positions.get(position_id, {})
        value = sum(q * self.prices.get(s, np.nan) for s, q in legs.items())
        return float(self.position_cash.get(position_id, 0.0) + value)

    def daily_pnl(self) -> float:
        if len(self.equity_curve) < 2:
            return 0.0
        return self.equity_curve[-1][1] - self.equity_curve[-2][1]

    def previous_equity(self) -> float:
        """Equity at the previous mark (starting capital before the second mark)."""
        return self.equity_curve[-2][1] if len(self.equity_curve) >= 2 else self.capital

    def drawdown(self) -> float:
        """Fractional decline from the high-water mark (0 = at the high)."""
        if not self.equity_curve:
            return 0.0
        peak = max(self.capital, max(e for _, e in self.equity_curve))
        return 1.0 - self.equity_curve[-1][1] / peak

    def view(self) -> BookView:
        return BookView(capital=self.equity(), positions={k: dict(v) for k, v in self.positions.items()})

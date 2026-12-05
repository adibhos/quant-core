"""Loss limits are fractions of current equity, not of starting capital."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd

from helpers import synthetic_pair_panel
from quantcore.config import RiskConfig
from quantcore.engine.portfolio import Portfolio
from quantcore.risk.manager import EngineHealth, RiskManager
from quantcore.strategies.base import MarketSnapshot

PANEL, GROUPS, _ = synthetic_pair_panel()
DAY = PANEL.adj_close.index[100]
CFG = replace(RiskConfig(), daily_loss_reduce_pct=0.10, drawdown_reduce_pct=1.0, drawdown_flatten_pct=1.0,
              pair_loss_limit_pct=1.0)


def book_with(equity_yesterday: float, equity_today: float) -> Portfolio:
    book = Portfolio(1_000_000.0)
    book.cash = equity_yesterday
    book.mark(DAY - pd.Timedelta(days=1), pd.Series(dtype=float))
    book.cash = equity_today
    book.mark(DAY, pd.Series(dtype=float))
    return book


def daily_breach(book: Portfolio) -> bool:
    a = RiskManager(CFG).assess_book(book, MarketSnapshot(DAY, PANEL, GROUPS), EngineHealth())
    return any(b.rule == "daily_loss" for b in a.breaches)


def test_daily_loss_is_measured_against_yesterdays_equity():
    # grown book: -150k is 15% of starting capital but 5% of equity -> under a 10% limit
    assert not daily_breach(book_with(3_000_000.0, 2_850_000.0))
    # shrunk book: -60k is 6% of starting capital but 12% of equity -> over a 10% limit
    assert daily_breach(book_with(500_000.0, 440_000.0))

"""One session of the trading loop, shared by the backtest and live engines.

    mark book ─► kill switch latched? ─► assess current book ─► strategy.on_bar (guarded)
             ─► risk.review targets ─► orders = targets − book ─► risk.check_orders
             ─► tell the strategy what risk changed ─► return orders to the engine

The backtest engine fills the returned orders with simulated prices and costs; the live
engine sends them to IBKR. Neither contains any strategy or risk logic of its own, so a
backtest is a faithful rehearsal of live trading.

Fail-closed: if the strategy *or the risk manager itself* raises, the strategy is
halted (or flattened, per ``RiskConfig.on_strategy_error``) and nothing new is sent.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from quantcore.config import RiskConfig
from quantcore.data.panel import PricePanel
from quantcore.risk.killswitch import KillSwitch, RiskLevel
from quantcore.risk.manager import Breach, EngineHealth, RiskDecision, RiskManager
from quantcore.strategies.base import MarketSnapshot, Strategy, StrategyOutput

from .orders import Order, flatten_orders, orders_from_targets
from .portfolio import Portfolio

log = logging.getLogger(__name__)


@dataclass
class StepResult:
    as_of: pd.Timestamp
    level: RiskLevel
    orders: list[Order]
    breaches: list[Breach] = field(default_factory=list)
    output: StrategyOutput | None = None
    decision: RiskDecision | None = None
    note: str = ""


class EngineCore:
    def __init__(self, strategy: Strategy, risk: RiskManager, killswitch: KillSwitch, book: Portfolio,
                 cfg: RiskConfig):
        self.strategy, self.risk, self.ks, self.book, self.cfg = strategy, risk, killswitch, book, cfg
        self.scope = strategy.name

    def _stop(self, as_of: pd.Timestamp, level: RiskLevel, reason: str, breaches: list[Breach] | None = None,
              output: StrategyOutput | None = None) -> StepResult:
        self.ks.trip(self.scope, level, reason, at=as_of)
        level = self.ks.level(self.scope)
        orders: list[Order] = []
        if level == RiskLevel.FLATTEN:
            orders = flatten_orders(self.book)
            self.strategy.on_risk(closed=set(self.book.positions), rejected=set())
        return StepResult(as_of, level, orders, breaches or [], output, note=reason)

    def step(self, as_of: pd.Timestamp, panel: PricePanel, groups: pd.Series,
             health: EngineHealth | None = None) -> StepResult:
        as_of = pd.Timestamp(as_of)
        health = health or EngineHealth()
        held = sorted(self.book.holdings())
        probe = MarketSnapshot(as_of, panel, groups)
        self.book.mark(as_of, probe.close(held) if held else pd.Series(dtype=float))

        latched = self.ks.level(self.scope)
        if latched == RiskLevel.FLATTEN:
            orders = flatten_orders(self.book)
            if orders:
                self.strategy.on_risk(closed=set(self.book.positions), rejected=set())
            return StepResult(as_of, latched, orders, note=f"flatten latched: {self.ks.reason(self.scope)}")
        if latched == RiskLevel.HALT:
            return StepResult(as_of, latched, [], note=f"halt latched: {self.ks.reason(self.scope)}")

        try:
            assessment = self.risk.assess_book(self.book, probe, health)
        except Exception as exc:  # noqa: BLE001 - fail closed
            log.exception("risk manager failed")
            return self._stop(as_of, RiskLevel.HALT, f"risk manager error: {type(exc).__name__}: {exc}")
        if assessment.level >= RiskLevel.HALT:
            worst = max(assessment.breaches, key=lambda b: b.level)
            return self._stop(as_of, assessment.level, str(worst), assessment.breaches)

        snapshot = MarketSnapshot(as_of, panel, groups, allow_new_entries=assessment.level < RiskLevel.REDUCE)
        try:
            output = self.strategy.on_bar(snapshot, self.book.view())
        except Exception as exc:  # noqa: BLE001 - any strategy bug stops the strategy, not the process
            log.exception("strategy %s failed", self.scope)
            level = RiskLevel.FLATTEN if self.cfg.on_strategy_error == "flatten" else RiskLevel.HALT
            return self._stop(as_of, level, f"strategy error: {type(exc).__name__}: {exc}")

        try:
            decision = self.risk.review(output, self.book, snapshot, assessment)
            if decision.level >= RiskLevel.HALT:
                worst = max(decision.breaches, key=lambda b: b.level)
                return self._stop(as_of, decision.level, str(worst), decision.breaches, output)
            orders = orders_from_targets(decision.targets, self.book, decision.reasons)
            order_breaches = self.risk.check_orders(orders, self.book.prices | {
                s: float(p) for s, p in snapshot.close(sorted({o.symbol for o in orders})).items() if pd.notna(p)},
                self.book.equity())
        except Exception as exc:  # noqa: BLE001 - fail closed
            log.exception("risk review failed")
            return self._stop(as_of, RiskLevel.HALT, f"risk manager error: {type(exc).__name__}: {exc}")
        if order_breaches:
            return self._stop(as_of, RiskLevel.HALT, str(order_breaches[0]), decision.breaches + order_breaches,
                              output)

        self.strategy.on_risk(decision.closed, decision.rejected)
        return StepResult(as_of, decision.level, orders, decision.breaches, output, decision)

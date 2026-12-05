"""Risk manager: independent checks between the strategy and the market.

The strategy proposes, the risk manager disposes. It runs in three places each session:

1. ``assess_book``  before the strategy runs: operational health, loss limits, per-pair
                    problems on the *current* book. Sets the level the strategy sees.
2. ``review``       on the strategy's targets: validity, sizing, exposure, VaR / ES and
                    stress limits on the *proposed* book. Returns approved targets.
3. ``check_orders`` on the final orders: count and fat-finger guards.

Rules and defaults: ``RiskConfig``; rationale: docs/methodology.md D-24..D-27.

Actions are graded. Position-level problems close that position only (``closed``);
opening trades that would breach a limit are refused (``rejected``); book-level problems
raise the level (REDUCE, HALT, FLATTEN; see ``killswitch``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from quantcore.config import RiskConfig
from quantcore.engine.orders import Order
from quantcore.engine.portfolio import Portfolio
from quantcore.strategies.base import MarketSnapshot, StrategyOutput

from .killswitch import RiskLevel
from .var import STRESS_WINDOWS, expected_shortfall, historical_var

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Breach:
    rule: str
    level: RiskLevel
    detail: str
    position_id: str | None = None

    def __str__(self) -> str:
        where = f" [{self.position_id}]" if self.position_id else ""
        return f"{self.level.name} {self.rule}{where}: {self.detail}"


@dataclass(frozen=True)
class EngineHealth:
    """Operational state reported by the engine. The backtest engine uses the defaults."""

    data_fresh: bool = True              # today's bars arrived and passed validation
    broker_connected: bool = True
    positions_reconciled: bool = True    # our ledger == broker positions
    rejections_today: int = 0
    excess_liquidity_pct: float | None = None   # IBKR ExcessLiquidity / NetLiquidation


@dataclass
class BookAssessment:
    level: RiskLevel
    breaches: list[Breach]
    close: set[str]                      # positions to close regardless of the strategy


@dataclass
class RiskDecision:
    level: RiskLevel
    targets: dict[str, dict[str, float]]     # approved: position_id -> {symbol: shares}
    reasons: dict[str, str]
    closed: set[str] = field(default_factory=set)
    rejected: set[str] = field(default_factory=set)
    breaches: list[Breach] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)


class RiskManager:
    def __init__(self, cfg: RiskConfig):
        self.cfg = cfg
        self._missing: dict[str, int] = {}   # held symbol -> consecutive sessions without a genuine price
        self._hwm: float | None = None       # high-water mark of equity for the drawdown limits
        self._flat_since: pd.Timestamp | None = None   # first session flat while in drawdown

    # -- 1. current book ------------------------------------------------------------------------
    def assess_book(self, book: Portfolio, snapshot: MarketSnapshot, health: EngineHealth) -> BookAssessment:
        c, breaches, close = self.cfg, [], set()
        if not health.broker_connected:
            breaches.append(Breach("broker_disconnected", RiskLevel.HALT, "no broker connection"))
        if not health.positions_reconciled:
            breaches.append(Breach("reconciliation", RiskLevel.HALT, "ledger and broker positions differ"))
        if not health.data_fresh:
            breaches.append(Breach("stale_data", RiskLevel.HALT, "today's data missing or failed validation"))
        if health.rejections_today >= c.max_rejections_per_day:
            breaches.append(Breach("order_rejections", RiskLevel.HALT, f"{health.rejections_today} rejections today"))
        if health.excess_liquidity_pct is not None:
            if health.excess_liquidity_pct < c.flatten_excess_liquidity_pct:
                breaches.append(Breach("margin", RiskLevel.FLATTEN,
                                       f"excess liquidity {health.excess_liquidity_pct:.1%}"))
            elif health.excess_liquidity_pct < c.min_excess_liquidity_pct:
                breaches.append(Breach("margin", RiskLevel.REDUCE,
                                       f"excess liquidity {health.excess_liquidity_pct:.1%}"))

        # Loss limits are fractions of equity now (previous close for the day's loss), not of starting
        # capital: a book that has grown (or shrunk) keeps the same limits in percent.
        prev = book.previous_equity()
        dd, day = self._drawdown(book, snapshot, breaches), (book.daily_pnl() / prev if prev > 0 else 0.0)
        if dd >= c.drawdown_flatten_pct:
            breaches.append(Breach("drawdown", RiskLevel.FLATTEN, f"{dd:.1%} from high-water mark"))
        elif dd >= c.drawdown_reduce_pct:
            breaches.append(Breach("drawdown", RiskLevel.REDUCE, f"{dd:.1%} from high-water mark"))
        if day <= -c.daily_loss_reduce_pct:
            breaches.append(Breach("daily_loss", RiskLevel.REDUCE, f"{day:.2%} today"))

        held = book.holdings()
        genuine = snapshot.genuine_log_price(sorted(held)) if held else pd.Series(dtype=float)
        self._missing = {s: (self._missing.get(s, 0) + 1 if pd.isna(genuine.get(s)) else 0) for s in held}
        capital = book.equity()
        for pid, legs in book.positions.items():
            nonzero = [s for s, q in legs.items() if q != 0]
            if len(legs) >= 2 and len(nonzero) == 1:
                close.add(pid)
                breaches.append(Breach("leg_imbalance", RiskLevel.NORMAL, f"only {nonzero[0]} held", pid))
            pnl = book.position_pnl(pid)
            if pnl <= -c.pair_loss_limit_pct * capital:
                close.add(pid)
                breaches.append(Breach("position_loss", RiskLevel.NORMAL, f"${pnl:,.0f} since entry", pid))
            stale = [s for s in nonzero if self._missing.get(s, 0) >= c.max_missing_price_sessions]
            if stale:
                close.add(pid)
                breaches.append(Breach("missing_prices", RiskLevel.NORMAL,
                                       f"no genuine price for {stale} in {c.max_missing_price_sessions}+ sessions",
                                       pid))
        level = RiskLevel(max([b.level for b in breaches], default=RiskLevel.NORMAL))
        return BookAssessment(level, breaches, close)

    def _drawdown(self, book: Portfolio, snapshot: MarketSnapshot, breaches: list[Breach]) -> float:
        """Drawdown from the high-water mark, with a reset once nothing has been at risk for a while.

        Without the reset, a drawdown limit deadlocks: at REDUCE (or after FLATTEN) the book is
        flat, a flat book cannot earn its way back to the old high, so the limit never clears and
        the strategy never trades again. Once the book has been flat for ``drawdown_rebase_sessions``
        the loss is realised and reviewed, so the risk budget restarts from current equity (logged).
        """
        eq = book.equity()
        self._hwm = max(self._hwm if self._hwm is not None else book.capital, eq)
        dd = 1.0 - eq / self._hwm
        if dd >= self.cfg.drawdown_reduce_pct and not book.positions:
            if self._flat_since is None:
                self._flat_since = snapshot.as_of
            idx = snapshot.panel.adj_close.index
            flat = int(idx.searchsorted(snapshot.as_of) - idx.searchsorted(self._flat_since))
            if flat >= self.cfg.drawdown_rebase_sessions:
                breaches.append(Breach("drawdown_rebase", RiskLevel.NORMAL,
                                       f"flat {flat} sessions at {dd:.1%} drawdown: high-water mark reset to "
                                       f"${eq:,.0f}"))
                self._hwm, self._flat_since, dd = eq, None, 0.0
        else:
            self._flat_since = None
        return dd

    # -- 2. proposed targets ----------------------------------------------------------------------
    def review(self, output: StrategyOutput, book: Portfolio, snapshot: MarketSnapshot,
               assessment: BookAssessment) -> RiskDecision:
        c = self.cfg
        capital = book.equity()
        breaches = list(assessment.breaches)
        level = assessment.level

        # Validity: anything malformed means the strategy is broken -> HALT.
        known = set(snapshot.panel.adj_close.columns)
        for t in output.targets:
            bad = [s for s, q in t.shares.items() if s not in known or not np.isfinite(q)]
            if bad:
                breaches.append(Breach("invalid_output", RiskLevel.HALT, f"bad symbols/shares {bad}", t.position_id))
        if any(b.rule == "invalid_output" for b in breaches):
            return RiskDecision(RiskLevel.HALT, {}, {}, breaches=breaches)

        targets = {pid: dict(legs) for pid, legs in book.positions.items()}
        reasons: dict[str, str] = {}
        for t in output.targets:
            targets[t.position_id] = dict(t.shares)
            reasons[t.position_id] = t.event

        closed = set(assessment.close)
        for pid in closed:
            targets[pid] = {s: 0.0 for s in book.positions.get(pid, {})}
            reasons[pid] = "risk_close"

        close_px = snapshot.close(sorted({s for legs in targets.values() for s in legs}))

        def gross(legs: dict[str, float]) -> float:
            return sum(abs(q) * close_px.get(s, np.nan) for s, q in legs.items() if q)

        # Decided here from the numbers, never from the strategy's own label: any target that
        # adds gross exposure (a new entry, or a larger position) is "opening" and gets checked.
        opening = {pid for pid in reasons if pid not in closed
                   and not gross(targets[pid]) <= gross(book.positions.get(pid, {})) + 1e-6}
        rejected: set[str] = set()   # refused *entries*, reported back to the strategy

        def reject(pids: set[str], rule: str, detail: str) -> None:
            for pid in sorted(pids):
                targets[pid] = dict(book.positions.get(pid, {}))
                reasons[pid] = f"rejected:{rule}"
                breaches.append(Breach(rule, RiskLevel.NORMAL, detail, pid))
                if not any(book.positions.get(pid, {}).values()):
                    rejected.add(pid)
            opening.difference_update(pids)

        if level >= RiskLevel.REDUCE and opening:
            reject(set(opening), "reduce_mode", "no new entries or increases while at REDUCE")

        # Sizing: shrink each opening position (both legs together, hedge ratio kept).
        if opening:
            adv = snapshot.median_dollar_volume(sorted({s for p in opening for s in targets[p]}))
            for pid in sorted(opening):
                legs = targets[pid]
                dollars = {s: abs(q) * close_px.get(s, np.nan) for s, q in legs.items()}
                if any(not np.isfinite(v) for v in dollars.values()):
                    reject({pid}, "no_price", "no close price for a leg")
                    continue
                scale = 1.0
                gross = sum(dollars.values())
                if gross > c.max_pair_gross_pct * capital:
                    scale = min(scale, c.max_pair_gross_pct * capital / gross)
                for s, v in dollars.items():
                    cap = c.max_adv_pct * adv.get(s, 0.0)
                    if v > cap:
                        scale = min(scale, cap / v if v else 0.0)
                if scale < 1.0:
                    targets[pid] = {s: float(np.trunc(q * scale)) for s, q in legs.items()}
                    breaches.append(Breach("size_cap", RiskLevel.NORMAL, f"scaled to {scale:.0%}", pid))
                    if not any(targets[pid].values()):
                        reject({pid}, "size_cap", "position rounds to zero shares")

        # Exposure, VaR / ES and stress on the proposed book; refuse openings that breach.
        prices = {**book.prices, **{s: float(p) for s, p in close_px.items() if np.isfinite(p)}}
        metrics = self._book_metrics(targets, prices, snapshot, capital)
        if opening:
            for rule, value, limit in (
                ("gross_leverage", metrics["gross"], c.max_gross_leverage),
                ("net_exposure", abs(metrics["net"]), c.max_net_exposure_pct),
                ("var", metrics["var"], c.max_var_pct_of_capital),
                ("expected_shortfall", metrics["es"], c.max_es_pct_of_capital),
                ("stress_loss", metrics["stress"], c.max_stress_loss_pct),
            ):
                if value > limit:
                    reject(set(opening), rule, f"{value:.2%} of capital > limit {limit:.2%}")
            if rejected:
                metrics = self._book_metrics(targets, prices, snapshot, capital)

        # De-risk: if the book itself (markets moved, not new trades) is far over the VaR limit.
        if metrics["var"] > c.var_derisk_multiple * c.max_var_pct_of_capital:
            scale = c.max_var_pct_of_capital / metrics["var"]
            for pid, legs in targets.items():
                targets[pid] = {s: float(np.trunc(q * scale)) for s, q in legs.items()}
                reasons.setdefault(pid, "var_derisk")
            detail = f"VaR {metrics['var']:.2%} > {c.var_derisk_multiple:g}x limit; scaled to {scale:.0%}"
            breaches.append(Breach("var_derisk", RiskLevel.REDUCE, detail))
            level = max(level, RiskLevel.REDUCE)
            metrics = self._book_metrics(targets, prices, snapshot, capital)

        def nonzero(legs: dict[str, float]) -> dict[str, float]:
            return {s: q for s, q in legs.items() if q}

        targets = {pid: legs for pid, legs in targets.items()
                   if nonzero(legs) != nonzero(book.positions.get(pid, {})) or pid in closed}
        return RiskDecision(level, targets, reasons, closed, rejected, breaches, metrics)

    def _book_metrics(self, positions: dict[str, dict[str, float]], prices: dict[str, float],
                      snapshot: MarketSnapshot, capital: float) -> dict[str, float]:
        c = self.cfg
        expo: dict[str, float] = {}
        for legs in positions.values():
            for s, q in legs.items():
                expo[s] = expo.get(s, 0.0) + q * prices.get(s, np.nan)
        e = pd.Series(expo, dtype=float).fillna(0.0)
        e = e[e != 0]
        out = {"gross": float(e.abs().sum() / capital), "net": float(e.sum() / capital),
               "var": 0.0, "es": 0.0, "stress": 0.0}
        if e.empty:
            return out
        rets = np.expm1(snapshot.history(c.var_window + 1).log_returns.reindex(columns=e.index)).fillna(0.0)
        pnl = rets @ e
        if len(pnl) >= 20:
            out["var"] = max(historical_var(pnl, c.var_confidence), 0.0) / capital
            out["es"] = max(expected_shortfall(pnl, c.es_confidence), 0.0) / capital
        full = np.expm1(snapshot.history().log_returns.reindex(columns=e.index)).fillna(0.0) @ e
        worst = 0.0
        for start, end in STRESS_WINDOWS.values():
            w = full.loc[start:end]
            if len(w):
                worst = min(worst, float(w.cumsum().min()))
        out["stress"] = -worst / capital
        return out

    # -- 3. final orders ------------------------------------------------------------------------
    def check_orders(self, orders: list[Order], prices: dict[str, float], capital: float) -> list[Breach]:
        c, out = self.cfg, []
        if len(orders) > c.max_orders_per_bar:
            out.append(Breach("order_count", RiskLevel.HALT, f"{len(orders)} orders > {c.max_orders_per_bar}"))
        for o in orders:
            value = abs(o.shares) * prices.get(o.symbol, np.nan)
            if not o.risk_reducing and (not np.isfinite(value) or value > c.max_order_pct_of_capital * capital):
                out.append(Breach("fat_finger", RiskLevel.HALT,
                                  f"{o.symbol} {o.shares:+,.0f} sh = ${value:,.0f}", o.position_id))
        return out

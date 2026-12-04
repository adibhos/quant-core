"""Walk-forward backtest engine: replays history one session at a time through ``EngineCore``.

Walk-forward by construction. Every input a strategy gets is a :class:`MarketSnapshot`
truncated at the current close, so nothing it fits (pairs, hedge ratios, regime models) can
use data from the period it is traded in. Strategies re-fit on their own schedule and may
report each fit through :meth:`Strategy.formation_log`.

Per session ``d``:

    1. interest on cash (``backtest.cash_rate_*``), dividends and borrow fees on the book held overnight into d
    2. fill yesterday's orders at the open of d (or close of d, or as limit orders), paying IBKR costs
    3. EngineCore.step(d): mark to close, kill switch, risk, strategy, orders for d+1
    4. record equity, exposure and the risk level

Limit orders (``backtest.fill = "limit"``) on daily bars, deliberately conservative:

* placed at the signal close (+/- ``limit_offset_bps``) and live for the whole next session;
* if the next open is already through the limit, the order is marketable: it fills at the open
  and pays half the spread plus slippage like a market order;
* otherwise it fills at the limit only if the day's low (buy) / high (sell) trades *through* it by
  ``limit_through_bps``; a passive fill pays fees but no spread or slippage;
* unfilled orders are repriced ``limit_step_bps`` toward the market each session, and after
  ``limit_max_reprices`` either cross at the next open or are cancelled (``limit_on_expiry``);
* risk exits (reasons in ``limit_market_reasons``) always go at market.

Daily bars cannot show queue position or the order of the high and low, so a limit backtest
still flatters passive fills (adverse selection: a resting buy fills exactly when the price keeps
falling). The fills table records each fill's ``kind`` so the share of passive fills is visible.

Everything a live engine would add (broker, reconciliation, rejections) is absent; everything
that decides *what* to trade is the same code that would run live.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from quantcore.config import PipelineConfig
from quantcore.data.panel import PricePanel
from quantcore.risk.killswitch import KillSwitch, RiskLevel
from quantcore.risk.manager import RiskManager
from quantcore.strategies.base import Strategy

from .core import EngineCore
from .costs import commission, order_cost, spread_bps_frame
from .orders import Order
from .portfolio import Portfolio

log = logging.getLogger(__name__)


@dataclass
class _Pending:
    order: Order
    decided: pd.Timestamp
    tries: int = 0
    limit: float | None = None       # None = market order (fills at the next open / close)
    reprices: int = 0


@dataclass
class _Trip:
    """Running tally for one position from its first fill until it is flat again."""

    position_id: str
    opened: pd.Timestamp
    entry_event: str
    trading_pnl: float = 0.0     # fills (incl. costs) + dividends + borrow
    costs: float = 0.0
    borrow: float = 0.0
    dividends: float = 0.0
    gross_entry: float = 0.0     # $ gross of the first fills, for return on notional


@dataclass
class BacktestResult:
    daily: pd.DataFrame                  # one row per session: equity, exposure, costs, level, ...
    fills: pd.DataFrame                  # every simulated execution
    round_trips: pd.DataFrame            # one row per closed position
    risk_events: pd.DataFrame            # non-trivial breaches and kill-switch changes
    formations: pd.DataFrame             # one row per strategy re-fit (Strategy.formation_log)
    capital: float
    open_positions: pd.DataFrame = field(default_factory=pd.DataFrame)  # still held at the end, with P&L
    benchmark: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # total-return index

    @property
    def equity(self) -> pd.Series:
        return self.daily["equity"]


class Backtester:
    def __init__(self, cfg: PipelineConfig, panel: PricePanel, groups: pd.Series,
                 strategy_factory: Callable[[PipelineConfig], Strategy]):
        if cfg.backtest.fill not in ("next_open", "next_close", "limit"):
            raise ValueError(f"backtest.fill must be next_open, next_close or limit, not {cfg.backtest.fill!r}")
        if cfg.backtest.limit_on_expiry not in ("market", "cancel"):
            raise ValueError(f"backtest.limit_on_expiry must be market or cancel, not {cfg.backtest.limit_on_expiry!r}")
        self.cfg, self.panel, self.groups = cfg, panel, groups
        self.strategy_factory = strategy_factory
        self.spread = (None if cfg.costs.spread_model == "flat"
                       else spread_bps_frame(panel.dollar_volume, cfg.costs))

    # -- helpers -------------------------------------------------------------------------------
    def _traded_range(self, day: pd.Timestamp, symbol: str) -> tuple[float, float]:
        """Day's low and high in traded (split-adjusted) prices: adjusted range x close/adj_close."""
        p = self.panel
        try:
            ratio = p.close.at[day, symbol] / p.adj_close.at[day, symbol]
            lo, hi = p.adj_low.at[day, symbol] * ratio, p.adj_high.at[day, symbol] * ratio
        except KeyError:
            return np.nan, np.nan
        return float(lo), float(hi)

    def _limit_fill(self, day: pd.Timestamp, pend: _Pending) -> tuple[float, str]:
        """(price, kind) if the resting limit fills on ``day``, else (nan, "")."""
        o, lim = pend.order, pend.limit
        opx = self._fill_price(day, o.symbol, at_open=True)
        if not np.isfinite(opx):
            return np.nan, ""
        buy = o.shares > 0
        if (buy and opx <= lim) or (not buy and opx >= lim):
            return opx, "limit_marketable"
        lo, hi = self._traded_range(day, o.symbol)
        through = self.cfg.backtest.limit_through_bps / 1e4
        if buy and np.isfinite(lo) and lo < lim * (1 - through):
            return lim, "limit_passive"
        if not buy and np.isfinite(hi) and hi > lim * (1 + through):
            return lim, "limit_passive"
        return np.nan, ""

    def _new_pending(self, o: Order, day: pd.Timestamp) -> _Pending:
        bt = self.cfg.backtest
        p = _Pending(o, day)
        if bt.fill == "limit" and not any(r in o.reason for r in bt.limit_market_reasons):
            close = self.panel.close.at[day, o.symbol] if o.symbol in self.panel.close.columns else np.nan
            if pd.notna(close) and close > 0:
                sign = 1.0 if o.shares > 0 else -1.0
                p.limit = float(close) * (1 + sign * bt.limit_offset_bps / 1e4)
        return p

    def _fill_price(self, day: pd.Timestamp, symbol: str, at_open: bool | None = None) -> float:
        p = self.panel
        if at_open is None:
            at_open = self.cfg.backtest.fill in ("next_open", "limit")
        if at_open and p.open is not None and symbol in p.open.columns:
            px = p.open.at[day, symbol]
            if pd.notna(px) and px > 0:
                return float(px)
        px = p.close.at[day, symbol] if symbol in p.close.columns else np.nan
        return float(px) if pd.notna(px) and px > 0 else np.nan

    # -- main loop -----------------------------------------------------------------------------
    def run(self, start: str | pd.Timestamp | None = None, end: str | pd.Timestamp | None = None,
            progress: Callable[[pd.Timestamp, Portfolio], None] | None = None) -> BacktestResult:
        cfg, bt, panel = self.cfg, self.cfg.backtest, self.panel
        start = pd.Timestamp(start or bt.start)
        end = pd.Timestamp(end or bt.end or panel.close.index[-1])
        sessions = panel.close.index[(panel.close.index >= start) & (panel.close.index <= end)]
        if len(sessions) < 2:
            raise ValueError(f"no sessions between {start.date()} and {end.date()}")

        strategy = self.strategy_factory(cfg)
        book = Portfolio(bt.capital)
        ks = KillSwitch()                      # in memory: a backtest never touches the live kill switch
        core = EngineCore(strategy, RiskManager(cfg.risk), ks, book, cfg.risk)
        spread_bps = cfg.costs.assumed_spread_bps

        pending: list[_Pending] = []
        trips: dict[str, _Trip] = {}
        daily, fills, closed_trips, events = [], [], [], []
        latched_since: pd.Timestamp | None = None
        prev_day: pd.Timestamp | None = None

        cash_rate = cash_rate_series(bt, sessions)

        for day in sessions:
            costs_today = borrow_today = divs_today = interest_today = 0.0

            # 1. overnight cash flows on the book held into today
            if prev_day is not None and book.cash > 0 and cash_rate is not None:
                interest_today = book.cash * float(cash_rate.at[prev_day]) * (day - prev_day).days / 360.0
                book.apply_cash("", interest_today)
            if prev_day is not None and book.positions:
                nights = (day - prev_day).days
                div_row = panel.dividend.loc[day] if panel.dividend is not None else None
                for pid, legs in book.positions.items():
                    for sym, q in legs.items():
                        if not q:
                            continue
                        flow = 0.0
                        if div_row is not None:
                            d = div_row.get(sym, 0.0)
                            if pd.notna(d) and d:
                                flow += q * float(d)           # long receives, short pays
                                divs_today += q * float(d)
                                trips[pid].dividends += q * float(d)
                        if q < 0:
                            fee = -q * book.prices.get(sym, 0.0) * cfg.costs.borrow_rate_annual * nights / 360.0
                            flow -= fee
                            borrow_today += fee
                            trips[pid].borrow += fee
                        if flow:
                            book.apply_cash(pid, flow)
                            trips[pid].trading_pnl += flow

            # 2. fill yesterday's orders
            still: list[_Pending] = []
            for p in pending:
                o = p.order
                if p.limit is not None:
                    px, kind = self._limit_fill(day, p)
                    if not np.isfinite(px):
                        if not np.isfinite(self._fill_price(day, o.symbol, at_open=True)):
                            p.tries += 1               # no price at all today: same rule as market orders
                            if p.tries >= bt.max_fill_delay:
                                detail = f"{o.symbol} {o.shares:+.0f}: no price for {p.tries} sessions"
                                events.append({"date": day, "kind": "unfilled", "position_id": o.position_id,
                                               "detail": detail})
                                continue
                            still.append(p)
                            continue
                        p.reprices += 1
                        if p.reprices > bt.limit_max_reprices:
                            if bt.limit_on_expiry == "market":
                                p.limit = None             # crosses at the next open
                                still.append(p)
                            else:
                                events.append({"date": day, "kind": "limit_cancelled", "position_id": o.position_id,
                                               "detail": f"{o.symbol} {o.shares:+.0f}: unfilled after "
                                                         f"{bt.limit_max_reprices} reprices"})
                            continue
                        sign = 1.0 if o.shares > 0 else -1.0
                        p.limit *= 1 + sign * bt.limit_step_bps / 1e4
                        still.append(p)
                        continue
                else:
                    px, kind = self._fill_price(day, o.symbol), "market"
                    if not np.isfinite(px):
                        p.tries += 1
                        if p.tries < bt.max_fill_delay:
                            still.append(p)
                        else:
                            events.append({"date": day, "kind": "unfilled", "position_id": o.position_id,
                                           "detail": f"{o.symbol} {o.shares:+.0f}: no price for {p.tries} sessions"})
                        continue
                bps = spread_bps
                if self.spread is not None and o.symbol in self.spread.columns:
                    bps = float(self.spread.at[day, o.symbol])
                if kind == "limit_passive":       # resting order: fees only, no spread or slippage
                    cost = commission(o.shares, px, cfg.costs, sell=o.shares < 0)
                else:
                    cost = order_cost(o.shares, px, bps, cfg.costs, sell=o.shares < 0)
                was_open = o.position_id in book.positions
                book.apply_fill(o.position_id, o.symbol, o.shares, px, cost)
                trip = trips.get(o.position_id)
                if trip is None or not was_open:
                    trip = trips[o.position_id] = _Trip(o.position_id, day, o.reason)
                if trip.opened == day:
                    trip.gross_entry += abs(o.shares) * px
                trip.trading_pnl += -o.shares * px - cost
                trip.costs += cost
                costs_today += cost
                fills.append({"date": day, "decided": p.decided, "position_id": o.position_id,
                              "symbol": o.symbol, "shares": o.shares, "price": px, "cost": cost,
                              "reason": o.reason, "kind": kind})
                if o.position_id not in book.positions:   # flat again: the round trip is complete
                    t = trips.pop(o.position_id)
                    closed_trips.append({
                        "position_id": t.position_id, "opened": t.opened, "closed": day,
                        "sessions": int(sessions.get_loc(day) - sessions.get_loc(t.opened))
                        if t.opened in sessions else np.nan,
                        "entry_event": t.entry_event, "exit_event": o.reason, "pnl": t.trading_pnl,
                        "costs": t.costs, "borrow": t.borrow, "dividends": t.dividends,
                        "gross_entry": t.gross_entry,
                        "return_on_gross": t.trading_pnl / t.gross_entry if t.gross_entry else np.nan})
            pending = still

            # 3. one engine session (backtest: simulate the human reset of a latched stop)
            if latched_since is not None and ks.level(core.scope) >= RiskLevel.HALT:
                if sessions.get_loc(day) - sessions.get_loc(latched_since) >= cfg.risk.backtest_reset_after_sessions:
                    ks.reset(core.scope, by="backtest")
                    events.append({"date": day, "kind": "reset", "position_id": None,
                                   "detail": f"simulated human reset after {cfg.risk.backtest_reset_after_sessions}"
                                             " sessions"})
                    latched_since = None
            result = core.step(day, panel, self.groups)
            if result.level >= RiskLevel.HALT and latched_since is None:
                latched_since = day
                events.append({"date": day, "kind": result.level.name, "position_id": None, "detail": result.note})
            for b in result.breaches:
                if b.rule not in ("size_cap",):
                    events.append({"date": day, "kind": b.rule, "position_id": b.position_id, "detail": b.detail})
            # A new order for the same leg supersedes the old one (targets are absolute, not deltas).
            pending = [p for p in pending
                       if (p.order.position_id, p.order.symbol) not in {(o.position_id, o.symbol)
                                                                        for o in result.orders}]
            pending += [self._new_pending(o, day) for o in result.orders]

            # 4. record
            expo = book.exposures()
            daily.append({"date": day, "equity": book.equity(), "cash": book.cash,
                          "gross": float(expo.abs().sum()), "net": float(expo.sum()),
                          "positions": len(book.positions), "orders": len(result.orders),
                          "costs": costs_today, "borrow": borrow_today, "dividends": divs_today,
                          "interest": interest_today, "level": result.level.name})
            prev_day = day
            if progress is not None:
                progress(day, book)

        formations = strategy.formation_log()

        bench = pd.Series(dtype=float)
        if bt.benchmark in panel.adj_close.columns:
            b = panel.adj_close[bt.benchmark].loc[sessions].ffill()
            bench = bt.capital * b / b.dropna().iloc[0]

        return BacktestResult(
            daily=pd.DataFrame(daily).set_index("date"),
            fills=pd.DataFrame(fills, columns=["date", "decided", "position_id", "symbol", "shares", "price",
                                               "cost", "reason", "kind"]),
            round_trips=pd.DataFrame(closed_trips, columns=[
                "position_id", "opened", "closed", "sessions", "entry_event", "exit_event", "pnl", "costs",
                "borrow", "dividends", "gross_entry", "return_on_gross"]),
            risk_events=pd.DataFrame(events, columns=["date", "kind", "position_id", "detail"]),
            formations=formations, capital=bt.capital, benchmark=bench,
            open_positions=pd.DataFrame(
                [{"position_id": pid, "opened": trips[pid].opened if pid in trips else pd.NaT,
                  "legs": dict(legs), "pnl": book.position_pnl(pid)} for pid, legs in book.positions.items()],
                columns=["position_id", "opened", "legs", "pnl"]))


def cash_rate_series(bt, sessions: pd.DatetimeIndex) -> pd.Series | None:
    """Annual cash rate (decimal) per session, or None when cash earns nothing."""
    if bt.cash_rate_file:
        raw = pd.read_csv(bt.cash_rate_file, index_col=0, parse_dates=True, na_values=["."])
        rate = pd.to_numeric(raw.iloc[:, 0], errors="coerce").dropna() / 100.0
        rate = rate.sort_index()
        if rate.empty or rate.index[0] > sessions[0]:
            raise ValueError(f"{bt.cash_rate_file} does not cover {sessions[0].date()}")
        # The rate published on a date is known that day: carry it forward, never back.
        return rate.reindex(rate.index.union(sessions)).ffill().loc[sessions]
    if bt.cash_rate_annual:
        return pd.Series(bt.cash_rate_annual, index=sessions)
    return None


def with_backtest(cfg: PipelineConfig, **overrides) -> PipelineConfig:
    """Copy of ``cfg`` with some ``backtest`` fields replaced (CLI flags, tests)."""
    return replace(cfg, backtest=replace(cfg.backtest, **{k: v for k, v in overrides.items() if v is not None}))

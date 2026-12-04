"""Turning approved targets into orders (the only place orders are created).

Targets are idempotent: the order for a symbol is always ``target - current``. After a
rejected order, a partial fill or a restart, the next bar's diff produces exactly the
order still needed, with no separate retry logic to get wrong.
"""

from __future__ import annotations

from dataclasses import dataclass

from .portfolio import Portfolio


@dataclass(frozen=True)
class Order:
    position_id: str
    symbol: str
    shares: float            # signed: + buy, - sell
    reason: str              # strategy event, "risk_close", "flatten", ...
    risk_reducing: bool      # moves the holding toward zero without crossing it


def _reducing(current: float, delta: float) -> bool:
    new = current + delta
    return abs(new) < abs(current) and (new == 0 or (new > 0) == (current > 0))


def orders_from_targets(targets: dict[str, dict[str, float]], book: Portfolio,
                        reasons: dict[str, str] | None = None) -> list[Order]:
    """Diff target shares against the book. Positions absent from ``targets`` are left alone."""
    reasons = reasons or {}
    orders = []
    for pid, legs in targets.items():
        held = book.positions.get(pid, {})
        for sym in sorted(set(legs) | set(held)):
            current = held.get(sym, 0.0)
            delta = round(legs.get(sym, current) - current)
            if delta != 0:
                orders.append(Order(pid, sym, float(delta), reasons.get(pid, ""), _reducing(current, delta)))
    return orders


def flatten_orders(book: Portfolio, reason: str = "flatten", only: set[str] | None = None) -> list[Order]:
    """Orders that close every position (or the ones in ``only``), both legs of a pair together."""
    orders = []
    for pid, legs in book.positions.items():
        if only is not None and pid not in only:
            continue
        for sym, q in sorted(legs.items()):
            if q != 0:
                orders.append(Order(pid, sym, -q, reason, True))
    return orders

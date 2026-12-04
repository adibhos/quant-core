"""Escalation levels and a latched, persisted kill switch.

Levels, from least to most severe:

=========  =====================================================  =========  ============
Level      Engine behaviour                                       Latched?   Typical cause
=========  =====================================================  =========  ============
NORMAL     trade normally                                         -          -
REDUCE     no new entries or increases; exits, stops and          no         daily loss, drawdown
           risk-reducing trades continue                                     warning, VaR near limit
HALT       cancel open orders, send nothing new, keep positions,  yes        strategy exception,
           alert a human                                                     broker disconnect,
                                                                             reconciliation mismatch
FLATTEN    liquidate every position of the strategy, then stay    yes        hard drawdown limit,
           disabled                                                          margin emergency
=========  =====================================================  =========  ============

Why not liquidate on *every* problem: when the cause is our own software or a data
outage, prices may be wrong or the broker unreachable, and a forced market sale into a
bad price can cost more than the risk it removes. A pair with one leg missing is the
exception and is always closed (see ``RiskManager``). Errors therefore HALT and page a
human; only loss and margin limits FLATTEN automatically.

Latched levels survive restarts (JSON file) and only a human can clear them
(``quantcore risk reset``), so a crash-and-restart loop cannot resume trading by itself.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass
from enum import IntEnum
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)


class RiskLevel(IntEnum):
    NORMAL = 0
    REDUCE = 1
    HALT = 2
    FLATTEN = 3


@dataclass
class Trip:
    level: int
    reason: str
    at: str


class KillSwitch:
    """Latched HALT / FLATTEN per scope (a strategy name, or "global"). Thread-unsafe by design: one engine."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else None
        self._trips: dict[str, Trip] = {}
        if self.path and self.path.exists():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self._trips = {k: Trip(**v) for k, v in raw.items()}

    def level(self, scope: str) -> RiskLevel:
        levels = [self._trips[s].level for s in (scope, "global") if s in self._trips]
        return RiskLevel(max(levels, default=RiskLevel.NORMAL))

    def reason(self, scope: str) -> str:
        return "; ".join(self._trips[s].reason for s in (scope, "global") if s in self._trips)

    def trip(self, scope: str, level: RiskLevel, reason: str, at: pd.Timestamp | None = None) -> None:
        """Escalate (never de-escalate) ``scope`` to ``level``. Only HALT and FLATTEN latch."""
        if level < RiskLevel.HALT:
            return
        current = self._trips.get(scope)
        if current is not None and current.level >= level:
            return
        stamp = str(at if at is not None else pd.Timestamp.now(tz="UTC"))
        self._trips[scope] = Trip(int(level), reason, stamp)
        log.critical("KILL SWITCH %s -> %s: %s", scope, level.name, reason)
        self._save()

    def reset(self, scope: str, by: str) -> None:
        """Human action: clear a latched level."""
        if self._trips.pop(scope, None) is not None:
            log.warning("kill switch %s reset by %s", scope, by)
            self._save()

    def tripped(self) -> dict[str, Trip]:
        return dict(self._trips)

    def _save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps({k: asdict(v) for k, v in self._trips.items()}, indent=2)
        fd, tmp = tempfile.mkstemp(dir=self.path.parent, suffix=".tmp")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
        os.replace(tmp, self.path)  # atomic: a crash mid-write never leaves a corrupt file

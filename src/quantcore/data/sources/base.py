"""Source interface plus the retry / pacing utilities every vendor needs."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Callable
from typing import TypeVar

import pandas as pd

log = logging.getLogger(__name__)
T = TypeVar("T")


class DataSourceError(RuntimeError):
    """A vendor request failed after all retries."""


class PriceSource(ABC):
    """Fetches end-of-day bars for one symbol.

    Implementations must return :func:`quantcore.data.schema.conform_raw` output, and an
    empty frame (not an exception) when the vendor simply has no data for the symbol,
    e.g. a delisted ticker. Exceptions are reserved for transport / auth failures.
    """

    name: str = "base"

    @abstractmethod
    def fetch_daily(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        """Bars for sessions in ``[start, end]`` (inclusive)."""

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release connections. Default: nothing to do."""

    def __enter__(self) -> PriceSource:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


class RateLimiter:
    """Sliding-window limiter: at most ``max_calls`` per ``period`` seconds."""

    def __init__(self, max_calls: int, period: float, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if max_calls < 1 or period <= 0:
            raise ValueError("max_calls must be >= 1 and period > 0")
        self.max_calls = max_calls
        self.period = period
        self._clock = clock
        self._sleep = sleep
        self._calls: deque[float] = deque()

    def acquire(self) -> None:
        now = self._clock()
        while self._calls and now - self._calls[0] >= self.period:
            self._calls.popleft()
        if len(self._calls) >= self.max_calls:
            wait = self.period - (now - self._calls[0])
            log.info("rate limit reached, sleeping %.1fs", wait)
            self._sleep(max(wait, 0.0))
            self._calls.popleft()
        self._calls.append(self._clock())


def with_retries(fn: Callable[[], T], *, attempts: int = 3, backoff: float = 2.0, what: str = "request",
                 sleep: Callable[[float], None] = time.sleep) -> T:
    """Call ``fn`` with exponential backoff. Re-raises as :class:`DataSourceError`."""
    last: Exception | None = None
    for i in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - vendor SDKs raise anything
            last = exc
            if i < attempts - 1:
                delay = backoff ** i
                log.warning("%s failed (%s); retry %d/%d in %.0fs", what, exc, i + 1, attempts - 1, delay)
                sleep(delay)
    raise DataSourceError(f"{what} failed after {attempts} attempts: {last}") from last

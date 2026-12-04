"""Interactive Brokers historical bars (requires TWS or IB Gateway running).

Using the same vendor for research and execution removes a whole class of
"backtest used different prices than live" bugs, so this is the preferred source
once you have a funded account with US equity market-data subscriptions.

Notes
-----
* ``TRADES`` daily bars are split-adjusted but not dividend-adjusted -> ``close``.
  ``ADJUSTED_LAST`` gives split+dividend adjusted bars -> ``adj_close``.
* IB enforces pacing limits on historical requests; :class:`RateLimiter` keeps us
  under them. A full S&P 500 + Nasdaq-100 backfill is ~1,100 requests, i.e. a few hours.
* IB only serves currently listed contracts, so like Yahoo it cannot fix
  survivorship bias on its own.
* ``ib_insync`` is unmaintained; ``ib_async`` is its drop-in successor and is used
  when installed.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import pandas as pd

from quantcore.config import IBKRConfig

from ..schema import conform_raw, empty_raw_frame, to_vendor_symbol
from .base import DataSourceError, PriceSource, RateLimiter

log = logging.getLogger(__name__)


def _import_ib() -> Any:
    try:
        import ib_async as ib_mod  # type: ignore[import-not-found]
    except ImportError:
        try:
            import ib_insync as ib_mod  # type: ignore[import-not-found,no-redef]
        except ImportError as exc:  # pragma: no cover - environment specific
            raise ImportError("Install 'ib_async' (or legacy 'ib_insync') to use the IBKR source") from exc
    return ib_mod


class IBKRSource(PriceSource):
    name = "ibkr"

    def __init__(self, config: IBKRConfig) -> None:
        self.config = config
        self._ib_mod = _import_ib()
        self._ib: Any = None
        self._limiter = RateLimiter(config.max_requests_per_window, config.window_seconds)

    # -- connection -----------------------------------------------------------------
    def _connect(self) -> Any:
        if self._ib is None or not self._ib.isConnected():
            ib = self._ib_mod.IB()
            ib.connect(self.config.host, self.config.port, clientId=self.config.client_id,
                       timeout=self.config.request_timeout, readonly=True)
            self._ib = ib
            log.info("connected to IBKR at %s:%s", self.config.host, self.config.port)
        return self._ib

    def close(self) -> None:
        if self._ib is not None and self._ib.isConnected():
            self._ib.disconnect()
        self._ib = None

    # -- data -----------------------------------------------------------------------
    def _request(self, contract: Any, duration: str, what: str) -> pd.DataFrame:
        self._limiter.acquire()
        bars = self._ib.reqHistoricalData(
            contract,
            endDateTime="",  # ADJUSTED_LAST requires "now" as the end
            durationStr=duration,
            barSizeSetting="1 day",
            whatToShow=what,
            useRTH=True,
            formatDate=1,
            timeout=self.config.request_timeout,
        )
        df = self._ib_mod.util.df(bars)
        if df is None or df.empty:
            return pd.DataFrame()
        return df.set_index("date")

    def fetch_daily(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        ib = self._connect()
        contract = self._ib_mod.Stock(to_vendor_symbol(symbol, "ibkr"), "SMART", "USD")
        try:
            qualified = ib.qualifyContracts(contract)
        except Exception as exc:  # noqa: BLE001
            raise DataSourceError(f"ibkr qualify {symbol}: {exc}") from exc
        if not qualified:
            log.info("ibkr: no contract for %s (delisted or renamed?)", symbol)
            return empty_raw_frame()

        years = max(1, math.ceil((pd.Timestamp.today() - pd.Timestamp(start)).days / 365.25))
        duration = f"{years} Y"
        trades = self._request(contract, duration, "TRADES")
        if trades.empty:
            return empty_raw_frame()
        adjusted = self._request(contract, duration, "ADJUSTED_LAST")

        df = trades[["open", "high", "low", "close", "volume"]].copy()
        df["volume"] = df["volume"].astype("float64") * self.config.volume_multiplier
        df["adj_close"] = adjusted["close"] if not adjusted.empty else float("nan")
        out = conform_raw(df)
        return out.loc[pd.Timestamp(start).normalize(): pd.Timestamp(end).normalize()]

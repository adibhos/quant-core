"""Yahoo Finance via ``yfinance``: free, convenient, good for prototyping.

Caveats worth knowing (and worth saying in an interview):

* Unofficial scrape of Yahoo's endpoints; it can break or throttle without notice.
* No delisted tickers, so a universe built only from Yahoo is survivorship-biased.
* ``Close`` is split-adjusted, ``Adj Close`` is split+dividend adjusted, and Yahoo
  silently revises adjusted history whenever a new dividend goes ex. The pipeline
  detects that on incremental updates and re-downloads the full history.
"""

from __future__ import annotations

import logging

import pandas as pd
import yfinance as yf

from ..schema import conform_raw, empty_raw_frame, to_vendor_symbol
from .base import PriceSource, RateLimiter, with_retries

log = logging.getLogger(__name__)

_RENAME = {
    "Open": "open",
    "High": "high",
    "Low": "low",
    "Close": "close",
    "Adj Close": "adj_close",
    "Volume": "volume",
    "Dividends": "dividend",
    "Stock Splits": "split_ratio",
}


class YahooSource(PriceSource):
    name = "yahoo"

    def __init__(self, max_requests_per_minute: int = 60, attempts: int = 3) -> None:
        self._limiter = RateLimiter(max_requests_per_minute, 60.0)
        self._attempts = attempts

    def fetch_daily(self, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        ticker = to_vendor_symbol(symbol, "yahoo")
        # yfinance treats ``end`` as exclusive.
        end_exclusive = pd.Timestamp(end) + pd.Timedelta(days=1)

        def _call() -> pd.DataFrame:
            self._limiter.acquire()
            return yf.Ticker(ticker).history(
                start=pd.Timestamp(start).strftime("%Y-%m-%d"),
                end=end_exclusive.strftime("%Y-%m-%d"),
                interval="1d",
                auto_adjust=False,  # we want both close and adj_close
                actions=True,
                raise_errors=False,
            )

        df = with_retries(_call, attempts=self._attempts, what=f"yahoo {ticker}")
        if df is None or df.empty:
            log.info("yahoo returned no data for %s", symbol)
            return empty_raw_frame()
        df = df.rename(columns=_RENAME)
        out = conform_raw(df)
        return out.loc[pd.Timestamp(start).normalize(): pd.Timestamp(end).normalize()]

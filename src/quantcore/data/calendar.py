"""Exchange trading calendar helpers.

Aligning every series to the *exchange* calendar (not business days) is what lets
the cleaner tell "the vendor dropped a bar" apart from "the market was closed".
"""

from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

_CALENDAR_START = "1990-01-01"


@lru_cache(maxsize=8)
def _calendar(name: str) -> xcals.ExchangeCalendar:
    return xcals.get_calendar(name, start=_CALENDAR_START)


def trading_sessions(start: str | pd.Timestamp, end: str | pd.Timestamp, calendar: str = "XNYS") -> pd.DatetimeIndex:
    """All sessions in ``[start, end]`` as a tz-naive DatetimeIndex named ``date``."""
    cal = _calendar(calendar)
    start_ts = max(pd.Timestamp(start), cal.first_session)
    end_ts = min(pd.Timestamp(end), cal.last_session)
    if start_ts > end_ts:
        return pd.DatetimeIndex([], name="date")
    sessions = cal.sessions_in_range(start_ts, end_ts)
    return pd.DatetimeIndex(sessions.tz_localize(None) if sessions.tz else sessions, name="date").normalize()


def last_completed_session(calendar: str = "XNYS", now: datetime | None = None) -> pd.Timestamp:
    """Most recent session whose close has passed. Avoids storing a partial intraday 'daily' bar."""
    cal = _calendar(calendar)
    now_utc = pd.Timestamp(now or datetime.now(tz=ZoneInfo("UTC")))
    if now_utc.tz is None:
        now_utc = now_utc.tz_localize("UTC")
    today = now_utc.tz_convert(cal.tz).normalize().tz_localize(None)
    if cal.is_session(today):
        if now_utc >= cal.session_close(today):
            return today
        return pd.Timestamp(cal.previous_session(today))
    return pd.Timestamp(cal.date_to_session(today, direction="previous"))

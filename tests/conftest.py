from __future__ import annotations

import pandas as pd
import pytest

from helpers import make_bars
from quantcore.data.calendar import trading_sessions


@pytest.fixture
def sessions() -> pd.DatetimeIndex:
    return trading_sessions("2022-01-01", "2023-12-31")


@pytest.fixture
def bars(sessions: pd.DatetimeIndex) -> pd.DataFrame:
    return make_bars(sessions)

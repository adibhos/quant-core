"""Shared synthetic-data builders for tests."""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcore.data.calendar import trading_sessions
from quantcore.data.panel import PricePanel
from quantcore.data.schema import conform_raw


def make_bars(sessions: pd.DatetimeIndex, seed: int = 0, start_price: float = 100.0,
              vol: float = 0.01) -> pd.DataFrame:
    """Synthetic, internally consistent daily bars on the given sessions."""
    rng = np.random.default_rng(seed)
    close = start_price * np.exp(np.cumsum(rng.normal(0, vol, len(sessions))))
    open_ = close * np.exp(rng.normal(0, vol / 3, len(sessions)))
    high = np.maximum(open_, close) * (1 + rng.uniform(0, vol, len(sessions)))
    low = np.minimum(open_, close) * (1 - rng.uniform(0, vol, len(sessions)))
    df = pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "adj_close": close * 0.95,
         "volume": rng.integers(1_000_000, 5_000_000, len(sessions)).astype(float)},
        index=sessions,
    )
    return conform_raw(df)


def ou_path(n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    s = np.zeros(n)
    for t in range(1, n):
        s[t] = phi * s[t - 1] + rng.normal(0, sigma)
    return s


def synthetic_pair_panel(seed: int = 5, start: str = "2022-01-03",
                         end: str = "2023-06-30") -> tuple[PricePanel, pd.Series, list[tuple[str, str]]]:
    """Two sectors, each with 3 planted cointegrated pairs and 3 unrelated names, plus SPY."""
    rng = np.random.default_rng(seed)
    dates = trading_sessions(start, end)
    n = len(dates)
    market = np.cumsum(rng.normal(0, 0.01, n))
    logp, planted, sectors = {"SPY": market}, [], {}
    for sector in ("Energy", "Financials"):
        for k in range(3):
            base = market + np.cumsum(rng.normal(0, 0.012, n))
            a, b = f"{sector[:3].upper()}{k}A", f"{sector[:3].upper()}{k}B"
            logp[a] = 4.0 + base
            logp[b] = 3.5 + 0.9 * base + ou_path(n, 0.85, 0.008, rng)
            planted.append(tuple(sorted((a, b))))
            sectors[a] = sectors[b] = sector
        for k in range(3):
            noise = f"{sector[:3].upper()}N{k}"
            logp[noise] = 4.0 + market + np.cumsum(rng.normal(0, 0.015, n))
            sectors[noise] = sector
    adj = pd.DataFrame(np.exp(pd.DataFrame(logp, index=dates)))
    true = pd.DataFrame(True, index=dates, columns=adj.columns)
    panel = PricePanel(adj_close=adj, close=adj, adj_high=adj * 1.01, adj_low=adj * 0.99,
                       log_returns=np.log(adj).diff(), dollar_volume=adj * 1e6, genuine=true,
                       eligible=true, large_move=~true)
    return panel, pd.Series(sectors), planted

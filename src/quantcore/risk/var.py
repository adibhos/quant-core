"""Risk measurement and sizing.

* Sizing: each pair is scaled so its expected daily P&L volatility is a fixed fraction of
  capital (inverse-volatility). A quiet pair and a wild pair then contribute similar risk.
* VaR: the loss exceeded on (1 - confidence) of days, by historical simulation (no normality
  assumption, so fat tails in the data are kept).
* Expected Shortfall (CVaR): the average loss on those worst days. It is preferred over
  VaR because it sees how bad the tail is, not just where it starts.
* Stress tests: historical VaR underestimates the main pairs-trading risk, a spread that
  diverges and never reverts. Replaying known stat-arb crises covers that gap.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

STRESS_WINDOWS: dict[str, tuple[str, str]] = {
    "quant_quake_2007": ("2007-07-30", "2007-08-14"),  # needs data from before 2010 (config.start)
    "flash_crash_2010": ("2010-05-03", "2010-05-10"),
    "aug_2011_downgrade": ("2011-08-01", "2011-08-12"),
    "covid_crash_2020": ("2020-02-20", "2020-03-23"),
    "momentum_crash_2020": ("2020-11-06", "2020-11-13"),  # vaccine-news factor rotation
    "rate_shock_2022": ("2022-01-03", "2022-06-16"),
}


def historical_var(pnl: pd.Series, confidence: float = 0.99) -> float:
    """VaR as a positive loss number (same units as ``pnl``)."""
    x = pnl.dropna()
    return float(-np.quantile(x, 1.0 - confidence)) if len(x) else float("nan")


def expected_shortfall(pnl: pd.Series, confidence: float = 0.99) -> float:
    """Mean loss beyond VaR, as a positive number."""
    x = pnl.dropna()
    if not len(x):
        return float("nan")
    cutoff = np.quantile(x, 1.0 - confidence)
    return float(-x[x <= cutoff].mean())


def portfolio_pnl(pair_returns: pd.DataFrame, notionals: pd.Series) -> pd.Series:
    """Daily $ P&L of holding ``notionals`` in each pair's spread-return series."""
    return pair_returns[notionals.index].mul(notionals, axis=1).sum(axis=1, min_count=1)


def vol_target_notional(spread_daily_vol: float, capital: float, target_daily_vol: float) -> float:
    """Notional per pair so that its daily P&L stdev = target_daily_vol x capital."""
    if not spread_daily_vol or spread_daily_vol <= 0 or np.isnan(spread_daily_vol):
        return 0.0
    return capital * target_daily_vol / spread_daily_vol


def stress_test(pair_returns: pd.DataFrame, notionals: pd.Series,
                windows: dict[str, tuple[str, str]] = STRESS_WINDOWS) -> pd.DataFrame:
    """Cumulative and worst-day $ P&L of today's book replayed through each stress window."""
    pnl = portfolio_pnl(pair_returns, notionals)
    rows = []
    for name, (start, end) in windows.items():
        w = pnl.loc[start:end].dropna()
        rows.append({"scenario": name, "days": len(w),
                     "total_pnl": float(w.sum()) if len(w) else np.nan,
                     "worst_day": float(w.min()) if len(w) else np.nan})
    return pd.DataFrame(rows).set_index("scenario")

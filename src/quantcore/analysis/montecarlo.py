"""Monte Carlo tools for judging a walk-forward result.

A walk-forward backtest gives one path. Two questions every strategy study asks of it:

1. **How lucky was the path?** :func:`bootstrap_paths` resamples the out-of-sample *daily* returns
   in blocks (stationary bootstrap, mean block one month, so autocorrelation and volatility
   clustering survive) and recomputes Sharpe, total return and max drawdown on each simulated
   path. The spread of those numbers is what the single backtest number hides.
2. **Does the strategy's decision beat chance?** Re-run the identical walk-forward with the
   decision randomised (random pairs, shuffled regime labels, ...) many times;
   :func:`permutation_pvalue` is the share of null runs that did at least as well.

Synthetic markets with a planted edge are strategy-specific and live in each strategy package.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# -- 1. bootstrap ---------------------------------------------------------------------------
def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap: blocks of geometric length (mean ``mean_block``), wrapping."""
    if n <= 0:
        return np.empty(0, dtype=int)
    p = 1.0 / max(mean_block, 1.0)
    idx = np.empty(n, dtype=int)
    idx[0] = rng.integers(n)
    new_block = rng.random(n) < p
    starts = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = starts[t] if new_block[t] else (idx[t - 1] + 1) % n
    return idx


def path_stats(returns: np.ndarray) -> dict[str, float]:
    r = np.asarray(returns, dtype=float)
    sd = r.std(ddof=1) if len(r) > 1 else np.nan
    equity = np.cumprod(1.0 + r)
    peak = np.maximum.accumulate(equity)
    return {
        "sharpe": float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd and sd > 0 else 0.0,
        "total_return": float(equity[-1] - 1.0) if len(r) else 0.0,
        "max_drawdown": float((equity / peak - 1.0).min()) if len(r) else 0.0,
    }


def bootstrap_paths(daily_returns: pd.Series, n_paths: int = 5000, mean_block: float = 21.0,
                    seed: int = 0) -> pd.DataFrame:
    """One row of :func:`path_stats` per resampled path of the same length as the input."""
    r = daily_returns.dropna().to_numpy(float)
    rng = np.random.default_rng(seed)
    rows = [path_stats(r[stationary_bootstrap_indices(len(r), mean_block, rng)]) for _ in range(n_paths)]
    return pd.DataFrame(rows)


def summarize_distribution(paths: pd.DataFrame, actual: dict[str, float] | None = None) -> pd.DataFrame:
    """5th / 50th / 95th percentiles per statistic, P(stat > 0) and the actual value."""
    q = paths.quantile([0.05, 0.5, 0.95]).T
    q.columns = ["p05", "median", "p95"]
    q["prob_positive"] = (paths > 0).mean()
    if actual is not None:
        q["actual"] = pd.Series(actual)
    return q


def monthly_folds(daily: pd.DataFrame, formations: pd.DataFrame, lookback_sessions: int) -> pd.DataFrame:
    """The walk-forward as a table of folds: formation window -> test month -> result.

    Fold m forms on the trailing ``lookback_sessions`` ending at the first session of month m
    (i.e. the previous 12 months) and trades from the next session to the end of month m.
    """
    eq = daily["equity"]
    sessions = eq.index
    rows = []
    for f in formations.itertuples():
        as_of = pd.Timestamp(f.as_of)
        month = sessions[(sessions.year == as_of.year) & (sessions.month == as_of.month)]
        if len(month) == 0:
            continue
        pos = sessions.get_loc(month[0])
        start_eq = eq.iloc[pos - 1] if pos > 0 else eq.iloc[0]
        rows.append({
            "test_month": as_of.strftime("%Y-%m"),
            "formation_start": None,  # filled below from the panel calendar when available
            "formation_end": as_of.date(),
            "pairs_selected": int(getattr(f, "selected", 0)),
            "month_return": float(eq.loc[month[-1]] / start_eq - 1.0),
            "avg_positions": float(daily.loc[month, "positions"].mean()) if "positions" in daily else np.nan,
            "costs": float(daily.loc[month, "costs"].sum()) if "costs" in daily else np.nan,
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["formation_start"] = f"{lookback_sessions} sessions before formation_end"
    return out


# -- 2. permutation test --------------------------------------------------------------------
def permutation_pvalue(actual: float, null: np.ndarray | pd.Series) -> float:
    """Share of null outcomes >= actual, with the +1 correction (never exactly 0)."""
    null = np.asarray(null, dtype=float)
    null = null[np.isfinite(null)]
    return float((1 + (null >= actual).sum()) / (1 + len(null)))

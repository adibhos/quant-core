"""Performance statistics for an equity curve and its trades.

Conventions: daily returns from the equity curve; annualised with 252 sessions;
Sharpe and Sortino use a zero risk-free rate (stated, not hidden: with cash earning
~0-5% over the sample, the excess-return Sharpe would be somewhat lower).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SESSIONS_PER_YEAR = 252


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Fractional distance below the running high (0 at a new high, negative below it)."""
    return equity / equity.cummax() - 1.0


def max_drawdown_duration(equity: pd.Series) -> int:
    """Longest run of sessions spent below a previous high."""
    under = (drawdown_series(equity) < 0).to_numpy()
    longest = run = 0
    for u in under:
        run = run + 1 if u else 0
        longest = max(longest, run)
    return longest


def summary(equity: pd.Series, benchmark: pd.Series | None = None, round_trips: pd.DataFrame | None = None,
            daily: pd.DataFrame | None = None) -> dict[str, float]:
    """Headline statistics. Every value is a plain float so the dict serialises to JSON."""
    equity = equity.dropna()
    rets = equity.pct_change().dropna()
    years = len(rets) / SESSIONS_PER_YEAR
    total = equity.iloc[-1] / equity.iloc[0] - 1.0
    vol = rets.std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR)
    downside = rets[rets < 0].std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR)
    cagr = (1.0 + total) ** (1.0 / years) - 1.0 if years > 0 and total > -1 else np.nan
    mdd = drawdown_series(equity).min()
    out: dict[str, float] = {
        "start_equity": float(equity.iloc[0]),
        "end_equity": float(equity.iloc[-1]),
        "years": float(years),
        "total_return": float(total),
        "cagr": float(cagr),
        "ann_volatility": float(vol),
        "sharpe": float(rets.mean() / rets.std(ddof=1) * np.sqrt(SESSIONS_PER_YEAR)) if rets.std() > 0 else np.nan,
        "sortino": float(rets.mean() * SESSIONS_PER_YEAR / downside) if downside > 0 else np.nan,
        "max_drawdown": float(mdd),
        "max_drawdown_sessions": float(max_drawdown_duration(equity)),
        "calmar": float(cagr / -mdd) if mdd < 0 else np.nan,
        "best_day": float(rets.max()),
        "worst_day": float(rets.min()),
        "pct_positive_days": float((rets > 0).mean()),
        "pct_positive_months": float((equity.resample("ME").last().pct_change().dropna() > 0).mean()),
    }
    if benchmark is not None and len(benchmark.dropna()) > 2:
        b = benchmark.reindex(equity.index).ffill().pct_change()
        both = rets.rename("s").to_frame().join(b.rename("b")).dropna()
        if len(both) > 2 and both["b"].var() > 0:
            beta = both["s"].cov(both["b"]) / both["b"].var()
            out["beta_to_benchmark"] = float(beta)
            out["correlation_to_benchmark"] = float(both["s"].corr(both["b"]))
            alpha = (both["s"] - beta * both["b"]).mean() * SESSIONS_PER_YEAR
            out["alpha_annual"] = float(alpha)
        bench = benchmark.reindex(equity.index).ffill().dropna()
        btot = bench.iloc[-1] / bench.iloc[0] - 1.0
        out["benchmark_total_return"] = float(btot)
        out["benchmark_cagr"] = float((1 + btot) ** (1 / years) - 1) if years > 0 else np.nan
        out["benchmark_max_drawdown"] = float(drawdown_series(bench).min())
        br = bench.pct_change().dropna()
        out["benchmark_sharpe"] = float(br.mean() / br.std() * np.sqrt(SESSIONS_PER_YEAR)) if br.std() > 0 else np.nan
    if daily is not None and not daily.empty:
        eq = daily["equity"]
        out["avg_gross_leverage"] = float((daily["gross"] / eq).mean())
        out["avg_net_exposure"] = float((daily["net"] / eq).mean())
        out["avg_positions"] = float(daily["positions"].mean())
        out["total_costs"] = float(daily["costs"].sum())
        out["total_borrow"] = float(daily["borrow"].sum())
        out["total_dividends_net"] = float(daily["dividends"].sum())
        out["costs_pct_of_start_equity"] = float((daily["costs"].sum() + daily["borrow"].sum()) / eq.iloc[0])
        out["sessions_not_normal"] = float((daily["level"] != "NORMAL").sum())
    if round_trips is not None and not round_trips.empty:
        rt = round_trips
        wins, losses = rt.loc[rt["pnl"] > 0, "pnl"], rt.loc[rt["pnl"] <= 0, "pnl"]
        out["round_trips"] = float(len(rt))
        out["trades_per_year"] = float(len(rt) / years) if years > 0 else np.nan
        out["win_rate"] = float((rt["pnl"] > 0).mean())
        out["avg_win"] = float(wins.mean()) if len(wins) else 0.0
        out["avg_loss"] = float(losses.mean()) if len(losses) else 0.0
        out["profit_factor"] = float(wins.sum() / -losses.sum()) if losses.sum() < 0 else np.nan
        out["avg_holding_sessions"] = float(rt["sessions"].mean())
        out["median_return_on_gross"] = float(rt["return_on_gross"].median())
    return out


def annual_returns(equity: pd.Series, benchmark: pd.Series | None = None) -> pd.DataFrame:
    """Calendar-year returns of the strategy (and benchmark)."""
    yearly = equity.resample("YE").last()
    first = pd.Series([equity.iloc[0]], index=[equity.index[0] - pd.Timedelta(days=1)])
    out = pd.DataFrame({"strategy": pd.concat([first, yearly]).pct_change().dropna()})
    if benchmark is not None and len(benchmark.dropna()):
        b = benchmark.reindex(equity.index).ffill()
        by = b.resample("YE").last()
        bfirst = pd.Series([b.iloc[0]], index=first.index)
        out["benchmark"] = pd.concat([bfirst, by]).pct_change().dropna()
    out.index = out.index.year
    out.index.name = "year"
    return out


def exit_breakdown(round_trips: pd.DataFrame) -> pd.DataFrame:
    """Count, win rate and P&L by how positions were closed (exit, stop, time stop, risk close, ...)."""
    if round_trips.empty:
        return pd.DataFrame(columns=["trades", "win_rate", "total_pnl", "avg_pnl"])
    g = round_trips.groupby("exit_event")["pnl"]
    return pd.DataFrame({"trades": g.size(), "win_rate": g.apply(lambda x: (x > 0).mean()),
                         "total_pnl": g.sum(), "avg_pnl": g.mean()}).sort_values("trades", ascending=False)

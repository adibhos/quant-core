"""Write a backtest's results to a folder: CSV tables, metrics JSON, charts and a Markdown summary."""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path

import numpy as np

from quantcore.analysis.performance import annual_returns, drawdown_series, exit_breakdown, summary
from quantcore.config import PipelineConfig

from .backtest import BacktestResult

log = logging.getLogger(__name__)


def _git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _plots(result: BacktestResult, out: Path, label: str = "Strategy") -> list[str]:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        log.warning("matplotlib not installed: skipping charts (pip install -e \".[plot]\")")
        return []
    eq = result.equity
    made = []

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    ax1.plot(eq.index, eq / eq.iloc[0], label=f"{label} (net of costs)", color="#1f4e79", lw=1.4)
    if len(result.benchmark):
        b = result.benchmark.reindex(eq.index).ffill()
        ax1.plot(b.index, b / b.dropna().iloc[0], label="SPY buy & hold (total return)", color="#999999", lw=1.0)
    ax1.set_ylabel("Growth of $1")
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(alpha=0.3)
    ax1.set_title(f"Walk-forward backtest: {label}")
    dd = drawdown_series(eq) * 100
    ax2.fill_between(dd.index, dd, 0, color="#c0392b", alpha=0.5, lw=0)
    ax2.set_ylabel("Drawdown %")
    ax2.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "equity_curve.png", dpi=130)
    plt.close(fig)
    made.append("equity_curve.png")

    d = result.daily
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(d.index, d["gross"] / d["equity"], label="Gross leverage", color="#1f4e79", lw=1.0)
    ax.plot(d.index, d["net"] / d["equity"], label="Net exposure", color="#e67e22", lw=1.0)
    ax.axhline(0, color="black", lw=0.5)
    ax.set_ylabel("x equity")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.3)
    ax.set_title("Exposure: gross vs. net (dollar neutrality)")
    fig.tight_layout()
    fig.savefig(out / "exposure.png", dpi=130)
    plt.close(fig)
    made.append("exposure.png")

    if not result.round_trips.empty:
        fig, ax = plt.subplots(figsize=(10, 3.2))
        r = result.round_trips["return_on_gross"].dropna() * 100
        ax.hist(r.clip(r.quantile(0.01), r.quantile(0.99)), bins=60, color="#1f4e79", alpha=0.8)
        ax.axvline(0, color="black", lw=0.7)
        ax.set_xlabel("Round-trip P&L, % of gross position (net of costs)")
        ax.set_ylabel("Trades")
        ax.set_title("Distribution of trade outcomes")
        fig.tight_layout()
        fig.savefig(out / "trade_returns.png", dpi=130)
        plt.close(fig)
        made.append("trade_returns.png")
    return made


def _fmt(v: float, pct: bool) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    return f"{v:.2%}" if pct else f"{v:,.2f}"


def write_report(result: BacktestResult, cfg: PipelineConfig, out: Path, notes: list[str] | None = None,
                 label: str = "Strategy") -> dict:
    out.mkdir(parents=True, exist_ok=True)
    metrics = summary(result.equity, result.benchmark, result.round_trips, result.daily)
    result.daily.to_csv(out / "daily.csv")
    result.fills.to_csv(out / "fills.csv", index=False)
    result.round_trips.to_csv(out / "round_trips.csv", index=False)
    result.risk_events.to_csv(out / "risk_events.csv", index=False)
    result.formations.to_csv(out / "formations.csv", index=False)
    yearly = annual_returns(result.equity, result.benchmark if len(result.benchmark) else None)
    yearly.to_csv(out / "annual_returns.csv")
    exits = exit_breakdown(result.round_trips)
    exits.to_csv(out / "exits.csv")
    meta = {"commit": _git_commit(), "start": str(result.equity.index[0].date()),
            "end": str(result.equity.index[-1].date()), "fill": cfg.backtest.fill,
            "notes": notes or []}
    (out / "metrics.json").write_text(json.dumps({"meta": meta, "metrics": metrics}, indent=2, default=float),
                                      encoding="utf-8")
    charts = _plots(result, out, label)

    pct = {"total_return", "cagr", "ann_volatility", "max_drawdown", "best_day", "worst_day", "pct_positive_days",
           "pct_positive_months", "alpha_annual", "benchmark_total_return", "benchmark_cagr",
           "benchmark_max_drawdown", "avg_net_exposure", "costs_pct_of_start_equity", "win_rate",
           "median_return_on_gross", "correlation_to_benchmark"}
    lines = [f"# Backtest {meta['start']} to {meta['end']}", "",
             f"Commit `{meta['commit']}`, fills at **{cfg.backtest.fill.replace('_', ' ')}**, "
             f"starting capital ${result.capital:,.0f}.", ""]
    for n in meta["notes"]:
        lines.append(f"> {n}")
    lines += ["", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {_fmt(v, k in pct)} |" for k, v in metrics.items()]
    lines += ["", "## Calendar-year returns", "", (yearly * 100).round(2).to_markdown()
              if hasattr(yearly, "to_markdown") and _has_tabulate() else (yearly * 100).round(2).to_string()]
    lines += ["", "## How positions were closed", "", exits.round(3).to_string()]
    for c in charts:
        lines += ["", f"![{c}]({c})"]
    (out / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return metrics


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
    except ImportError:
        return False
    return True

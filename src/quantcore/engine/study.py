"""Run many walk-forward backtests in parallel for research studies.

A :class:`Job` is one complete backtest: a config, a strategy factory and optional hooks. The
studies every strategy needs (Monte Carlo nulls, parameter sensitivity, synthetic markets) are
lists of jobs that differ only in their inputs, so they all go through :func:`run_jobs`.

Everything in a job crosses a process boundary, so factories and hooks must be picklable:
top-level classes or functions, or :func:`functools.partial` of them (not lambdas).
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field

import pandas as pd

from quantcore.analysis.performance import summary
from quantcore.config import PipelineConfig
from quantcore.data.panel import PricePanel, load_panel
from quantcore.data.store import DataStore
from quantcore.data.universe import all_symbols
from quantcore.strategies.base import Strategy

from .backtest import Backtester, BacktestResult, with_backtest

log = logging.getLogger(__name__)
HOLDOUT_START = pd.Timestamp("2020-01-01")    # default development / holdout split (D-20)
KEEP = ["total_return", "cagr", "ann_volatility", "sharpe", "max_drawdown", "round_trips", "win_rate",
        "avg_gross_leverage", "total_costs"]

_PANELS: dict[tuple, tuple[PricePanel, pd.Series]] = {}


def load_inputs(cfg: PipelineConfig) -> tuple[PricePanel, pd.Series]:
    """Panel + groups for the configured universe, memoised per process.

    With ``backtest.indices`` set, only names that were ever in those indices (plus
    ``extra_symbols``) are loaded and eligibility is point-in-time membership. With
    ``backtest.indices = ()`` the universe is exactly ``extra_symbols`` (ETF strategies).
    """
    key = (str(cfg.store_root), tuple(cfg.backtest.indices), tuple(cfg.extra_symbols), cfg.filters,
           cfg.backtest.group_by)
    if key not in _PANELS:
        store = DataStore(cfg.store_root)
        indices = tuple(cfg.backtest.indices)
        intervals = store.read_reference("universe_intervals") if indices else None
        wanted = set(cfg.extra_symbols)
        if indices:
            wanted |= set(all_symbols(intervals, indices))
        symbols = [s for s in store.list_symbols("clean") if s in wanted]
        panel = load_panel(store, symbols, cfg.filters, intervals=intervals, indices=indices or None)
        groups = pd.Series(dtype=object)
        master = store.read_reference("security_master")
        if master is not None and len(master) and cfg.backtest.group_by in master:
            groups = master.drop_duplicates("symbol").set_index("symbol")[cfg.backtest.group_by]
        _PANELS[key] = (panel, groups)
    return _PANELS[key]


def month_starts(sessions: pd.DatetimeIndex, start, end) -> list[pd.Timestamp]:
    """First session of every month in [start, end]: the usual walk-forward re-fit dates."""
    s = sessions[(sessions >= pd.Timestamp(start)) & (sessions <= pd.Timestamp(end))]
    months = pd.Series(s, index=s).groupby([s.year, s.month]).first()
    return list(months)


formation_dates = month_starts   # the pairs studies' name for it


def _quiet() -> None:
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger().setLevel(logging.WARNING)


@dataclass
class Job:
    name: str
    cfg: PipelineConfig
    factory: Callable[[PipelineConfig], Strategy]
    seed: int = 0
    tags: dict = field(default_factory=dict)      # carried through to the result row
    keep_daily: bool = False                      # also return daily, formations and round trips
    # Simulated market instead of the store: seed -> (panel, groups, extras). The backtest starts
    # ``warmup`` sessions in, so the strategy has history to fit on.
    market: Callable[[int], tuple[PricePanel, pd.Series, dict]] | None = None
    warmup: int = 260
    setup: Callable[[Job], None] | None = None    # runs in the worker first (e.g. point a cache)
    # (result, extras from ``market``) -> extra result columns
    extra_metrics: Callable[[BacktestResult, dict], dict] | None = None
    holdout_start: pd.Timestamp = HOLDOUT_START


def period_metrics(r: BacktestResult, start=None, end=None) -> dict[str, float]:
    daily = r.daily.loc[slice(start, end)]
    if len(daily) < 3:
        return dict.fromkeys(KEEP, float("nan"))
    rt = r.round_trips
    if len(rt):
        lo = pd.Timestamp(start) if start is not None else rt["closed"].min()
        hi = pd.Timestamp(end) if end is not None else rt["closed"].max()
        rt = rt[(rt["closed"] >= lo) & (rt["closed"] <= hi)]
    m = summary(daily["equity"], None, rt, daily)
    return {k: m.get(k, float("nan")) for k in KEEP}


def run_job(job: Job) -> dict:
    """One backtest -> one result row: ``full_*``, ``dev_*`` and ``holdout_*`` metrics plus tags."""
    _quiet()
    if job.setup is not None:
        job.setup(job)
    extras: dict = {}
    if job.market is not None:
        panel, groups, extras = job.market(job.seed)
        cfg = with_backtest(job.cfg, start=str(panel.close.index[job.warmup].date()), end=None)
        cfg = with_backtest(cfg, benchmark="none")
        periods = {"full": (None, None)}
    else:
        cfg = job.cfg
        panel, groups = load_inputs(cfg)
        h = pd.Timestamp(job.holdout_start)
        periods = {"full": (None, None), "dev": (None, h - pd.Timedelta(days=1)), "holdout": (h, None)}
    r = Backtester(cfg, panel, groups, strategy_factory=job.factory).run()
    row: dict = {"name": job.name, "seed": job.seed, **job.tags}
    for p, (a, b) in periods.items():
        for k, v in period_metrics(r, a, b).items():
            row[f"{p}_{k}"] = v
    if job.extra_metrics is not None:
        row.update(job.extra_metrics(r, extras))
    if job.keep_daily:
        row["_daily"] = r.daily
        row["_formations"] = r.formations
        row["_round_trips"] = r.round_trips
    return row


def run_jobs(jobs_list: list, jobs: int, runner: Callable[[object], dict] = run_job) -> list[dict]:
    """Run every job (in parallel when ``jobs > 1``); ``runner`` lets a strategy package wrap its own job type."""
    if jobs <= 1:
        return [runner(j) for j in jobs_list]
    with ProcessPoolExecutor(max_workers=jobs) as ex:
        return list(ex.map(runner, jobs_list))


def default_jobs() -> int:
    return max(1, (os.cpu_count() or 2) - 2)

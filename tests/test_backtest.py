"""Backtester accounting, timing, dividends, limit orders, metrics and the study runner.

The core is tested with tiny strategies defined here, never with a real strategy package.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial

import numpy as np
import pandas as pd
import pytest

from helpers import synthetic_pair_panel
from quantcore.analysis.montecarlo import bootstrap_paths, path_stats, permutation_pvalue, stationary_bootstrap_indices
from quantcore.analysis.performance import annual_returns, drawdown_series, max_drawdown_duration, summary
from quantcore.config import PipelineConfig, load_config
from quantcore.data.universe import snapshots_from_date_added, snapshots_to_intervals
from quantcore.engine.backtest import Backtester, with_backtest
from quantcore.engine.report import write_report
from quantcore.engine.study import Job, month_starts, run_job, run_jobs
from quantcore.strategies.base import PositionTarget, Strategy, StrategyOutput

BASE, GROUPS, PLANTED = synthetic_pair_panel(seed=5, end="2023-09-29")
OPEN = BASE.close * np.exp(np.random.default_rng(1).normal(0, 0.002, BASE.close.shape))
PANEL = replace(BASE, open=OPEN, dividend=BASE.close * 0.0)
DATES = PANEL.close.index
A, B = PLANTED[0]
CFG = with_backtest(PipelineConfig(), start=str(DATES[270].date()))


class Hold(Strategy):
    """Buys a fixed book on the first bar and holds it."""

    name = "hold"

    def __init__(self, cfg=None, legs=None, reason="enter"):
        self.legs, self.reason, self.sent = legs or {A: 100.0, B: -100.0}, reason, False

    def on_bar(self, snapshot, book):
        if self.sent:
            return StrategyOutput(snapshot.as_of, [])
        self.sent = True
        return StrategyOutput(snapshot.as_of, [PositionTarget("P", dict(self.legs), self.reason)])

    def on_risk(self, closed, rejected):
        pass


class Flip(Strategy):
    """Long A on even weeks, flat on odd weeks: trades often, for accounting checks."""

    name = "flip"

    def __init__(self, cfg=None):
        pass

    def on_bar(self, snapshot, book):
        week = snapshot.as_of.isocalendar().week
        shares = 100.0 if week % 2 == 0 else 0.0
        return StrategyOutput(snapshot.as_of, [PositionTarget("A", {A: shares}, "flip")])

    def on_risk(self, closed, rejected):
        pass

    def formation_log(self):
        return pd.DataFrame({"as_of": [DATES[0]], "fitted": [1]})


def run(cfg=CFG, panel=PANEL, factory=Flip, end=None):
    return Backtester(cfg, panel, GROUPS, strategy_factory=factory).run(end=end)


@pytest.fixture(scope="module")
def result():
    return run()


# -- accounting and timing ------------------------------------------------------------------------
def test_pnl_adds_up(result):
    eq = result.daily["equity"]
    closed = result.round_trips["pnl"].sum()
    open_pnl = result.open_positions["pnl"].sum() if len(result.open_positions) else 0.0
    assert eq.iloc[-1] - CFG.backtest.capital == pytest.approx(closed + open_pnl, abs=1e-6)


def test_orders_fill_at_the_next_open_never_the_same_close(result):
    for row in result.fills.head(30).itertuples():
        assert row.date > row.decided
        assert row.price == pytest.approx(PANEL.open.at[row.date, row.symbol])
        assert row.kind == "market"


def test_next_close_mode_fills_at_close():
    r = run(with_backtest(CFG, fill="next_close"), end=DATES[340])
    for row in r.fills.head(20).itertuples():
        assert row.price == pytest.approx(PANEL.close.at[row.date, row.symbol])


def test_strategy_formation_log_is_reported(result):
    assert list(result.formations.columns) == ["as_of", "fitted"]


def test_dividends_paid_on_shorts_received_on_longs_and_borrow_charged():
    div = PANEL.dividend.copy()
    ex = DATES[275]
    div.loc[ex, A], div.loc[ex, B] = 1.0, 2.0
    r = run(panel=replace(PANEL, dividend=div), factory=Hold, end=DATES[280])
    assert r.daily.at[ex, "dividends"] == pytest.approx(100 * 1.0 - 100 * 2.0)
    assert r.daily["borrow"].iloc[2:].gt(0).all()


def test_cash_earns_interest_act_360_at_the_previous_sessions_rate(tmp_path):
    end = DATES[300]
    flat = run(with_backtest(CFG, cash_rate_annual=0.0), factory=Hold, end=end)
    assert flat.daily["interest"].eq(0).all()
    const = run(with_backtest(CFG, cash_rate_annual=0.05), factory=Hold, end=end)
    d = const.daily
    nights = d.index.to_series().diff().dt.days
    assert (d["cash"] > 0).all()
    # interest is booked before today's fills, so it accrues on yesterday's closing cash
    approx = (d["cash"].shift(1) * 0.05 * nights / 360.0).iloc[1:]
    assert d["interest"].iloc[1:].to_numpy() == pytest.approx(approx.to_numpy(), rel=1e-9)
    gain = (const.daily["equity"] - flat.daily["equity"]).iloc[-1]
    assert gain == pytest.approx(const.daily["interest"].sum(), rel=0.01)

    # a FRED-style file: "." is missing, rates in percent, carried forward (never back)
    csv = tmp_path / "rate.csv"
    days = DATES[250:301]
    vals = ["2.0"] * 30 + ["."] + ["4.0"] * 20
    csv.write_text("observation_date,DTB3\n" + "\n".join(f"{t.date()},{v}" for t, v in zip(days, vals, strict=True)))
    r = run(with_backtest(CFG, cash_rate_file=str(csv), cash_rate_annual=9.0), factory=Hold, end=end)
    i = r.daily["interest"]
    nights = r.daily.index.to_series().diff().dt.days
    implied = (i / (r.daily["cash"].shift(1) * nights / 360.0)).iloc[1:]
    assert set(implied.round(6)) <= {0.02, 0.04}
    with pytest.raises(ValueError, match="does not cover"):
        run(with_backtest(CFG, cash_rate_file=str(csv), start=str(DATES[240].date())), factory=Hold, end=end)


def test_order_without_a_price_is_retried_then_dropped():
    gone = PANEL.open.copy(), PANEL.close.copy()
    for frame in gone:
        frame.loc[DATES[271]:, B] = np.nan
    r = run(with_backtest(CFG, max_fill_delay=3), replace(PANEL, open=gone[0], close=gone[1]), Hold, DATES[285])
    assert set(r.fills["symbol"]) == {A}
    assert (r.risk_events["kind"] == "unfilled").sum() == 1


# -- limit orders ----------------------------------------------------------------------------------
def _flat_day_panel(day, open_, low, high, close=100.0):
    """PANEL with A's prices pinned around ``day`` so limit outcomes are known exactly."""
    p = {k: getattr(PANEL, k).copy() for k in ("adj_close", "close", "open", "adj_low", "adj_high")}
    for k in p:
        p[k][A] = close
    p["open"].loc[day, A], p["adj_low"].loc[day, A], p["adj_high"].loc[day, A] = open_, low, high
    return replace(PANEL, **p)


LIMIT = with_backtest(CFG, fill="limit", limit_through_bps=2.0)
D0, D1 = DATES[270], DATES[271]      # signal on D0 at a close of 100, first chance to fill on D1


def _hold_long(cfg=None):
    return Hold(cfg, {A: 100.0})


def test_limit_fills_passively_only_when_the_low_trades_through():
    r = run(LIMIT, _flat_day_panel(D1, 100.5, 99.9, 101.0), _hold_long, DATES[275])
    f = r.fills.iloc[0]
    assert f.date == D1 and f.price == pytest.approx(100.0) and f.kind == "limit_passive"
    from quantcore.engine.costs import commission
    assert f.cost == pytest.approx(commission(100.0, 100.0, CFG.costs))      # no spread, no slippage


def test_touching_the_limit_is_not_a_fill_and_the_order_is_repriced():
    # D1 low 99.99 only touches the 100 limit (needs < 99.98); later days sit at 100 (no trade-through)
    r = run(LIMIT, _flat_day_panel(D1, 100.5, 99.99, 101.0), _hold_long, DATES[290])
    f = r.fills.iloc[0]
    assert f.date > D1
    assert f.kind in ("limit_marketable", "limit_passive", "market")


def test_open_through_the_limit_is_a_marketable_fill_at_the_open():
    r = run(LIMIT, _flat_day_panel(D1, 99.0, 98.5, 100.2), _hold_long, DATES[275])
    f = r.fills.iloc[0]
    assert f.date == D1 and f.price == pytest.approx(99.0) and f.kind == "limit_marketable"


def test_unfilled_limit_goes_to_market_or_is_cancelled_after_max_reprices():
    # prices pinned at 100 with no range: a limit at 100 never trades through; step 0 keeps it there
    p = {k: getattr(PANEL, k).copy() for k in ("adj_close", "close", "open", "adj_low", "adj_high")}
    for k in p:
        p[k][A] = 100.0
    p["open"][A] = 100.01                 # open always just above a buy limit at 100
    panel = replace(PANEL, **p)
    cfg = with_backtest(LIMIT, limit_step_bps=0.0, limit_max_reprices=2)
    r = run(cfg, panel, _hold_long, DATES[285])
    f = r.fills.iloc[0]
    assert f.kind == "market" and f.date == DATES[274]    # D1, D2 reprice, D3 expires -> market on D4
    r = run(with_backtest(cfg, limit_on_expiry="cancel"), panel, _hold_long, DATES[285])
    assert r.fills.empty and (r.risk_events["kind"] == "limit_cancelled").sum() == 1


def test_risk_exits_never_wait_on_a_limit():
    r = run(LIMIT, PANEL, partial(Hold, legs={A: 100.0}, reason="stop"), DATES[275])
    assert r.fills.iloc[0].kind == "market"


# -- reporting, metrics, config ---------------------------------------------------------------------
def test_report_writes_all_outputs(result, tmp_path):
    m = write_report(result, CFG, tmp_path)
    for f in ("daily.csv", "fills.csv", "round_trips.csv", "metrics.json", "summary.md", "annual_returns.csv"):
        assert (tmp_path / f).exists()
    assert m["round_trips"] == len(result.round_trips)


def test_performance_metrics_on_known_series():
    idx = pd.bdate_range("2020-01-01", periods=253)
    eq = pd.Series(100 * 1.001 ** np.arange(253), index=idx)
    m = summary(eq)
    assert m["total_return"] == pytest.approx(1.001 ** 252 - 1)
    assert m["max_drawdown"] == 0 and m["pct_positive_days"] == 1
    dd = pd.Series([100, 120, 90, 95, 130, 117], index=pd.bdate_range("2020-01-01", periods=6), dtype=float)
    assert drawdown_series(dd).min() == pytest.approx(-0.25)
    assert max_drawdown_duration(dd) == 2
    yr = annual_returns(pd.Series([100.0, 110.0, 121.0], index=pd.to_datetime(["2020-01-02", "2020-12-31",
                                                                              "2021-12-31"])))
    assert yr["strategy"].round(6).tolist() == [0.1, 0.1]


def test_benchmark_beta_of_a_levered_copy_is_the_leverage():
    idx = pd.bdate_range("2020-01-01", periods=300)
    r = np.random.default_rng(0).normal(0, 0.01, 300)
    bench = pd.Series(100 * np.cumprod(1 + r), index=idx)
    strat = pd.Series(100 * np.cumprod(1 + 0.5 * r), index=idx)
    assert summary(strat, bench)["beta_to_benchmark"] == pytest.approx(0.5)


def test_members_become_eligible_only_from_their_date_added():
    cons = pd.DataFrame({"symbol": ["OLD", "NEW", "UNK"], "index": "sp500",
                         "date_added": pd.to_datetime(["1990-01-01", "2015-06-01", None])})
    snaps = snapshots_from_date_added(cons, "2010-01-01", "2026-01-01")
    iv = snapshots_to_intervals(snaps).set_index("symbol")
    assert iv.at["OLD", "start"] == pd.Timestamp("2010-01-01")
    assert iv.at["NEW", "start"] == pd.Timestamp("2015-06-01")
    assert iv["end"].isna().all()


@dataclass(frozen=True)
class ExtraSection:
    knob: float = 1.0


@dataclass(frozen=True)
class StrategyConfig(PipelineConfig):
    extra: ExtraSection = ExtraSection()


def test_strategies_extend_the_config_with_their_own_sections(tmp_path):
    f = tmp_path / "c.yaml"
    f.write_text("extra:\n  knob: 2.5\ncosts:\n  spread_model: liquidity\nbacktest:\n  indices: []\n")
    cfg = load_config(f, cls=StrategyConfig)
    assert isinstance(cfg, StrategyConfig) and cfg.extra.knob == 2.5
    assert cfg.costs.spread_model == "liquidity" and cfg.backtest.indices == ()
    with pytest.raises(ValueError):
        replace(cfg.costs, spread_model="bogus")


# -- Monte Carlo and the study runner ---------------------------------------------------------------
def test_stationary_bootstrap_keeps_blocks_and_length():
    idx = stationary_bootstrap_indices(1000, 20, np.random.default_rng(0))
    assert len(idx) == 1000 and idx.min() >= 0 and idx.max() < 1000
    assert 0.9 < np.mean(np.diff(idx) % 1000 == 1) < 0.99


def test_bootstrap_of_a_positive_drift_is_mostly_positive():
    rets = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 2000))
    assert (bootstrap_paths(rets, n_paths=300, seed=2)["sharpe"] > 0).mean() > 0.95
    assert path_stats(np.array([0.1, -0.5, 0.2]))["max_drawdown"] == pytest.approx(-0.5)


def test_permutation_pvalue():
    assert permutation_pvalue(1000, np.arange(99)) == pytest.approx(1 / 100)
    assert permutation_pvalue(-1, np.arange(99)) == pytest.approx(1.0)


def _market(seed):
    return PANEL, GROUPS, {"seed": seed}


def _extra(result, extras):
    return {"echo_seed": extras["seed"], "fills": len(result.fills)}


def test_study_jobs_run_on_a_simulated_market_with_hooks():
    jobs = [Job(f"j{s}", PipelineConfig(), Flip, seed=s, market=_market, warmup=270, extra_metrics=_extra,
                tags={"k": s}) for s in (1, 2)]
    rows = run_jobs(jobs, 1)        # (test-module functions cannot cross a process boundary)
    assert [r["echo_seed"] for r in rows] == [1, 2] and rows[0]["full_round_trips"] > 0
    assert run_job(jobs[0])["full_sharpe"] == pytest.approx(rows[0]["full_sharpe"])


def test_month_starts():
    m = month_starts(DATES, DATES[0], DATES[-1])
    assert all(d.month != p.month for d, p in zip(m[1:], m[:-1], strict=False)) and m[0] == DATES[0]

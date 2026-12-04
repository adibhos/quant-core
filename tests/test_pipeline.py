"""End-to-end tests of ingest -> clean -> panel against an in-memory fake vendor."""

from __future__ import annotations

import pandas as pd
import pytest

from helpers import make_bars
from quantcore.config import FilterConfig, PipelineConfig
from quantcore.data import pipeline
from quantcore.data.calendar import trading_sessions
from quantcore.data.panel import compute_eligibility, load_panel
from quantcore.data.schema import empty_raw_frame
from quantcore.data.sources.base import DataSourceError, PriceSource, RateLimiter
from quantcore.data.store import DataStore

SESSIONS = trading_sessions("2021-01-01", "2023-12-29")


class FakeSource(PriceSource):
    name = "fake"

    def __init__(self, data: dict[str, pd.DataFrame], fail: set[str] = frozenset()):
        self.data = data
        self.fail = fail
        self.calls: list[tuple[str, pd.Timestamp, pd.Timestamp]] = []

    def fetch_daily(self, symbol, start, end):
        self.calls.append((symbol, start, end))
        if symbol in self.fail:
            raise DataSourceError("boom")
        df = self.data.get(symbol)
        return empty_raw_frame() if df is None else df.loc[start:end]


@pytest.fixture
def cfg(tmp_path) -> PipelineConfig:
    return PipelineConfig(store_root=tmp_path, start="2021-01-01", end="2023-12-29",
                          filters=FilterConfig(min_median_dollar_volume=1e6, min_history_sessions=60))


def test_ingest_create_update_and_revision(cfg):
    store = DataStore(cfg.store_root)
    full = make_bars(SESSIONS, seed=3)
    src = FakeSource({"AAA": full.loc[:"2023-06-30"]})
    end = pd.Timestamp(cfg.end)
    start = pd.Timestamp(cfg.start)

    assert pipeline.ingest_symbol(store, src, "AAA", start, end).status == "created"
    assert pipeline.ingest_symbol(store, src, "AAA", start, pd.Timestamp("2023-06-30")).status == "unchanged"

    src.data["AAA"] = full  # new bars arrive
    res = pipeline.ingest_symbol(store, src, "AAA", start, end)
    assert res.status == "updated"
    pd.testing.assert_frame_equal(store.read_raw("fake", "AAA"), full, check_freq=False)
    assert src.calls[-1][1] > start  # incremental: did not re-download everything

    revised = full.copy()
    revised["adj_close"] *= 0.98  # vendor re-adjusted history for a new dividend
    src.data["AAA"] = pd.concat([revised, make_bars(trading_sessions("2024-01-02", "2024-01-31"), seed=4)])
    res = pipeline.ingest_symbol(store, src, "AAA", start, pd.Timestamp("2024-01-31"))
    assert res.status == "reloaded"
    assert store.read_raw("fake", "AAA")["adj_close"].iloc[0] == pytest.approx(revised["adj_close"].iloc[0])


def test_ingest_records_failures_and_empty(cfg):
    store = DataStore(cfg.store_root)
    src = FakeSource({"GOOD": make_bars(SESSIONS), "GONE": make_bars(SESSIONS).iloc[0:0]}, fail={"BAD"})
    report = pipeline.ingest(store, src, ["GOOD", "GONE", "BAD"], cfg).set_index("symbol")
    assert report.loc["GOOD", "status"] == "created"
    assert report.loc["GONE", "status"] == "empty"
    assert report.loc["BAD", "status"] == "failed"
    manifest = store.read_manifest().set_index("symbol")
    assert manifest.loc["BAD", "status"] == "failed"


def test_clean_and_panel_end_to_end(cfg):
    store = DataStore(cfg.store_root)
    data = {s: make_bars(SESSIONS, seed=i, start_price=50 + 10 * i) for i, s in enumerate(["AAA", "BBB", "BRK.B"])}
    late = make_bars(SESSIONS[300:], seed=9)  # IPO'd later
    data["NEW"] = late
    pipeline.ingest(store, FakeSource(data), list(data), cfg)
    qc = pipeline.clean(store, "fake", None, cfg)
    assert qc["passed"].all()
    assert set(store.list_symbols("clean")) == set(data)

    panel = load_panel(store, list(data), cfg.filters)
    assert panel.adj_close.shape == (len(SESSIONS), 4)
    assert panel.adj_close.loc[: SESSIONS[299], "NEW"].isna().all()
    # NEW becomes eligible only after min_history_sessions genuine bars (+1 day lag)
    first_ok = panel.eligible["NEW"].idxmax()
    assert first_ok == SESSIONS[300 + cfg.filters.min_history_sessions]


def test_eligibility_has_no_lookahead():
    dates = pd.bdate_range("2022-01-03", periods=100)
    close = pd.DataFrame({"X": 10.0}, index=dates)
    dv = pd.DataFrame({"X": 5e7}, index=dates)
    genuine = pd.DataFrame({"X": True}, index=dates)
    filters = FilterConfig(min_history_sessions=10, liquidity_window=10)
    base = compute_eligibility(close, dv, genuine, filters)
    crashed = close.copy()
    crashed.iloc[50:] = 1.0  # falls below min_price on day 50
    after = compute_eligibility(crashed, dv, genuine, filters)
    pd.testing.assert_frame_equal(base.iloc[:51], after.iloc[:51])  # day 50 decided on day-49 data
    assert not after["X"].iloc[51]


def test_rate_limiter_waits_when_window_full():
    t = [0.0]
    slept: list[float] = []

    def sleep(s: float) -> None:
        slept.append(s)
        t[0] += s

    rl = RateLimiter(2, 10.0, clock=lambda: t[0], sleep=sleep)
    rl.acquire()
    rl.acquire()
    rl.acquire()
    assert slept == [10.0]

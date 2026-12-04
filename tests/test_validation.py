"""Post-clean validation, the repair ladder, quarantine, and genuine-only statistics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from helpers import make_bars
from quantcore.config import CleaningConfig, FilterConfig, PipelineConfig
from quantcore.data import pipeline
from quantcore.data.calendar import trading_sessions
from quantcore.data.cleaning import clean_daily_bars
from quantcore.data.panel import load_panel
from quantcore.data.store import DataStore
from quantcore.data.validation import DataValidationError, assert_valid, validate_clean

CFG = CleaningConfig()
PCFG = PipelineConfig(start="2022-01-01", end="2023-12-31")


def _rules(df, sessions):
    return {v.rule for v in validate_clean(df, sessions, CFG)}


def _with_dividends(bars: pd.DataFrame) -> pd.DataFrame:
    """Bars with quarterly dividends and a vendor-style adjusted close."""
    df = bars.copy()
    df["dividend"] = 0.0
    df.loc[df.index[60::63], "dividend"] = 0.5
    prev = df["close"].shift(1)
    step = pd.Series(1.0, index=df.index)
    ex = df["dividend"] > 0
    step[ex] = 1 - df.loc[ex, "dividend"] / prev[ex]
    df["adj_close"] = df["close"] * step[::-1].cumprod()[::-1].shift(-1).fillna(1.0)
    return df


# -- validator ---------------------------------------------------------------------------------
def test_clean_output_passes_every_rule(bars, sessions):
    clean, _ = clean_daily_bars(_with_dividends(bars), sessions, CFG)
    assert validate_clean(clean, sessions, CFG) == []
    assert_valid(clean, sessions, CFG)  # does not raise


@pytest.mark.parametrize("corrupt, rule", [
    (lambda d: d.drop(d.index[10]), "V01 index"),
    (lambda d: d.astype({"volume": "int64"}), "V02 schema"),
    (lambda d: d.assign(volume=d["volume"].where(d.index != d.index[5], -1.0)), "V03 values"),
    (lambda d: d.assign(high=d["high"].where(d.index != d.index[7], d["low"] * 0.5)), "V04 OHLC"),
    (lambda d: d.assign(adj_close=d["adj_close"].where(d.index != d.index[9])), "V05 gaps"),
    (lambda d: d.assign(flag_filled=d["flag_filled"] | (d.index == d.index[12])), "V06 fills"),
    (lambda d: d.assign(log_return=d["log_return"] * 1.01), "V07 derived"),
])
def test_validator_catches_broken_invariants(bars, sessions, corrupt, rule):
    clean, _ = clean_daily_bars(bars, sessions, CFG)
    bad = corrupt(clean.copy())
    assert rule in _rules(bad, sessions)
    with pytest.raises(DataValidationError) as err:
        assert_valid(bad, sessions, CFG, "X")
    assert not err.value.only_data


def test_validator_catches_unflagged_stale_run(bars, sessions):
    clean, _ = clean_daily_bars(bars, sessions, CFG)
    rows = clean.index[100:108]
    clean.loc[rows, ["close", "adj_close"]] = clean.loc[rows[0], ["close", "adj_close"]].to_numpy()
    clean.loc[rows, "volume"] = 0.0
    assert "V08 stale" in _rules(clean, sessions)


# -- repair ladder -----------------------------------------------------------------------------
def _unadjusted_split(bars: pd.DataFrame, at: int, k: float) -> pd.DataFrame:
    """Vendor reports a k:1 split on day ``at`` but left the history before it unadjusted."""
    dirty = bars.copy()
    before = dirty.index < dirty.index[at]
    dirty.loc[before, ["open", "high", "low", "close", "adj_close"]] *= k
    dirty.loc[before, "volume"] /= k
    dirty.loc[before, "dividend"] *= k
    dirty.loc[dirty.index[at], "split_ratio"] = k
    return dirty


def test_unadjusted_split_is_repaired_exactly(bars, sessions):
    truth, _ = pipeline.clean_symbol(_with_dividends(bars), sessions, PCFG, "S")
    dirty = _unadjusted_split(_with_dividends(bars), at=300, k=4.0)
    clean, report = pipeline.clean_symbol(dirty, sessions, PCFG, "S")
    assert report.status == "repaired"
    assert any(r.startswith("R1 close") for r in report.repairs)
    np.testing.assert_allclose(clean["close"], truth["close"], rtol=1e-9)
    np.testing.assert_allclose(clean["adj_close"], truth["adj_close"], rtol=1e-9)
    np.testing.assert_allclose(clean["volume"], truth["volume"], rtol=1e-9)


def test_split_detected_even_when_stock_moves_on_split_day(bars, sessions):
    moved = bars.copy()
    moved.loc[moved.index[300]:, ["open", "high", "low", "close", "adj_close"]] *= 1.04  # +4% on the day
    clean, report = pipeline.clean_symbol(_unadjusted_split(moved, at=300, k=4.0), sessions, PCFG, "S")
    assert report.status == "repaired"
    assert clean["log_return"].abs().max() < 0.1


def test_broken_dividend_adjustment_is_rebuilt(bars, sessions):
    good = _with_dividends(bars)
    dirty = good.copy()
    dirty.loc[dirty.index < dirty.index[200], "adj_close"] *= 0.97  # factor jumps on a non-dividend day
    clean, report = pipeline.clean_symbol(dirty, sessions, PCFG, "S")
    assert report.status == "repaired"
    np.testing.assert_allclose(clean["adj_close"], good["adj_close"], rtol=1e-9)


def test_cleaner_bug_is_quarantined_not_repaired(bars, sessions, monkeypatch):
    real = pipeline.clean_daily_bars

    def buggy(*args, **kwargs):
        df, report = real(*args, **kwargs)
        df["dollar_volume"] *= 2  # a bug in a derived column
        return df, report

    monkeypatch.setattr(pipeline, "clean_daily_bars", buggy)
    _, report = pipeline.clean_symbol(bars, sessions, PCFG, "S")
    assert report.status == "quarantined"
    assert report.repairs == []
    assert any("V07" in v for v in report.violations)


# -- store-level behaviour -----------------------------------------------------------------------
@pytest.fixture
def store_cfg(tmp_path) -> PipelineConfig:
    return PipelineConfig(store_root=tmp_path, start="2021-01-01", end="2023-12-29",
                          filters=FilterConfig(min_median_dollar_volume=1e6, min_history_sessions=60))


def _ingest(store: DataStore, data: dict[str, pd.DataFrame], cfg: PipelineConfig) -> None:
    for sym, df in data.items():
        store.write_raw("fake", sym, df)


def test_crash_is_quarantined_and_excluded_from_panel(store_cfg, monkeypatch):
    store = DataStore(store_cfg.store_root)
    sessions = trading_sessions(store_cfg.start, store_cfg.end)
    _ingest(store, {s: make_bars(sessions, seed=i) for i, s in enumerate(["AAA", "BBB", "CCC"])}, store_cfg)
    real = pipeline.clean_symbol

    def flaky(raw, sessions, config, symbol="", market=None):
        if symbol == "BBB":
            raise ValueError("unexpected vendor format")
        return real(raw, sessions, config, symbol, market)

    monkeypatch.setattr(pipeline, "clean_symbol", flaky)
    qc = pipeline.clean(store, "fake", None, store_cfg).set_index("symbol")
    assert qc.loc["BBB", "status"] == "quarantined"
    assert qc.loc["AAA", "status"] == "ok"
    panel = load_panel(store, ["AAA", "BBB", "CCC"], store_cfg.filters)
    assert list(panel.adj_close.columns) == ["AAA", "CCC"]


def test_panel_skips_symbols_whose_raw_is_newer_than_clean(store_cfg):
    store = DataStore(store_cfg.store_root)
    sessions = trading_sessions(store_cfg.start, store_cfg.end)
    data = {s: make_bars(sessions, seed=i) for i, s in enumerate(["AAA", "BBB"])}
    _ingest(store, data, store_cfg)
    pipeline.clean(store, "fake", None, store_cfg)
    store.write_raw("fake", "BBB", data["BBB"])  # new raw data, not yet cleaned
    panel = load_panel(store, ["AAA", "BBB"], store_cfg.filters)
    assert list(panel.adj_close.columns) == ["AAA"]


def test_statistics_ignore_filled_prices(store_cfg):
    store = DataStore(store_cfg.store_root)
    sessions = trading_sessions(store_cfg.start, store_cfg.end)
    bars = make_bars(sessions, seed=1)
    gap = bars.index[100:102]
    _ingest(store, {"AAA": bars.drop(gap), "BBB": make_bars(sessions, seed=2)}, store_cfg)
    pipeline.clean(store, "fake", None, store_cfg)
    panel = load_panel(store, ["AAA", "BBB"], store_cfg.filters)
    assert panel.adj_close.loc[gap, "AAA"].notna().all()            # kept for marking to market
    after = bars.index[102]
    assert panel.log_returns.loc[[*gap, after], "AAA"].isna().all()  # no fake 0% or multi-day return
    assert panel.genuine_prices().loc[gap, "AAA"].isna().all()

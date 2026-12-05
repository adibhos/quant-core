from __future__ import annotations

import numpy as np
import pandas as pd

from quantcore.config import CleaningConfig
from quantcore.data.cleaning import FLAG_COLUMNS, clean_daily_bars, robust_zscore

CFG = CleaningConfig()


def test_clean_passes_on_good_data(bars, sessions):
    clean, report = clean_daily_bars(bars, sessions, CFG, "GOOD")
    assert report.passed, report.issues
    assert report.coverage == 1.0
    assert len(clean) == len(bars)
    assert not clean[list(FLAG_COLUMNS)].any().any()
    np.testing.assert_allclose(clean["log_return"].iloc[1:], np.log(bars["adj_close"]).diff().iloc[1:])


def test_duplicates_and_off_calendar_rows_removed(bars, sessions):
    weekend = bars.iloc[[0]].copy()
    weekend.index = pd.DatetimeIndex([pd.Timestamp("2022-01-08")])  # Saturday
    dirty = pd.concat([bars, bars.iloc[[10]], weekend]).sort_index()
    clean, report = clean_daily_bars(dirty, sessions, CFG)
    assert report.duplicates == 1
    assert report.off_calendar == 1
    assert clean.index.is_unique and clean.index.isin(sessions).all()


def test_short_gap_filled_long_gap_left_missing(bars, sessions):
    dropped_short = bars.index[50:52]   # 2 sessions -> filled
    dropped_long = bars.index[100:110]  # 10 sessions -> not filled
    dirty = bars.drop(dropped_short.union(dropped_long))
    clean, report = clean_daily_bars(dirty, sessions, CFG)
    assert clean.loc[dropped_short, "flag_filled"].all()
    assert (clean.loc[dropped_short, "volume"] == 0).all()
    assert (clean.loc[dropped_short, "adj_close"] == bars["adj_close"].iloc[49]).all()
    assert clean.loc[dropped_long, "adj_close"].isna().all()
    assert report.filled == 2 and report.missing_after_fill == 10


def test_bad_tick_is_replaced_but_real_jump_is_kept(bars, sessions):
    dirty = bars.copy()
    tick_day, jump_day = dirty.index[200], dirty.index[300]
    dirty.loc[tick_day, ["close", "adj_close", "high"]] *= 3.0          # spike that reverts
    dirty.loc[jump_day:, ["open", "high", "low", "close", "adj_close"]] *= 1.35  # persistent news gap
    clean, report = clean_daily_bars(dirty, sessions, CFG)
    assert clean.loc[tick_day, "flag_bad_tick"]
    assert clean.loc[tick_day, "adj_close"] == clean["adj_close"].iloc[199]
    assert report.bad_ticks == 1
    # the reverting bar after the tick is not mistaken for news
    assert not clean["flag_large_move"].iloc[201]
    assert clean.loc[jump_day, "flag_large_move"]
    assert clean.loc[jump_day, "adj_close"] == dirty.loc[jump_day, "adj_close"]


def test_market_wide_reversal_is_not_a_bad_tick(bars, sessions):
    """A stock that whipsaws with the whole market (e.g. March 2020) is real data."""
    market = bars["adj_close"].rename("SPY") * 1.0
    stock = bars.copy()
    day = stock.index[200]
    stock.loc[day, ["close", "adj_close", "high"]] *= 1.3
    market.loc[day] *= 1.28
    _, without_market = clean_daily_bars(stock, sessions, CFG)
    _, with_market = clean_daily_bars(stock, sessions, CFG, market=market)
    assert without_market.bad_ticks == 1
    assert with_market.bad_ticks == 0


def test_unadjusted_split_detected(bars, sessions):
    dirty = bars.copy()
    split_day = dirty.index[250]
    dirty.loc[split_day:, ["open", "high", "low", "close", "adj_close"]] /= 2.0
    dirty.loc[split_day, "split_ratio"] = 2.0
    clean, report = clean_daily_bars(dirty, sessions, CFG)
    assert clean.loc[split_day, "flag_split_suspect"]
    assert not report.passed
    assert any("unadjusted split" in msg for msg in report.issues)


def test_ohlc_inconsistency_repaired(bars, sessions):
    dirty = bars.copy()
    day = dirty.index[20]
    dirty.loc[day, "high"] = dirty.loc[day, "close"] * 0.9
    clean, report = clean_daily_bars(dirty, sessions, CFG)
    row = clean.loc[day]
    assert row["high"] >= max(row["open"], row["close"]) and row["flag_ohlc_repaired"]
    assert report.ohlc_repaired == 1


def test_nonpositive_price_becomes_missing(bars, sessions):
    dirty = bars.copy()
    dirty.iloc[30, dirty.columns.get_loc("close")] = 0.0
    clean, report = clean_daily_bars(dirty, sessions, CFG)
    assert report.nonpositive_prices == 1
    assert clean["flag_filled"].iloc[30]


def test_stale_series_flagged(bars, sessions):
    dirty = bars.copy()
    frozen = dirty.index[400:410]
    dirty.loc[frozen, ["open", "high", "low", "close", "adj_close"]] = dirty.iloc[399][
        ["close", "close", "close", "close", "adj_close"]].to_numpy()
    dirty.loc[frozen, "volume"] = 0.0
    clean, report = clean_daily_bars(dirty, sessions, CFG)
    assert clean.loc[frozen, "flag_stale"].all()
    assert report.stale == len(frozen)


def test_robust_zscore_uses_only_past_data():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0, 0.01, 300))
    z_full = robust_zscore(r, 63)
    r_mut = r.copy()
    r_mut.iloc[200:] = 5.0  # changing the future must not change past scores
    z_mut = robust_zscore(r_mut, 63)
    pd.testing.assert_series_equal(z_full.iloc[:200], z_mut.iloc[:200])


def test_unconfirmed_split_like_jump_stays_a_large_move(bars, sessions):
    # A real +50% earnings day (AMD 2016-04-22, ARM 2024-02-08) looks like a 3:2 ratio.
    jumped = bars.copy()
    day = jumped.index[300]
    jumped.loc[day:, ["open", "high", "low", "close", "adj_close"]] *= 1.5
    clean, report = clean_daily_bars(jumped, sessions, CFG)
    assert clean.loc[day, "flag_split_suspect"]
    assert clean.loc[day, "flag_large_move"]  # still blocks new entries in the signal layer
    assert report.passed


def test_large_move_flag_does_not_depend_on_the_next_day(bars, sessions):
    """At the close of an extreme day nobody knows yet whether it reverts: the flag must be the same."""
    day = bars.index[200]
    spike = bars.copy()
    spike.loc[day, ["close", "adj_close", "high"]] *= 3.0                 # reverts the next day
    jump = bars.copy()
    jump.loc[day:, ["open", "high", "low", "close", "adj_close"]] *= 3.0  # persists
    a, _ = clean_daily_bars(spike, sessions, CFG)
    b, _ = clean_daily_bars(jump, sessions, CFG)
    assert a.loc[day, "flag_large_move"] and b.loc[day, "flag_large_move"]

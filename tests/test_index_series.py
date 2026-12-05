"""Close-only index path: validation rules and the store round trip (no network)."""

import numpy as np
import pandas as pd
import pytest

from quantcore.data.index_series import IndexRules, load_index, save_index, validate_index


def series(n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("1950-01-02", periods=n)
    return pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))), index=idx, name="close")


def test_clean_series_passes_and_round_trips(tmp_path):
    s = series()
    assert validate_index(s).empty
    save_index(tmp_path, "^GSPC", s)
    back = load_index(tmp_path, "^GSPC")
    pd.testing.assert_series_equal(back, s, check_freq=False)
    assert (tmp_path / "index" / "_GSPC.parquet").exists()
    assert len(load_index(tmp_path, "^GSPC", start="1950-06-01", end="1950-06-30")) > 15


def test_bad_values_and_duplicates_are_reported():
    s = series()
    s.iloc[10] = -1.0
    s.iloc[20] = np.nan
    r = validate_index(s)
    assert (r["rule"] == "I02 values").sum() == 2
    d = pd.concat([s.iloc[:5], s.iloc[4:6]])
    assert "I01 index" in set(validate_index(d)["rule"])


def test_gaps_need_a_known_closure():
    s = series().drop(pd.bdate_range("1950-03-06", "1950-03-17"))
    r = validate_index(s)
    assert list(r["rule"]) == ["I03 gaps"]
    rules = IndexRules(known_gaps={("1950-03-06", "1950-03-17"): "test closure"})
    assert validate_index(s, rules).empty


def test_reversing_spike_is_flagged_but_a_crash_is_not():
    s = series()
    crash = s.copy()
    crash.iloc[300:] *= 0.8                                 # -22% and stays down: genuine
    assert validate_index(crash).empty
    tick = s.copy()
    tick.iloc[300] *= 1.3                                   # +26% then back: bad tick
    r = validate_index(tick)
    assert list(r["rule"]) == ["I04 spikes"] and r["date"].iloc[0] == s.index[300]
    assert validate_index(tick, IndexRules(known_moves={str(s.index[300].date()): "checked"})).empty


def test_load_refuses_a_failing_series(tmp_path):
    s = series()
    s.iloc[3] = 0.0
    save_index(tmp_path, "X", s)
    with pytest.raises(ValueError, match="I02"):
        load_index(tmp_path, "X")
    with pytest.raises(FileNotFoundError):
        load_index(tmp_path, "MISSING")


def test_timezone_aware_index_is_rejected():
    s = series()
    s.index = s.index.tz_localize("America/New_York")
    assert list(validate_index(s)["rule"]) == ["I01 index"]

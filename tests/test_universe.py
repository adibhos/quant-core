from __future__ import annotations

import pandas as pd

from quantcore.data.universe import (
    append_snapshots,
    load_snapshot_file,
    membership_mask,
    snapshots_to_intervals,
)


def _snaps(rows):
    return pd.DataFrame(
        [(pd.Timestamp(d), "sp500", s) for d, syms in rows for s in syms],
        columns=["date", "index", "symbol"],
    )


def test_intervals_track_entries_exits_and_reentries():
    snaps = _snaps([
        ("2020-01-02", ["AAA", "BBB"]),
        ("2020-06-01", ["AAA", "CCC"]),      # BBB out, CCC in
        ("2021-01-04", ["AAA", "BBB", "CCC"]),  # BBB back
    ])
    iv = snapshots_to_intervals(snaps).set_index("symbol")
    assert iv.loc["AAA", "start"] == pd.Timestamp("2020-01-02") and pd.isna(iv.loc["AAA", "end"])
    assert iv.loc["CCC", "start"] == pd.Timestamp("2020-06-01")
    bbb = iv.loc[["BBB"]].sort_values("start")
    assert list(bbb["start"]) == [pd.Timestamp("2020-01-02"), pd.Timestamp("2021-01-04")]
    assert bbb["end"].iloc[0] == pd.Timestamp("2020-06-01") and pd.isna(bbb["end"].iloc[1])


def test_membership_mask_is_point_in_time():
    snaps = _snaps([("2020-01-02", ["AAA", "BBB"]), ("2020-01-06", ["AAA"])])
    iv = snapshots_to_intervals(snaps)
    dates = pd.bdate_range("2020-01-02", "2020-01-08")
    mask = membership_mask(iv, dates, ["AAA", "BBB", "ZZZ"])
    assert mask["AAA"].all()
    assert mask.loc[:"2020-01-03", "BBB"].all() and not mask.loc["2020-01-06":, "BBB"].any()
    assert not mask["ZZZ"].any()


def test_append_snapshots_replaces_same_day():
    first = _snaps([("2024-01-02", ["AAA", "BBB"])])
    rerun = _snaps([("2024-01-02", ["AAA"])])
    combined = append_snapshots(first, rerun)
    assert combined["symbol"].tolist() == ["AAA"]


def test_load_wide_snapshot_file(tmp_path):
    path = tmp_path / "hist.csv"
    path.write_text('date,tickers\n2019-01-02,"AAPL,BRK-B,MSFT"\n2019-02-01,"AAPL,MSFT"\n')
    snaps = load_snapshot_file(path, "sp500")
    assert set(snaps.loc[snaps["date"] == "2019-01-02", "symbol"]) == {"AAPL", "BRK.B", "MSFT"}
    iv = snapshots_to_intervals(snaps).set_index("symbol")
    assert iv.loc["BRK.B", "end"] == pd.Timestamp("2019-02-01")

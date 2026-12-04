"""Point-in-time index membership (the "universe").

Survivorship bias is the single most common flaw in retail backtests: testing pairs
drawn from *today's* S&P 500 over 2010-2024 silently excludes every company that
was dropped, acquired or went bankrupt, which inflates mean-reversion results
(the pairs that blew up are exactly the ones that vanished).

The fix is to know, for every date, which symbols were actually in the index:

* Membership is stored as dated *snapshots* ``(date, index, symbol)``.
* :func:`snapshots_to_intervals` turns snapshots into ``[start, end)`` intervals.
* :func:`membership_mask` gives a dates x symbols boolean matrix for the panel.

Snapshot sources:

1. ``quantcore universe snapshot`` appends today's constituents (from Wikipedia).
   Run it on a schedule and the store accumulates its own point-in-time history.
   ``quantcore universe history`` backfills the S&P 500 from each member's "date added"
   (see :func:`snapshots_from_date_added` for what that does and does not fix).
2. ``quantcore universe import`` loads a historical file such as the open-source
   ``fja05680/sp500`` "S&P 500 Historical Components" CSV (columns ``date,tickers``)
   or a CRSP / Norgate export, to cover the past.

Limitation to state openly: free sources only provide prices for symbols that still
trade, so names that were delisted will have membership but no data. The ingest
report counts these so the residual bias is measured rather than hidden.
"""

from __future__ import annotations

import logging
from io import StringIO
from pathlib import Path

import pandas as pd
import requests

from .schema import normalize_symbol

log = logging.getLogger(__name__)

SNAPSHOT_COLUMNS = ["date", "index", "symbol"]
INTERVAL_COLUMNS = ["index", "symbol", "start", "end"]

_WIKI = {
    "sp500": ("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies",
              "Symbol", "Security", "GICS Sector", "GICS Sub-Industry"),
    "nasdaq100": ("https://en.wikipedia.org/wiki/List_of_NASDAQ-100_companies",
                  "Ticker", "Company", "ICB Industry", "ICB Subsector"),
    # S&P MidCap 400 / SmallCap 600: the expanded search universe (S&P 1500 with the 500).
    "sp400": ("https://en.wikipedia.org/wiki/List_of_S%26P_400_companies",
              "Symbol", "Security", "GICS Sector", "GICS Sub-Industry"),
    "sp600": ("https://en.wikipedia.org/wiki/List_of_S%26P_600_companies",
              "Symbol", "Security", "GICS Sector", "GICS Sub-Industry"),
}
_HEADERS = {"User-Agent": "quantcore-research/0.1 (python-requests)"}

# Nasdaq-100 is published with ICB industries; S&P with GICS sectors. Map ICB onto the
# closest GICS sector so the two indices share one grouping (ICB detail stays in `industry`).
ICB_TO_GICS = {
    "Technology": "Information Technology",
    "Telecommunications": "Communication Services",
    "Health Care": "Health Care",
    "Financials": "Financials",
    "Real Estate": "Real Estate",
    "Consumer Discretionary": "Consumer Discretionary",
    "Consumer Staples": "Consumer Staples",
    "Industrials": "Industrials",
    "Basic Materials": "Materials",
    "Energy": "Energy",
    "Utilities": "Utilities",
}


# -- fetching -----------------------------------------------------------------------------
def _find_column(df: pd.DataFrame, prefix: str) -> str:
    """Wikipedia headers carry footnote markers (``ICB Industry[2]``); match by prefix."""
    for col in df.columns:
        if str(col).startswith(prefix):
            return col
    raise KeyError(f"column starting with {prefix!r} not found in {list(df.columns)}")


def fetch_current_constituents(index: str, session: requests.Session | None = None) -> pd.DataFrame:
    """Current constituents with sector labels: columns ``symbol,name,sector,industry,index``."""
    if index not in _WIKI:
        raise ValueError(f"unknown index {index!r}; expected one of {sorted(_WIKI)}")
    url, sym_col, name_col, sector_col, industry_col = _WIKI[index]
    http = session or requests.Session()
    resp = http.get(url, headers=_HEADERS, timeout=30)
    resp.raise_for_status()
    tables = pd.read_html(StringIO(resp.text))
    for table in tables:
        if any(str(c).startswith(sym_col) for c in table.columns) and len(table) >= 90:
            break
    else:
        raise ValueError(f"constituents table not found at {url} (page layout changed?)")

    out = pd.DataFrame({
        "symbol": table[_find_column(table, sym_col)].astype(str).map(normalize_symbol),
        "name": table[_find_column(table, name_col)].astype(str),
        "sector": table[_find_column(table, sector_col)].astype(str),
        "industry": table[_find_column(table, industry_col)].astype(str),
    })
    added = [c for c in table.columns if str(c).startswith("Date added")]
    if added:  # S&P 500 only: when each *current* member joined (used by `universe history`)
        out["date_added"] = pd.to_datetime(table[added[0]].astype(str).str.slice(0, 10), errors="coerce")
    if index == "nasdaq100":
        out["sector"] = out["sector"].map(ICB_TO_GICS).fillna(out["sector"])
    out["index"] = index
    log.info("fetched %d %s constituents", len(out), index)
    return out.drop_duplicates("symbol").reset_index(drop=True)


# -- snapshots ----------------------------------------------------------------------------
def snapshot_from_constituents(constituents: pd.DataFrame, as_of: pd.Timestamp) -> pd.DataFrame:
    snap = constituents[["index", "symbol"]].copy()
    snap.insert(0, "date", pd.Timestamp(as_of).normalize())
    return snap[SNAPSHOT_COLUMNS]


def append_snapshots(existing: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """Union of snapshots; re-running on the same day replaces that day's snapshot."""
    if existing is None or existing.empty:
        combined = new
    else:
        keys = set(zip(new["date"], new["index"], strict=True))
        keep = ~pd.Series(list(zip(existing["date"], existing["index"], strict=True)), index=existing.index).isin(keys)
        combined = pd.concat([existing[keep], new], ignore_index=True)
    return combined.sort_values(SNAPSHOT_COLUMNS).reset_index(drop=True)


def snapshots_from_date_added(constituents: pd.DataFrame, since: str | pd.Timestamp,
                               as_of: str | pd.Timestamp) -> pd.DataFrame:
    """Backfill snapshots from each current member's "date added" (partial point-in-time history).

    One snapshot at ``since`` with every member added on or before it, then one at each later
    date on which a member was added, up to ``as_of``. A name therefore becomes eligible only
    from the day it joined the index, which removes the look-ahead of trading a stock *because*
    it later grew into the index. What it cannot do is add back names that have since left
    (their prices are not available from free sources anyway): the residual survivorship bias
    is stated in the results. Members without a parseable date are treated as long-standing.
    """
    since, as_of = pd.Timestamp(since).normalize(), pd.Timestamp(as_of).normalize()
    if "date_added" not in constituents:
        # S&P 400 / 600 pages publish no join dates: every current member counts from ``since``.
        # Larger survivorship bias than the S&P 500 backfill; eligibility still needs the
        # point-in-time price and dollar-volume filters, and results/README state the bias.
        return snapshot_from_constituents(constituents, since)
    added = constituents["date_added"].fillna(pd.Timestamp("1957-03-04")).dt.normalize()
    dates = sorted({since, *[d for d in added.unique() if since < d < as_of]})
    snaps = [snapshot_from_constituents(constituents[added <= d], d) for d in dates]
    return pd.concat(snaps, ignore_index=True)[SNAPSHOT_COLUMNS]


def load_snapshot_file(path: str | Path, index: str) -> pd.DataFrame:
    """Read a historical membership file.

    Accepts either long format ``date,symbol`` or the wide ``date,tickers`` format
    (comma-separated tickers in one cell) used by the fja05680/sp500 dataset.
    """
    raw = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in raw.columns}
    if "tickers" in cols:
        long = raw[[cols["date"], cols["tickers"]]].copy()
        long.columns = ["date", "symbol"]
        long["symbol"] = long["symbol"].astype(str).str.split(",")
        long = long.explode("symbol")
    elif "symbol" in cols:
        long = raw[[cols["date"], cols["symbol"]]].copy()
        long.columns = ["date", "symbol"]
    else:
        raise ValueError("expected columns 'date,tickers' or 'date,symbol'")
    long["date"] = pd.to_datetime(long["date"]).dt.normalize()
    long["symbol"] = long["symbol"].astype(str).map(normalize_symbol)
    long = long[long["symbol"] != ""]
    long["index"] = index
    return long[SNAPSHOT_COLUMNS].drop_duplicates().reset_index(drop=True)


# -- intervals ----------------------------------------------------------------------------
def snapshots_to_intervals(snapshots: pd.DataFrame) -> pd.DataFrame:
    """Convert snapshots into membership intervals ``[start, end)``.

    A symbol enters on the first snapshot it appears in and leaves on the first
    later snapshot it is missing from. Changes between two snapshots are dated to
    the later snapshot, i.e. we only treat a name as a member once we have *seen*
    it listed (conservative; never uses future information). ``end`` is NaT for
    names in the latest snapshot.
    """
    if snapshots.empty:
        return pd.DataFrame(columns=INTERVAL_COLUMNS)
    rows: list[dict[str, object]] = []
    for index, grp in snapshots.groupby("index", sort=True):
        dates = pd.DatetimeIndex(sorted(grp["date"].unique()))
        present = (
            grp.assign(flag=True)
            .pivot_table(index="date", columns="symbol", values="flag", aggfunc="any", fill_value=False)
            .reindex(dates, fill_value=False)
            .astype(bool)
        )
        for symbol in present.columns:
            col = present[symbol].to_numpy()
            start = None
            for i, is_member in enumerate(col):
                if is_member and start is None:
                    start = dates[i]
                elif not is_member and start is not None:
                    rows.append({"index": index, "symbol": symbol, "start": start, "end": dates[i]})
                    start = None
            if start is not None:
                rows.append({"index": index, "symbol": symbol, "start": start, "end": pd.NaT})
    out = pd.DataFrame(rows, columns=INTERVAL_COLUMNS)
    out["start"] = pd.to_datetime(out["start"])
    out["end"] = pd.to_datetime(out["end"])
    return out.sort_values(["index", "symbol", "start"]).reset_index(drop=True)


def membership_mask(intervals: pd.DataFrame, dates: pd.DatetimeIndex, symbols: list[str],
                    indices: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Boolean dates x symbols frame: True where the symbol belongs to any of ``indices``."""
    mask = pd.DataFrame(False, index=dates, columns=pd.Index(symbols, name="symbol"))
    if intervals.empty:
        return mask
    sel = intervals if indices is None else intervals[intervals["index"].isin(indices)]
    sel = sel[sel["symbol"].isin(symbols)]
    for row in sel.itertuples(index=False):
        end = row.end if pd.notna(row.end) else dates.max() + pd.Timedelta(days=1)
        in_window = (dates >= row.start) & (dates < end)
        mask.loc[in_window, row.symbol] = True
    return mask


def all_symbols(intervals: pd.DataFrame, indices: tuple[str, ...] | None = None) -> list[str]:
    sel = intervals if indices is None else intervals[intervals["index"].isin(indices)]
    return sorted(sel["symbol"].unique())

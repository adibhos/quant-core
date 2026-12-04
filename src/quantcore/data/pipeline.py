"""Orchestration: ingest (incremental, revision-aware) and clean.

Ingest is idempotent: running it twice is a no-op apart from fetching new bars, and
it can be resumed after a crash because each symbol is committed independently.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from quantcore.config import PipelineConfig

from .calendar import last_completed_session, trading_sessions
from .cleaning import QualityReport, clean_daily_bars
from .repair import repair_raw
from .sources import DataSourceError, PriceSource
from .store import DataStore
from .validation import DataValidationError, assert_valid

log = logging.getLogger(__name__)

# Re-fetch a small overlap on every update to detect vendor revisions.
_OVERLAP_DAYS = 14
# Relative difference in adj_close on the overlap that signals re-adjusted history.
_REVISION_TOL = 1e-4


@dataclass
class IngestResult:
    symbol: str
    status: str  # created | updated | reloaded | unchanged | empty | failed
    rows: int = 0
    message: str = ""


def resolve_end(config: PipelineConfig) -> pd.Timestamp:
    return pd.Timestamp(config.end) if config.end else last_completed_session(config.calendar)


def ingest_symbol(store: DataStore, source: PriceSource, symbol: str,
                  start: pd.Timestamp, end: pd.Timestamp) -> IngestResult:
    existing = store.read_raw(source.name, symbol)
    try:
        if existing is None or existing.empty or existing.index.min() > start + pd.Timedelta(days=7):
            fresh = source.fetch_daily(symbol, start, end)
            if fresh.empty:
                store.record_failure("raw", source.name, symbol, "vendor returned no data")
                return IngestResult(symbol, "empty", 0, "vendor returned no data (delisted / renamed?)")
            store.write_raw(source.name, symbol, fresh)
            return IngestResult(symbol, "created", len(fresh))

        last = existing.index.max()
        if last >= end:
            return IngestResult(symbol, "unchanged", len(existing))

        update = source.fetch_daily(symbol, last - pd.Timedelta(days=_OVERLAP_DAYS), end)
        if update.empty:
            return IngestResult(symbol, "unchanged", len(existing), "no new bars")

        overlap = existing.index.intersection(update.index)
        if len(overlap):
            old = existing.loc[overlap, "adj_close"]
            new = update.loc[overlap, "adj_close"]
            rel = ((new - old).abs() / old.abs()).max()
            if np.isfinite(rel) and rel > _REVISION_TOL:
                # A new dividend/split re-scaled the whole adjusted history: reload it all.
                full = source.fetch_daily(symbol, start, end)
                store.write_raw(source.name, symbol, full, message=f"adjustment revision {rel:.2e}")
                return IngestResult(symbol, "reloaded", len(full), f"adjusted history revised ({rel:.2e})")

        combined = pd.concat([existing[~existing.index.isin(update.index)], update]).sort_index()
        store.write_raw(source.name, symbol, combined)
        return IngestResult(symbol, "updated", len(combined))
    except DataSourceError as exc:
        store.record_failure("raw", source.name, symbol, str(exc))
        return IngestResult(symbol, "failed", 0, str(exc))


def ingest(store: DataStore, source: PriceSource, symbols: Iterable[str], config: PipelineConfig) -> pd.DataFrame:
    start, end = pd.Timestamp(config.start), resolve_end(config)
    symbols = list(dict.fromkeys(symbols))
    log.info("ingesting %d symbols from %s, %s -> %s", len(symbols), source.name, start.date(), end.date())
    results = []
    for i, sym in enumerate(symbols, 1):
        res = ingest_symbol(store, source, sym, start, end)
        results.append(asdict(res))
        level = logging.WARNING if res.status in {"failed", "empty"} else logging.INFO
        log.log(level, "[%d/%d] %-6s %-9s %s", i, len(symbols), sym, res.status, res.message)
    report = pd.DataFrame(results)
    store.write_reference(f"ingest_report_{source.name}", report)
    return report


_MIN_PROXY_SYMBOLS = 5


def market_proxy(store: DataStore, source_name: str) -> pd.Series | None:
    """Price index built from the cross-sectional *median* daily log return of all raw symbols.

    Used to judge outliers relative to the market. The median (rather than SPY) is
    robust to bad prints in any single series, including the benchmark ETF itself.
    """
    closes = {}
    for sym in store.list_symbols("raw", source_name):
        raw = store.read_raw(source_name, sym)
        if raw is not None and not raw.empty:
            closes[sym] = raw["adj_close"][~raw.index.duplicated(keep="last")]
    if len(closes) < _MIN_PROXY_SYMBOLS:
        return None
    rets = np.log(pd.DataFrame(closes).sort_index()).diff()
    median = rets.median(axis=1, skipna=True).fillna(0.0)
    return np.exp(median.cumsum()).rename("market_proxy")


def clean_symbol(raw: pd.DataFrame, sessions: pd.DatetimeIndex, config: PipelineConfig, symbol: str = "",
                 market: pd.Series | None = None) -> tuple[pd.DataFrame, QualityReport]:
    """Clean, validate, and escalate: the validation ladder for one symbol.

    1. Standard clean, then validate the result against every rule (validation.py).
    2. If only *data* rules fail (vendor problems with a verifiable fix), repair a copy of
       the raw bars (repair.py), clean again and validate again.
    3. Anything still failing, any *invariant* failure (a cleaner bug), or any unexpected
       exception -> ``quarantined``: written for inspection, excluded from research panels.
    """
    cc = config.cleaning
    df, report = clean_daily_bars(raw, sessions, cc, symbol=symbol, market=market)
    try:
        assert_valid(df, sessions, cc, symbol)
        report.status = "ok"
        return df, report
    except DataValidationError as first:
        if not first.only_data:
            report.status = "quarantined"
            report.violations = [str(v) for v in first.violations]
            log.error("validation invariant broken for %s (cleaner bug?): %s", symbol, first)
            return df, report
        repaired, notes = repair_raw(raw, first.violations, cc)

    df, report = clean_daily_bars(repaired, sessions, cc, symbol=symbol, market=market)
    report.repairs = notes
    try:
        assert_valid(df, sessions, cc, symbol)
        report.status = "repaired"
        log.info("repaired %s: %s", symbol, "; ".join(notes))
    except DataValidationError as second:
        report.status = "quarantined"
        report.violations = [str(v) for v in second.violations]
        log.warning("quarantined %s after repair: %s", symbol, second)
    return df, report


def clean(store: DataStore, source_name: str, symbols: Iterable[str] | None, config: PipelineConfig) -> pd.DataFrame:
    symbols = list(symbols) if symbols is not None else store.list_symbols("raw", source_name)
    sessions = trading_sessions(config.start, resolve_end(config), config.calendar)
    market = market_proxy(store, source_name)
    if market is None:
        log.warning("fewer than %d symbols in raw store: outliers judged on total returns", _MIN_PROXY_SYMBOLS)
    reports = []
    for sym in symbols:
        raw = store.read_raw(source_name, sym)
        if raw is None or raw.empty:
            continue
        try:
            clean_df, report = clean_symbol(raw, sessions, config, sym, market)
        except Exception as exc:  # noqa: BLE001 - one bad symbol must not stop a 650-symbol run
            log.exception("cleaning crashed for %s", sym)
            store.record_failure("clean", source_name, sym, f"quarantined: {type(exc).__name__}: {exc}")
            reports.append(QualityReport(symbol=sym, status="quarantined",
                                         violations=[f"exception {type(exc).__name__}: {exc}"]).to_dict())
            continue
        if not clean_df.empty:
            row = report.to_dict()
            message = "; ".join(str(row[k]) for k in ("issues", "repairs", "violations") if row[k])
            store.write_clean(sym, clean_df, source=source_name, status=report.status, message=message)
        reports.append(report.to_dict())
    qc = pd.DataFrame(reports)
    if not qc.empty:
        store.write_reference("quality_report", qc)
        counts = qc["status"].value_counts().to_dict()
        log.info("cleaned %d symbols: %s", len(qc), ", ".join(f"{k} {v}" for k, v in counts.items()))
    return qc

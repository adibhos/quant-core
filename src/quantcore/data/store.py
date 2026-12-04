"""Parquet-backed local data store with a manifest.

Layout (``store_root`` defaults to ``data_store/``, which is git-ignored)::

    raw/<source>/<SYMBOL>.parquet     exactly what the vendor returned (schema-conformed)
    clean/daily/<SYMBOL>.parquet      validated, calendar-aligned, flagged bars
    reference/<name>.parquet          universe snapshots, security master, QC reports
    _manifest.parquet                 one row per (layer, source, symbol) with lineage info

Why Parquet: columnar, typed, compressed (~10x smaller than CSV), and readable from
pandas, Polars, DuckDB and Spark, so the store scales from a laptop to a cluster.
Writes are atomic (temp file + rename) so a crash never leaves a half-written file.
"""

from __future__ import annotations

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

_SAFE = re.compile(r"[^A-Za-z0-9._-]")
_MANIFEST_COLUMNS = ["layer", "source", "symbol", "rows", "first_date", "last_date",
                     "content_hash", "written_at", "status", "message"]


def _safe_name(symbol: str) -> str:
    return _SAFE.sub("_", symbol.upper())


def content_hash(df: pd.DataFrame) -> str:
    """Order-sensitive hash of index + values; identifies an exact dataset version."""
    hashed = pd.util.hash_pandas_object(df, index=True).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]


@dataclass
class DataStore:
    root: Path

    def __post_init__(self) -> None:
        self.root = Path(self.root)

    # -- paths -------------------------------------------------------------------------
    def raw_path(self, source: str, symbol: str) -> Path:
        return self.root / "raw" / source / f"{_safe_name(symbol)}.parquet"

    def clean_path(self, symbol: str) -> Path:
        return self.root / "clean" / "daily" / f"{_safe_name(symbol)}.parquet"

    def reference_path(self, name: str) -> Path:
        return self.root / "reference" / f"{name}.parquet"

    @property
    def manifest_path(self) -> Path:
        return self.root / "_manifest.parquet"

    # -- io primitives -----------------------------------------------------------------
    @staticmethod
    def _write(df: pd.DataFrame, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        os.close(fd)
        try:
            df.to_parquet(tmp, engine="pyarrow", compression="zstd")
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)

    @staticmethod
    def _read(path: Path) -> pd.DataFrame | None:
        if not path.exists():
            return None
        return pd.read_parquet(path, engine="pyarrow")

    # -- layers ------------------------------------------------------------------------
    def write_raw(self, source: str, symbol: str, df: pd.DataFrame, status: str = "ok", message: str = "") -> None:
        self._write(df, self.raw_path(source, symbol))
        self._record("raw", source, symbol, df, status, message)

    def read_raw(self, source: str, symbol: str) -> pd.DataFrame | None:
        return self._read(self.raw_path(source, symbol))

    def write_clean(self, symbol: str, df: pd.DataFrame, source: str, status: str = "ok", message: str = "") -> None:
        self._write(df, self.clean_path(symbol))
        self._record("clean", source, symbol, df, status, message)

    def read_clean(self, symbol: str) -> pd.DataFrame | None:
        return self._read(self.clean_path(symbol))

    def write_reference(self, name: str, df: pd.DataFrame) -> None:
        self._write(df, self.reference_path(name))

    def read_reference(self, name: str) -> pd.DataFrame | None:
        return self._read(self.reference_path(name))

    def list_symbols(self, layer: str, source: str | None = None) -> list[str]:
        if layer == "raw":
            if source is None:
                raise ValueError("source is required for the raw layer")
            folder = self.root / "raw" / source
        elif layer == "clean":
            folder = self.root / "clean" / "daily"
        else:
            raise ValueError(f"unknown layer {layer!r}")
        if not folder.exists():
            return []
        # File names are sanitised; the manifest holds the canonical spelling.
        manifest = self.read_manifest()
        rows = manifest[(manifest["layer"] == layer) & ((manifest["source"] == source) | (source is None))]
        by_safe = {_safe_name(s): s for s in rows["symbol"]}
        return sorted(by_safe.get(p.stem, p.stem) for p in folder.glob("*.parquet"))

    # -- manifest ----------------------------------------------------------------------
    def read_manifest(self) -> pd.DataFrame:
        df = self._read(self.manifest_path)
        return df if df is not None else pd.DataFrame(columns=_MANIFEST_COLUMNS)

    def record_failure(self, layer: str, source: str, symbol: str, message: str) -> None:
        self._record(layer, source, symbol, None, "failed", message)

    def _record(self, layer: str, source: str, symbol: str, df: pd.DataFrame | None, status: str, message: str) -> None:
        has_rows = df is not None and not df.empty
        row = {
            "layer": layer,
            "source": source,
            "symbol": symbol,
            "rows": 0 if df is None else len(df),
            "first_date": df.index.min() if has_rows else pd.NaT,
            "last_date": df.index.max() if has_rows else pd.NaT,
            "content_hash": content_hash(df) if df is not None else "",
            "written_at": pd.Timestamp.now(tz="UTC").tz_localize(None),
            "status": status,
            "message": message,
        }
        manifest = self.read_manifest()
        key = (manifest["layer"] == layer) & (manifest["source"] == source) & (manifest["symbol"] == symbol)
        new_row = pd.DataFrame([row], columns=_MANIFEST_COLUMNS)
        manifest = new_row if manifest.empty else pd.concat([manifest[~key], new_row], ignore_index=True)
        self._write(manifest, self.manifest_path)

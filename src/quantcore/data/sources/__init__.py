"""Market-data sources. Each returns frames in the canonical raw schema (see ``schema``)."""

from __future__ import annotations

from quantcore.config import PipelineConfig

from .base import DataSourceError, PriceSource


def make_source(name: str, config: PipelineConfig) -> PriceSource:
    """Factory so the pipeline never imports a vendor SDK it is not using."""
    if name == "yahoo":
        from .yahoo import YahooSource

        return YahooSource()
    if name == "ibkr":
        from .ibkr import IBKRSource

        return IBKRSource(config.ibkr)
    raise ValueError(f"unknown data source {name!r} (expected 'yahoo' or 'ibkr')")


__all__ = ["DataSourceError", "PriceSource", "make_source"]

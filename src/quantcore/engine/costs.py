"""Interactive Brokers US-equity transaction-cost model.

Costs per order = commission (with IBKR's per-order minimum and 1% cap)
                + venue / clearing fees (tiered plan)
                + regulatory fees on sells (FINRA TAF, SEC Section 31)
                + half the bid-ask spread + slippage (market impact)
and per position: short-borrow fee for the days held.

The per-order minimum makes small orders disproportionately expensive, which is why
the signal layer avoids small re-hedges. Default rates live in ``CostConfig`` and
must be checked against IBKR's current schedule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from quantcore.config import CostConfig


def commission(shares: float, price: float, cfg: CostConfig, sell: bool = False) -> float:
    """Broker + exchange + regulatory fees for one order, in dollars."""
    shares = abs(shares)
    if shares == 0:
        return 0.0
    value = shares * price
    if cfg.plan == "tiered":
        broker = max(shares * cfg.tiered_per_share, cfg.tiered_min)
        fees = shares * (cfg.exchange_per_share + cfg.clearing_per_share)
    elif cfg.plan == "fixed":
        broker = max(shares * cfg.fixed_per_share, cfg.fixed_min)
        fees = 0.0  # bundled into the fixed rate
    else:
        raise ValueError(f"unknown IBKR plan {cfg.plan!r}")
    broker = min(broker, cfg.max_pct_of_value * value)
    regulatory = 0.0
    if sell:
        regulatory = min(shares * cfg.finra_taf_per_share, cfg.finra_taf_max) + value * cfg.sec_fee_rate
    return broker + fees + regulatory


def order_cost(shares: float, price: float, spread_bps: float, cfg: CostConfig, sell: bool = False) -> float:
    """All-in cost of one order: fees plus crossing half the spread plus slippage."""
    value = abs(shares) * price
    return commission(shares, price, cfg, sell) + value * (spread_bps / 2.0 + cfg.slippage_bps) / 1e4


def spread_bps_frame(dollar_volume: pd.DataFrame, fc: CostConfig, window: int = 63) -> pd.DataFrame:
    """Assumed bid-ask spread (bps) per date and symbol, known at the previous close.

    ``flat`` gives every name ``fc.assumed_spread_bps``. ``liquidity`` scales it by
    sqrt(reference $ volume / trailing median $ volume), clipped to [1, spread_max_multiple]:
    a $10M/day name pays ~2.2x the large-cap spread, a $2M/day name the 5x cap.
    """
    if fc.spread_model == "flat":
        return pd.DataFrame(fc.assumed_spread_bps, index=dollar_volume.index, columns=dollar_volume.columns)
    adv = dollar_volume.rolling(window, min_periods=20).median().shift(1)
    mult = np.sqrt(fc.spread_reference_dollar_volume / adv.where(adv > 0)).clip(1.0, fc.spread_max_multiple)
    return fc.assumed_spread_bps * mult.fillna(fc.spread_max_multiple)

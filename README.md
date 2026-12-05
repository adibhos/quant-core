# quantcore

[![CI](https://github.com/adibhos/quant-core/actions/workflows/ci.yml/badge.svg)](https://github.com/adibhos/quant-core/actions/workflows/ci.yml)

Shared infrastructure for my trading-strategy research. Every strategy is its own repository and paper.
Each one installs this package and adds only its own logic: a `Strategy` subclass, a config section and its
study scripts. There's no strategy-specific data loading and no strategy-specific backtest code.

| Strategy repository | Paper | Uses |
|---|---|---|
| [algorithmic-trading](https://github.com/adibhos/algorithmic-trading): statistical-arbitrage pairs, US equities | Research note (5 pages) | Index-membership universe, cost model, risk manager, study runner |
| regime-jump: statistical jump model regimes on ETFs (in progress) | In progress | Fixed ETF universe, limit-order fills, study runner |

## What it provides

```
 Yahoo / IBKR ─► ingest ─► clean + validate ─► point-in-time PricePanel
                                                     │
                       MarketSnapshot (cannot return data after as_of)
                                                     │
            Strategy.on_bar ─► PositionTargets  (the only strategy-specific code)
                                                     │
            RiskManager ── sizing, exposure, VaR / ES / stress, loss limits, kill switch
                                                     │
            EngineCore ── orders = target − book ──► Backtester fills: next open | next close | limit orders
                                                     │
            report · performance · bootstrap / permutation tests · parallel study runner
```

- **Data pipeline** (`quantcore.data`):
  - Raw, clean and reference Parquet layers with a manifest.
  - Incremental ingest from Yahoo or Interactive Brokers.
  - Flag-based cleaning: gaps, bad ticks, missed splits, stale prices.
  - An independent validator (rules V01–V10) with a repair or quarantine path.
  - Point-in-time index membership and eligibility, lagged one day.
  - A fixed-universe mode (`backtest.indices: []`) for ETF strategies. Details: [docs/data_pipeline.md](docs/data_pipeline.md).
  - A separate close-only path for long index-level histories (`quantcore.data.index_series`, v0.4.0), e.g.
    ^GSPC from 1928, whose early bars have open = close and no volume. It has its own rules (dates, values,
    gaps with listed closures, reversing spikes flagged for review) so the stock validator is not weakened.
- **Strategy contract** (`quantcore.strategies.base`):
  - Data is pushed in and never pulled.
  - Strategies output target holdings, not orders.
  - Every position is tagged, so it can be closed on its own.
  - `formation_log()` reports each re-fit for the study tools.
- **Backtester** (`quantcore.engine`):
  - Event-driven, using the same `EngineCore.step` a live engine would run.
  - IBKR commissions, exchange and regulatory fees, spread and slippage. Spreads can scale with each name's liquidity.
  - Dividends, and borrow fees on shorts.
  - Three fill modes: next open, next close, or **limit orders**.
- **Limit orders** (`backtest.fill: limit`), placed at the signal close:
  - An order counts as filled at its limit only if the day's range trades *through* it.
  - If the next open is already past the limit, it fills at the open and pays the spread.
  - Unfilled orders are repriced toward the market each session, then cross the market or are cancelled.
  - Risk exits always go at market.
  - Each fill records its kind, so the share of passive fills is visible.
- **Risk** (`quantcore.risk`):
  - An independent manager that reviews every proposed book: size, exposure, historical VaR, Expected Shortfall, stress replays and loss limits.
  - A latched kill switch: REDUCE, HALT, FLATTEN.
- **Research tools** (`quantcore.analysis`, `quantcore.engine.study`):
  - Performance metrics.
  - Stationary block bootstrap and permutation p-values.
  - A parallel runner for many walk-forward backtests (nulls, sensitivity, synthetic markets).
- **Cross-validation inside a walk-forward window** (`quantcore.analysis.cv`, v0.3.0):
  - Blocked k-fold: each validation fold is one contiguous block; days are never shuffled.
  - Purge and embargo: training sessions within `embargo` sessions of the validation block are dropped.
    Folds index only the window, so nothing after its end can enter (both properties are tested).
  - A default-unless-clearly-better rule: keep the default setting unless the best candidate beats it by more
    than one standard error of the paired fold differences.
  - `WalkForwardTuner` makes that choice at every refit date and logs it, for reporting how often each
    setting was chosen.

## Using it from a strategy package

```python
from dataclasses import dataclass, field
from quantcore.config import PipelineConfig, load_config
from quantcore.engine.backtest import Backtester
from quantcore.engine.study import load_inputs
from quantcore.strategies.base import PositionTarget, Strategy, StrategyOutput

@dataclass(frozen=True)
class MyConfig(PipelineConfig):            # core sections + the strategy's own
    my_strategy: MySection = field(default_factory=MySection)

class MyStrategy(Strategy):
    def __init__(self, cfg: MyConfig): ...
    def on_bar(self, snapshot, book):     # snapshot.history(n) can only see the past
        return StrategyOutput(snapshot.as_of, [PositionTarget("SPY", {"SPY": 100})])
    def on_risk(self, closed, rejected): ...

cfg = load_config("config/pipeline.yaml", cls=MyConfig)
panel, groups = load_inputs(cfg)
result = Backtester(cfg, panel, groups, strategy_factory=MyStrategy).run()
```

A strategy's command line is the core one plus its own commands:
`quantcore.cli.main(argv, prog="mystrat", factory=MyStrategy, config_cls=MyConfig)`.

## Install and test

```bash
python -m venv .venv
.venv\Scripts\activate                 # macOS / Linux: source .venv/bin/activate
pip install -e ".[dev]"
pytest                                 # synthetic data, no network
```

Strategy repositories pin a release:
`pip install "quantcore @ git+https://github.com/adibhos/quant-core@v0.4.0"`.
Pinning keeps old papers reproducible when the core changes.

## Layout

```
src/quantcore/
  config.py, cli.py    typed config (strategies subclass PipelineConfig) and the shared command line
  data/                sources (Yahoo, IBKR), store, universe, calendar, cleaning, validation, repair, panel
  strategies/base.py   the strategy contract
  engine/              costs, portfolio ledger, orders, core session step, backtest (incl. limit orders), report, study runner
  risk/                manager (limits), killswitch (levels), var (VaR / ES / stress, sizing)
  analysis/            performance statistics, bootstrap and permutation tests
tests/                 pytest suite on synthetic data
config/                pipeline.example.yaml (core sections)
```

## Licence and citation

MIT ([LICENSE](LICENSE)). To cite, see [CITATION.cff](CITATION.cff).

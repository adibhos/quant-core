"""quantcore: shared research and trading infrastructure for every strategy.

Layout
------
quantcore.data        Data pipeline: sources -> raw store -> cleaning -> validation -> panels.
quantcore.config      Typed configuration loaded from YAML; strategies subclass PipelineConfig.
quantcore.strategies  The Strategy contract (MarketSnapshot in, PositionTarget out).
quantcore.engine      Event-driven backtester, costs, orders, portfolio, reports, study runner.
quantcore.risk        Independent risk manager, VaR / ES, kill switch.
quantcore.analysis    Performance metrics and Monte Carlo tools.
quantcore.cli         Command-line entry point (``quantcore --help``).
"""

__version__ = "0.1.0"

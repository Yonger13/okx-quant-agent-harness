"""Deterministic event-driven backtest engine, stress tests, and anti-lookahead checks."""

from okxquant.engine.backtest import BacktestEngine
from okxquant.engine.models import (
    BacktestConfig,
    BacktestMetrics,
    BacktestResult,
    EquityPoint,
    FeeCurrencyMode,
    OrderStatus,
    SimulatedOrder,
)
from okxquant.engine.stress import (
    LookaheadCheckResult,
    StressScenarioResult,
    StressSuiteReport,
    run_cost_stress_suite,
    run_lookahead_perturbation_check,
)

__all__ = [
    "BacktestConfig",
    "BacktestEngine",
    "BacktestMetrics",
    "BacktestResult",
    "EquityPoint",
    "FeeCurrencyMode",
    "LookaheadCheckResult",
    "OrderStatus",
    "SimulatedOrder",
    "StressScenarioResult",
    "StressSuiteReport",
    "run_cost_stress_suite",
    "run_lookahead_perturbation_check",
]

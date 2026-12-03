"""Cost/latency stress suites and future-price perturbation anti-lookahead verification."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from pydantic import BaseModel, ConfigDict

from okxquant.domain.types import Candle, InstrumentSpec
from okxquant.engine.backtest import BacktestEngine
from okxquant.engine.models import BacktestConfig, BacktestMetrics
from okxquant.strategy.protocol import Strategy


class StressScenarioResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    scenario: str
    fee_bps: int
    slippage_bps: int
    order_delay_bars: int
    metrics: BacktestMetrics
    normalized_output_hash: str


class StressSuiteReport(BaseModel):
    """Reports ALL cost/latency scenarios without cherry-picking the best."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy_version_id: str
    dataset_id: str
    window_label: str
    scenarios: tuple[StressScenarioResult, ...]


class LookaheadCheckResult(BaseModel):
    """Section 10/14 future-perturbation check result."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    perturb_from_index: int
    orders_prefix_identical: bool
    fills_prefix_identical: bool
    equity_prefix_identical: bool


def run_cost_stress_suite(
    *,
    strategy: Strategy,
    candles: Sequence[Candle],
    instrument: InstrumentSpec,
    base_config: BacktestConfig,
    dataset_id: str = "inline",
    window_label: str = "dev",
    scenarios: Sequence[str] = ("zero_cost", "ref_cost", "double_cost", "delayed_bar"),
) -> StressSuiteReport:
    """Execute zero/reference/double cost and +1 bar latency scenarios on identical data."""
    engine = BacktestEngine()
    results: list[StressScenarioResult] = []

    for name in scenarios:
        if name == "zero_cost":
            cfg = base_config.model_copy(update={"fee_bps": 0, "slippage_bps": 0})
        elif name == "ref_cost":
            cfg = base_config
        elif name == "double_cost":
            cfg = base_config.model_copy(
                update={
                    "fee_bps": base_config.fee_bps * 2,
                    "slippage_bps": base_config.slippage_bps * 2,
                }
            )
        elif name == "delayed_bar":
            cfg = base_config.model_copy(
                update={"order_delay_bars": base_config.order_delay_bars + 1}
            )
        else:
            raise ValueError(f"Unsupported stress scenario: {name!r}")

        bt = engine.run(
            strategy=strategy,
            candles=candles,
            instrument=instrument,
            config=cfg,
            dataset_id=dataset_id,
            window_label=f"{window_label}:{name}",
        )
        results.append(
            StressScenarioResult(
                scenario=name,
                fee_bps=cfg.fee_bps,
                slippage_bps=cfg.slippage_bps,
                order_delay_bars=cfg.order_delay_bars,
                metrics=bt.metrics,
                normalized_output_hash=bt.normalized_output_hash,
            )
        )

    return StressSuiteReport(
        strategy_version_id=strategy.version_id,
        dataset_id=dataset_id,
        window_label=window_label,
        scenarios=tuple(results),
    )


def run_lookahead_perturbation_check(
    *,
    strategy: Strategy,
    candles: Sequence[Candle],
    instrument: InstrumentSpec,
    config: BacktestConfig | None = None,
    perturb_tail_bars: int = 10,
) -> LookaheadCheckResult:
    """Mutate the last N candles sharply and prove all earlier orders, fills, and equity match."""
    ordered = tuple(candles)
    if len(ordered) <= perturb_tail_bars + 2:
        raise ValueError("Not enough candles for future perturbation check")

    perturb_idx = len(ordered) - perturb_tail_bars
    cutoff_ts = ordered[perturb_idx].open_ts_ms

    mutated: list[Candle] = list(ordered[:perturb_idx])
    for bar in ordered[perturb_idx:]:
        mutated.append(
            bar.model_copy(
                update={
                    "open": (bar.open * Decimal("1.5")).quantize(instrument.tick_sz),
                    "high": (bar.high * Decimal("1.6")).quantize(instrument.tick_sz),
                    "low": (bar.low * Decimal("1.4")).quantize(instrument.tick_sz),
                    "close": (bar.close * Decimal("1.5")).quantize(instrument.tick_sz),
                    "volume": bar.volume * Decimal("3"),
                }
            )
        )

    engine = BacktestEngine()
    base_res = engine.run(strategy=strategy, candles=ordered, instrument=instrument, config=config)
    pert_res = engine.run(strategy=strategy, candles=mutated, instrument=instrument, config=config)

    # Orders created strictly before perturb_idx must match identically in creation metadata
    # (note: status/filled_qty could differ if an order was still open across perturb_idx,
    # so we compare all orders created before cutoff_ts AND completed/canceled before cutoff_ts,
    # plus all order creation fields up to cutoff_ts).
    base_order_creations = [
        (o.ord_id, o.side, o.limit_price, o.qty, o.created_bar_ts_ms, o.reason)
        for o in base_res.orders
        if o.created_bar_ts_ms < cutoff_ts
    ]
    pert_order_creations = [
        (o.ord_id, o.side, o.limit_price, o.qty, o.created_bar_ts_ms, o.reason)
        for o in pert_res.orders
        if o.created_bar_ts_ms < cutoff_ts
    ]
    orders_ok = base_order_creations == pert_order_creations

    base_fills = [f for f in base_res.fills if f.ts_ms < cutoff_ts]
    pert_fills = [f for f in pert_res.fills if f.ts_ms < cutoff_ts]
    fills_ok = base_fills == pert_fills

    base_eq = base_res.equity_curve[:perturb_idx]
    pert_eq = pert_res.equity_curve[:perturb_idx]
    eq_ok = base_eq == pert_eq

    return LookaheadCheckResult(
        passed=orders_ok and fills_ok and eq_ok,
        perturb_from_index=perturb_idx,
        orders_prefix_identical=orders_ok,
        fills_prefix_identical=fills_ok,
        equity_prefix_identical=eq_ok,
    )

"""Unit tests for deterministic BacktestEngine, anti-lookahead, baselines, and stress suite."""

from __future__ import annotations

from decimal import Decimal

from okxquant.compiler import compile_strategy_spec
from okxquant.domain import BarInterval, ExecutionPolicy
from okxquant.engine import (
    BacktestConfig,
    BacktestEngine,
    FeeCurrencyMode,
    OrderStatus,
    run_cost_stress_suite,
    run_lookahead_perturbation_check,
)
from okxquant.market import default_btc_usdt_spec, generate_synthetic_candles
from okxquant.spec import StrategySpec
from okxquant.strategy import (
    BuyAndHoldBaselineStrategy,
    FixedSmaBaselineStrategy,
    NoTradeBaselineStrategy,
)


def _sample_dsl_strategy() -> StrategySpec:
    return StrategySpec.model_validate(
        {
            "schema": "strategy/1",
            "hypothesis": "10-bar breakout with volume confirmation and cooldown.",
            "instrument": "BTC-USDT",
            "bar": "15m",
            "enter": [
                "and",
                ["gt", "close", ["lag", ["max", "high", 10], 1]],
                ["gt", "volume", ["lag", ["mean", "volume", 10], 1]],
            ],
            "exit": ["lt", "close", ["lag", ["mean", "close", 6], 1]],
            "target_bps": 2000,
            "cooldown_bars": 2,
            "stop_loss_bps": 200,
            "execution_policy": {
                "limit_offset_bps": 150,
                "order_ttl_bars": 3,
                "rebalance_deadband_bps": 50,
                "min_order_notional": "10",
            },
        }
    )


def test_three_repeat_runs_have_identical_normalized_output_hash() -> None:
    candles = generate_synthetic_candles(bar=BarInterval.M15, count=180)
    instrument = default_btc_usdt_spec()
    strategy = compile_strategy_spec(_sample_dsl_strategy())
    cfg = BacktestConfig(initial_quote=Decimal("1000"), fee_bps=10, slippage_bps=5)
    engine = BacktestEngine()

    r1 = engine.run(
        strategy=strategy, candles=candles, instrument=instrument, config=cfg, run_id="R1"
    )
    r2 = engine.run(
        strategy=strategy, candles=candles, instrument=instrument, config=cfg, run_id="R2"
    )
    r3 = engine.run(
        strategy=strategy, candles=candles, instrument=instrument, config=cfg, run_id="R3"
    )

    assert r1.metrics.total_fills > 0
    assert r1.metrics.invariant_violation_count == 0
    assert r1.normalized_output_hash == r2.normalized_output_hash == r3.normalized_output_hash
    assert r1.ledger_state_hash == r2.ledger_state_hash == r3.ledger_state_hash
    # Signal bar never fills on the same bar (strict anti-lookahead ordering)
    for order in r1.orders:
        for fill in r1.fills:
            if fill.ord_id == order.ord_id:
                assert fill.ts_ms > order.created_bar_ts_ms + BarInterval.M15.duration_ms


def test_future_price_perturbation_has_zero_effect_on_prefix() -> None:
    candles = generate_synthetic_candles(bar=BarInterval.M15, count=160)
    instrument = default_btc_usdt_spec()
    strategy = compile_strategy_spec(_sample_dsl_strategy())
    cfg = BacktestConfig(initial_quote=Decimal("1000"), fee_bps=10, slippage_bps=5)

    check = run_lookahead_perturbation_check(
        strategy=strategy,
        candles=candles,
        instrument=instrument,
        config=cfg,
        perturb_tail_bars=10,
    )
    assert check.passed is True
    assert check.orders_prefix_identical is True
    assert check.fills_prefix_identical is True
    assert check.equity_prefix_identical is True


def test_no_trade_buy_and_hold_and_sma_baselines_on_same_engine() -> None:
    candles = generate_synthetic_candles(bar=BarInterval.M15, count=120)
    instrument = default_btc_usdt_spec()
    engine = BacktestEngine()
    cfg = BacktestConfig(initial_quote=Decimal("1000"), fee_bps=10, slippage_bps=5)

    # 1. NoTrade keeps cash untouched across every bar
    no_trade = engine.run(
        strategy=NoTradeBaselineStrategy(),
        candles=candles,
        instrument=instrument,
        config=cfg,
    )
    assert no_trade.metrics.total_orders == 0
    assert no_trade.metrics.total_fills == 0
    assert no_trade.metrics.final_equity == Decimal("1000")
    assert all(pt.equity_quote == Decimal("1000") for pt in no_trade.equity_curve)

    # 2. BuyAndHold enters once and holds
    bh = engine.run(
        strategy=BuyAndHoldBaselineStrategy(
            target_bps=2000,
            execution_policy=ExecutionPolicy(limit_offset_bps=200),
        ),
        candles=candles,
        instrument=instrument,
        config=cfg,
    )
    assert bh.metrics.total_orders == 1
    assert bh.metrics.total_fills >= 1
    assert bh.metrics.invariant_violation_count == 0

    # 3. Fixed 5/20 SMA baseline runs cleanly on the same Strategy interface
    sma = engine.run(
        strategy=FixedSmaBaselineStrategy(
            execution_policy=ExecutionPolicy(limit_offset_bps=200),
        ),
        candles=candles,
        instrument=instrument,
        config=cfg,
    )
    assert sma.metrics.bars_evaluated == 120
    assert sma.metrics.invariant_violation_count == 0


def test_cost_stress_suite_and_base_fee_mode_and_partial_fills() -> None:
    candles = generate_synthetic_candles(bar=BarInterval.M15, count=180)
    instrument = default_btc_usdt_spec()
    strategy = compile_strategy_spec(_sample_dsl_strategy())
    base_cfg = BacktestConfig(initial_quote=Decimal("1000"), fee_bps=10, slippage_bps=5)

    suite = run_cost_stress_suite(
        strategy=strategy,
        candles=candles,
        instrument=instrument,
        base_config=base_cfg,
    )
    by_name = {s.scenario: s for s in suite.scenarios}
    assert set(by_name) == {"zero_cost", "ref_cost", "double_cost", "delayed_bar"}
    assert by_name["zero_cost"].metrics.total_fees_quote_equiv == Decimal("0")
    assert by_name["zero_cost"].metrics.final_equity >= by_name["ref_cost"].metrics.final_equity
    assert by_name["ref_cost"].metrics.final_equity >= by_name["double_cost"].metrics.final_equity

    # Tight volume_share_cap forces partial fills & TTL cancel with zero invariant errors
    tight_cfg = BacktestConfig(
        initial_quote=Decimal("100000"),
        fee_bps=10,
        slippage_bps=2,
        volume_share_cap=Decimal("0.01"),
        fee_ccy_mode=FeeCurrencyMode.BASE,
    )
    bt_tight = BacktestEngine().run(
        strategy=BuyAndHoldBaselineStrategy(
            target_bps=5000,
            execution_policy=ExecutionPolicy(limit_offset_bps=200, order_ttl_bars=2),
        ),
        candles=candles[:20],
        instrument=instrument,
        config=tight_cfg,
    )
    assert bt_tight.metrics.invariant_violation_count == 0
    assert bt_tight.metrics.total_fills >= 1
    assert any(o.status is OrderStatus.CANCELED for o in bt_tight.orders)

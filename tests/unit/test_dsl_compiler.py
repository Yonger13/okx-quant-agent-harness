"""Unit tests for native Strategy protocol, strategy/1 DSL compiler, and AlphaAgent bounds."""

from __future__ import annotations

from decimal import Decimal

import pytest

from okxquant.compiler import CompilationError, compile_strategy_spec
from okxquant.domain import BarInterval, Candle
from okxquant.spec import ComplexityLimits, StrategySpec
from okxquant.strategy import (
    BuyAndHoldBaselineStrategy,
    FixedSmaBaselineStrategy,
    NoTradeBaselineStrategy,
    Strategy,
    StrategyContext,
)


def _make_candles(closes: list[str], *, volumes: list[str] | None = None) -> tuple[Candle, ...]:
    vols = volumes or ["100"] * len(closes)
    out: list[Candle] = []
    step = BarInterval.M15.duration_ms
    for i, (c_str, v_str) in enumerate(zip(closes, vols, strict=True)):
        c = Decimal(c_str)
        out.append(
            Candle(
                inst_id="BTC-USDT",
                bar=BarInterval.M15,
                open_ts_ms=i * step,
                close_ts_ms=(i + 1) * step,
                open=c,
                high=c + Decimal("5"),
                low=c - Decimal("5"),
                close=c,
                volume=Decimal(v_str),
                confirm=True,
            )
        )
    return tuple(out)


def _base_spec_dict() -> dict[str, object]:
    return {
        "schema": "strategy/1",
        "hypothesis": "Volume-confirmed breakout reduces whipsaw trades.",
        "instrument": "BTC-USDT",
        "bar": "15m",
        "enter": [
            "and",
            ["gt", "close", ["lag", ["max", "high", 3], 1]],
            ["gt", "volume", ["lag", ["mean", "volume", 3], 1]],
        ],
        "exit": ["lt", "close", ["lag", ["mean", "close", 2], 1]],
        "target_bps": 1000,
        "cooldown_bars": 2,
        "stop_loss_bps": 200,
    }


def test_compiled_dsl_and_baselines_share_native_strategy_protocol() -> None:
    spec = StrategySpec.model_validate(_base_spec_dict())
    compiled = compile_strategy_spec(spec)
    assert isinstance(compiled, Strategy)
    assert isinstance(FixedSmaBaselineStrategy(), Strategy)
    assert isinstance(BuyAndHoldBaselineStrategy(), Strategy)
    assert isinstance(NoTradeBaselineStrategy(), Strategy)
    assert compiled.warmup_bars == 4


def test_canonical_hash_matches_for_commuted_and_and_inverted_lt() -> None:
    d1 = _base_spec_dict()
    d2 = {
        **d1,
        "hypothesis": "Different prose explanation for the exact same rule.",
        "enter": [
            "and",
            ["gt", "volume", ["lag", ["mean", "volume", 3], 1]],
            ["lt", ["lag", ["max", "high", 3], 1], "close"],
        ],
    }
    c1 = compile_strategy_spec(StrategySpec.model_validate(d1))
    c2 = compile_strategy_spec(StrategySpec.model_validate(d2))
    assert c1.plan.canonical_hash == c2.plan.canonical_hash


def test_rejects_negative_and_zero_lag_lookahead() -> None:
    bad = {**_base_spec_dict(), "enter": ["gt", "close", ["lag", "close", -1]]}
    with pytest.raises(CompilationError) as exc_info:
        compile_strategy_spec(StrategySpec.model_validate(bad))
    assert any(e.code == "NEGATIVE_OR_ZERO_LAG" for e in exc_info.value.errors)

    zero_lag = {**_base_spec_dict(), "enter": ["gt", "close", ["lag", "close", 0]]}
    with pytest.raises(CompilationError) as exc_info2:
        compile_strategy_spec(StrategySpec.model_validate(zero_lag))
    assert any(e.code == "NEGATIVE_OR_ZERO_LAG" for e in exc_info2.value.errors)


def test_rejects_unknown_operator_and_type_errors() -> None:
    bad_op = {**_base_spec_dict(), "enter": ["eval_python", "close"]}
    with pytest.raises(CompilationError) as exc_info:
        compile_strategy_spec(StrategySpec.model_validate(bad_op))
    assert any(e.code == "UNKNOWN_OPERATOR" for e in exc_info.value.errors)

    bad_root = {**_base_spec_dict(), "enter": ["mean", "close", 5]}
    with pytest.raises(CompilationError) as exc_info2:
        compile_strategy_spec(StrategySpec.model_validate(bad_root))
    assert any(e.code == "ROOT_TYPE_ERROR" for e in exc_info2.value.errors)


def test_alphaagent_complexity_caps_reject_bloated_ast() -> None:
    spec = StrategySpec.model_validate(_base_spec_dict())
    tight_limits = ComplexityLimits(max_ast_depth=3, max_ast_nodes=10, max_numeric_params=2)
    with pytest.raises(CompilationError) as exc_info:
        compile_strategy_spec(spec, limits=tight_limits)
    codes = {e.code for e in exc_info.value.errors}
    assert "COMPLEXITY_DEPTH_EXCEEDED" in codes
    assert "COMPLEXITY_NODES_EXCEEDED" in codes
    assert "COMPLEXITY_PARAMS_EXCEEDED" in codes


def test_compiled_dsl_evaluation_respects_warmup_cooldown_and_stop_loss() -> None:
    spec = StrategySpec.model_validate(_base_spec_dict())
    strategy = compile_strategy_spec(spec)

    # 3 flat bars then a strong breakout with surge volume on bar 4 (index 3)
    candles = _make_candles(
        ["100", "100", "100", "120", "117"],
        volumes=["10", "10", "10", "50", "10"],
    )

    # Before warmup (only 3 bars), must emit None
    assert strategy.on_bar(StrategyContext(history=candles[:3])) is None

    # Bar 4 satisfies breakout & volume filter -> enters 1000 bps
    sig_enter = strategy.on_bar(StrategyContext(history=candles[:4], bars_since_exit=10))
    assert sig_enter is not None
    assert sig_enter.target_bps == 1000
    assert sig_enter.reason == "dsl_enter_signal"

    # During cooldown (bars_since_exit < 2), entry must be blocked
    sig_cooldown = strategy.on_bar(StrategyContext(history=candles[:4], bars_since_exit=1))
    assert sig_cooldown is None

    # Bar 5 drops from 120 to 117 (-2.5% <= -2% stop_loss_bps=200) -> stop loss triggers
    sig_stop = strategy.on_bar(
        StrategyContext(
            history=candles[:5],
            current_target_bps=1000,
            entry_price=Decimal("120"),
            peak_price_since_entry=Decimal("120"),
        )
    )
    assert sig_stop is not None
    assert sig_stop.target_bps == 0
    assert sig_stop.reason == "stop_loss_triggered"

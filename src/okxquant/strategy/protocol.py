"""Native Strategy protocol decoupling execution engines from DSL vs custom Python code.

Both AI-compiled DSL strategies and hand-written personal Python/ML strategies implement
the exact same deterministic ``Strategy`` protocol.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol, runtime_checkable

from okxquant.domain.types import ZERO, Candle, ExecutionPolicy, TargetAllocation


@dataclass(frozen=True)
class StrategyContext:
    """Read-only, lookahead-safe snapshot exposed to a strategy on each confirmed bar close."""

    history: tuple[Candle, ...]
    current_target_bps: int = 0
    current_position_qty: Decimal = ZERO
    entry_price: Decimal | None = None
    peak_price_since_entry: Decimal | None = None
    bars_in_position: int = 0
    bars_since_exit: int = 10_000
    equity_quote: Decimal = Decimal("1000")

    @property
    def current_bar(self) -> Candle:
        if not self.history:
            raise ValueError("StrategyContext history cannot be empty")
        return self.history[-1]


@runtime_checkable
class Strategy(Protocol):
    """Unified deterministic strategy interface for backtest, paper, and demo engines."""

    @property
    def version_id(self) -> str: ...

    @property
    def warmup_bars(self) -> int: ...

    def on_bar(self, ctx: StrategyContext) -> TargetAllocation | None: ...


class NoTradeBaselineStrategy:
    """Sanity baseline that never emits trades (verifies zero-drift cash ledger)."""

    def __init__(self, version_id: str = "baseline/no-trade-v1") -> None:
        self._version_id = version_id

    @property
    def version_id(self) -> str:
        return self._version_id

    @property
    def warmup_bars(self) -> int:
        return 1

    def on_bar(self, ctx: StrategyContext) -> TargetAllocation | None:
        return None


class BuyAndHoldBaselineStrategy:
    """Long-only spot Buy & Hold benchmark allocation."""

    def __init__(
        self,
        *,
        target_bps: int = 1000,
        version_id: str = "baseline/buy-and-hold-v1",
        execution_policy: ExecutionPolicy | None = None,
    ) -> None:
        if not (0 < target_bps <= 10_000):
            raise ValueError("target_bps must be in (0, 10000]")
        self._target_bps = target_bps
        self._version_id = version_id
        self._policy = execution_policy or ExecutionPolicy()

    @property
    def version_id(self) -> str:
        return self._version_id

    @property
    def warmup_bars(self) -> int:
        return 1

    def on_bar(self, ctx: StrategyContext) -> TargetAllocation | None:
        if ctx.current_target_bps == self._target_bps:
            return None
        bar = ctx.current_bar
        return TargetAllocation(
            inst_id=bar.inst_id,
            target_bps=self._target_bps,
            bar_open_ts_ms=bar.open_ts_ms,
            strategy_version_id=self._version_id,
            reason="buy_and_hold_entry",
            execution_policy=self._policy,
        )


class FixedSmaBaselineStrategy:
    """Section 10 fixed 5/20 SMA crossover benchmark (never modified by Research Agent)."""

    def __init__(
        self,
        *,
        fast_window: int = 5,
        slow_window: int = 20,
        target_bps: int = 1000,
        version_id: str = "baseline/sma-5-20-v1",
        execution_policy: ExecutionPolicy | None = None,
    ) -> None:
        if fast_window < 2 or slow_window <= fast_window:
            raise ValueError("Require 2 <= fast_window < slow_window")
        if not (0 < target_bps <= 10_000):
            raise ValueError("target_bps must be in (0, 10000]")
        self._fast = fast_window
        self._slow = slow_window
        self._target_bps = target_bps
        self._version_id = version_id
        self._policy = execution_policy or ExecutionPolicy()

    @property
    def version_id(self) -> str:
        return self._version_id

    @property
    def warmup_bars(self) -> int:
        return self._slow + 1

    def on_bar(self, ctx: StrategyContext) -> TargetAllocation | None:
        if len(ctx.history) < self.warmup_bars:
            return None
        closes = [c.close for c in ctx.history]
        fast_now = sum(closes[-self._fast :], ZERO) / Decimal(self._fast)
        slow_now = sum(closes[-self._slow :], ZERO) / Decimal(self._slow)
        fast_prev = sum(closes[-self._fast - 1 : -1], ZERO) / Decimal(self._fast)
        slow_prev = sum(closes[-self._slow - 1 : -1], ZERO) / Decimal(self._slow)

        bar = ctx.current_bar
        if fast_prev <= slow_prev and fast_now > slow_now and ctx.current_target_bps == 0:
            return TargetAllocation(
                inst_id=bar.inst_id,
                target_bps=self._target_bps,
                bar_open_ts_ms=bar.open_ts_ms,
                strategy_version_id=self._version_id,
                reason="sma_bullish_cross",
                execution_policy=self._policy,
            )
        if fast_prev >= slow_prev and fast_now < slow_now and ctx.current_target_bps > 0:
            return TargetAllocation(
                inst_id=bar.inst_id,
                target_bps=0,
                bar_open_ts_ms=bar.open_ts_ms,
                strategy_version_id=self._version_id,
                reason="sma_bearish_cross",
                execution_policy=self._policy,
            )
        return None

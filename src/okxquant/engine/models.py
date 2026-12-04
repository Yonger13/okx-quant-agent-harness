"""Data models for deterministic backtesting, orders, equity curves, and metrics."""

from __future__ import annotations

from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field, model_validator

from okxquant.domain.types import ZERO, FillEvent, Side, StrictDecimal


class FeeCurrencyMode(StrEnum):
    QUOTE = "quote"
    BASE = "base"


class OrderStatus(StrEnum):
    LIVE = "live"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELED = "canceled"


class BacktestConfig(BaseModel):
    """Explicitly versioned backtest assumptions (cost, slippage, capacity, latency)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    initial_quote: StrictDecimal = Field(default=Decimal("1000"))
    fee_bps: int = Field(default=10, ge=0, le=500)
    slippage_bps: int = Field(default=5, ge=0, le=500)
    volume_share_cap: StrictDecimal = Field(default=Decimal("0.10"))
    fee_ccy_mode: FeeCurrencyMode = FeeCurrencyMode.QUOTE
    order_delay_bars: int = Field(default=1, ge=1, le=10)

    @model_validator(mode="after")
    def _validate_bounds(self) -> BacktestConfig:
        if self.initial_quote <= ZERO:
            raise ValueError("initial_quote must be strictly positive")
        if self.volume_share_cap <= ZERO or self.volume_share_cap > Decimal("1"):
            raise ValueError("volume_share_cap must be in (0, 1]")
        return self


class SimulatedOrder(BaseModel):
    """Immutable snapshot of a simulated resting limit order."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ord_id: str
    intent_seq: int = Field(ge=1)
    strategy_version_id: str
    inst_id: str
    side: Side
    limit_price: StrictDecimal
    qty: StrictDecimal
    filled_qty: StrictDecimal
    status: OrderStatus
    created_bar_ts_ms: int = Field(ge=0)
    eligible_from_bar_idx: int = Field(ge=1)
    expires_at_bar_idx: int = Field(ge=1)
    reason: str = ""


class EquityPoint(BaseModel):
    """Per-bar mark-to-market equity point traceable to the exact ledger."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ts_ms: int = Field(ge=0)
    close_price: StrictDecimal
    quote_available: StrictDecimal
    quote_frozen: StrictDecimal
    base_total: StrictDecimal
    equity_quote: StrictDecimal
    drawdown_bps: int = Field(ge=0)


class BacktestMetrics(BaseModel):
    """Summary performance and integrity metrics computed strictly from ledger outputs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    bars_evaluated: int = Field(ge=0)
    initial_equity: StrictDecimal
    final_equity: StrictDecimal
    net_return_bps: int
    buy_and_hold_return_bps: int
    excess_return_bps: int
    max_drawdown_bps: int = Field(ge=0)
    total_orders: int = Field(ge=0)
    total_fills: int = Field(ge=0)
    turnover_quote: StrictDecimal
    total_fees_quote_equiv: StrictDecimal
    invariant_violation_count: int = Field(ge=0)


class BacktestResult(BaseModel):
    """Complete reproducible backtest output with run-ID-independent normalized hash."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    strategy_version_id: str
    dataset_id: str
    window_label: str
    config: BacktestConfig
    metrics: BacktestMetrics
    orders: tuple[SimulatedOrder, ...]
    fills: tuple[FillEvent, ...]
    equity_curve: tuple[EquityPoint, ...]
    ledger_state_hash: str
    normalized_output_hash: str
    fill_model_version: str = "bar-close-v2"

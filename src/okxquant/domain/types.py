"""Deterministic financial domain models using exact Decimal arithmetic."""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

ZERO = Decimal("0")


def parse_decimal(value: object) -> Decimal:
    """Parse exact decimal values while explicitly rejecting binary floats."""
    if isinstance(value, bool):
        raise TypeError("Boolean is not a valid Decimal value")
    if isinstance(value, float):
        raise TypeError(
            f"Binary float {value!r} is forbidden in financial domain models; "
            "pass a Decimal, int, or decimal string instead"
        )
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ValueError(f"Non-finite Decimal is forbidden: {value!r}")
        return value
    if isinstance(value, (int, str)):
        try:
            parsed = Decimal(str(value).strip())
        except InvalidOperation as exc:
            raise ValueError(f"Invalid decimal representation: {value!r}") from exc
        if not parsed.is_finite():
            raise ValueError(f"Non-finite Decimal is forbidden: {value!r}")
        return parsed
    raise TypeError(f"Unsupported type for Decimal: {type(value).__name__}")


StrictDecimal = Annotated[Decimal, BeforeValidator(parse_decimal)]


class BarInterval(StrEnum):
    """Supported OHLCV bar intervals across research (15m/1h) and live stress testing (1m)."""

    M1 = "1m"
    M5 = "5m"
    M15 = "15m"
    H1 = "1h"
    H4 = "4h"

    @property
    def duration_ms(self) -> int:
        return {
            BarInterval.M1: 60_000,
            BarInterval.M5: 300_000,
            BarInterval.M15: 900_000,
            BarInterval.H1: 3_600_000,
            BarInterval.H4: 14_400_000,
        }[self]


class InstrumentType(StrEnum):
    """Instrument class; v0.1 enforces SPOT while keeping SWAP additive for v0.3+."""

    SPOT = "SPOT"
    SWAP = "SWAP"


class Side(StrEnum):
    BUY = "BUY"
    SELL = "SELL"


class InstrumentSpec(BaseModel):
    """Exchange instrument metadata snapshot (pinned to dataset/run manifest)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    inst_id: str = Field(min_length=3)
    inst_type: InstrumentType = InstrumentType.SPOT
    base_ccy: str = Field(min_length=1)
    quote_ccy: str = Field(min_length=1)
    tick_sz: StrictDecimal
    lot_sz: StrictDecimal
    min_sz: StrictDecimal
    state: str = "live"

    @model_validator(mode="after")
    def _validate_positive_steps(self) -> InstrumentSpec:
        if self.tick_sz <= ZERO or self.lot_sz <= ZERO or self.min_sz <= ZERO:
            raise ValueError("tick_sz, lot_sz, and min_sz must all be positive")
        return self


class Candle(BaseModel):
    """Confirmed OHLCV bar event. Strategies only observe bars with confirm=True."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    inst_id: str = Field(min_length=3)
    bar: BarInterval
    open_ts_ms: int = Field(ge=0)
    close_ts_ms: int = Field(gt=0)
    open: StrictDecimal
    high: StrictDecimal
    low: StrictDecimal
    close: StrictDecimal
    volume: StrictDecimal
    confirm: bool = True
    source: str = "historical"

    @model_validator(mode="after")
    def _validate_ohlcv(self) -> Candle:
        if self.close_ts_ms <= self.open_ts_ms:
            raise ValueError("close_ts_ms must be strictly greater than open_ts_ms")
        if self.open <= ZERO or self.high <= ZERO or self.low <= ZERO or self.close <= ZERO:
            raise ValueError("OHLC prices must be strictly positive")
        if self.high < max(self.open, self.close):
            raise ValueError("high must be >= max(open, close)")
        if self.low > min(self.open, self.close):
            raise ValueError("low must be <= min(open, close)")
        if self.low > self.high:
            raise ValueError("low must be <= high")
        if self.volume < ZERO:
            raise ValueError("volume must be non-negative")
        return self


class ExecutionPolicy(BaseModel):
    """Explicit bridge between target_bps allocations and resting limit orders.

    Uses instrument-agnostic ``limit_offset_bps`` (plus optional tick offset) alongside
    order TTL and rebalance deadband semantics before OMS execution.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    limit_offset_bps: int = Field(default=50, ge=0, le=500)
    limit_offset_ticks: int = Field(default=0, ge=0, le=500)
    order_ttl_bars: int = Field(default=3, ge=1, le=60)
    rebalance_deadband_bps: int = Field(default=50, ge=0, le=5_000)
    min_order_notional: StrictDecimal = Field(default=Decimal("10"))

    @model_validator(mode="after")
    def _validate_notional(self) -> ExecutionPolicy:
        if self.min_order_notional <= ZERO:
            raise ValueError("min_order_notional must be positive")
        return self


class TargetAllocation(BaseModel):
    """Deterministic strategy output representing desired long spot allocation in bps."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    inst_id: str = Field(min_length=3)
    target_bps: int = Field(ge=0, le=10_000)
    bar_open_ts_ms: int = Field(ge=0)
    strategy_version_id: str = Field(min_length=1)
    reason: str = Field(min_length=1)
    execution_policy: ExecutionPolicy = Field(default_factory=ExecutionPolicy)


class FillEvent(BaseModel):
    """Immutable trade fill event keyed globally by (env, inst_id, ord_id, trade_id)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    env: str = Field(min_length=1)
    inst_id: str = Field(min_length=3)
    ord_id: str = Field(min_length=1)
    trade_id: str = Field(min_length=1)
    side: Side
    base_ccy: str = Field(min_length=1)
    quote_ccy: str = Field(min_length=1)
    qty: StrictDecimal
    price: StrictDecimal
    fee_ccy: str = Field(min_length=1)
    fee: StrictDecimal
    ts_ms: int = Field(ge=0)
    feed: str = "paper"

    @model_validator(mode="after")
    def _validate_fill(self) -> FillEvent:
        if self.qty <= ZERO or self.price <= ZERO:
            raise ValueError("qty and price must be strictly positive")
        if self.fee < ZERO:
            raise ValueError("fee magnitude must be non-negative")
        if self.fee_ccy not in {self.base_ccy, self.quote_ccy}:
            raise ValueError(
                f"fee_ccy {self.fee_ccy!r} must match base_ccy or quote_ccy for spot fills"
            )
        return self

    @property
    def dedup_key(self) -> tuple[str, str, str, str]:
        """Channel-independent deduplication key (immune to WS + REST double arrival)."""
        return (self.env, self.inst_id, self.ord_id, self.trade_id)

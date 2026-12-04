"""Pre-trade risk chain following Section 11 exact ordering and boundary rules."""

from __future__ import annotations

from collections import deque
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field

from okxquant.domain.types import (
    ZERO,
    InstrumentSpec,
    InstrumentType,
    Side,
    StrictDecimal,
)
from okxquant.ledger import Ledger
from okxquant.market.live import MarketHealth

BPS_SCALE = Decimal("10000")


class RiskReasonCode(StrEnum):
    ALLOW = "ALLOW"
    EMERGENCY_HALTED = "EMERGENCY_HALTED"
    ENV_NOT_ALLOWED = "ENV_NOT_ALLOWED"
    INSTRUMENT_NOT_ALLOWED = "INSTRUMENT_NOT_ALLOWED"
    INSTRUMENT_NOT_SPOT = "INSTRUMENT_NOT_SPOT"
    INSTRUMENT_NOT_LIVE = "INSTRUMENT_NOT_LIVE"
    MARKET_UNHEALTHY = "MARKET_UNHEALTHY"
    INVALID_MARK_PRICE = "INVALID_MARK_PRICE"
    DRAWDOWN_LIMIT_TRIPPED = "DRAWDOWN_LIMIT_TRIPPED"
    RATE_LIMIT_TRIPPED = "RATE_LIMIT_TRIPPED"
    CONSECUTIVE_REJECTIONS_TRIPPED = "CONSECUTIVE_REJECTIONS_TRIPPED"
    INVALID_ORDER_PRECISION = "INVALID_ORDER_PRECISION"
    BELOW_MIN_SIZE = "BELOW_MIN_SIZE"
    ORDER_NOTIONAL_EXCEEDED = "ORDER_NOTIONAL_EXCEEDED"
    EXPOSURE_CAP_EXCEEDED = "EXPOSURE_CAP_EXCEEDED"
    MAX_OPEN_ORDERS_EXCEEDED = "MAX_OPEN_ORDERS_EXCEEDED"
    INSUFFICIENT_BALANCE = "INSUFFICIENT_BALANCE"


class RiskConfig(BaseModel):
    """Section 11 test-fixture and runtime risk parameters (never investment advice)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed_envs: tuple[str, ...] = ("backtest", "paper", "demo")
    allowed_instruments: tuple[str, ...] = ("BTC-USDT",)
    max_order_notional: StrictDecimal = Field(default=Decimal("100"))
    max_single_instrument_exposure_bps: int = Field(default=2000, gt=0, le=10_000)
    max_open_orders: int = Field(default=2, ge=1, le=50)
    max_drawdown_bps: int = Field(default=500, gt=0, le=10_000)
    max_bar_age_ms: int = Field(default=120_000, ge=1_000)
    max_requests_per_minute: int = Field(default=20, ge=1)
    max_consecutive_rejections: int = Field(default=3, ge=1)
    fee_buffer_bps: int = Field(default=10, ge=0, le=500)


class RiskDecision(BaseModel):
    """Machine-readable audit record for every pre-trade risk check."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allowed: bool
    reason_code: RiskReasonCode
    message: str
    equity_quote: StrictDecimal
    peak_equity_quote: StrictDecimal
    drawdown_bps: int = Field(ge=0)
    halted: bool


class RiskEngine:
    """Stateful pre-trade risk guard enforcing Section 11 exact boundaries.

    Boundary conventions (Section 11):
    - Order notional & single-instrument exposure: ``<=`` limit is ALLOWED, ``>`` is REJECTED.
    - Runtime drawdown: ``>=`` max_drawdown_bps TRIPS the halt breaker immediately.
    """

    def __init__(self, config: RiskConfig, *, initial_equity: Decimal) -> None:
        self._cfg = config
        self._peak_equity = initial_equity
        self._halted = False
        self._halt_reason = ""
        self._consecutive_rejections = 0
        self._req_timestamps: deque[int] = deque()

    @property
    def is_halted(self) -> bool:
        return self._halted

    @property
    def halt_reason(self) -> str:
        return self._halt_reason

    @property
    def peak_equity(self) -> Decimal:
        return self._peak_equity

    def halt(self, reason: str) -> None:
        """Close new-order gate immediately (queries, cancels, and reconcile remain allowed)."""
        self._halted = True
        self._halt_reason = reason

    def reset_halt(self, *, operator: str, reason: str) -> None:
        """Explicit manual reset after verifying recovery evidence."""
        if not operator.strip() or not reason.strip():
            raise ValueError("Operator identity and reset reason are required")
        self._halted = False
        self._halt_reason = ""
        self._consecutive_rejections = 0

    def record_venue_rejection(self) -> None:
        self._consecutive_rejections += 1
        if self._consecutive_rejections >= self._cfg.max_consecutive_rejections:
            self.halt(
                f"Consecutive rejections reached {self._consecutive_rejections}"
            )

    def record_venue_accepted(self) -> None:
        self._consecutive_rejections = 0

    def check_order(
        self,
        *,
        env: str,
        instrument: InstrumentSpec,
        side: Side,
        price: Decimal,
        qty: Decimal,
        ledger: Ledger,
        mark_price: Decimal,
        open_order_count: int,
        pending_buy_qty: Decimal = ZERO,
        market_health: MarketHealth | None = None,
        now_ms: int = 0,
    ) -> RiskDecision:
        if mark_price <= ZERO:
            return self._deny(
                RiskReasonCode.INVALID_MARK_PRICE,
                f"Mark price must be positive, got {mark_price}",
                equity=ZERO,
                dd_bps=0,
            )

        equity = ledger.equity(
            quote_ccy=instrument.quote_ccy,
            mark_prices={instrument.base_ccy: mark_price},
        )
        if equity > self._peak_equity:
            self._peak_equity = equity
        dd_bps = (
            int(((self._peak_equity - equity) / self._peak_equity) * BPS_SCALE)
            if self._peak_equity > ZERO
            else 0
        )

        # 1. Emergency halt check
        if self._halted:
            return self._deny(
                RiskReasonCode.EMERGENCY_HALTED,
                f"Risk engine halted: {self._halt_reason}",
                equity=equity,
                dd_bps=dd_bps,
            )

        # 2. Environment & instrument rules
        if env not in self._cfg.allowed_envs:
            return self._deny(
                RiskReasonCode.ENV_NOT_ALLOWED,
                f"Environment {env!r} not in whitelist {self._cfg.allowed_envs}",
                equity=equity,
                dd_bps=dd_bps,
            )
        if instrument.inst_type is not InstrumentType.SPOT:
            return self._deny(
                RiskReasonCode.INSTRUMENT_NOT_SPOT,
                f"Only SPOT is allowed in v0.2, got {instrument.inst_type.value}",
                equity=equity,
                dd_bps=dd_bps,
            )
        if instrument.inst_id not in self._cfg.allowed_instruments:
            return self._deny(
                RiskReasonCode.INSTRUMENT_NOT_ALLOWED,
                f"Instrument {instrument.inst_id!r} not in whitelist",
                equity=equity,
                dd_bps=dd_bps,
            )
        if instrument.state != "live":
            return self._deny(
                RiskReasonCode.INSTRUMENT_NOT_LIVE,
                f"Instrument {instrument.inst_id!r} state is {instrument.state!r}",
                equity=equity,
                dd_bps=dd_bps,
            )

        # 3. Market health check
        if market_health is not None and not market_health.healthy:
            return self._deny(
                RiskReasonCode.MARKET_UNHEALTHY,
                f"Market feed unhealthy: {market_health.reason}",
                equity=equity,
                dd_bps=dd_bps,
            )

        # 4. Drawdown & frequency circuit breakers (exact >= triggers drawdown halt)
        if dd_bps >= self._cfg.max_drawdown_bps:
            self.halt(f"Drawdown {dd_bps}bps >= halt threshold {self._cfg.max_drawdown_bps}bps")
            return self._deny(
                RiskReasonCode.DRAWDOWN_LIMIT_TRIPPED,
                self._halt_reason,
                equity=equity,
                dd_bps=dd_bps,
            )
        if self._consecutive_rejections >= self._cfg.max_consecutive_rejections:
            self.halt(f"Consecutive rejections {self._consecutive_rejections} hit limit")
            return self._deny(
                RiskReasonCode.CONSECUTIVE_REJECTIONS_TRIPPED,
                self._halt_reason,
                equity=equity,
                dd_bps=dd_bps,
            )
        if now_ms > 0:
            while self._req_timestamps and now_ms - self._req_timestamps[0] >= 60_000:
                self._req_timestamps.popleft()
            if len(self._req_timestamps) >= self._cfg.max_requests_per_minute:
                return self._deny(
                    RiskReasonCode.RATE_LIMIT_TRIPPED,
                    f"Exceeded {self._cfg.max_requests_per_minute} order checks/min",
                    equity=equity,
                    dd_bps=dd_bps,
                )

        # 5. Precision, min size, open orders, notional, exposure & available balance
        if price <= ZERO or qty <= ZERO:
            return self._deny(
                RiskReasonCode.INVALID_ORDER_PRECISION,
                "Order price and qty must be positive",
                equity=equity,
                dd_bps=dd_bps,
            )
        if (price % instrument.tick_sz) != ZERO or (qty % instrument.lot_sz) != ZERO:
            return self._deny(
                RiskReasonCode.INVALID_ORDER_PRECISION,
                f"Price {price} or qty {qty} violates tick_sz/lot_sz",
                equity=equity,
                dd_bps=dd_bps,
            )
        if qty < instrument.min_sz:
            return self._deny(
                RiskReasonCode.BELOW_MIN_SIZE,
                f"Order qty {qty} < min_sz {instrument.min_sz}",
                equity=equity,
                dd_bps=dd_bps,
            )
        if open_order_count >= self._cfg.max_open_orders:
            return self._deny(
                RiskReasonCode.MAX_OPEN_ORDERS_EXCEEDED,
                f"Open orders {open_order_count} >= max {self._cfg.max_open_orders}",
                equity=equity,
                dd_bps=dd_bps,
            )

        notional = price * qty
        if notional > self._cfg.max_order_notional:
            return self._deny(
                RiskReasonCode.ORDER_NOTIONAL_EXCEEDED,
                f"Notional {notional} > max_order_notional {self._cfg.max_order_notional}",
                equity=equity,
                dd_bps=dd_bps,
            )

        fee_mult = Decimal("1") + Decimal(self._cfg.fee_buffer_bps) / BPS_SCALE
        if side is Side.BUY:
            current_base = ledger.balance(instrument.base_ccy).total
            projected_exposure = (current_base + pending_buy_qty + qty) * mark_price
            max_exposure = (
                equity * Decimal(self._cfg.max_single_instrument_exposure_bps) / BPS_SCALE
            )
            if projected_exposure > max_exposure:
                return self._deny(
                    RiskReasonCode.EXPOSURE_CAP_EXCEEDED,
                    f"Projected exposure {projected_exposure} > cap {max_exposure}",
                    equity=equity,
                    dd_bps=dd_bps,
                )
            needed_quote = notional * fee_mult
            avail_quote = ledger.balance(instrument.quote_ccy).available
            if avail_quote < needed_quote:
                return self._deny(
                    RiskReasonCode.INSUFFICIENT_BALANCE,
                    f"Available {instrument.quote_ccy} {avail_quote} < needed {needed_quote}",
                    equity=equity,
                    dd_bps=dd_bps,
                )
        else:
            avail_base = ledger.balance(instrument.base_ccy).available
            if avail_base < qty:
                return self._deny(
                    RiskReasonCode.INSUFFICIENT_BALANCE,
                    f"Available {instrument.base_ccy} {avail_base} < sell qty {qty}",
                    equity=equity,
                    dd_bps=dd_bps,
                )

        if now_ms > 0:
            self._req_timestamps.append(now_ms)

        return RiskDecision(
            allowed=True,
            reason_code=RiskReasonCode.ALLOW,
            message="Passed all pre-trade risk checks",
            equity_quote=equity,
            peak_equity_quote=self._peak_equity,
            drawdown_bps=dd_bps,
            halted=self._halted,
        )

    def _deny(
        self,
        code: RiskReasonCode,
        message: str,
        *,
        equity: Decimal,
        dd_bps: int,
    ) -> RiskDecision:
        return RiskDecision(
            allowed=False,
            reason_code=code,
            message=message,
            equity_quote=equity,
            peak_equity_quote=self._peak_equity,
            drawdown_bps=dd_bps,
            halted=self._halted,
        )

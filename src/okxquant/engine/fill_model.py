"""Shared deterministic bar-close limit fill simulator used by BOTH Backtest and Paper (R11)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from okxquant.domain.types import ZERO, Candle, InstrumentSpec, Side
from okxquant.engine.models import FeeCurrencyMode

BPS_SCALE = Decimal("10000")
FEE_QUANT = Decimal("0.00000001")
FILL_MODEL_VERSION = "bar-close-v2"


def floor_step(value: Decimal, step: Decimal) -> Decimal:
    if value <= ZERO:
        return ZERO
    return (value / step).to_integral_value(rounding=ROUND_FLOOR) * step


def ceil_step(value: Decimal, step: Decimal) -> Decimal:
    if value <= ZERO:
        return ZERO
    return (value / step).to_integral_value(rounding=ROUND_CEILING) * step


@dataclass(frozen=True)
class RestingOrderView:
    """Minimal read-only order snapshot consumed by LimitFillSimulator."""

    ord_id: str
    side: Side
    limit_price: Decimal
    remaining_qty: Decimal
    eligible_from_bar_idx: int
    expires_at_bar_idx: int


@dataclass(frozen=True)
class SimulatedFillDecision:
    """Single deterministic fill or expiration decision emitted by LimitFillSimulator."""

    ord_id: str
    expired: bool
    fill_qty: Decimal = ZERO
    exec_price: Decimal = ZERO
    fee_ccy: str = ""
    fee: Decimal = ZERO
    fee_quote_equiv: Decimal = ZERO
    is_complete: bool = False


class LimitFillSimulator:
    """Versioned bar-close fill model enforcing shared bar volume cap, FIFO queue, and steps.

    R11 guarantees:
    - Backtest and Paper execute the EXACT same capacity, precision, partial-fill, and TTL logic.
    - Total filled quantity across ALL orders on a bar NEVER exceeds
      ``min(bar.volume, bar.volume * volume_share_cap)``.
    - Zero-volume bars fill zero quantity.
    - Partial fills leave remaining quantity resting until filled or expired by TTL.
    """

    def __init__(
        self,
        *,
        fee_bps: int = 10,
        slippage_bps: int = 5,
        volume_share_cap: Decimal = Decimal("0.10"),
        fee_ccy_mode: FeeCurrencyMode = FeeCurrencyMode.QUOTE,
    ) -> None:
        if volume_share_cap <= ZERO or volume_share_cap > Decimal("1"):
            raise ValueError("volume_share_cap must be in (0, 1]")
        self._fee_rate = Decimal(fee_bps) / BPS_SCALE
        self._slip_rate = Decimal(slippage_bps) / BPS_SCALE
        self._volume_share_cap = volume_share_cap
        self._fee_ccy_mode = fee_ccy_mode

    @property
    def version(self) -> str:
        return FILL_MODEL_VERSION

    @property
    def fee_rate(self) -> Decimal:
        return self._fee_rate

    @property
    def volume_share_cap(self) -> Decimal:
        return self._volume_share_cap

    @property
    def fee_ccy_mode(self) -> FeeCurrencyMode:
        return self._fee_ccy_mode

    def evaluate_bar(
        self,
        *,
        bar: Candle,
        bar_idx: int,
        instrument: InstrumentSpec,
        resting_orders: Sequence[RestingOrderView],
    ) -> list[SimulatedFillDecision]:
        """Evaluate resting orders in FIFO order under shared bar volume capacity."""
        decisions: list[SimulatedFillDecision] = []
        # Shared bar capacity capped strictly at <= bar.volume
        total_remaining_cap = (
            min(bar.volume, bar.volume * self._volume_share_cap) if bar.volume > ZERO else ZERO
        )

        for order in resting_orders:
            if bar_idx >= order.expires_at_bar_idx:
                decisions.append(SimulatedFillDecision(ord_id=order.ord_id, expired=True))
                continue

            if bar_idx < order.eligible_from_bar_idx or total_remaining_cap <= ZERO:
                continue

            if order.side is Side.BUY:
                exec_px = ceil_step(
                    bar.close * (Decimal("1") + self._slip_rate), instrument.tick_sz
                )
                price_ok = exec_px <= order.limit_price
            else:
                exec_px = floor_step(
                    bar.close * (Decimal("1") - self._slip_rate), instrument.tick_sz
                )
                if exec_px < instrument.tick_sz:
                    exec_px = instrument.tick_sz
                price_ok = exec_px >= order.limit_price

            if not price_ok:
                continue

            raw_fill = min(order.remaining_qty, total_remaining_cap)
            fill_qty = floor_step(raw_fill, instrument.lot_sz)
            is_final_remainder = fill_qty == order.remaining_qty and fill_qty > ZERO
            if fill_qty <= ZERO or (fill_qty < instrument.min_sz and not is_final_remainder):
                continue

            notional = fill_qty * exec_px
            if self._fee_ccy_mode is FeeCurrencyMode.QUOTE:
                fee_ccy = instrument.quote_ccy
                fee = (notional * self._fee_rate).quantize(FEE_QUANT)
                fee_quote_equiv = fee
            else:
                fee_ccy = instrument.base_ccy
                fee = (fill_qty * self._fee_rate).quantize(FEE_QUANT)
                fee_quote_equiv = fee * exec_px

            new_remaining = order.remaining_qty - fill_qty
            is_complete = new_remaining < instrument.lot_sz
            total_remaining_cap -= fill_qty

            decisions.append(
                SimulatedFillDecision(
                    ord_id=order.ord_id,
                    expired=False,
                    fill_qty=fill_qty,
                    exec_price=exec_px,
                    fee_ccy=fee_ccy,
                    fee=fee,
                    fee_quote_equiv=fee_quote_equiv,
                    is_complete=is_complete,
                )
            )
        return decisions

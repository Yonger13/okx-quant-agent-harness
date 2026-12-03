"""Exact multi-currency spot ledger with order reservation, idempotent fills, and invariants."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal

from okxquant.domain.types import ZERO, FillEvent, Side, parse_decimal


def _dec_str(value: Decimal) -> str:
    normalized = value.normalize()
    if normalized == ZERO:
        return "0"
    return format(normalized, "f")


@dataclass
class Balance:
    """Per-currency available and frozen balances."""

    available: Decimal = ZERO
    frozen: Decimal = ZERO

    @property
    def total(self) -> Decimal:
        return self.available + self.frozen


@dataclass
class OrderReserve:
    """Active balance reservation tied to an order before terminal settlement."""

    ord_id: str
    ccy: str
    reserved_total: Decimal
    remaining_frozen: Decimal
    is_closed: bool = False


@dataclass(frozen=True)
class LedgerEntry:
    """Immutable audit journal record for every ledger state transition."""

    seq: int
    kind: str
    ord_id: str | None
    fill_key: tuple[str, str, str, str] | None
    ccy: str
    available_delta: Decimal
    frozen_delta: Decimal
    ts_ms: int
    note: str = ""


@dataclass(frozen=True)
class InvariantViolation:
    """Structured ledger anomaly consumed by offline diagnose_diff and harness gates."""

    code: str
    message: str
    ccy: str | None = None
    ord_id: str | None = None


class Ledger:
    """Exact Decimal spot ledger immune to binary float drift and duplicate fill channels.

    Design invariants:
    - All inputs pass through ``parse_decimal`` (binary floats raise TypeError).
    - Fills deduplicate strictly on ``(env, inst_id, ord_id, trade_id)`` regardless of feed.
    - Fees deduct from the exact ``fee_ccy`` (quote or base currency).
    - Order reserves release cleanly upon terminal settlement or cancellation.
    """

    def __init__(self, initial_balances: dict[str, Decimal | str | int]) -> None:
        self._balances: dict[str, Balance] = {}
        self._reserves: dict[str, OrderReserve] = {}
        self._seen_fills: set[tuple[str, str, str, str]] = set()
        self._journal: list[LedgerEntry] = []
        self._seq = 0

        for ccy, raw_amount in sorted(initial_balances.items()):
            amount = parse_decimal(raw_amount)
            if amount < ZERO:
                raise ValueError(f"Initial balance for {ccy} cannot be negative: {amount}")
            self._balances[ccy] = Balance(available=amount, frozen=ZERO)

    def _ensure_ccy(self, ccy: str) -> Balance:
        if ccy not in self._balances:
            self._balances[ccy] = Balance(available=ZERO, frozen=ZERO)
        return self._balances[ccy]

    def _record(
        self,
        *,
        kind: str,
        ord_id: str | None,
        fill_key: tuple[str, str, str, str] | None,
        ccy: str,
        available_delta: Decimal,
        frozen_delta: Decimal,
        ts_ms: int,
        note: str = "",
    ) -> None:
        self._seq += 1
        self._journal.append(
            LedgerEntry(
                seq=self._seq,
                kind=kind,
                ord_id=ord_id,
                fill_key=fill_key,
                ccy=ccy,
                available_delta=available_delta,
                frozen_delta=frozen_delta,
                ts_ms=ts_ms,
                note=note,
            )
        )

    def balance(self, ccy: str) -> Balance:
        bal = self._balances.get(ccy)
        if bal is None:
            return Balance(available=ZERO, frozen=ZERO)
        return Balance(available=bal.available, frozen=bal.frozen)

    @property
    def journal(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._journal)

    @property
    def seen_fill_count(self) -> int:
        return len(self._seen_fills)

    def reserve_for_order(
        self,
        *,
        ord_id: str,
        ccy: str,
        amount: Decimal | str | int,
        ts_ms: int,
    ) -> None:
        """Freeze worst-case order funds/assets before transmitting order."""
        amt = parse_decimal(amount)
        if amt <= ZERO:
            raise ValueError(f"Reserve amount must be positive: {amt}")
        if ord_id in self._reserves:
            raise ValueError(f"Reserve already exists for order {ord_id!r}")
        bal = self._ensure_ccy(ccy)
        if bal.available < amt:
            raise ValueError(
                f"Insufficient available {ccy}: need {amt}, have {bal.available}"
            )
        bal.available -= amt
        bal.frozen += amt
        self._reserves[ord_id] = OrderReserve(
            ord_id=ord_id,
            ccy=ccy,
            reserved_total=amt,
            remaining_frozen=amt,
            is_closed=False,
        )
        self._record(
            kind="reserve",
            ord_id=ord_id,
            fill_key=None,
            ccy=ccy,
            available_delta=-amt,
            frozen_delta=amt,
            ts_ms=ts_ms,
        )

    def apply_fill(self, fill: FillEvent, *, close_order: bool = False) -> bool:
        """Apply a fill idempotently.

        Returns ``True`` if the fill was applied, or ``False`` if it was a duplicate.
        """
        key = fill.dedup_key
        if key in self._seen_fills:
            return False
        self._seen_fills.add(key)

        notional = fill.qty * fill.price
        base_bal = self._ensure_ccy(fill.base_ccy)
        quote_bal = self._ensure_ccy(fill.quote_ccy)
        reserve = self._reserves.get(fill.ord_id)

        if fill.side is Side.BUY:
            quote_outflow = notional + (fill.fee if fill.fee_ccy == fill.quote_ccy else ZERO)
            base_inflow = fill.qty - (fill.fee if fill.fee_ccy == fill.base_ccy else ZERO)
            if base_inflow < ZERO:
                raise ValueError("Base fee cannot exceed filled base quantity")

            self._consume_outflow(
                bal=quote_bal,
                reserve=reserve,
                ccy=fill.quote_ccy,
                amount=quote_outflow,
                ord_id=fill.ord_id,
                fill_key=key,
                ts_ms=fill.ts_ms,
            )
            base_bal.available += base_inflow
            self._record(
                kind="fill_credit",
                ord_id=fill.ord_id,
                fill_key=key,
                ccy=fill.base_ccy,
                available_delta=base_inflow,
                frozen_delta=ZERO,
                ts_ms=fill.ts_ms,
                note=f"fee_ccy={fill.fee_ccy},fee={_dec_str(fill.fee)}",
            )
        else:
            base_outflow = fill.qty + (fill.fee if fill.fee_ccy == fill.base_ccy else ZERO)
            quote_inflow = notional - (fill.fee if fill.fee_ccy == fill.quote_ccy else ZERO)
            if quote_inflow < ZERO:
                raise ValueError("Quote fee cannot exceed filled quote notional")

            self._consume_outflow(
                bal=base_bal,
                reserve=reserve,
                ccy=fill.base_ccy,
                amount=base_outflow,
                ord_id=fill.ord_id,
                fill_key=key,
                ts_ms=fill.ts_ms,
            )
            quote_bal.available += quote_inflow
            self._record(
                kind="fill_credit",
                ord_id=fill.ord_id,
                fill_key=key,
                ccy=fill.quote_ccy,
                available_delta=quote_inflow,
                frozen_delta=ZERO,
                ts_ms=fill.ts_ms,
                note=f"fee_ccy={fill.fee_ccy},fee={_dec_str(fill.fee)}",
            )

        if close_order and reserve is not None and not reserve.is_closed:
            self.release_order_reserve(ord_id=fill.ord_id, ts_ms=fill.ts_ms)
        return True

    def _consume_outflow(
        self,
        *,
        bal: Balance,
        reserve: OrderReserve | None,
        ccy: str,
        amount: Decimal,
        ord_id: str,
        fill_key: tuple[str, str, str, str],
        ts_ms: int,
    ) -> None:
        from_frozen = ZERO
        if reserve is not None and reserve.ccy == ccy and reserve.remaining_frozen > ZERO:
            from_frozen = min(reserve.remaining_frozen, amount)
            reserve.remaining_frozen -= from_frozen
            bal.frozen -= from_frozen

        from_available = amount - from_frozen
        if from_available > ZERO:
            if bal.available < from_available:
                raise ValueError(
                    f"Insufficient {ccy} to settle fill {fill_key}: "
                    f"shortfall {from_available - bal.available}"
                )
            bal.available -= from_available

        self._record(
            kind="fill_debit",
            ord_id=ord_id,
            fill_key=fill_key,
            ccy=ccy,
            available_delta=-from_available,
            frozen_delta=-from_frozen,
            ts_ms=ts_ms,
        )

    def release_order_reserve(self, *, ord_id: str, ts_ms: int) -> Decimal:
        """Release any remaining frozen balance when an order reaches a terminal state."""
        reserve = self._reserves.get(ord_id)
        if reserve is None or reserve.is_closed:
            return ZERO
        released = reserve.remaining_frozen
        reserve.remaining_frozen = ZERO
        reserve.is_closed = True
        if released > ZERO:
            bal = self._ensure_ccy(reserve.ccy)
            bal.frozen -= released
            bal.available += released
            self._record(
                kind="release_reserve",
                ord_id=ord_id,
                fill_key=None,
                ccy=reserve.ccy,
                available_delta=released,
                frozen_delta=-released,
                ts_ms=ts_ms,
            )
        return released

    def equity(self, *, quote_ccy: str, mark_prices: dict[str, Decimal | str | int]) -> Decimal:
        """Compute total account equity in quote_ccy (frozen assets counted once)."""
        total = self.balance(quote_ccy).total
        for ccy, bal in self._balances.items():
            if ccy == quote_ccy or bal.total == ZERO:
                continue
            if ccy not in mark_prices:
                raise KeyError(f"Missing mark price for non-zero balance currency {ccy!r}")
            px = parse_decimal(mark_prices[ccy])
            if px <= ZERO:
                raise ValueError(f"Mark price for {ccy!r} must be positive: {px}")
            total += bal.total * px
        return total

    def check_invariants(self) -> list[InvariantViolation]:
        """Verify ledger integrity invariants for offline fault attribution."""
        violations: list[InvariantViolation] = []
        for ccy, bal in sorted(self._balances.items()):
            if bal.available < ZERO:
                violations.append(
                    InvariantViolation(
                        code="NEGATIVE_AVAILABLE",
                        message=f"Negative available balance for {ccy}: {bal.available}",
                        ccy=ccy,
                    )
                )
            if bal.frozen < ZERO:
                violations.append(
                    InvariantViolation(
                        code="NEGATIVE_FROZEN",
                        message=f"Negative frozen balance for {ccy}: {bal.frozen}",
                        ccy=ccy,
                    )
                )

        expected_frozen: dict[str, Decimal] = {}
        for reserve in self._reserves.values():
            if reserve.remaining_frozen < ZERO:
                violations.append(
                    InvariantViolation(
                        code="NEGATIVE_ORDER_RESERVE",
                        message=f"Order {reserve.ord_id} has negative remaining freeze",
                        ccy=reserve.ccy,
                        ord_id=reserve.ord_id,
                    )
                )
            if reserve.is_closed and reserve.remaining_frozen != ZERO:
                violations.append(
                    InvariantViolation(
                        code="DANGLING_CLOSED_RESERVE",
                        message=f"Closed order {reserve.ord_id} retains frozen funds",
                        ccy=reserve.ccy,
                        ord_id=reserve.ord_id,
                    )
                )
            expected_frozen[reserve.ccy] = (
                expected_frozen.get(reserve.ccy, ZERO) + reserve.remaining_frozen
            )

        all_ccys = sorted(set(self._balances) | set(expected_frozen))
        for ccy in all_ccys:
            actual = self.balance(ccy).frozen
            expected = expected_frozen.get(ccy, ZERO)
            if actual != expected:
                violations.append(
                    InvariantViolation(
                        code="FROZEN_MISMATCH",
                        message=f"{ccy} ledger frozen {actual} != sum(reserves) {expected}",
                        ccy=ccy,
                    )
                )
        return violations

    def snapshot_dict(self) -> dict[str, dict[str, str]]:
        """Normalized currency snapshot using canonical decimal strings."""
        return {
            ccy: {
                "available": _dec_str(bal.available),
                "frozen": _dec_str(bal.frozen),
                "total": _dec_str(bal.total),
            }
            for ccy, bal in sorted(self._balances.items())
        }

    def state_hash(self) -> str:
        """Deterministic SHA-256 fingerprint of current balances and seen fill count."""
        payload = {
            "balances": self.snapshot_dict(),
            "seen_fills": sorted(self._seen_fills),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

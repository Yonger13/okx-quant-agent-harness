"""Section 12 startup & reconnect reconciliation merging private WS buffer with REST snapshots."""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from decimal import Decimal
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from okxquant.domain.types import ZERO, StrictDecimal
from okxquant.execution.okx_demo.adapter import OkxDemoAdapter
from okxquant.ledger import Ledger
from okxquant.oms import OrderManager, VenueOrderState
from okxquant.risk import HaltSource, RiskEngine

OKX_STATE_MAP: dict[str, VenueOrderState] = {
    "live": VenueOrderState.LIVE,
    "partially_filled": VenueOrderState.PARTIALLY_FILLED,
    "filled": VenueOrderState.FILLED,
    "canceled": VenueOrderState.CANCELED,
    "mmp_canceled": VenueOrderState.CANCELED,
}


class ReconcileStatus(StrEnum):
    CONVERGED = "CONVERGED"
    UNEXPLAINED_BALANCE_DIFF = "UNEXPLAINED_BALANCE_DIFF"
    UNKNOWN_ORDER_UNRESOLVED = "UNKNOWN_ORDER_UNRESOLVED"
    OPEN_ORDER_MISMATCH = "OPEN_ORDER_MISMATCH"


class BalanceDiff(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    ccy: str
    local_total: StrictDecimal
    venue_total: StrictDecimal
    delta: StrictDecimal
    within_tolerance: bool


class ReconciliationReport(BaseModel):
    """Structured reconciliation outcome deciding whether new-order gate may re-open."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ReconcileStatus
    new_orders_enabled: bool
    unknown_orders_resolved: int = Field(ge=0)
    unknown_orders_remaining: int = Field(ge=0)
    fills_merged: int = Field(ge=0)
    balance_diffs: tuple[BalanceDiff, ...] = Field(default=())
    active_halt_ids: tuple[str, ...] = Field(default=())
    notes: tuple[str, ...] = Field(default=())


class Reconciler:
    """Executes Section 12 startup/reconnect protocol: pause -> merge WS+REST -> verify balance."""

    def __init__(
        self,
        *,
        adapter: OkxDemoAdapter,
        oms: OrderManager,
        ledger: Ledger,
        risk_engine: RiskEngine,
        rounding_tolerance: Decimal = Decimal("0.00000001"),
    ) -> None:
        self._adapter = adapter
        self._oms = oms
        self._ledger = ledger
        self._risk = risk_engine
        self._tolerance = rounding_tolerance

    def reconcile(
        self,
        *,
        inst_id: str,
        buffered_ws_orders: Sequence[dict[str, Any]] = (),
        now_ms: int = 0,
    ) -> ReconciliationReport:
        """Pause entries with a scoped reconcile halt, merge WS+REST, and clear ONLY own halt."""
        reconcile_instance = f"rec-{uuid.uuid4().hex[:10]}"
        self._risk.halt(
            "RECONCILIATION_IN_PROGRESS",
            source=HaltSource.RECONCILER,
            instance_id=reconcile_instance,
            ts_ms=now_ms,
        )
        notes: list[str] = []

        # 1. Resolve any RESPONSE_UNKNOWN / SENDING orders via query-before-decide
        unknown_resolved = 0
        unknown_remaining = 0
        for unk in self._oms.list_unknown_transport_orders():
            queried = self._adapter.query_order(inst_id=inst_id, cl_ord_id=unk.cl_ord_id)
            if queried is None:
                unknown_remaining += 1
                notes.append(f"Order {unk.cl_ord_id} not yet confirmable on venue; staying halted.")
                continue
            mapped = OKX_STATE_MAP.get(str(queried.get("state", "")).lower())
            if mapped is not None:
                self._oms.apply_venue_update(
                    unk.cl_ord_id,
                    venue_state=mapped,
                    ord_id=str(queried.get("ordId") or ""),
                    transport_received=True,
                    ts_ms=now_ms,
                )
                unknown_resolved += 1

        # 2. Fetch REST pending orders (since private WS orders channel has NO initial snapshot)
        pending_rest = self._adapter.fetch_pending_orders(inst_id=inst_id)
        rest_open_cl_ids: set[str] = set()
        for item in pending_rest:
            cl_id = str(item.get("clOrdId") or "")
            if not cl_id:
                continue
            rest_open_cl_ids.add(cl_id)
            mapped = OKX_STATE_MAP.get(str(item.get("state", "")).lower())
            if mapped is not None and self._oms.get_by_cl_ord_id(cl_id) is not None:
                self._oms.apply_venue_update(
                    cl_id,
                    venue_state=mapped,
                    ord_id=str(item.get("ordId") or ""),
                    transport_received=True,
                    ts_ms=now_ms,
                )

        # 3. Merge buffered private WS order updates (monotonic OMS rejects stale regressions)
        for ws_item in buffered_ws_orders:
            cl_id = str(ws_item.get("clOrdId") or "")
            mapped = OKX_STATE_MAP.get(str(ws_item.get("state", "")).lower())
            if cl_id and mapped is not None and self._oms.get_by_cl_ord_id(cl_id) is not None:
                self._oms.apply_venue_update(
                    cl_id,
                    venue_state=mapped,
                    ord_id=str(ws_item.get("ordId") or ""),
                    ts_ms=int(ws_item.get("uTime") or now_ms),
                )

        # 4. Pull recent REST fills and post idempotently to OMS + Ledger
        fills_merged = 0
        for fill in self._adapter.fetch_recent_fills(inst_id=inst_id):
            if self._oms.get_by_cl_ord_id(fill.ord_id) is not None:
                _, applied = self._oms.apply_fill(fill.ord_id, fill)
                if applied:
                    fills_merged += 1
            else:
                if self._ledger.apply_fill(fill):
                    fills_merged += 1

        # 5. Re-check open-order set & per-currency venue balance convergence
        base_ccy, quote_ccy = inst_id.split("-", maxsplit=1)
        venue_bal = self._adapter.fetch_account_balance(ccys=(base_ccy, quote_ccy))
        balance_diffs: list[BalanceDiff] = []
        any_balance_mismatch = False
        for ccy in (base_ccy, quote_ccy):
            local_total = self._ledger.balance(ccy).total
            venue_total = venue_bal.get(ccy, ZERO)
            delta = venue_total - local_total
            ok = abs(delta) <= self._tolerance
            if not ok:
                any_balance_mismatch = True
                notes.append(f"Balance mismatch on {ccy}: local={local_total}, venue={venue_total}")
            balance_diffs.append(
                BalanceDiff(
                    ccy=ccy,
                    local_total=local_total,
                    venue_total=venue_total,
                    delta=delta,
                    within_tolerance=ok,
                )
            )

        local_open_ids = {o.cl_ord_id for o in self._oms.list_open_orders()}
        open_mismatch = local_open_ids != rest_open_cl_ids
        if open_mismatch:
            notes.append(
                f"Open order mismatch: local={sorted(local_open_ids)}, "
                f"venue={sorted(rest_open_cl_ids)}"
            )

        if unknown_remaining > 0:
            status = ReconcileStatus.UNKNOWN_ORDER_UNRESOLVED
        elif any_balance_mismatch:
            status = ReconcileStatus.UNEXPLAINED_BALANCE_DIFF
        elif open_mismatch:
            status = ReconcileStatus.OPEN_ORDER_MISMATCH
        else:
            status = ReconcileStatus.CONVERGED

        enabled = False
        if status is ReconcileStatus.CONVERGED and not self._ledger.check_invariants():
            # R01 fix: ONLY clear THIS reconcile instance; preserve manual & breaker halts!
            self._risk.clear_halt(
                source=HaltSource.RECONCILER,
                instance_id=reconcile_instance,
                operator="reconciler",
                reason="Clean startup/reconnect convergence",
                ts_ms=now_ms,
            )
            enabled = not self._risk.is_halted
            if enabled:
                notes.append("Reconciliation converged cleanly; new-order gate re-opened.")
            else:
                notes.append(
                    "Reconciliation converged, but other active halt reasons remain: "
                    f"{self._risk.halt_reason}"
                )

        return ReconciliationReport(
            status=status,
            new_orders_enabled=enabled,
            unknown_orders_resolved=unknown_resolved,
            unknown_orders_remaining=unknown_remaining,
            fills_merged=fills_merged,
            balance_diffs=tuple(balance_diffs),
            active_halt_ids=tuple(h.halt_id for h in self._risk.active_halts),
            notes=tuple(notes),
        )

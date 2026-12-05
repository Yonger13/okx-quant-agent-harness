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
    UNATTRIBUTED_FILL = "UNATTRIBUTED_FILL"
    UNSETTLED_ORDER_FILLS = "UNSETTLED_ORDER_FILLS"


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

        # 2. Fetch REST pending orders (resolve by clOrdId or venue ordId)
        pending_rest = self._adapter.fetch_pending_orders(inst_id=inst_id)
        rest_open_cl_ids: set[str] = set()
        for item in pending_rest:
            cl_id = str(item.get("clOrdId") or "")
            ord_id = str(item.get("ordId") or "")
            local_order = self._oms.get_by_cl_ord_id(cl_id) if cl_id else None
            if local_order is None and ord_id:
                local_order = self._oms.get_by_ord_id(ord_id, env="demo", inst_id=inst_id)
            resolved_cl = local_order.cl_ord_id if local_order is not None else cl_id
            if not resolved_cl:
                continue
            rest_open_cl_ids.add(resolved_cl)
            mapped = OKX_STATE_MAP.get(str(item.get("state", "")).lower())
            if mapped is not None and local_order is not None:
                self._oms.apply_venue_update(
                    resolved_cl,
                    venue_state=mapped,
                    ord_id=ord_id,
                    transport_received=True,
                    ts_ms=now_ms,
                )

        # 3. Merge buffered private WS order updates (monotonic OMS rejects stale regressions)
        for ws_item in buffered_ws_orders:
            cl_id = str(ws_item.get("clOrdId") or "")
            ord_id = str(ws_item.get("ordId") or "")
            local_order = self._oms.get_by_cl_ord_id(cl_id) if cl_id else None
            if local_order is None and ord_id:
                local_order = self._oms.get_by_ord_id(ord_id, env="demo", inst_id=inst_id)
            mapped = OKX_STATE_MAP.get(str(ws_item.get("state", "")).lower())
            if local_order is not None and mapped is not None:
                self._oms.apply_venue_update(
                    local_order.cl_ord_id,
                    venue_state=mapped,
                    ord_id=ord_id,
                    ts_ms=int(ws_item.get("uTime") or now_ms),
                )

        # 4. Pull recent REST fills: ALWAYS resolve to a single OMS order and commit via OMS TX!
        fills_merged = 0
        unattributed_fills = 0
        for fill in self._adapter.fetch_recent_fills(inst_id=inst_id):
            matched, err_code = self._oms.resolve_order_for_fill(fill)
            if matched is not None:
                _, applied = self._oms.apply_fill(matched.cl_ord_id, fill)
                if applied:
                    fills_merged += 1
            else:
                self._oms.record_unattributed_fill(
                    fill,
                    reason=err_code or "UNKNOWN_ORDER_FOR_FILL",
                    ts_ms=now_ms or fill.ts_ms,
                )
                unattributed_fills += 1
                notes.append(
                    f"Unattributed fill queued ({err_code}): "
                    f"ord_id={fill.ord_id}, trade_id={fill.trade_id}"
                )

        # 5. Re-check open-order set, unsettled orders, pending queue & venue balances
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

        unsettled_orders = self._oms.list_unsettled_orders(inst_id=inst_id)
        if unsettled_orders:
            notes.append(
                "Venue-FILLED orders still awaiting fill settlement: "
                f"{[o.cl_ord_id for o in unsettled_orders]}"
            )
        pending_queue = self._oms.list_pending_reconcile_queue()
        if pending_queue and unattributed_fills == 0:
            notes.append(f"Pending reconcile queue has {len(pending_queue)} unresolved item(s).")

        if unknown_remaining > 0:
            status = ReconcileStatus.UNKNOWN_ORDER_UNRESOLVED
        elif unattributed_fills > 0 or pending_queue:
            status = ReconcileStatus.UNATTRIBUTED_FILL
        elif unsettled_orders:
            status = ReconcileStatus.UNSETTLED_ORDER_FILLS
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

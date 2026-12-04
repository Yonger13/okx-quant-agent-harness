"""Crash-safe Order Management System (Section 11) with split transport/venue states."""

from __future__ import annotations

import hashlib
import sqlite3
from decimal import Decimal
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from okxquant.domain.types import ZERO, FillEvent, Side, StrictDecimal, parse_decimal
from okxquant.ledger import Ledger


class TransportState(StrEnum):
    PENDING_SEND = "PENDING_SEND"
    SENDING = "SENDING"
    RESPONSE_UNKNOWN = "RESPONSE_UNKNOWN"
    RESPONSE_RECEIVED = "RESPONSE_RECEIVED"


class VenueOrderState(StrEnum):
    PENDING_ACK = "PENDING_ACK"
    LIVE = "LIVE"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCELED = "CANCELED"
    REJECTED = "REJECTED"


TERMINAL_VENUE_STATES = frozenset(
    {VenueOrderState.FILLED, VenueOrderState.CANCELED, VenueOrderState.REJECTED}
)


class ManagedOrder(BaseModel):
    """Persisted order tracking local transport state separately from venue lifecycle."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    intent_id: str = Field(min_length=1)
    cl_ord_id: str = Field(min_length=1, max_length=32)
    ord_id: str | None = None
    env: str
    inst_id: str
    side: Side
    price: StrictDecimal
    qty: StrictDecimal
    cum_fill_qty: StrictDecimal = ZERO
    transport_state: TransportState
    venue_state: VenueOrderState
    reserved_ccy: str
    reserved_amount: StrictDecimal
    reject_reason: str | None = None
    late_fill_after_cancel: bool = False
    updated_ts_ms: int = Field(ge=0)

    @property
    def is_terminal(self) -> bool:
        return self.venue_state in TERMINAL_VENUE_STATES


def make_cl_ord_id(env: str, intent_id: str) -> str:
    """Deterministic OKX-compliant alphanumeric clOrdId (<= 32 chars) from intent_id."""
    digest = hashlib.sha256(f"{env}:{intent_id}".encode()).hexdigest()[:24]
    return f"okxq{digest}"


class OrderManager:
    """SQLite-backed OMS enforcing pre-send persistence, idempotency, and monotonic states.

    Guarantees (Section 11):
    - Same ``intent_id`` never produces duplicate orders or double-reserves funds.
    - Order row and ``Ledger.reserve_for_order`` commit BEFORE transmitting to venue.
    - Timeout / crash sets ``TransportState.RESPONSE_UNKNOWN`` (forbids blind resend).
    - Terminal ``VenueOrderState`` can NEVER regress upon delayed/stale WS updates.
    - Late fills arriving after ``CANCELED`` still post idempotently to ``Ledger`` and flag
      ``late_fill_after_cancel=True`` for reconciliation review.
    """

    def __init__(self, db_path: str | Path, ledger: Ledger) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path)
        self._conn.row_factory = sqlite3.Row
        self._ledger = ledger
        self._anomalies: list[str] = []
        self._init_schema()

    def close(self) -> None:
        self._conn.close()

    @property
    def anomalies(self) -> tuple[str, ...]:
        return tuple(self._anomalies)

    def _init_schema(self) -> None:
        with self._conn:
            if self._db_path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS oms_orders (
                    cl_ord_id TEXT PRIMARY KEY,
                    intent_id TEXT NOT NULL UNIQUE,
                    ord_id TEXT,
                    env TEXT NOT NULL,
                    inst_id TEXT NOT NULL,
                    side TEXT NOT NULL,
                    price TEXT NOT NULL,
                    qty TEXT NOT NULL,
                    cum_fill_qty TEXT NOT NULL,
                    transport_state TEXT NOT NULL,
                    venue_state TEXT NOT NULL,
                    reserved_ccy TEXT NOT NULL,
                    reserved_amount TEXT NOT NULL,
                    reject_reason TEXT,
                    late_fill_after_cancel INTEGER NOT NULL DEFAULT 0,
                    updated_ts_ms INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_oms_ord_id ON oms_orders (ord_id);
                """
            )

    def _row_to_order(self, row: sqlite3.Row) -> ManagedOrder:
        return ManagedOrder(
            intent_id=str(row["intent_id"]),
            cl_ord_id=str(row["cl_ord_id"]),
            ord_id=None if row["ord_id"] is None else str(row["ord_id"]),
            env=str(row["env"]),
            inst_id=str(row["inst_id"]),
            side=Side(str(row["side"])),
            price=Decimal(str(row["price"])),
            qty=Decimal(str(row["qty"])),
            cum_fill_qty=Decimal(str(row["cum_fill_qty"])),
            transport_state=TransportState(str(row["transport_state"])),
            venue_state=VenueOrderState(str(row["venue_state"])),
            reserved_ccy=str(row["reserved_ccy"]),
            reserved_amount=Decimal(str(row["reserved_amount"])),
            reject_reason=None if row["reject_reason"] is None else str(row["reject_reason"]),
            late_fill_after_cancel=bool(row["late_fill_after_cancel"]),
            updated_ts_ms=int(row["updated_ts_ms"]),
        )

    def get_by_intent(self, intent_id: str) -> ManagedOrder | None:
        row = self._conn.execute(
            "SELECT * FROM oms_orders WHERE intent_id = ?", (intent_id,)
        ).fetchone()
        return None if row is None else self._row_to_order(row)

    def get_by_cl_ord_id(self, cl_ord_id: str) -> ManagedOrder | None:
        row = self._conn.execute(
            "SELECT * FROM oms_orders WHERE cl_ord_id = ?", (cl_ord_id,)
        ).fetchone()
        return None if row is None else self._row_to_order(row)

    def list_open_orders(self) -> list[ManagedOrder]:
        rows = self._conn.execute(
            """
            SELECT * FROM oms_orders
            WHERE venue_state NOT IN ('FILLED', 'CANCELED', 'REJECTED')
            ORDER BY updated_ts_ms ASC
            """
        ).fetchall()
        return [self._row_to_order(r) for r in rows]

    def list_unknown_transport_orders(self) -> list[ManagedOrder]:
        """Orders whose HTTP send timed out / crashed and require query-before-decide."""
        rows = self._conn.execute(
            """
            SELECT * FROM oms_orders
            WHERE transport_state IN ('SENDING', 'RESPONSE_UNKNOWN')
              AND venue_state NOT IN ('FILLED', 'CANCELED', 'REJECTED')
            """
        ).fetchall()
        return [self._row_to_order(r) for r in rows]

    def create_order_intent(
        self,
        *,
        intent_id: str,
        env: str,
        inst_id: str,
        side: Side,
        price: Decimal | str | int,
        qty: Decimal | str | int,
        reserved_ccy: str,
        reserved_amount: Decimal | str | int,
        ts_ms: int,
    ) -> tuple[ManagedOrder, bool]:
        """Persist order intent & reserve ledger funds BEFORE sending. Returns (order, created)."""
        existing = self.get_by_intent(intent_id)
        if existing is not None:
            return existing, False

        px = parse_decimal(price)
        q = parse_decimal(qty)
        res_amt = parse_decimal(reserved_amount)
        cl_ord_id = make_cl_ord_id(env, intent_id)

        # Reserve funds first so insufficient balance rejects cleanly before DB insert
        self._ledger.reserve_for_order(
            ord_id=cl_ord_id,
            ccy=reserved_ccy,
            amount=res_amt,
            ts_ms=ts_ms,
        )
        try:
            with self._conn:
                self._conn.execute(
                    """
                    INSERT INTO oms_orders (
                        cl_ord_id, intent_id, ord_id, env, inst_id, side, price, qty,
                        cum_fill_qty, transport_state, venue_state, reserved_ccy,
                        reserved_amount, reject_reason, late_fill_after_cancel, updated_ts_ms
                    ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, '0', ?, ?, ?, ?, NULL, 0, ?)
                    """,
                    (
                        cl_ord_id,
                        intent_id,
                        env,
                        inst_id,
                        side.value,
                        str(px),
                        str(q),
                        TransportState.PENDING_SEND.value,
                        VenueOrderState.PENDING_ACK.value,
                        reserved_ccy,
                        str(res_amt),
                        ts_ms,
                    ),
                )
        except Exception:
            self._ledger.release_order_reserve(ord_id=cl_ord_id, ts_ms=ts_ms)
            raise

        created = self.get_by_cl_ord_id(cl_ord_id)
        assert created is not None
        return created, True

    def mark_sending(self, cl_ord_id: str, *, ts_ms: int) -> ManagedOrder:
        order = self._require(cl_ord_id)
        if order.transport_state is not TransportState.PENDING_SEND:
            raise RuntimeError(
                f"Refusing duplicate send for {cl_ord_id}: "
                f"transport_state={order.transport_state.value} (query venue instead)"
            )
        return self._update(
            cl_ord_id,
            transport_state=TransportState.SENDING,
            updated_ts_ms=ts_ms,
        )

    def mark_response_unknown(self, cl_ord_id: str, *, ts_ms: int) -> ManagedOrder:
        """Called on HTTP timeout/network crash; locks order into query-before-decide state."""
        self._require(cl_ord_id)
        return self._update(
            cl_ord_id,
            transport_state=TransportState.RESPONSE_UNKNOWN,
            updated_ts_ms=ts_ms,
        )

    def apply_venue_update(
        self,
        cl_ord_id: str,
        *,
        venue_state: VenueOrderState,
        ts_ms: int,
        ord_id: str | None = None,
        transport_received: bool = False,
        reject_reason: str | None = None,
    ) -> ManagedOrder:
        """Apply REST or WS venue state update while blocking terminal-state regressions."""
        order = self._require(cl_ord_id)
        new_transport = (
            TransportState.RESPONSE_RECEIVED if transport_received else order.transport_state
        )
        new_ord_id = ord_id or order.ord_id

        # Guard against delayed/stale WS messages regressing a terminal order (Section 15)
        if order.venue_state in TERMINAL_VENUE_STATES and venue_state != order.venue_state:
            self._anomalies.append(
                f"stale_regression_ignored:{cl_ord_id}:{order.venue_state.value}->{venue_state.value}"
            )
            return self._update(
                cl_ord_id,
                ord_id=new_ord_id,
                transport_state=new_transport,
                updated_ts_ms=max(order.updated_ts_ms, ts_ms),
            )

        updated = self._update(
            cl_ord_id,
            ord_id=new_ord_id,
            transport_state=new_transport,
            venue_state=venue_state,
            reject_reason=reject_reason or order.reject_reason,
            updated_ts_ms=max(order.updated_ts_ms, ts_ms),
        )

        # Release remaining frozen funds strictly upon verified terminal state
        if venue_state in TERMINAL_VENUE_STATES:
            self._ledger.release_order_reserve(ord_id=cl_ord_id, ts_ms=ts_ms)
        return updated

    def apply_fill(
        self,
        cl_ord_id: str,
        fill: FillEvent,
    ) -> tuple[ManagedOrder, bool]:
        """Apply fill idempotently to Ledger & OMS, enforcing cumulative qty <= order qty."""
        order = self._require(cl_ord_id)
        # Re-key fill.ord_id to cl_ord_id when settling against our local reserve
        ledger_fill = (
            fill if fill.ord_id == cl_ord_id else fill.model_copy(update={"ord_id": cl_ord_id})
        )

        # Pre-check overfill before ledger mutation (only if this fill is unseen)
        applied = self._ledger.apply_fill(ledger_fill, close_order=False)
        if not applied:
            return order, False

        new_cum = order.cum_fill_qty + fill.qty
        if new_cum > order.qty:
            raise ValueError(
                f"Overfill detected on {cl_ord_id}: cum_fill_qty {new_cum} > order qty {order.qty}"
            )

        late_after_cancel = order.late_fill_after_cancel
        new_state = order.venue_state
        if order.venue_state is VenueOrderState.CANCELED:
            late_after_cancel = True
            self._anomalies.append(f"late_fill_after_cancel:{cl_ord_id}:{fill.trade_id}")
        elif new_cum == order.qty:
            new_state = VenueOrderState.FILLED
            self._ledger.release_order_reserve(ord_id=cl_ord_id, ts_ms=fill.ts_ms)
        else:
            new_state = VenueOrderState.PARTIALLY_FILLED

        updated = self._update(
            cl_ord_id,
            cum_fill_qty=new_cum,
            venue_state=new_state,
            late_fill_after_cancel=late_after_cancel,
            updated_ts_ms=max(order.updated_ts_ms, fill.ts_ms),
        )
        return updated, True

    def _require(self, cl_ord_id: str) -> ManagedOrder:
        order = self.get_by_cl_ord_id(cl_ord_id)
        if order is None:
            raise KeyError(f"Unknown cl_ord_id: {cl_ord_id!r}")
        return order

    def _update(
        self,
        cl_ord_id: str,
        *,
        ord_id: str | None = None,
        cum_fill_qty: Decimal | None = None,
        transport_state: TransportState | None = None,
        venue_state: VenueOrderState | None = None,
        reject_reason: str | None = None,
        late_fill_after_cancel: bool | None = None,
        updated_ts_ms: int | None = None,
    ) -> ManagedOrder:
        current = self._require(cl_ord_id)
        with self._conn:
            self._conn.execute(
                """
                UPDATE oms_orders
                SET ord_id = ?, cum_fill_qty = ?, transport_state = ?, venue_state = ?,
                    reject_reason = ?, late_fill_after_cancel = ?, updated_ts_ms = ?
                WHERE cl_ord_id = ?
                """,
                (
                    ord_id if ord_id is not None else current.ord_id,
                    str(cum_fill_qty if cum_fill_qty is not None else current.cum_fill_qty),
                    (transport_state or current.transport_state).value,
                    (venue_state or current.venue_state).value,
                    reject_reason if reject_reason is not None else current.reject_reason,
                    int(
                        late_fill_after_cancel
                        if late_fill_after_cancel is not None
                        else current.late_fill_after_cancel
                    ),
                    updated_ts_ms if updated_ts_ms is not None else current.updated_ts_ms,
                    cl_ord_id,
                ),
            )
        updated = self.get_by_cl_ord_id(cl_ord_id)
        assert updated is not None
        return updated

"""Unified SQLite OMS + Ledger transaction engine solving R01-R04 atomically."""

from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from okxquant.domain.types import ZERO, FillEvent, Side, StrictDecimal, parse_decimal
from okxquant.ledger import (
    Balance,
    DuplicateFillConflictError,
    Ledger,
    LedgerEntry,
    OrderReserve,
    fill_content_hash,
)
from okxquant.risk.engine import HaltRecord, HaltSource

OMS_SCHEMA_VERSION = "2"


class LegacyOmsSchemaError(RuntimeError):
    """Raised when opening an unmigrated legacy v1 OMS SQLite database."""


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
    """Persisted order separating venue lifecycle, settled fills, and remaining reserve."""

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
    remaining_frozen: StrictDecimal = ZERO
    reserve_closed: bool = False
    reject_reason: str | None = None
    late_fill_after_cancel: bool = False
    updated_ts_ms: int = Field(ge=0)

    @property
    def is_terminal(self) -> bool:
        return self.venue_state in TERMINAL_VENUE_STATES

    @property
    def unsettled_qty(self) -> Decimal:
        """For venue-FILLED orders awaiting fill details, remaining quantity not yet posted."""
        if self.venue_state is VenueOrderState.FILLED:
            return max(ZERO, self.qty - self.cum_fill_qty)
        return ZERO


def make_cl_ord_id(env: str, intent_id: str) -> str:
    """Deterministic OKX-compliant alphanumeric clOrdId (<= 32 chars) from intent_id."""
    digest = hashlib.sha256(f"{env}:{intent_id}".encode()).hexdigest()[:24]
    return f"okxq{digest}"


def _encode_fill_key(key: tuple[str, str, str, str]) -> str:
    return json.dumps(list(key), separators=(",", ":"))


def _decode_fill_key(raw: str | None) -> tuple[str, str, str, str] | None:
    if raw is None:
        return None
    parts = json.loads(raw)
    return (str(parts[0]), str(parts[1]), str(parts[2]), str(parts[3]))


class OrderManager:
    """Unified SQLite-backed OMS + Ledger + HaltStore enforcing R01-R04 invariants.

    Guarantees (Section 04):
    - **R01**: Persists multi-source ``halt_reasons`` in SQLite so restarts preserve halts.
    - **R02**: Pre-validates dedup, content conflict, overfill, and balance math on a shadow
      ledger BEFORE committing orders + ledger entries + balances + seen_fills in ONE SQLite
      transaction; rejected fills leave both SQLite and in-memory ``Ledger`` untouched.
    - **R03**: Opening an existing DB automatically reconstructs in-memory ``Ledger`` balances,
      active order reserves, journal, and seen_fills from SQLite — surviving process restarts.
    - **R04**: Separates ``venue_state``, ``cum_fill_qty``, and ``remaining_frozen``; a terminal
      ``FILLED``/``CANCELED``/``REJECTED`` order NEVER regresses back to an active state on
      late/partial fills, and ``FILLED`` reserves stay locked until full quantity settles.
    """

    def __init__(
        self,
        db_path: str | Path,
        ledger: Ledger,
        *,
        account_id: str = "default",
        auto_migrate: bool = False,
    ) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._ledger = ledger
        self._account_id = account_id
        self._anomalies: list[str] = []
        try:
            self._check_or_migrate_legacy_schema(auto_migrate=auto_migrate)
            self._init_schema()
            self._bootstrap_or_recover_ledger()
        except Exception:
            self._conn.close()
            raise

    @classmethod
    def migrate_legacy_db(
        cls,
        db_path: str | Path,
        *,
        backup_path: str | Path | None = None,
        account_id: str = "default",
    ) -> Path:
        """Back up and migrate a v0.2.0 (v1) OMS SQLite DB to v2 without assuming zero freezes."""
        src = Path(db_path)
        if not src.exists():
            raise FileNotFoundError(f"Legacy OMS database not found: {src}")
        bak = Path(backup_path) if backup_path is not None else Path(f"{src}.v1.bak")
        bak.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, bak)

        conn = sqlite3.connect(str(src), isolation_level=None)
        conn.row_factory = sqlite3.Row
        try:
            cls._apply_v1_to_v2_migration(conn, account_id=account_id)
        finally:
            conn.close()
        return bak

    @staticmethod
    def _detect_legacy_v1_columns(conn: sqlite3.Connection) -> set[str] | None:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='oms_orders'"
        ).fetchone()
        if exists is None:
            return None
        cols = {str(r["name"]) for r in conn.execute("PRAGMA table_info(oms_orders)").fetchall()}
        return cols

    @classmethod
    def _apply_v1_to_v2_migration(cls, conn: sqlite3.Connection, *, account_id: str) -> None:
        cols = cls._detect_legacy_v1_columns(conn)
        if cols is None:
            return
        conn.execute("BEGIN IMMEDIATE")
        try:
            if "remaining_frozen" not in cols:
                conn.execute(
                    "ALTER TABLE oms_orders ADD COLUMN remaining_frozen TEXT NOT NULL DEFAULT '0'"
                )
            if "reserve_closed" not in cols:
                conn.execute(
                    "ALTER TABLE oms_orders ADD COLUMN reserve_closed INTEGER NOT NULL DEFAULT 0"
                )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS oms_meta (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS halt_reasons (
                    halt_id TEXT PRIMARY KEY,
                    account_id TEXT NOT NULL,
                    env TEXT NOT NULL,
                    source TEXT NOT NULL,
                    instance_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    cleared_at_ms INTEGER,
                    cleared_by TEXT,
                    clear_note TEXT
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS pending_reconcile_queue (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ord_id TEXT,
                    trade_id TEXT,
                    payload_json TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    ts_ms INTEGER NOT NULL
                )
                """
            )
            rows = conn.execute(
                """
                SELECT cl_ord_id, ord_id, env, inst_id, venue_state,
                       reserved_ccy, reserved_amount, cum_fill_qty, updated_ts_ms
                FROM oms_orders
                """
            ).fetchall()
            needs_reconcile = False
            for r in rows:
                vstate = str(r["venue_state"])
                if vstate in {VenueOrderState.CANCELED.value, VenueOrderState.REJECTED.value}:
                    conn.execute(
                        """
                        UPDATE oms_orders
                        SET remaining_frozen = '0', reserve_closed = 1
                        WHERE cl_ord_id = ?
                        """,
                        (r["cl_ord_id"],),
                    )
                else:
                    # Conservative freeze retention: never assume 0 frozen on unverified v1 orders
                    needs_reconcile = True
                    conn.execute(
                        """
                        UPDATE oms_orders
                        SET remaining_frozen = reserved_amount, reserve_closed = 0
                        WHERE cl_ord_id = ?
                        """,
                        (r["cl_ord_id"],),
                    )
                    conn.execute(
                        """
                        INSERT INTO pending_reconcile_queue (
                            ord_id, trade_id, payload_json, reason, ts_ms
                        ) VALUES (?, NULL, ?, ?, ?)
                        """,
                        (
                            str(r["ord_id"] or r["cl_ord_id"]),
                            json.dumps(
                                {
                                    "cl_ord_id": str(r["cl_ord_id"]),
                                    "ord_id": r["ord_id"],
                                    "env": str(r["env"]),
                                    "inst_id": str(r["inst_id"]),
                                    "venue_state": vstate,
                                    "reserved_ccy": str(r["reserved_ccy"]),
                                    "reserved_amount": str(r["reserved_amount"]),
                                },
                                sort_keys=True,
                            ),
                            "LEGACY_V1_ORDER_RECONCILE_REQUIRED",
                            int(r["updated_ts_ms"]),
                        ),
                    )
            if needs_reconcile:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO halt_reasons (
                        halt_id, account_id, env, source, instance_id, reason,
                        created_at_ms, cleared_at_ms, cleared_by, clear_note
                    ) VALUES (?, ?, '*', ?, 'legacy_migration', ?, 1, NULL, NULL, NULL)
                    """,
                    (
                        f"{HaltSource.OMS_CONFLICT.value}:legacy_migration",
                        account_id,
                        HaltSource.OMS_CONFLICT.value,
                        "Legacy v1 OMS schema migrated; reconcile balances & fills before trading",
                    ),
                )
            conn.execute(
                "INSERT OR REPLACE INTO oms_meta (key, value_json) VALUES (?, ?)",
                ("schema_version", json.dumps(OMS_SCHEMA_VERSION)),
            )
            conn.execute("COMMIT")
        except Exception:
            conn.execute("ROLLBACK")
            raise

    def _check_or_migrate_legacy_schema(self, *, auto_migrate: bool) -> None:
        cols = self._detect_legacy_v1_columns(self._conn)
        if cols is None:
            return
        missing = {"remaining_frozen", "reserve_closed"} - cols
        if not missing:
            return
        if not auto_migrate:
            raise LegacyOmsSchemaError(
                f"Legacy v1 OMS SQLite schema detected at {self._db_path!r} "
                f"(missing columns: {sorted(missing)}). Refusing to assume zero freezes or "
                "partial fills. Back up and migrate first via "
                "OrderManager.migrate_legacy_db(db_path) or pass auto_migrate=True, "
                "then reconcile against venue balances before enabling new orders."
            )
        if self._db_path != ":memory:":
            bak = Path(f"{self._db_path}.v1.bak")
            if not bak.exists():
                shutil.copy2(self._db_path, bak)
        self._apply_v1_to_v2_migration(self._conn, account_id=self._account_id)

    def close(self) -> None:
        self._conn.close()

    @property
    def anomalies(self) -> tuple[str, ...]:
        return tuple(self._anomalies)

    @property
    def ledger(self) -> Ledger:
        return self._ledger

    def _init_schema(self) -> None:
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS oms_meta (
                key TEXT PRIMARY KEY,
                value_json TEXT NOT NULL
            );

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
                remaining_frozen TEXT NOT NULL DEFAULT '0',
                reserve_closed INTEGER NOT NULL DEFAULT 0,
                reject_reason TEXT,
                late_fill_after_cancel INTEGER NOT NULL DEFAULT 0,
                updated_ts_ms INTEGER NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_oms_ord_id ON oms_orders (ord_id);

            CREATE TABLE IF NOT EXISTS ledger_balances (
                ccy TEXT PRIMARY KEY,
                available TEXT NOT NULL,
                frozen TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ledger_entries (
                seq INTEGER PRIMARY KEY,
                kind TEXT NOT NULL,
                ord_id TEXT,
                fill_key TEXT,
                ccy TEXT NOT NULL,
                available_delta TEXT NOT NULL,
                frozen_delta TEXT NOT NULL,
                ts_ms INTEGER NOT NULL,
                note TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ledger_seen_fills (
                dedup_key TEXT PRIMARY KEY,
                content_hash TEXT NOT NULL,
                ord_id TEXT NOT NULL,
                trade_id TEXT NOT NULL,
                ts_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS raw_venue_reports (
                recv_seq INTEGER PRIMARY KEY AUTOINCREMENT,
                kind TEXT NOT NULL,
                cl_ord_id TEXT,
                ord_id TEXT,
                payload_json TEXT NOT NULL,
                status TEXT NOT NULL,
                error_note TEXT,
                ts_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS halt_reasons (
                halt_id TEXT PRIMARY KEY,
                account_id TEXT NOT NULL,
                env TEXT NOT NULL,
                source TEXT NOT NULL,
                instance_id TEXT NOT NULL,
                reason TEXT NOT NULL,
                created_at_ms INTEGER NOT NULL,
                cleared_at_ms INTEGER,
                cleared_by TEXT,
                clear_note TEXT
            );

            CREATE TABLE IF NOT EXISTS pending_reconcile_queue (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ord_id TEXT,
                trade_id TEXT,
                payload_json TEXT NOT NULL,
                reason TEXT NOT NULL,
                ts_ms INTEGER NOT NULL
            );
            """
        )

    def _bootstrap_or_recover_ledger(self) -> None:
        """Seed fresh DB from initial ledger, OR recover ledger state from existing SQLite DB."""
        existing = self._conn.execute(
            "SELECT ccy, available, frozen FROM ledger_balances"
        ).fetchall()
        if not existing:
            # Check whether this DB was just migrated from legacy v1 with unclosed order reserves
            migrated_orders = self._conn.execute(
                """
                SELECT cl_ord_id, reserved_ccy, reserved_amount, remaining_frozen, reserve_closed
                FROM oms_orders
                """
            ).fetchall()
            if migrated_orders:
                for mr in migrated_orders:
                    rem = Decimal(str(mr["remaining_frozen"]))
                    if not bool(mr["reserve_closed"]) and rem > ZERO:
                        self._ledger.reserve_for_order(
                            ord_id=str(mr["cl_ord_id"]),
                            ccy=str(mr["reserved_ccy"]),
                            amount=rem,
                            ts_ms=1,
                        )
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                snap = self._ledger.snapshot_dict()
                self._conn.execute(
                    "INSERT OR REPLACE INTO oms_meta (key, value_json) VALUES (?, ?)",
                    ("schema_version", json.dumps(OMS_SCHEMA_VERSION)),
                )
                self._conn.execute(
                    "INSERT OR REPLACE INTO oms_meta (key, value_json) VALUES (?, ?)",
                    ("initial_balances", json.dumps(snap, sort_keys=True)),
                )
                for ccy, info in snap.items():
                    self._conn.execute(
                        "INSERT INTO ledger_balances (ccy, available, frozen) VALUES (?, ?, ?)",
                        (ccy, info["available"], info["frozen"]),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
            return

        # Recover complete ledger projection from durable SQLite tables (R03)
        balances = {
            str(r["ccy"]): Balance(
                available=Decimal(str(r["available"])),
                frozen=Decimal(str(r["frozen"])),
            )
            for r in existing
        }
        order_rows = self._conn.execute(
            """
            SELECT cl_ord_id, reserved_ccy, reserved_amount, remaining_frozen, reserve_closed
            FROM oms_orders
            """
        ).fetchall()
        reserves: dict[str, OrderReserve] = {
            str(r["cl_ord_id"]): OrderReserve(
                ord_id=str(r["cl_ord_id"]),
                ccy=str(r["reserved_ccy"]),
                reserved_total=Decimal(str(r["reserved_amount"])),
                remaining_frozen=Decimal(str(r["remaining_frozen"])),
                is_closed=bool(r["reserve_closed"]),
            )
            for r in order_rows
        }
        seen_rows = self._conn.execute(
            "SELECT dedup_key, content_hash FROM ledger_seen_fills"
        ).fetchall()
        seen_fills: dict[tuple[str, str, str, str], str] = {}
        for sr in seen_rows:
            decoded = _decode_fill_key(str(sr["dedup_key"]))
            if decoded is not None:
                seen_fills[decoded] = str(sr["content_hash"])

        entry_rows = self._conn.execute(
            "SELECT * FROM ledger_entries ORDER BY seq ASC"
        ).fetchall()
        journal = [
            LedgerEntry(
                seq=int(er["seq"]),
                kind=str(er["kind"]),
                ord_id=None if er["ord_id"] is None else str(er["ord_id"]),
                fill_key=_decode_fill_key(er["fill_key"]),
                ccy=str(er["ccy"]),
                available_delta=Decimal(str(er["available_delta"])),
                frozen_delta=Decimal(str(er["frozen_delta"])),
                ts_ms=int(er["ts_ms"]),
                note=str(er["note"]),
            )
            for er in entry_rows
        ]
        self._ledger.replace_state(
            balances=balances,
            reserves=reserves,
            seen_fills=seen_fills,
            journal=journal,
        )
        violations = self._ledger.check_invariants()
        if violations:
            raise RuntimeError(
                f"Recovered ledger failed invariant check: {[v.code for v in violations]}"
            )

    def _sync_ledger_tables_in_tx(
        self,
        shadow: Ledger,
        *,
        prev_journal_len: int,
        new_seen_fill: tuple[tuple[str, str, str, str], str, str, str, int] | None = None,
    ) -> None:
        """Write balances, new journal entries, and new seen fill key inside an open SQLite tx."""
        for ccy, info in shadow.snapshot_dict().items():
            self._conn.execute(
                """
                INSERT INTO ledger_balances (ccy, available, frozen)
                VALUES (?, ?, ?)
                ON CONFLICT(ccy) DO UPDATE SET
                    available = excluded.available,
                    frozen = excluded.frozen
                """,
                (ccy, info["available"], info["frozen"]),
            )
        for entry in shadow.journal[prev_journal_len:]:
            self._conn.execute(
                """
                INSERT INTO ledger_entries (
                    seq, kind, ord_id, fill_key, ccy, available_delta, frozen_delta, ts_ms, note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    entry.seq,
                    entry.kind,
                    entry.ord_id,
                    None if entry.fill_key is None else _encode_fill_key(entry.fill_key),
                    entry.ccy,
                    str(entry.available_delta),
                    str(entry.frozen_delta),
                    entry.ts_ms,
                    entry.note,
                ),
            )
        if new_seen_fill is not None:
            key, digest, ord_id, trade_id, ts_ms = new_seen_fill
            self._conn.execute(
                """
                INSERT INTO ledger_seen_fills (dedup_key, content_hash, ord_id, trade_id, ts_ms)
                VALUES (?, ?, ?, ?, ?)
                """,
                (_encode_fill_key(key), digest, ord_id, trade_id, ts_ms),
            )

    def _record_raw_report(
        self,
        *,
        kind: str,
        cl_ord_id: str | None,
        ord_id: str | None,
        payload: dict[str, Any],
        status: str,
        error_note: str | None,
        ts_ms: int,
        in_tx: bool = False,
    ) -> None:
        if not in_tx:
            self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO raw_venue_reports (
                    kind, cl_ord_id, ord_id, payload_json, status, error_note, ts_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    kind,
                    cl_ord_id,
                    ord_id,
                    json.dumps(payload, sort_keys=True, ensure_ascii=False),
                    status,
                    error_note,
                    ts_ms,
                ),
            )
            if not in_tx:
                self._conn.execute("COMMIT")
        except Exception:
            if not in_tx:
                self._conn.execute("ROLLBACK")
            raise

    # --- HaltStore implementation (R01 persistence) ---

    def persist_halt(self, record: HaltRecord) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO halt_reasons (
                    halt_id, account_id, env, source, instance_id,
                    reason, created_at_ms, cleared_at_ms, cleared_by, clear_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL)
                ON CONFLICT(halt_id) DO UPDATE SET
                    reason = excluded.reason,
                    created_at_ms = excluded.created_at_ms,
                    cleared_at_ms = NULL,
                    cleared_by = NULL,
                    clear_note = NULL
                """,
                (
                    record.halt_id,
                    record.account_id,
                    record.env,
                    record.source.value,
                    record.instance_id,
                    record.reason,
                    record.created_at_ms,
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def clear_persisted_halt(
        self,
        *,
        halt_id: str,
        cleared_at_ms: int,
        cleared_by: str,
        clear_note: str,
    ) -> bool:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            cur = self._conn.execute(
                """
                UPDATE halt_reasons
                SET cleared_at_ms = ?, cleared_by = ?, clear_note = ?
                WHERE halt_id = ? AND cleared_at_ms IS NULL
                """,
                (cleared_at_ms, cleared_by, clear_note, halt_id),
            )
            self._conn.execute("COMMIT")
            return cur.rowcount > 0
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def load_active_halts(self) -> list[HaltRecord]:
        rows = self._conn.execute(
            "SELECT * FROM halt_reasons WHERE cleared_at_ms IS NULL ORDER BY created_at_ms ASC"
        ).fetchall()
        return [
            HaltRecord(
                halt_id=str(r["halt_id"]),
                account_id=str(r["account_id"]),
                env=str(r["env"]),
                source=HaltSource(str(r["source"])),
                instance_id=str(r["instance_id"]),
                reason=str(r["reason"]),
                created_at_ms=int(r["created_at_ms"]),
            )
            for r in rows
        ]

    def enqueue_unmatched_report(
        self,
        *,
        ord_id: str | None,
        trade_id: str | None,
        payload: dict[str, Any],
        reason: str,
        ts_ms: int,
    ) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO pending_reconcile_queue (ord_id, trade_id, payload_json, reason, ts_ms)
                VALUES (?, ?, ?, ?, ?)
                """,
                (ord_id, trade_id, json.dumps(payload, sort_keys=True), reason, ts_ms),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_pending_reconcile_queue(self) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM pending_reconcile_queue ORDER BY id ASC"
        ).fetchall()
        return [dict(r) for r in rows]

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
            remaining_frozen=Decimal(str(row["remaining_frozen"])),
            reserve_closed=bool(row["reserve_closed"]),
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

    def get_by_ord_id(
        self,
        ord_id: str,
        *,
        env: str | None = None,
        inst_id: str | None = None,
    ) -> ManagedOrder | None:
        if env is not None and inst_id is not None:
            row = self._conn.execute(
                "SELECT * FROM oms_orders WHERE ord_id = ? AND env = ? AND inst_id = ?",
                (ord_id, env, inst_id),
            ).fetchone()
        else:
            row = self._conn.execute(
                "SELECT * FROM oms_orders WHERE ord_id = ?", (ord_id,)
            ).fetchone()
        return None if row is None else self._row_to_order(row)

    def resolve_order_for_fill(
        self,
        fill: FillEvent,
        *,
        cl_ord_id_hint: str | None = None,
    ) -> tuple[ManagedOrder | None, str | None]:
        """Resolve local cl_ord_id or venue ord_id scoped strictly by (env, inst_id)."""
        if cl_ord_id_hint:
            row = self._conn.execute(
                "SELECT * FROM oms_orders WHERE cl_ord_id = ? AND env = ? AND inst_id = ?",
                (cl_ord_id_hint, fill.env, fill.inst_id),
            ).fetchone()
            if row is not None:
                return self._row_to_order(row), None

        by_cl = self._conn.execute(
            "SELECT * FROM oms_orders WHERE cl_ord_id = ? AND env = ? AND inst_id = ?",
            (fill.ord_id, fill.env, fill.inst_id),
        ).fetchone()
        if by_cl is not None:
            return self._row_to_order(by_cl), None

        by_venue = self._conn.execute(
            "SELECT * FROM oms_orders WHERE ord_id = ? AND env = ? AND inst_id = ?",
            (fill.ord_id, fill.env, fill.inst_id),
        ).fetchall()
        if len(by_venue) == 1:
            return self._row_to_order(by_venue[0]), None
        if len(by_venue) > 1:
            return None, "AMBIGUOUS_VENUE_ORD_ID"
        return None, "UNKNOWN_ORDER_FOR_FILL"

    def record_unattributed_fill(
        self,
        fill: FillEvent,
        *,
        reason: str,
        ts_ms: int,
    ) -> None:
        """Persist unattributed/foreign fill to pending queue + OMS_CONFLICT halt (never Ledger)."""
        self._record_raw_report(
            kind="fill",
            cl_ord_id=None,
            ord_id=fill.ord_id,
            payload=fill.model_dump(mode="json"),
            status="unattributed_queued",
            error_note=reason,
            ts_ms=ts_ms,
        )
        self.enqueue_unmatched_report(
            ord_id=fill.ord_id,
            trade_id=fill.trade_id,
            payload=fill.model_dump(mode="json"),
            reason=reason,
            ts_ms=ts_ms,
        )
        self.persist_halt(
            HaltRecord(
                halt_id=f"{HaltSource.OMS_CONFLICT.value}:unattributed:{fill.ord_id}:{fill.trade_id}",
                account_id=self._account_id,
                env=fill.env,
                source=HaltSource.OMS_CONFLICT,
                instance_id=f"unattributed:{fill.ord_id}:{fill.trade_id}",
                reason=(
                    f"Unattributed fill ({reason}): ord_id={fill.ord_id}, trade_id={fill.trade_id}"
                ),
                created_at_ms=ts_ms,
            )
        )

    def list_unsettled_orders(self, *, inst_id: str | None = None) -> list[ManagedOrder]:
        """Return venue-FILLED orders whose settled fill quantity is still below order qty."""
        if inst_id is not None:
            rows = self._conn.execute(
                """
                SELECT * FROM oms_orders
                WHERE venue_state = 'FILLED' AND inst_id = ?
                ORDER BY updated_ts_ms ASC
                """,
                (inst_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM oms_orders
                WHERE venue_state = 'FILLED'
                ORDER BY updated_ts_ms ASC
                """
            ).fetchall()
        return [o for o in (self._row_to_order(r) for r in rows) if o.unsettled_qty > ZERO]

    def list_all_orders(self) -> list[ManagedOrder]:
        rows = self._conn.execute(
            "SELECT * FROM oms_orders ORDER BY updated_ts_ms ASC, cl_ord_id ASC"
        ).fetchall()
        return [self._row_to_order(r) for r in rows]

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
        """Atomically persist order intent AND ledger reserve BEFORE transmitting."""
        existing = self.get_by_intent(intent_id)
        if existing is not None:
            return existing, False

        px = parse_decimal(price)
        q = parse_decimal(qty)
        res_amt = parse_decimal(reserved_amount)
        cl_ord_id = make_cl_ord_id(env, intent_id)

        shadow = self._ledger.clone()
        prev_len = len(shadow.journal)
        shadow.reserve_for_order(
            ord_id=cl_ord_id,
            ccy=reserved_ccy,
            amount=res_amt,
            ts_ms=ts_ms,
        )
        violations = shadow.check_invariants()
        if violations:
            raise RuntimeError(f"Reserve invariant error: {violations}")

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO oms_orders (
                    cl_ord_id, intent_id, ord_id, env, inst_id, side, price, qty,
                    cum_fill_qty, transport_state, venue_state, reserved_ccy,
                    reserved_amount, remaining_frozen, reserve_closed,
                    reject_reason, late_fill_after_cancel, updated_ts_ms
                ) VALUES (?, ?, NULL, ?, ?, ?, ?, ?, '0', ?, ?, ?, ?, ?, 0, NULL, 0, ?)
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
                    str(res_amt),
                    ts_ms,
                ),
            )
            self._sync_ledger_tables_in_tx(shadow, prev_journal_len=prev_len)
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

        self._ledger.restore_from(shadow)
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
        return self._update_simple(
            cl_ord_id,
            transport_state=TransportState.SENDING,
            updated_ts_ms=ts_ms,
        )

    def mark_response_unknown(self, cl_ord_id: str, *, ts_ms: int) -> ManagedOrder:
        self._require(cl_ord_id)
        return self._update_simple(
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
        """Apply REST/WS order state atomically while preventing terminal regressions (R04)."""
        order = self._require(cl_ord_id)
        new_transport = (
            TransportState.RESPONSE_RECEIVED if transport_received else order.transport_state
        )
        new_ord_id = ord_id or order.ord_id

        # Terminal states NEVER regress on delayed/stale WS updates
        if order.venue_state in TERMINAL_VENUE_STATES and venue_state != order.venue_state:
            self._anomalies.append(
                f"stale_regression_ignored:{cl_ord_id}:{order.venue_state.value}->{venue_state.value}"
            )
            return self._update_simple(
                cl_ord_id,
                ord_id=new_ord_id,
                transport_state=new_transport,
                updated_ts_ms=max(order.updated_ts_ms, ts_ms),
            )

        shadow = self._ledger.clone()
        prev_len = len(shadow.journal)

        # R04: Release reserve on CANCELED/REJECTED, OR on FILLED ONLY when cum_fill_qty == qty!
        should_release = venue_state in {VenueOrderState.CANCELED, VenueOrderState.REJECTED} or (
            venue_state is VenueOrderState.FILLED and order.cum_fill_qty >= order.qty
        )
        if should_release:
            shadow.release_order_reserve(ord_id=cl_ord_id, ts_ms=ts_ms)

        res_snap = shadow.reserve_snapshot(cl_ord_id)
        rem_frozen = res_snap.remaining_frozen if res_snap is not None else ZERO
        res_closed = res_snap.is_closed if res_snap is not None else True

        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                UPDATE oms_orders
                SET ord_id = ?, transport_state = ?, venue_state = ?,
                    remaining_frozen = ?, reserve_closed = ?,
                    reject_reason = ?, updated_ts_ms = ?
                WHERE cl_ord_id = ?
                """,
                (
                    new_ord_id,
                    new_transport.value,
                    venue_state.value,
                    str(rem_frozen),
                    int(res_closed),
                    reject_reason if reject_reason is not None else order.reject_reason,
                    max(order.updated_ts_ms, ts_ms),
                    cl_ord_id,
                ),
            )
            self._sync_ledger_tables_in_tx(shadow, prev_journal_len=prev_len)
            self._record_raw_report(
                kind="venue_update",
                cl_ord_id=cl_ord_id,
                ord_id=new_ord_id,
                payload={"venue_state": venue_state.value, "reject_reason": reject_reason},
                status="applied",
                error_note=None,
                ts_ms=ts_ms,
                in_tx=True,
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

        self._ledger.restore_from(shadow)
        updated = self.get_by_cl_ord_id(cl_ord_id)
        assert updated is not None
        return updated

    def apply_fill(
        self,
        cl_ord_id: str,
        fill: FillEvent,
        *,
        _fail_before_commit: bool = False,
        _fail_after_commit_before_memory: bool = False,
    ) -> tuple[ManagedOrder, bool]:
        """Atomic fill transaction (R02 + R04): pre-validate everything BEFORE mutating state."""
        order = self._require(cl_ord_id)
        ledger_fill = (
            fill if fill.ord_id == cl_ord_id else fill.model_copy(update={"ord_id": cl_ord_id})
        )
        key = ledger_fill.dedup_key
        digest = fill_content_hash(ledger_fill)

        # 1. Dedup & content-conflict check BEFORE any mutation
        seen_map = self._ledger.seen_fills_map()
        if key in seen_map:
            if seen_map[key] != digest:
                self._record_raw_report(
                    kind="fill",
                    cl_ord_id=cl_ord_id,
                    ord_id=fill.ord_id,
                    payload=fill.model_dump(mode="json"),
                    status="conflict_rejected",
                    error_note="Duplicate fill key with conflicting economic payload",
                    ts_ms=fill.ts_ms,
                )
                self.persist_halt(
                    HaltRecord(
                        halt_id=f"{HaltSource.OMS_CONFLICT.value}:{cl_ord_id}:{fill.trade_id}",
                        account_id=self._account_id,
                        env=fill.env,
                        source=HaltSource.OMS_CONFLICT,
                        instance_id=f"{cl_ord_id}:{fill.trade_id}",
                        reason=f"Conflicting duplicate fill for {key}",
                        created_at_ms=fill.ts_ms,
                    )
                )
                raise DuplicateFillConflictError(key)
            return order, False

        # 2. Pre-validate cumulative fill qty BEFORE touching Ledger or SQLite (fixes R02!)
        new_cum = order.cum_fill_qty + fill.qty
        if new_cum > order.qty:
            self._record_raw_report(
                kind="fill",
                cl_ord_id=cl_ord_id,
                ord_id=fill.ord_id,
                payload=fill.model_dump(mode="json"),
                status="overfill_rejected",
                error_note=f"cum_fill_qty {new_cum} > order qty {order.qty}",
                ts_ms=fill.ts_ms,
            )
            raise ValueError(
                f"Overfill detected on {cl_ord_id}: cum_fill_qty {new_cum} > order qty {order.qty}"
            )

        # 3. Determine monotonic venue_state & reserve release (fixes R04!)
        late_after_cancel = order.late_fill_after_cancel
        if order.venue_state is VenueOrderState.CANCELED:
            new_state = VenueOrderState.CANCELED
            late_after_cancel = True
            close_reserve = True
        elif order.venue_state is VenueOrderState.REJECTED:
            new_state = VenueOrderState.REJECTED
            close_reserve = True
        elif order.venue_state is VenueOrderState.FILLED:
            # NEVER regress FILLED back to PARTIALLY_FILLED; release reserve ONLY once settled
            new_state = VenueOrderState.FILLED
            close_reserve = new_cum == order.qty
        elif new_cum == order.qty:
            new_state = VenueOrderState.FILLED
            close_reserve = True
        else:
            new_state = VenueOrderState.PARTIALLY_FILLED
            close_reserve = False

        # 4. Run full accounting on shadow ledger & verify invariants BEFORE SQLite write
        shadow = self._ledger.clone()
        prev_len = len(shadow.journal)
        try:
            shadow.apply_fill(ledger_fill, close_order=close_reserve)
        except Exception as exc:
            self._record_raw_report(
                kind="fill",
                cl_ord_id=cl_ord_id,
                ord_id=fill.ord_id,
                payload=fill.model_dump(mode="json"),
                status="ledger_rejected",
                error_note=str(exc),
                ts_ms=fill.ts_ms,
            )
            raise

        violations = shadow.check_invariants()
        if violations:
            raise RuntimeError(f"Fill violated ledger invariants: {violations}")

        res_snap = shadow.reserve_snapshot(cl_ord_id)
        rem_frozen = res_snap.remaining_frozen if res_snap is not None else ZERO
        res_closed = res_snap.is_closed if res_snap is not None else True

        # 5. Atomic single SQLite transaction for order + balances + entries + seen_fill + raw
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                UPDATE oms_orders
                SET cum_fill_qty = ?, venue_state = ?, remaining_frozen = ?,
                    reserve_closed = ?, late_fill_after_cancel = ?, updated_ts_ms = ?
                WHERE cl_ord_id = ?
                """,
                (
                    str(new_cum),
                    new_state.value,
                    str(rem_frozen),
                    int(res_closed),
                    int(late_after_cancel),
                    max(order.updated_ts_ms, fill.ts_ms),
                    cl_ord_id,
                ),
            )
            self._sync_ledger_tables_in_tx(
                shadow,
                prev_journal_len=prev_len,
                new_seen_fill=(key, digest, cl_ord_id, fill.trade_id, fill.ts_ms),
            )
            self._record_raw_report(
                kind="fill",
                cl_ord_id=cl_ord_id,
                ord_id=fill.ord_id,
                payload=fill.model_dump(mode="json"),
                status="applied",
                error_note=None,
                ts_ms=fill.ts_ms,
                in_tx=True,
            )
            if _fail_before_commit:
                raise RuntimeError("Injected crash before SQLite COMMIT")
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

        if _fail_after_commit_before_memory:
            raise RuntimeError("Injected crash after SQLite COMMIT before memory refresh")

        # 6. Publish committed shadow projection into memory ONLY after COMMIT succeeds
        self._ledger.restore_from(shadow)
        if late_after_cancel and not order.late_fill_after_cancel:
            self._anomalies.append(f"late_fill_after_cancel:{cl_ord_id}:{fill.trade_id}")

        updated = self.get_by_cl_ord_id(cl_ord_id)
        assert updated is not None
        return updated, True

    def _require(self, cl_ord_id: str) -> ManagedOrder:
        order = self.get_by_cl_ord_id(cl_ord_id)
        if order is None:
            raise KeyError(f"Unknown cl_ord_id: {cl_ord_id!r}")
        return order

    def _update_simple(
        self,
        cl_ord_id: str,
        *,
        ord_id: str | None = None,
        transport_state: TransportState | None = None,
        updated_ts_ms: int | None = None,
    ) -> ManagedOrder:
        current = self._require(cl_ord_id)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                UPDATE oms_orders
                SET ord_id = ?, transport_state = ?, updated_ts_ms = ?
                WHERE cl_ord_id = ?
                """,
                (
                    ord_id if ord_id is not None else current.ord_id,
                    (transport_state or current.transport_state).value,
                    updated_ts_ms if updated_ts_ms is not None else current.updated_ts_ms,
                    cl_ord_id,
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        updated = self.get_by_cl_ord_id(cl_ord_id)
        assert updated is not None
        return updated

"""Persistent SQLite WAL storage implementing v0.3 mission bindings, evidence, and budgets."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from okxquant.harness.models import (
    AgentAction,
    BudgetUsage,
    MissionSpec,
    MissionStatus,
    ToolResult,
)


class SealedHoldoutAlreadyUsedError(RuntimeError):
    """Raised when attempting to re-evaluate an already consumed sealed holdout interval."""


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _utc_now_ms() -> int:
    return int(time.time() * 1000)


class SQLiteHarnessStore:
    """Crash-safe SQLite repository for missions, bindings, evidence, budgets, and locks."""

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = str(db_path)
        if self._db_path != ":memory:":
            Path(self._db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self._db_path, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @property
    def db_path(self) -> str:
        return self._db_path

    def close(self) -> None:
        self._conn.close()

    def _init_schema(self) -> None:
        if self._db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA foreign_keys=ON;")
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS missions (
                mission_id TEXT PRIMARY KEY,
                spec_json TEXT NOT NULL,
                protocol_hash TEXT NOT NULL,
                status TEXT NOT NULL,
                budget_usage_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS mission_bindings (
                mission_id TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                dataset_root_dir TEXT NOT NULL,
                manifest_path TEXT NOT NULL,
                dataset_content_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (mission_id) REFERENCES missions (mission_id)
            );

            CREATE TABLE IF NOT EXISTS strategy_versions (
                version_id TEXT PRIMARY KEY,
                mission_id TEXT NOT NULL,
                canonical_hash TEXT NOT NULL,
                parent_version_id TEXT,
                hypothesis TEXT NOT NULL,
                spec_json TEXT NOT NULL,
                complexity_json TEXT NOT NULL,
                warmup_bars INTEGER NOT NULL,
                created_at TEXT NOT NULL,
                UNIQUE (mission_id, canonical_hash),
                FOREIGN KEY (mission_id) REFERENCES missions (mission_id)
            );

            CREATE TABLE IF NOT EXISTS tool_calls (
                mission_id TEXT NOT NULL,
                action_id TEXT NOT NULL,
                seq INTEGER NOT NULL,
                tool_name TEXT NOT NULL,
                args_json TEXT NOT NULL,
                reason TEXT NOT NULL,
                cited_evidence_json TEXT NOT NULL,
                status TEXT NOT NULL,
                evidence_id TEXT,
                result_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                PRIMARY KEY (mission_id, action_id),
                FOREIGN KEY (mission_id) REFERENCES missions (mission_id)
            );

            CREATE TABLE IF NOT EXISTS evidence_store (
                evidence_id TEXT PRIMARY KEY,
                mission_id TEXT NOT NULL,
                tool_name TEXT NOT NULL,
                version_id TEXT,
                parent_evidence_id TEXT,
                validity TEXT NOT NULL DEFAULT 'valid',
                invalidation_reason TEXT,
                summary_json TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (mission_id) REFERENCES missions (mission_id)
            );

            CREATE TABLE IF NOT EXISTS decisions (
                decision_id TEXT PRIMARY KEY,
                mission_id TEXT NOT NULL,
                version_id TEXT,
                decision_type TEXT NOT NULL,
                rationale TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (mission_id) REFERENCES missions (mission_id)
            );

            CREATE TABLE IF NOT EXISTS experiments (
                experiment_id TEXT PRIMARY KEY,
                mission_id TEXT NOT NULL,
                version_id TEXT NOT NULL,
                dataset_id TEXT NOT NULL,
                window_label TEXT NOT NULL,
                status TEXT NOT NULL,
                metrics_json TEXT NOT NULL,
                ledger_state_hash TEXT NOT NULL,
                normalized_output_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (mission_id) REFERENCES missions (mission_id),
                FOREIGN KEY (version_id) REFERENCES strategy_versions (version_id)
            );

            CREATE TABLE IF NOT EXISTS recorded_traces (
                run_id TEXT PRIMARY KEY,
                mission_id TEXT,
                trace_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS budget_requests (
                request_id TEXT PRIMARY KEY,
                mission_id TEXT NOT NULL,
                role TEXT NOT NULL,
                reserved_units INTEGER NOT NULL,
                settled_units INTEGER NOT NULL DEFAULT 0,
                prompt_tokens INTEGER NOT NULL DEFAULT 0,
                completion_tokens INTEGER NOT NULL DEFAULT 0,
                estimated_cost_usd REAL NOT NULL DEFAULT 0.0,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (mission_id) REFERENCES missions (mission_id)
            );

            CREATE TABLE IF NOT EXISTS sealed_holdout_locks (
                lock_key TEXT PRIMARY KEY,
                dataset_id TEXT NOT NULL,
                sealed_start_ms INTEGER NOT NULL,
                sealed_end_ms INTEGER NOT NULL,
                protocol_hash TEXT NOT NULL,
                mission_id TEXT NOT NULL,
                version_id TEXT NOT NULL,
                locked_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS llm_calls (
                call_id TEXT PRIMARY KEY,
                mission_id TEXT NOT NULL,
                role TEXT NOT NULL,
                provider TEXT NOT NULL,
                model_name TEXT NOT NULL,
                prompt_template_hash TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )

    def create_mission(self, spec: MissionSpec, *, now_ms: int | None = None) -> None:
        now = _utc_now()
        t_ms = now_ms if now_ms is not None else _utc_now_ms()
        deadline = t_ms + spec.budget.max_runtime_seconds * 1000
        usage = BudgetUsage(deadline_utc_ms=deadline)
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO missions (
                    mission_id, spec_json, protocol_hash, status,
                    budget_usage_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    spec.mission_id,
                    spec.model_dump_json(),
                    spec.protocol.protocol_hash(),
                    MissionStatus.PROTOCOL_LOCKED.value,
                    usage.model_dump_json(),
                    now,
                    now,
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_mission(self, mission_id: str) -> tuple[MissionSpec, MissionStatus, BudgetUsage]:
        row = self._conn.execute(
            "SELECT spec_json, status, budget_usage_json FROM missions WHERE mission_id = ?",
            (mission_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Mission not found: {mission_id!r}")
        spec = MissionSpec.model_validate_json(row["spec_json"])
        status = MissionStatus(row["status"])
        usage = BudgetUsage.model_validate_json(row["budget_usage_json"])
        return spec, status, usage

    def update_mission_state(
        self,
        mission_id: str,
        *,
        status: MissionStatus,
        usage: BudgetUsage,
    ) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                UPDATE missions
                SET status = ?, budget_usage_json = ?, updated_at = ?
                WHERE mission_id = ?
                """,
                (status.value, usage.model_dump_json(), _utc_now(), mission_id),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    # --- Cross-process Dataset Bindings (R09) ---

    def save_mission_binding(
        self,
        *,
        mission_id: str,
        dataset_id: str,
        dataset_root_dir: str,
        manifest_path: str,
        dataset_content_hash: str,
    ) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO mission_bindings (
                    mission_id, dataset_id, dataset_root_dir,
                    manifest_path, dataset_content_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(mission_id) DO UPDATE SET
                    dataset_id = excluded.dataset_id,
                    dataset_root_dir = excluded.dataset_root_dir,
                    manifest_path = excluded.manifest_path,
                    dataset_content_hash = excluded.dataset_content_hash
                """,
                (
                    mission_id,
                    dataset_id,
                    dataset_root_dir,
                    manifest_path,
                    dataset_content_hash,
                    _utc_now(),
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_mission_binding(self, mission_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM mission_bindings WHERE mission_id = ?", (mission_id,)
        ).fetchone()
        return None if row is None else dict(row)

    def list_mission_bindings(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM mission_bindings").fetchall()
        return [dict(r) for r in rows]

    # --- Atomic Pre-Request Budget Reservation (R08) ---

    def reserve_model_call(
        self,
        *,
        mission_id: str,
        request_id: str,
        role: str,
        now_ms: int | None = None,
    ) -> tuple[bool, str]:
        """Atomically check deadline, call cap, and cost cap BEFORE issuing any model call."""
        t_ms = now_ms if now_ms is not None else _utc_now_ms()
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute(
                "SELECT spec_json, status, budget_usage_json FROM missions WHERE mission_id = ?",
                (mission_id,),
            ).fetchone()
            if row is None:
                self._conn.execute("ROLLBACK")
                return False, f"Mission {mission_id!r} not found"

            spec = MissionSpec.model_validate_json(row["spec_json"])
            usage = BudgetUsage.model_validate_json(row["budget_usage_json"])

            if usage.deadline_utc_ms is not None and t_ms > usage.deadline_utc_ms:
                self._conn.execute(
                    "UPDATE missions SET status = ?, updated_at = ? WHERE mission_id = ?",
                    (MissionStatus.BUDGET_EXHAUSTED.value, _utc_now(), mission_id),
                )
                self._conn.execute("COMMIT")
                return False, "MISSION_DEADLINE_EXCEEDED"

            if usage.model_calls + usage.model_calls_reserved >= spec.budget.max_model_calls:
                self._conn.execute(
                    "UPDATE missions SET status = ?, updated_at = ? WHERE mission_id = ?",
                    (MissionStatus.BUDGET_EXHAUSTED.value, _utc_now(), mission_id),
                )
                self._conn.execute("COMMIT")
                return False, "MAX_MODEL_CALLS_REACHED"

            if usage.estimated_cost_usd >= spec.budget.max_estimated_cost_usd:
                self._conn.execute(
                    "UPDATE missions SET status = ?, updated_at = ? WHERE mission_id = ?",
                    (MissionStatus.BUDGET_EXHAUSTED.value, _utc_now(), mission_id),
                )
                self._conn.execute("COMMIT")
                return False, "MAX_COST_REACHED"

            usage.model_calls_reserved += 1
            self._conn.execute(
                """
                UPDATE missions SET budget_usage_json = ?, updated_at = ?
                WHERE mission_id = ?
                """,
                (usage.model_dump_json(), _utc_now(), mission_id),
            )
            self._conn.execute(
                """
                INSERT INTO budget_requests (
                    request_id, mission_id, role, reserved_units, settled_units,
                    prompt_tokens, completion_tokens, estimated_cost_usd, status, created_at
                ) VALUES (?, ?, ?, 1, 0, 0, 0, 0.0, 'reserved', ?)
                """,
                (request_id, mission_id, role, _utc_now()),
            )
            self._conn.execute("COMMIT")
            return True, "OK"
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def settle_model_call(
        self,
        *,
        mission_id: str,
        request_id: str,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        estimated_cost_usd: float = 0.0,
        status: str = "settled",
    ) -> None:
        """Convert one reserved model call into settled usage (or unknown on timeout)."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            row = self._conn.execute(
                "SELECT budget_usage_json FROM missions WHERE mission_id = ?",
                (mission_id,),
            ).fetchone()
            if row is None:
                self._conn.execute("ROLLBACK")
                return
            usage = BudgetUsage.model_validate_json(row["budget_usage_json"])
            usage.model_calls_reserved = max(0, usage.model_calls_reserved - 1)
            usage.model_calls += 1
            usage.prompt_tokens += max(0, prompt_tokens)
            usage.completion_tokens += max(0, completion_tokens)
            usage.estimated_cost_usd = round(
                usage.estimated_cost_usd + max(0.0, estimated_cost_usd), 6
            )
            if status == "unknown":
                usage.unknown_billing_calls += 1

            self._conn.execute(
                "UPDATE missions SET budget_usage_json = ?, updated_at = ? WHERE mission_id = ?",
                (usage.model_dump_json(), _utc_now(), mission_id),
            )
            self._conn.execute(
                """
                UPDATE budget_requests
                SET settled_units = 1, prompt_tokens = ?, completion_tokens = ?,
                    estimated_cost_usd = ?, status = ?
                WHERE request_id = ?
                """,
                (prompt_tokens, completion_tokens, estimated_cost_usd, status, request_id),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_budget_requests(self, mission_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM budget_requests WHERE mission_id = ? ORDER BY rowid ASC",
            (mission_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # --- Evidence Store & Lineage (R07, R10) ---

    def save_evidence(
        self,
        *,
        evidence_id: str,
        mission_id: str,
        tool_name: str,
        version_id: str | None,
        parent_evidence_id: str | None,
        validity: str,
        summary: dict[str, Any],
        payload: dict[str, Any],
    ) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO evidence_store (
                    evidence_id, mission_id, tool_name, version_id, parent_evidence_id,
                    validity, invalidation_reason, summary_json, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, NULL, ?, ?, ?)
                """,
                (
                    evidence_id,
                    mission_id,
                    tool_name,
                    version_id,
                    parent_evidence_id,
                    validity,
                    json.dumps(summary, sort_keys=True, ensure_ascii=False),
                    json.dumps(payload, sort_keys=True, ensure_ascii=False),
                    _utc_now(),
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_evidence(self, mission_id: str, evidence_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM evidence_store WHERE mission_id = ? AND evidence_id = ?",
            (mission_id, evidence_id),
        ).fetchone()
        return None if row is None else dict(row)

    def list_evidence(
        self,
        mission_id: str,
        *,
        version_id: str | None = None,
        tool_name: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM evidence_store WHERE mission_id = ?"
        params: list[Any] = [mission_id]
        if version_id is not None:
            query += " AND version_id = ?"
            params.append(version_id)
        if tool_name is not None:
            query += " AND tool_name = ?"
            params.append(tool_name)
        query += " ORDER BY rowid ASC"
        rows = self._conn.execute(query, tuple(params)).fetchall()
        return [dict(r) for r in rows]

    def invalidate_version_evidence(self, mission_id: str, version_id: str, reason: str) -> int:
        """Quarantine evidence & experiments and revoke any active nomination of version_id."""
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            c1 = self._conn.execute(
                """
                UPDATE evidence_store
                SET validity = 'quarantined', invalidation_reason = ?
                WHERE mission_id = ? AND version_id = ? AND validity = 'valid'
                """,
                (reason, mission_id, version_id),
            )
            c2 = self._conn.execute(
                """
                UPDATE experiments
                SET status = 'quarantined'
                WHERE mission_id = ? AND version_id = ? AND status = 'ok'
                """,
                (mission_id, version_id),
            )
            # If this version is currently nominated, atomically revoke nomination & re-open mission
            m_row = self._conn.execute(
                "SELECT status FROM missions WHERE mission_id = ?",
                (mission_id,),
            ).fetchone()
            dec_row = self._conn.execute(
                """
                SELECT decision_type, version_id FROM decisions
                WHERE mission_id = ? ORDER BY rowid DESC LIMIT 1
                """,
                (mission_id,),
            ).fetchone()
            if (
                m_row is not None
                and str(m_row["status"]) == MissionStatus.NOMINATED.value
                and dec_row is not None
                and str(dec_row["decision_type"]) == "nominate"
                and str(dec_row["version_id"]) == version_id
            ):
                now = _utc_now()
                self._conn.execute(
                    """
                    INSERT INTO decisions (
                        decision_id, mission_id, version_id, decision_type, rationale, created_at
                    ) VALUES (?, ?, ?, 'revoke_nomination', ?, ?)
                    """,
                    (
                        f"REV-{mission_id}-{version_id}-{uuid.uuid4().hex[:8]}",
                        mission_id,
                        version_id,
                        f"Nomination revoked due to quarantined evidence: {reason}",
                        now,
                    ),
                )
                self._conn.execute(
                    "UPDATE missions SET status = ?, updated_at = ? WHERE mission_id = ?",
                    (MissionStatus.RUNNING.value, now, mission_id),
                )
            self._conn.execute("COMMIT")
            return max(c1.rowcount, c2.rowcount)
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def check_evidence_chain_valid(
        self,
        mission_id: str,
        cited_ids: tuple[str, ...] | list[str],
    ) -> tuple[list[str], list[str]]:
        """Return (quarantined_ids, unknown_ids) walking full mission evidence & parent chains."""
        unknown: list[str] = []
        quarantined: list[str] = []
        known = self.known_evidence_ids(mission_id)

        for cid in cited_ids:
            if cid not in known:
                unknown.append(cid)
                continue

            # Check experiment table directly when EXP-... is cited
            if cid.startswith("EXP-"):
                exp = self.get_experiment(cid)
                if exp is None or exp["mission_id"] != mission_id:
                    unknown.append(cid)
                    continue
                if exp["status"] != "ok":
                    quarantined.append(cid)
                    continue
                linked_ev_id = cid.removeprefix("EXP-")
                ev_row = self.get_evidence(mission_id, linked_ev_id)
            else:
                ev_row = self.get_evidence(mission_id, cid)

            # Walk upstream parent_evidence_id chain for any quarantined ancestor
            visited: set[str] = set()
            cur = ev_row
            is_tainted = False
            while cur is not None:
                eid = str(cur["evidence_id"])
                if eid in visited:
                    break
                visited.add(eid)
                if str(cur["mission_id"]) != mission_id:
                    is_tainted = True
                    break
                if str(cur["validity"]) != "valid":
                    is_tainted = True
                    break
                # Also check if this evidence created an experiment that was later quarantined
                exp_linked = self.get_experiment(f"EXP-{eid}")
                if exp_linked is not None and str(exp_linked["status"]) != "ok":
                    is_tainted = True
                    break
                parent_id = cur.get("parent_evidence_id")
                cur = self.get_evidence(mission_id, str(parent_id)) if parent_id else None

            if is_tainted:
                quarantined.append(cid)

        return quarantined, unknown

    def is_version_quarantined_or_revoked(self, mission_id: str, version_id: str) -> str | None:
        """Return descriptive reason if version has quarantined evidence or revoked nomination."""
        bad_exp = self._conn.execute(
            """
            SELECT experiment_id, status FROM experiments
            WHERE mission_id = ? AND version_id = ? AND status != 'ok' LIMIT 1
            """,
            (mission_id, version_id),
        ).fetchone()
        if bad_exp is not None:
            return f"Experiment {bad_exp['experiment_id']!r} is {bad_exp['status']!r}"

        bad_ev = self._conn.execute(
            """
            SELECT evidence_id, validity, invalidation_reason FROM evidence_store
            WHERE mission_id = ? AND version_id = ? AND validity != 'valid' LIMIT 1
            """,
            (mission_id, version_id),
        ).fetchone()
        if bad_ev is not None:
            return (
                f"Evidence {bad_ev['evidence_id']!r} is {bad_ev['validity']!r}: "
                f"{bad_ev['invalidation_reason'] or 'quarantined'}"
            )

        dec = self._conn.execute(
            """
            SELECT decision_type, rationale FROM decisions
            WHERE mission_id = ? AND version_id = ? ORDER BY rowid DESC LIMIT 1
            """,
            (mission_id, version_id),
        ).fetchone()
        if dec is not None and str(dec["decision_type"]) == "revoke_nomination":
            return f"Nomination was revoked: {dec['rationale']}"
        return None

    # --- Recorded Traces Persistence (R06/R09) ---

    def save_trace(self, *, run_id: str, trace_json: str, mission_id: str | None = None) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO recorded_traces (run_id, mission_id, trace_json, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (run_id, mission_id, trace_json, _utc_now()),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_traces(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM recorded_traces").fetchall()
        return [dict(r) for r in rows]

    # --- Tool calls, Strategy Versions, Experiments, Decisions, Locks ---

    def get_cached_tool_result(self, mission_id: str, action_id: str) -> ToolResult | None:
        row = self._conn.execute(
            "SELECT result_json FROM tool_calls WHERE mission_id = ? AND action_id = ?",
            (mission_id, action_id),
        ).fetchone()
        if row is None:
            return None
        return ToolResult.model_validate_json(row["result_json"])

    def get_cached_tool_call(self, mission_id: str, action_id: str) -> dict[str, Any] | None:
        """Return persisted (tool_name, args_json, result) for strict idempotency & conflict."""
        row = self._conn.execute(
            """
            SELECT tool_name, args_json, result_json FROM tool_calls
            WHERE mission_id = ? AND action_id = ?
            """,
            (mission_id, action_id),
        ).fetchone()
        if row is None:
            return None
        return {
            "tool_name": str(row["tool_name"]),
            "args_json": str(row["args_json"]),
            "result": ToolResult.model_validate_json(row["result_json"]),
        }

    def record_tool_call(
        self,
        *,
        mission_id: str,
        action: AgentAction,
        result: ToolResult,
    ) -> int:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(seq), 0) AS max_seq FROM tool_calls WHERE mission_id = ?",
            (mission_id,),
        ).fetchone()
        next_seq = int(row["max_seq"]) + 1
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO tool_calls (
                    mission_id, action_id, seq, tool_name, args_json, reason,
                    cited_evidence_json, status, evidence_id, result_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    mission_id,
                    action.action_id,
                    next_seq,
                    action.tool,
                    json.dumps(action.args, sort_keys=True, ensure_ascii=False),
                    action.reason,
                    json.dumps(list(action.cited_evidence_ids)),
                    result.status.value,
                    result.evidence_id,
                    result.model_dump_json(),
                    _utc_now(),
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return next_seq

    def list_tool_calls(self, mission_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM tool_calls WHERE mission_id = ? ORDER BY seq ASC",
            (mission_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def known_evidence_ids(self, mission_id: str) -> set[str]:
        rows = self._conn.execute(
            """
            SELECT evidence_id FROM tool_calls
            WHERE mission_id = ? AND evidence_id IS NOT NULL
            """,
            (mission_id,),
        ).fetchall()
        ids = {str(r["evidence_id"]) for r in rows}
        exp_rows = self._conn.execute(
            "SELECT experiment_id FROM experiments WHERE mission_id = ?",
            (mission_id,),
        ).fetchall()
        ids.update(str(r["experiment_id"]) for r in exp_rows)
        return ids

    def find_strategy_by_hash(self, mission_id: str, canonical_hash: str) -> str | None:
        row = self._conn.execute(
            """
            SELECT version_id FROM strategy_versions
            WHERE mission_id = ? AND canonical_hash = ?
            """,
            (mission_id, canonical_hash),
        ).fetchone()
        return None if row is None else str(row["version_id"])

    def register_strategy_version(
        self,
        *,
        mission_id: str,
        version_id: str,
        canonical_hash: str,
        parent_version_id: str | None,
        hypothesis: str,
        spec_json: str,
        complexity_json: str,
        warmup_bars: int,
    ) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO strategy_versions (
                    version_id, mission_id, canonical_hash, parent_version_id,
                    hypothesis, spec_json, complexity_json, warmup_bars, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    version_id,
                    mission_id,
                    canonical_hash,
                    parent_version_id,
                    hypothesis,
                    spec_json,
                    complexity_json,
                    warmup_bars,
                    _utc_now(),
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_strategy_versions(self, mission_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM strategy_versions WHERE mission_id = ? ORDER BY created_at ASC",
            (mission_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_strategy_version(self, version_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM strategy_versions WHERE version_id = ?",
            (version_id,),
        ).fetchone()
        return None if row is None else dict(row)

    def record_experiment(
        self,
        *,
        experiment_id: str,
        mission_id: str,
        version_id: str,
        dataset_id: str,
        window_label: str,
        status: str,
        metrics_json: str,
        ledger_state_hash: str,
        normalized_output_hash: str,
    ) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO experiments (
                    experiment_id, mission_id, version_id, dataset_id, window_label,
                    status, metrics_json, ledger_state_hash, normalized_output_hash, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    experiment_id,
                    mission_id,
                    version_id,
                    dataset_id,
                    window_label,
                    status,
                    metrics_json,
                    ledger_state_hash,
                    normalized_output_hash,
                    _utc_now(),
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_experiment(self, experiment_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM experiments WHERE experiment_id = ?",
            (experiment_id,),
        ).fetchone()
        return None if row is None else dict(row)

    def list_experiments(
        self,
        mission_id: str,
        *,
        version_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if version_id is not None:
            rows = self._conn.execute(
                """
                SELECT * FROM experiments
                WHERE mission_id = ? AND version_id = ?
                ORDER BY rowid ASC
                """,
                (mission_id, version_id),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM experiments WHERE mission_id = ? ORDER BY rowid ASC",
                (mission_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def record_decision(
        self,
        *,
        decision_id: str,
        mission_id: str,
        version_id: str | None,
        decision_type: str,
        rationale: str,
    ) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO decisions (
                    decision_id, mission_id, version_id, decision_type, rationale, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (decision_id, mission_id, version_id, decision_type, rationale, _utc_now()),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def get_latest_decision(self, mission_id: str) -> dict[str, Any] | None:
        row = self._conn.execute(
            "SELECT * FROM decisions WHERE mission_id = ? ORDER BY rowid DESC LIMIT 1",
            (mission_id,),
        ).fetchone()
        return None if row is None else dict(row)

    def acquire_sealed_holdout_lock(
        self,
        *,
        mission_id: str,
        version_id: str,
        dataset_id: str,
        sealed_start_ms: int,
        sealed_end_ms: int,
        protocol_hash: str,
    ) -> str:
        """One-shot lock preventing repeated holdout peeking even under renamed mission IDs."""
        lock_key = f"{dataset_id}:{sealed_start_ms}:{sealed_end_ms}:{protocol_hash}"
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT INTO sealed_holdout_locks (
                    lock_key, dataset_id, sealed_start_ms, sealed_end_ms,
                    protocol_hash, mission_id, version_id, locked_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    lock_key,
                    dataset_id,
                    sealed_start_ms,
                    sealed_end_ms,
                    protocol_hash,
                    mission_id,
                    version_id,
                    _utc_now(),
                ),
            )
            self._conn.execute("COMMIT")
        except sqlite3.IntegrityError as exc:
            self._conn.execute("ROLLBACK")
            raise SealedHoldoutAlreadyUsedError(
                f"Sealed holdout lock {lock_key!r} has already been consumed; "
                "cannot re-query sealed test interval"
            ) from exc
        except Exception:
            self._conn.execute("ROLLBACK")
            raise
        return lock_key

    def is_sealed_holdout_consumed(self, mission_id: str) -> bool:
        row = self._conn.execute(
            "SELECT 1 FROM sealed_holdout_locks WHERE mission_id = ? LIMIT 1",
            (mission_id,),
        ).fetchone()
        return row is not None

    def list_missions(self) -> list[dict[str, Any]]:
        rows = self._conn.execute("SELECT * FROM missions ORDER BY created_at DESC").fetchall()
        return [dict(r) for r in rows]

    def record_llm_call(
        self,
        *,
        call_id: str,
        mission_id: str,
        role: str,
        provider: str,
        model_name: str,
        prompt_template_hash: str,
        payload_json: str,
    ) -> None:
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_calls (
                    call_id, mission_id, role, provider, model_name,
                    prompt_template_hash, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    call_id,
                    mission_id,
                    role,
                    provider,
                    model_name,
                    prompt_template_hash,
                    payload_json,
                    _utc_now(),
                ),
            )
            self._conn.execute("COMMIT")
        except Exception:
            self._conn.execute("ROLLBACK")
            raise

    def list_llm_calls(self, mission_id: str) -> list[dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM llm_calls WHERE mission_id = ? ORDER BY rowid ASC",
            (mission_id,),
        ).fetchall()
        return [dict(r) for r in rows]

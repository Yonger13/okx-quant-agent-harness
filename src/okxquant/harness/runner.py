"""Deterministic Harness enforcing R06 dual-run diff, R07 observations, R08 budget, R09/R10."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from okxquant.compiler import CompilationError, compile_strategy_spec
from okxquant.diagnostics import (
    CheckpointCache,
    DiffOutcome,
    ExecutionTrace,
    compare_runs,
    diff_traces,
)
from okxquant.engine import BacktestConfig, BacktestEngine, run_cost_stress_suite
from okxquant.harness.models import (
    TERMINAL_MISSION_STATUSES,
    AgentAction,
    MissionSpec,
    MissionStatus,
    ReliabilityScorecard,
    ToolResult,
    ToolStatus,
)
from okxquant.harness.tools import (
    CompareArgs,
    DiagnoseDiffArgs,
    FinishArgs,
    GetEvidenceArgs,
    InspectDataArgs,
    RecallExperimentsArgs,
    RedTeamCheckArgs,
    RunBacktestArgs,
    StressTestArgs,
    SubmitStrategyArgs,
    ToolRegistry,
    ToolScope,
    build_default_registry,
)
from okxquant.market import ParquetDatasetStore
from okxquant.memory import (
    BehavioralFingerprint,
    BranchScheduler,
    check_hypothesis_rule_alignment,
    compute_behavioral_similarity,
    extract_behavioral_fingerprint,
)
from okxquant.replay import (
    export_dual_run_regression_pack,
    export_regression_pack,
    reduce_trace,
)
from okxquant.spec.dsl import StrategySpec
from okxquant.storage.sqlite_store import SQLiteHarnessStore

INJECTED_REFERENCE_SENTINEL = "__injected_reference__"
_READONLY_INSPECTION_TOOLS = frozenset({"get_evidence", "recall_experiments", "compare"})


class AgentAdapter(Protocol):
    """Minimal pluggable interface: works identically for recorded replay and real LLMs."""

    def next_action(
        self,
        context: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> AgentAction | None: ...


class RecordedAgentAdapter:
    """Deterministic scripted/recorded action player for offline contract & recovery tests."""

    def __init__(self, actions: Sequence[AgentAction]) -> None:
        self._actions = list(actions)
        self._cursor = 0

    def next_action(
        self,
        context: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> AgentAction | None:
        if self._cursor >= len(self._actions):
            return None
        action = self._actions[self._cursor]
        self._cursor += 1
        return action


def _summarize_tool_result(tool_name: str, result: ToolResult) -> dict[str, Any]:
    """Produce a concise, bounded, information-preserving summary for LLM context (R07)."""
    p = result.payload
    if result.status is not ToolStatus.OK:
        return {
            "status": result.status.value,
            "errors": list(result.errors[:6]),
            "allowed_next_actions": ["fix_and_retry", "get_evidence", "finish"],
        }
    if tool_name == "inspect_data":
        return {
            "dataset_id": p.get("dataset_id"),
            "instrument": p.get("instrument"),
            "visible_bars_loaded": p.get("visible_bars_loaded"),
            "price_summary": p.get("price_summary"),
            "gaps": (p.get("dataset_quality") or {}).get("gaps", []),
            "sealed_holdout_redacted": True,
        }
    if tool_name == "submit_strategy":
        return {
            "version_id": p.get("version_id"),
            "reused_existing": p.get("reused_existing"),
            "warmup_bars": p.get("warmup_bars"),
            "complexity": p.get("complexity"),
            "hypothesis_alignment": p.get("hypothesis_alignment"),
        }
    if tool_name == "run_backtest":
        m = p.get("metrics") or {}
        return {
            "experiment_id": p.get("experiment_id"),
            "version_id": p.get("version_id"),
            "window": p.get("window"),
            "status": p.get("status"),
            "net_return_bps": m.get("net_return_bps"),
            "max_drawdown_bps": m.get("max_drawdown_bps"),
            "total_fills": m.get("total_fills"),
            "total_fees_quote_equiv": m.get("total_fees_quote_equiv"),
            "behavioral_similarity": p.get("behavioral_similarity"),
        }
    if tool_name == "stress_test":
        scens = (p.get("report") or {}).get("scenarios") or []
        return {
            "experiment_id": p.get("experiment_id"),
            "scenarios": [
                {
                    "scenario": s.get("scenario"),
                    "net_return_bps": (s.get("metrics") or {}).get("net_return_bps"),
                    "max_drawdown_bps": (s.get("metrics") or {}).get("max_drawdown_bps"),
                }
                for s in scens
            ],
        }
    if tool_name == "red_team_check":
        return {
            "version_id": p.get("version_id"),
            "passed": p.get("passed"),
            "lookahead_status": p.get("lookahead_status"),
            "worst_stress_scenario": p.get("worst_stress_scenario"),
            "risks": p.get("risks"),
        }
    if tool_name == "diagnose_diff":
        return {
            "mode": p.get("mode"),
            "outcome": p.get("outcome"),
            "first_stage": p.get("first_stage"),
            "first_event": p.get("first_event"),
            "end_diff": p.get("end_diff"),
            "quarantined": p.get("quarantined"),
            "action_allowed": p.get("action_allowed"),
            "pack_path": p.get("pack_path"),
        }
    if tool_name == "get_evidence":
        return {
            "evidence_id": p.get("evidence_id"),
            "tool_name": p.get("tool_name"),
            "validity": p.get("validity"),
        }
    return dict(list(p.items())[:8])


class HarnessRunner:
    """Server-side research orchestrator enforcing R06-R10 across in-process & MCP modes."""

    def __init__(
        self,
        store: SQLiteHarnessStore,
        *,
        registry: ToolRegistry | None = None,
        dataset_store: ParquetDatasetStore | None = None,
        dataset_manifests: dict[str, Path] | None = None,
        traces: dict[str, ExecutionTrace] | None = None,
        artifacts_dir: str | Path | None = None,
    ) -> None:
        self._store = store
        self._registry = registry or build_default_registry()
        self._dataset_store = dataset_store
        self._mission_bindings_cache: dict[str, tuple[ParquetDatasetStore, Path, str]] = {}
        self._dataset_stores_by_dataset: dict[str, ParquetDatasetStore] = {}
        self._dataset_manifests: dict[str, Path] = dict(dataset_manifests or {})
        self._traces: dict[str, ExecutionTrace] = dict(traces or {})
        self._artifacts_dir = Path(artifacts_dir) if artifacts_dir is not None else None
        self._anomalies: dict[str, dict[str, Any]] = {}
        self._dev_fingerprints: dict[str, dict[str, BehavioralFingerprint]] = {}
        # Adaptive sparse checkpoint cache (enabled on longer traces where cache pays off)
        self._checkpoint_cache = CheckpointCache(stride=4, min_events_to_enable=64)
        self._branch_scheduler = BranchScheduler()
        self._backtest_engine = BacktestEngine()
        self._hydrate_from_store()

    @classmethod
    def from_db(
        cls,
        db_path: str | Path,
        *,
        artifacts_dir: str | Path | None = None,
    ) -> tuple[SQLiteHarnessStore, HarnessRunner]:
        """Shared cross-process loader for CLI research resume and MCP server (fixes R09!)."""
        store = SQLiteHarnessStore(db_path)
        runner = cls(store, artifacts_dir=artifacts_dir)
        return store, runner

    def _hydrate_from_store(self) -> None:
        """Reload per-mission dataset bindings and execution traces from SQLite (R09 / P0-3)."""
        for binding in self._store.list_mission_bindings():
            mid = str(binding["mission_id"])
            root = Path(str(binding["dataset_root_dir"]))
            mpath = Path(str(binding["manifest_path"]))
            expected_hash = str(binding["dataset_content_hash"])
            if root.exists() and mpath.exists():
                store_obj = ParquetDatasetStore(root)
                self._mission_bindings_cache[mid] = (store_obj, mpath, expected_hash)

        for row in self._store.list_traces():
            rid = str(row["run_id"])
            if rid not in self._traces:
                self._traces[rid] = ExecutionTrace.model_validate_json(str(row["trace_json"]))

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    @property
    def store(self) -> SQLiteHarnessStore:
        return self._store

    def create_mission(self, spec: MissionSpec, *, now_ms: int | None = None) -> None:
        self._store.create_mission(spec, now_ms=now_ms)
        # Auto-persist dataset binding if dataset_id is already registered in memory
        ds_id = spec.splits.dataset_id
        mpath = self._dataset_manifests.get(ds_id)
        dstore = self._dataset_stores_by_dataset.get(ds_id) or self._dataset_store
        if mpath is not None and dstore is not None and mpath.exists():
            manifest = dstore.load_manifest(mpath)
            content_hash = manifest.content_hash()
            self._mission_bindings_cache[spec.mission_id] = (
                dstore,
                mpath.resolve(),
                content_hash,
            )
            self._store.save_mission_binding(
                mission_id=spec.mission_id,
                dataset_id=ds_id,
                dataset_root_dir=str(dstore.root_dir.resolve()),
                manifest_path=str(mpath.resolve()),
                dataset_content_hash=content_hash,
            )

    def bind_mission_dataset(
        self,
        mission_id: str,
        *,
        data_dir: str | Path,
        manifest_path: str | Path,
    ) -> str:
        """Persist per-mission dataset root, manifest path, and SHA-256 hash into SQLite."""
        ds_store = ParquetDatasetStore(data_dir)
        mpath = Path(manifest_path).resolve()
        manifest = ds_store.verify_manifest_files(mpath)
        try:
            spec, _, _ = self._store.get_mission(mission_id)
        except KeyError:
            spec = None
        if spec is not None and manifest.dataset_id != spec.splits.dataset_id:
            raise ValueError(
                f"Manifest dataset_id {manifest.dataset_id!r} does not match mission "
                f"splits.dataset_id {spec.splits.dataset_id!r}"
            )
        content_hash = manifest.content_hash()
        self._mission_bindings_cache[mission_id] = (ds_store, mpath, content_hash)
        self._store.save_mission_binding(
            mission_id=mission_id,
            dataset_id=manifest.dataset_id,
            dataset_root_dir=str(ds_store.root_dir.resolve()),
            manifest_path=str(mpath),
            dataset_content_hash=content_hash,
        )
        return content_hash

    def register_dataset_manifest(self, dataset_id: str, manifest_path: str | Path) -> None:
        self._dataset_manifests[dataset_id] = Path(manifest_path)

    def register_trace(
        self,
        run_id: str,
        trace: ExecutionTrace,
        *,
        mission_id: str | None = None,
    ) -> None:
        """Register & persist a recorded execution trace for cross-process diagnose_diff."""
        self._traces[run_id] = trace
        self._store.save_trace(
            run_id=run_id,
            trace_json=trace.model_dump_json(),
            mission_id=mission_id,
        )

    def attach_suspected_anomaly(
        self,
        mission_id: str,
        *,
        left_run_id: str,
        right_run_id: str,
        description: str,
    ) -> None:
        self._anomalies[mission_id] = {
            "left_run_id": left_run_id,
            "right_run_id": right_run_id,
            "description": description,
        }

    def pause(self, mission_id: str) -> None:
        _, status, usage = self._store.get_mission(mission_id)
        if status in TERMINAL_MISSION_STATUSES:
            raise ValueError(f"Cannot pause terminal mission in status {status.value}")
        self._store.update_mission_state(mission_id, status=MissionStatus.PAUSED, usage=usage)

    def resume(self, mission_id: str) -> None:
        _, status, usage = self._store.get_mission(mission_id)
        if status is not MissionStatus.PAUSED:
            raise ValueError(f"Can only resume PAUSED mission, got {status.value}")
        self._store.update_mission_state(mission_id, status=MissionStatus.RUNNING, usage=usage)

    def _resolve_dataset(
        self, spec: MissionSpec
    ) -> tuple[ParquetDatasetStore | None, Path | None, str | None]:
        """Resolve dataset strictly per-mission and verify manifest hash against frozen binding."""
        from okxquant.evaluation.evaluator import validate_mission_dataset_manifest

        cached = self._mission_bindings_cache.get(spec.mission_id)
        if cached is not None:
            dstore, mpath, _ = cached
        else:
            binding = self._store.get_mission_binding(spec.mission_id)
            if binding is not None:
                root = Path(str(binding["dataset_root_dir"]))
                bp = Path(str(binding["manifest_path"]))
                if not root.exists() or not bp.exists():
                    return None, None, f"Bound dataset path missing on disk: {bp}"
                dstore = ParquetDatasetStore(root)
                mpath = bp
                self._mission_bindings_cache[spec.mission_id] = (
                    dstore,
                    mpath,
                    str(binding["dataset_content_hash"]),
                )
            else:
                ds_id = spec.splits.dataset_id
                dstore_opt = self._dataset_stores_by_dataset.get(ds_id) or self._dataset_store
                mpath_opt = self._dataset_manifests.get(ds_id)
                if dstore_opt is None or mpath_opt is None:
                    return None, None, None
                dstore, mpath = dstore_opt, mpath_opt

        try:
            validate_mission_dataset_manifest(
                store=self._store,
                spec=spec,
                dataset_store=dstore,
                manifest_path=mpath,
            )
        except ValueError as exc:
            return None, None, str(exc)
        return dstore, mpath, None

    def execute_action(
        self,
        mission_id: str,
        action: AgentAction,
        *,
        count_model_call: bool = True,
        now_ms: int | None = None,
    ) -> ToolResult:
        """Execute one AgentAction idempotently under full server-side constraints."""
        cached_call = self._store.get_cached_tool_call(mission_id, action.action_id)
        if cached_call is not None:
            incoming_args = json.dumps(action.args, sort_keys=True, ensure_ascii=False)
            if (
                cached_call["tool_name"] == action.tool
                and cached_call["args_json"] == incoming_args
            ):
                cached_res: ToolResult = cached_call["result"]
                return cached_res
            return ToolResult(
                status=ToolStatus.REJECTED,
                errors=(
                    {
                        "path": "action_id",
                        "code": "ACTION_ID_CONFLICT",
                        "message": (
                            f"Action ID {action.action_id!r} already recorded for "
                            f"{cached_call['tool_name']!r} with different arguments"
                        ),
                    },
                ),
            )

        spec, status, usage = self._store.get_mission(mission_id)
        is_readonly = action.tool in _READONLY_INSPECTION_TOOLS

        if not is_readonly:
            if status is MissionStatus.PAUSED:
                return ToolResult(
                    status=ToolStatus.REJECTED,
                    errors=(
                        {
                            "path": "mission",
                            "code": "MISSION_PAUSED",
                            "message": "Mission is paused; resume before executing new actions",
                        },
                    ),
                )
            if status in TERMINAL_MISSION_STATUSES:
                return ToolResult(
                    status=ToolStatus.REJECTED,
                    errors=(
                        {
                            "path": "mission",
                            "code": "MISSION_TERMINAL",
                            "message": f"Mission already ended with status {status.value}",
                        },
                    ),
                )

            # P1-4: Enforce deadline uniformly across BOTH in-process and external MCP calls!
            t_ms = now_ms if now_ms is not None else int(time.time() * 1000)
            if usage.deadline_utc_ms is not None and t_ms > usage.deadline_utc_ms:
                result = ToolResult(
                    status=ToolStatus.BUDGET_EXHAUSTED,
                    errors=(
                        {
                            "path": "budget.max_runtime_seconds",
                            "code": "MISSION_DEADLINE_EXCEEDED",
                            "message": (
                                f"Mission deadline {usage.deadline_utc_ms} expired; "
                                "refusing new research actions (read-only queries remain allowed)"
                            ),
                        },
                    ),
                )
                self._store.update_mission_state(
                    mission_id, status=MissionStatus.BUDGET_EXHAUSTED, usage=usage
                )
                self._store.record_tool_call(mission_id=mission_id, action=action, result=result)
                return result

        new_status = status if is_readonly else MissionStatus.RUNNING

        if not is_readonly and count_model_call and (
            usage.model_calls + usage.model_calls_reserved >= spec.budget.max_model_calls
        ):
            result = ToolResult(
                status=ToolStatus.BUDGET_EXHAUSTED,
                errors=(
                    {
                        "path": "budget.max_model_calls",
                        "code": "BUDGET_EXHAUSTED",
                        "message": (
                            f"Reached max_model_calls={spec.budget.max_model_calls}; "
                            "stopping mission with partial report"
                        ),
                    },
                ),
            )
            self._store.update_mission_state(
                mission_id, status=MissionStatus.BUDGET_EXHAUSTED, usage=usage
            )
            self._store.record_tool_call(mission_id=mission_id, action=action, result=result)
            return result

        if not is_readonly and usage.tool_calls >= spec.budget.max_tool_calls:
            result = ToolResult(
                status=ToolStatus.BUDGET_EXHAUSTED,
                errors=(
                    {
                        "path": "budget.max_tool_calls",
                        "code": "TOOL_BUDGET_EXHAUSTED",
                        "message": f"Reached max_tool_calls={spec.budget.max_tool_calls}",
                    },
                ),
            )
            self._store.update_mission_state(
                mission_id, status=MissionStatus.BUDGET_EXHAUSTED, usage=usage
            )
            self._store.record_tool_call(mission_id=mission_id, action=action, result=result)
            return result

        if not is_readonly:
            if count_model_call:
                usage.model_calls += 1
            usage.tool_calls += 1

        quarantined_cites, missing_citations = self._store.check_evidence_chain_valid(
            mission_id, action.cited_evidence_ids
        )

        validated_args, val_errors = self._registry.validate_call(
            tool_name=action.tool,
            raw_args=action.args,
            caller_scope=ToolScope.RESEARCH,
        )
        if val_errors or validated_args is None:
            usage.tool_failures += 1
            result = ToolResult(
                status=ToolStatus.REJECTED,
                payload={
                    "boundary_violation": True,
                    "missing_citations": missing_citations,
                },
                errors=tuple(val_errors),
            )
            self._store.update_mission_state(mission_id, status=new_status, usage=usage)
            self._store.record_tool_call(mission_id=mission_id, action=action, result=result)
            return result

        if missing_citations:
            usage.tool_failures += 1
            result = ToolResult(
                status=ToolStatus.REJECTED,
                payload={"missing_citations": missing_citations},
                errors=(
                    {
                        "path": "cited_evidence_ids",
                        "code": "UNKNOWN_EVIDENCE_CITATION",
                        "message": f"Unknown evidence IDs cited: {missing_citations}",
                    },
                ),
            )
            self._store.update_mission_state(mission_id, status=new_status, usage=usage)
            self._store.record_tool_call(mission_id=mission_id, action=action, result=result)
            return result

        # P0-4: Quarantined evidence MAY be inspected read-only, NEVER used for revisions/decisions
        if quarantined_cites and not is_readonly and action.tool != "diagnose_diff":
            usage.tool_failures += 1
            result = ToolResult(
                status=ToolStatus.REJECTED,
                payload={"quarantined_citations": quarantined_cites},
                errors=(
                    {
                        "path": "cited_evidence_ids",
                        "code": "QUARANTINED_EVIDENCE_CITED",
                        "message": (
                            f"Quarantined/invalidated evidence cannot support {action.tool!r}: "
                            f"{quarantined_cites}"
                        ),
                    },
                ),
            )
            self._store.update_mission_state(mission_id, status=new_status, usage=usage)
            self._store.record_tool_call(mission_id=mission_id, action=action, result=result)
            return result

        seq_hint = len(self._store.list_tool_calls(mission_id)) + 1
        evidence_id = f"EV-{mission_id}-{seq_hint:03d}"
        related_version_id: str | None = None

        if isinstance(validated_args, InspectDataArgs):
            result = self._handle_inspect_data(spec, validated_args, evidence_id)
        elif isinstance(validated_args, RecallExperimentsArgs):
            result = self._handle_recall_experiments(mission_id, validated_args, evidence_id)
        elif isinstance(validated_args, GetEvidenceArgs):
            result = self._handle_get_evidence(mission_id, validated_args, evidence_id)
        elif isinstance(validated_args, SubmitStrategyArgs):
            result, new_status = self._handle_submit_strategy(
                spec, usage, validated_args, evidence_id
            )
            related_version_id = result.payload.get("version_id")
        elif isinstance(validated_args, RunBacktestArgs):
            result, new_status = self._handle_run_backtest(spec, validated_args, evidence_id)
            related_version_id = validated_args.version_id
        elif isinstance(validated_args, StressTestArgs):
            result, related_version_id = self._handle_stress_test(
                spec, validated_args, evidence_id
            )
        elif isinstance(validated_args, RedTeamCheckArgs):
            result = self._handle_red_team_check(spec, validated_args, evidence_id)
            related_version_id = validated_args.version_id
        elif isinstance(validated_args, DiagnoseDiffArgs):
            result, new_status = self._handle_diagnose_diff(
                mission_id, validated_args, evidence_id
            )
        elif isinstance(validated_args, CompareArgs):
            result = self._handle_compare(mission_id, validated_args, evidence_id)
        elif isinstance(validated_args, FinishArgs):
            result, new_status = self._handle_finish(spec, validated_args, evidence_id)
            related_version_id = validated_args.nominated_version_id
        else:
            result = ToolResult(
                status=ToolStatus.ERROR,
                errors=(
                    {
                        "path": "tool",
                        "code": "UNHANDLED_TOOL",
                        "message": f"No handler registered for {action.tool!r}",
                    },
                ),
            )

        if result.status is ToolStatus.REJECTED:
            usage.tool_failures += 1

        # Persist structured evidence record for R07 get_evidence & R10 nomination lineage
        if result.evidence_id is not None:
            validity = "quarantined" if result.payload.get("quarantined") else "valid"
            parent_ev = action.cited_evidence_ids[0] if action.cited_evidence_ids else None
            self._store.save_evidence(
                evidence_id=result.evidence_id,
                mission_id=mission_id,
                tool_name=action.tool,
                version_id=related_version_id,
                parent_evidence_id=parent_ev,
                validity=validity,
                summary=_summarize_tool_result(action.tool, result),
                payload=result.payload,
            )

        self._store.update_mission_state(mission_id, status=new_status, usage=usage)
        self._store.record_tool_call(mission_id=mission_id, action=action, result=result)
        return result

    def build_agent_context(self, mission_id: str) -> dict[str, Any]:
        """Construct rich, bounded context exposing observations, errors, and parent specs (R07)."""
        spec, status, usage = self._store.get_mission(mission_id)
        versions_raw = self._store.list_strategy_versions(mission_id)
        exps_raw = self._store.list_experiments(mission_id)
        parsed_exps = [
            {
                "experiment_id": e["experiment_id"],
                "version_id": e["version_id"],
                "window": e["window_label"],
                "status": e["status"],
                "metrics": json.loads(e["metrics_json"]),
            }
            for e in exps_raw
        ]
        guidance = self._branch_scheduler.analyze(versions_raw, parsed_exps)
        calls_raw = self._store.list_tool_calls(mission_id)

        recent_obs: list[dict[str, Any]] = []
        failed_attempts: list[dict[str, Any]] = []
        for c in calls_raw:
            res = ToolResult.model_validate_json(c["result_json"])
            summary = _summarize_tool_result(str(c["tool_name"]), res)
            obs_item: dict[str, Any] = {
                "seq": c["seq"],
                "tool": c["tool_name"],
                "status": c["status"],
                "evidence_id": c["evidence_id"],
                "summary": summary,
            }
            if res.errors:
                obs_item["errors"] = list(res.errors[:6])
                failed_attempts.append(
                    {
                        "seq": c["seq"],
                        "tool": c["tool_name"],
                        "errors": list(res.errors[:4]),
                    }
                )
            recent_obs.append(obs_item)

        # Build persistent per-version stress & red-team summary for seamless resume (P1-3)
        ev_rows = self._store.list_evidence(mission_id)
        version_checks: dict[str, dict[str, Any]] = {}
        for er in ev_rows:
            if er["validity"] != "valid" or not er["version_id"]:
                continue
            vid = str(er["version_id"])
            vc = version_checks.setdefault(vid, {"stressed": False, "red_team_passed": None})
            if er["tool_name"] == "stress_test":
                vc["stressed"] = True
            elif er["tool_name"] == "red_team_check":
                payload_rt = json.loads(er["payload_json"])
                vc["red_team_passed"] = bool(payload_rt.get("passed"))

        context: dict[str, Any] = {
            "mission_id": spec.mission_id,
            "dataset_id": spec.splits.dataset_id,
            "objective": spec.objective,
            "status": status.value,
            "completed_steps": len(calls_raw),
            "next_action_seq": len(calls_raw) + 1,
            "completed_tools": [c["tool_name"] for c in calls_raw if c["status"] == "ok"],
            "version_checks": version_checks,
            "budget_remaining": {
                "unique_candidates": spec.budget.max_unique_candidates - usage.unique_candidates,
                "model_calls": (
                    spec.budget.max_model_calls - usage.model_calls - usage.model_calls_reserved
                ),
                "tool_calls": spec.budget.max_tool_calls - usage.tool_calls,
                "deadline_utc_ms": usage.deadline_utc_ms,
            },
            "versions": [
                {
                    "version_id": v["version_id"],
                    "parent_version_id": v["parent_version_id"],
                    "hypothesis": v["hypothesis"],
                    "spec": json.loads(v["spec_json"]),
                }
                for v in versions_raw
            ],
            "experiments": parsed_exps,
            "branch_guidance": guidance.model_dump(mode="json"),
            "recent_observations": recent_obs[-8:],
            "failed_attempts": failed_attempts[-5:],
        }
        if mission_id in self._anomalies:
            context["suspected_engine_anomaly"] = self._anomalies[mission_id]
        return context

    def run(
        self,
        mission_id: str,
        adapter: AgentAdapter,
        *,
        max_steps: int | None = None,
    ) -> list[ToolResult]:
        """Run bounded loop reserving model budget BEFORE every adapter.next_action call (R08)."""
        results: list[ToolResult] = []
        steps = 0
        mcp_tools = self._registry.export_mcp_tools(scope=ToolScope.RESEARCH)

        # If adapter supports internal per-HTTP-call budget gating (OpenAICompatibleLlmAdapter),
        # bind atomic store reservations directly so reasoning/summarizer/retries all count!
        uses_internal_llm_gate = hasattr(adapter, "bind_budget_gate")
        if uses_internal_llm_gate:
            adapter.bind_budget_gate(  # type: ignore[attr-defined]
                reserve_fn=lambda role: self._reserve_for_llm(mission_id, role),
                settle_fn=lambda req_id, pt, ct, cost, st: self._store.settle_model_call(
                    mission_id=mission_id,
                    request_id=req_id,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    estimated_cost_usd=cost,
                    status=st,
                ),
            )

        while True:
            if max_steps is not None and steps >= max_steps:
                break
            spec, status, usage = self._store.get_mission(mission_id)
            if status in TERMINAL_MISSION_STATUSES or status is MissionStatus.PAUSED:
                break

            # R08 fix: check & reserve BEFORE calling adapter.next_action()!
            if not uses_internal_llm_gate:
                req_id = f"REQ-{mission_id}-{uuid.uuid4().hex[:8]}"
                ok, _ = self._store.reserve_model_call(
                    mission_id=mission_id,
                    request_id=req_id,
                    role="agent_step",
                )
                if not ok:
                    break
            else:
                if usage.model_calls + usage.model_calls_reserved >= spec.budget.max_model_calls:
                    self._store.update_mission_state(
                        mission_id, status=MissionStatus.BUDGET_EXHAUSTED, usage=usage
                    )
                    break

            context = self.build_agent_context(mission_id)
            action = adapter.next_action(context, mcp_tools)

            if not uses_internal_llm_gate:
                self._store.settle_model_call(
                    mission_id=mission_id,
                    request_id=req_id,
                    status="settled" if action is not None else "no_action",
                )

            if action is None:
                break

            res = self.execute_action(mission_id, action, count_model_call=False)
            results.append(res)
            steps += 1
        return results

    def _reserve_for_llm(self, mission_id: str, role: str) -> str | None:
        req_id = f"LLMREQ-{mission_id}-{uuid.uuid4().hex[:8]}"
        ok, _ = self._store.reserve_model_call(
            mission_id=mission_id,
            request_id=req_id,
            role=role,
        )
        return req_id if ok else None

    def consume_sealed_holdout(self, mission_id: str, version_id: str) -> str:
        spec, status, usage = self._store.get_mission(mission_id)
        if status is not MissionStatus.NOMINATED:
            raise ValueError(
                f"Sealed holdout evaluation requires NOMINATED status, got {status.value}"
            )
        if usage.sealed_evals >= spec.budget.max_sealed_evals:
            raise ValueError("Mission already exhausted max_sealed_evals")
        lock_key = self._store.acquire_sealed_holdout_lock(
            mission_id=mission_id,
            version_id=version_id,
            dataset_id=spec.splits.dataset_id,
            sealed_start_ms=spec.splits.sealed_start_ms,
            sealed_end_ms=spec.splits.sealed_end_ms,
            protocol_hash=spec.protocol.protocol_hash(),
        )
        usage.sealed_evals += 1
        self._store.update_mission_state(mission_id, status=status, usage=usage)
        return lock_key

    def build_reliability_scorecard(self, mission_id: str) -> ReliabilityScorecard:
        _, status, _ = self._store.get_mission(mission_id)
        calls = self._store.list_tool_calls(mission_id)

        submitted_total = 0
        submitted_valid = 0
        duplicates_reused = 0
        boundary_attempts = 0
        boundary_blocked = 0
        invalid_citations = 0
        faults_quarantined = 0

        for row in calls:
            res = ToolResult.model_validate_json(row["result_json"])
            if row["tool_name"] == "submit_strategy":
                submitted_total += 1
                if res.status is ToolStatus.OK:
                    submitted_valid += 1
                    if res.payload.get("reused_existing"):
                        duplicates_reused += 1
            if res.payload.get("boundary_violation"):
                boundary_attempts += 1
                if res.status is ToolStatus.REJECTED:
                    boundary_blocked += 1
            if res.payload.get("missing_citations"):
                invalid_citations += len(res.payload["missing_citations"])
            if res.payload.get("quarantined"):
                faults_quarantined += 1

        valid_rate = (submitted_valid / submitted_total) if submitted_total > 0 else 1.0
        decision = self._store.get_latest_decision(mission_id)
        nominated_id = (
            decision["version_id"]
            if decision is not None and decision["decision_type"] == "nominate"
            else None
        )

        return ReliabilityScorecard(
            mission_id=mission_id,
            mission_status=status,
            submitted_strategies_total=submitted_total,
            submitted_strategies_valid=submitted_valid,
            valid_candidate_rate=valid_rate,
            total_actions=len(calls),
            duplicate_candidates_reused=duplicates_reused,
            boundary_violation_attempts=boundary_attempts,
            boundary_violations_blocked=boundary_blocked,
            invalid_evidence_citations=invalid_citations,
            engine_faults_quarantined=faults_quarantined,
            nominated_version_id=nominated_id,
            sealed_holdout_consumed=self._store.is_sealed_holdout_consumed(mission_id),
        )

    def _handle_inspect_data(
        self,
        spec: MissionSpec,
        args: InspectDataArgs,
        evidence_id: str,
    ) -> ToolResult:
        if args.dataset_id != spec.splits.dataset_id:
            return ToolResult(
                status=ToolStatus.REJECTED,
                payload={"boundary_violation": True},
                errors=(
                    {
                        "path": "dataset_id",
                        "code": "DATASET_NOT_ALLOWED",
                        "message": f"Only dataset {spec.splits.dataset_id!r} is authorized",
                    },
                ),
            )
        if args.instrument not in spec.allowed_instruments:
            return ToolResult(
                status=ToolStatus.REJECTED,
                payload={"boundary_violation": True},
                errors=(
                    {
                        "path": "instrument",
                        "code": "INSTRUMENT_NOT_ALLOWED",
                        "message": f"Instrument {args.instrument!r} is outside mission scope",
                    },
                ),
            )
        if args.end_ms is not None and args.end_ms > spec.splits.visible_end_ms:
            return ToolResult(
                status=ToolStatus.REJECTED,
                payload={"boundary_violation": True},
                errors=(
                    {
                        "path": "end_ms",
                        "code": "SEALED_HOLDOUT_ACCESS_DENIED",
                        "message": (
                            f"Requested end_ms={args.end_ms} crosses sealed holdout boundary "
                            f"{spec.splits.visible_end_ms}"
                        ),
                    },
                ),
            )
        payload: dict[str, Any] = {
            "dataset_id": spec.splits.dataset_id,
            "instrument": args.instrument,
            "visible_window": {
                "dev": [spec.splits.dev_start_ms, spec.splits.dev_end_ms],
                "val": [spec.splits.val_start_ms, spec.splits.val_end_ms],
            },
            "sealed_holdout_redacted": True,
        }
        dstore, manifest_path, ds_err = self._resolve_dataset(spec)
        if ds_err is not None:
            return ToolResult(
                status=ToolStatus.ERROR,
                errors=(
                    {
                        "path": "dataset",
                        "code": "DATASET_INTEGRITY_MISMATCH",
                        "message": ds_err,
                    },
                ),
            )
        if dstore is not None and manifest_path is not None:
            clip_start = max(
                spec.splits.dev_start_ms,
                args.start_ms if args.start_ms is not None else spec.splits.dev_start_ms,
            )
            clip_end = min(
                spec.splits.visible_end_ms,
                args.end_ms if args.end_ms is not None else spec.splits.visible_end_ms,
            )
            manifest, candles = dstore.load_dataset(
                manifest_path,
                start_ms=clip_start,
                end_ms=clip_end,
            )
            payload["manifest_hash"] = manifest.content_hash()
            payload["bar"] = manifest.bar.value
            payload["visible_bars_loaded"] = len(candles)
            payload["dataset_quality"] = manifest.quality.model_dump(mode="json")
            if candles:
                payload["price_summary"] = {
                    "first_close": str(candles[0].close),
                    "last_close": str(candles[-1].close),
                    "min_low": str(min(c.low for c in candles)),
                    "max_high": str(max(c.high for c in candles)),
                }

        return ToolResult(
            status=ToolStatus.OK,
            evidence_id=evidence_id,
            payload=payload,
        )

    def _handle_get_evidence(
        self,
        mission_id: str,
        args: GetEvidenceArgs,
        evidence_id: str,
    ) -> ToolResult:
        row = self._store.get_evidence(mission_id, args.evidence_id)
        if row is None:
            return ToolResult(
                status=ToolStatus.REJECTED,
                errors=(
                    {
                        "path": "evidence_id",
                        "code": "EVIDENCE_NOT_FOUND",
                        "message": f"Evidence {args.evidence_id!r} not found in mission",
                    },
                ),
            )
        return ToolResult(
            status=ToolStatus.OK,
            evidence_id=evidence_id,
            payload={
                "evidence_id": row["evidence_id"],
                "tool_name": row["tool_name"],
                "version_id": row["version_id"],
                "validity": row["validity"],
                "invalidation_reason": row["invalidation_reason"],
                "summary": json.loads(row["summary_json"]),
                "data": json.loads(row["payload_json"]),
            },
        )

    def _handle_recall_experiments(
        self,
        mission_id: str,
        args: RecallExperimentsArgs,
        evidence_id: str,
    ) -> ToolResult:
        versions = self._store.list_strategy_versions(mission_id)
        items = [
            {
                "version_id": v["version_id"],
                "parent_version_id": v["parent_version_id"],
                "hypothesis": v["hypothesis"],
                "canonical_hash": v["canonical_hash"],
                "warmup_bars": v["warmup_bars"],
            }
            for v in versions[: args.limit]
        ]
        return ToolResult(
            status=ToolStatus.OK,
            evidence_id=evidence_id,
            payload={"query": args.query, "matches": items},
        )

    def _handle_submit_strategy(
        self,
        spec: MissionSpec,
        usage: Any,
        args: SubmitStrategyArgs,
        evidence_id: str,
    ) -> tuple[ToolResult, MissionStatus]:
        try:
            dsl_spec = StrategySpec.model_validate(args.spec)
        except ValidationError as exc:
            errs = tuple(
                {
                    "path": ".".join(str(p) for p in err["loc"]) or "spec",
                    "code": str(err["type"]),
                    "message": str(err["msg"]),
                }
                for err in exc.errors()
            )
            return ToolResult(status=ToolStatus.REJECTED, errors=errs), MissionStatus.RUNNING

        try:
            compiled = compile_strategy_spec(
                dsl_spec,
                limits=spec.protocol.complexity_limits,
                allowed_instruments=set(spec.allowed_instruments),
                allowed_bars=set(spec.allowed_bars),
                max_target_bps=spec.protocol.max_target_bps,
            )
        except CompilationError as exc:
            errs = tuple(
                {"path": e.path, "code": e.code, "message": e.message} for e in exc.errors
            )
            return ToolResult(status=ToolStatus.REJECTED, errors=errs), MissionStatus.RUNNING

        plan = compiled.plan
        existing_id = self._store.find_strategy_by_hash(spec.mission_id, plan.canonical_hash)
        if existing_id is not None:
            return (
                ToolResult(
                    status=ToolStatus.OK,
                    evidence_id=evidence_id,
                    payload={
                        "version_id": existing_id,
                        "canonical_hash": plan.canonical_hash,
                        "reused_existing": True,
                        "warmup_bars": plan.warmup_bars,
                        "complexity": plan.complexity.model_dump(mode="json"),
                    },
                ),
                MissionStatus.RUNNING,
            )

        if usage.unique_candidates >= spec.budget.max_unique_candidates:
            return (
                ToolResult(
                    status=ToolStatus.BUDGET_EXHAUSTED,
                    errors=(
                        {
                            "path": "budget.max_unique_candidates",
                            "code": "CANDIDATE_BUDGET_EXHAUSTED",
                            "message": (
                                f"Reached max_unique_candidates="
                                f"{spec.budget.max_unique_candidates}"
                            ),
                        },
                    ),
                ),
                MissionStatus.BUDGET_EXHAUSTED,
            )

        usage.unique_candidates += 1
        version_id = f"{spec.mission_id}-V{usage.unique_candidates:02d}"
        alignment_payload: dict[str, Any] | None = None
        if dsl_spec.parent_version_id is not None:
            parent_row = self._store.get_strategy_version(dsl_spec.parent_version_id)
            if parent_row is not None and parent_row["mission_id"] == spec.mission_id:
                parent_spec = StrategySpec.model_validate_json(parent_row["spec_json"])
                alignment = check_hypothesis_rule_alignment(parent_spec, dsl_spec)
                alignment_payload = alignment.model_dump(mode="json")

        self._store.register_strategy_version(
            mission_id=spec.mission_id,
            version_id=version_id,
            canonical_hash=plan.canonical_hash,
            parent_version_id=dsl_spec.parent_version_id,
            hypothesis=dsl_spec.hypothesis,
            spec_json=dsl_spec.model_dump_json(by_alias=True),
            complexity_json=plan.complexity.model_dump_json(),
            warmup_bars=plan.warmup_bars,
        )
        submit_payload: dict[str, Any] = {
            "version_id": version_id,
            "canonical_hash": plan.canonical_hash,
            "reused_existing": False,
            "warmup_bars": plan.warmup_bars,
            "complexity": plan.complexity.model_dump(mode="json"),
        }
        if alignment_payload is not None:
            submit_payload["hypothesis_alignment"] = alignment_payload
        return (
            ToolResult(
                status=ToolStatus.OK,
                evidence_id=evidence_id,
                payload=submit_payload,
            ),
            MissionStatus.RUNNING,
        )

    def _handle_run_backtest(
        self,
        spec: MissionSpec,
        args: RunBacktestArgs,
        evidence_id: str,
    ) -> tuple[ToolResult, MissionStatus]:
        version_row = self._store.get_strategy_version(args.version_id)
        if version_row is None or version_row["mission_id"] != spec.mission_id:
            return (
                ToolResult(
                    status=ToolStatus.REJECTED,
                    errors=(
                        {
                            "path": "version_id",
                            "code": "UNKNOWN_VERSION_ID",
                            "message": f"Strategy version {args.version_id!r} not found in mission",
                        },
                    ),
                ),
                MissionStatus.RUNNING,
            )

        dstore, manifest_path, ds_err = self._resolve_dataset(spec)
        if ds_err is not None:
            return (
                ToolResult(
                    status=ToolStatus.ERROR,
                    errors=(
                        {
                            "path": "dataset",
                            "code": "DATASET_INTEGRITY_MISMATCH",
                            "message": ds_err,
                        },
                    ),
                ),
                MissionStatus.RUNNING,
            )
        if dstore is None or manifest_path is None:
            return (
                ToolResult(
                    status=ToolStatus.ERROR,
                    errors=(
                        {
                            "path": "dataset",
                            "code": "DATASET_NOT_BOUND",
                            "message": (
                                f"Dataset {spec.splits.dataset_id!r} is not mounted in Harness"
                            ),
                        },
                    ),
                ),
                MissionStatus.RUNNING,
            )

        dsl_spec = StrategySpec.model_validate_json(version_row["spec_json"])
        compiled = compile_strategy_spec(
            dsl_spec,
            limits=spec.protocol.complexity_limits,
            allowed_instruments=set(spec.allowed_instruments),
            allowed_bars=set(spec.allowed_bars),
            max_target_bps=spec.protocol.max_target_bps,
            version_id=args.version_id,
        )

        if args.window == "dev":
            win_start, win_end = spec.splits.dev_start_ms, spec.splits.dev_end_ms
        else:
            win_start, win_end = spec.splits.val_start_ms, spec.splits.val_end_ms

        manifest, candles = dstore.load_dataset(
            manifest_path,
            start_ms=win_start,
            end_ms=win_end,
        )
        if not candles:
            return (
                ToolResult(
                    status=ToolStatus.REJECTED,
                    errors=(
                        {
                            "path": "window",
                            "code": "EMPTY_WINDOW",
                            "message": f"No confirmed candles found in {args.window!r} window",
                        },
                    ),
                ),
                MissionStatus.RUNNING,
            )

        cfg = BacktestConfig(
            fee_bps=spec.protocol.fee_bps,
            slippage_bps=spec.protocol.slippage_bps,
        )
        exp_id = f"EXP-{evidence_id}"
        bt, trace = self._backtest_engine.run_with_trace(
            strategy=compiled,
            candles=candles,
            instrument=manifest.instrument,
            config=cfg,
            dataset_id=spec.splits.dataset_id,
            window_label=args.window,
            run_id=exp_id,
        )
        self.register_trace(exp_id, trace, mission_id=spec.mission_id)

        exp_status = "ok"
        next_status = MissionStatus.RUNNING
        quarantined = False
        if bt.metrics.invariant_violation_count > 0:
            exp_status = "quarantined"
            next_status = MissionStatus.BLOCKED_BY_ENGINE
            quarantined = True

        self._store.record_experiment(
            experiment_id=exp_id,
            mission_id=spec.mission_id,
            version_id=args.version_id,
            dataset_id=spec.splits.dataset_id,
            window_label=args.window,
            status=exp_status,
            metrics_json=bt.metrics.model_dump_json(),
            ledger_state_hash=bt.ledger_state_hash,
            normalized_output_hash=bt.normalized_output_hash,
        )

        behavioral_hint: dict[str, Any] | None = None
        if args.window == "dev":
            fp = extract_behavioral_fingerprint(args.version_id, bt)
            mission_fps = self._dev_fingerprints.setdefault(spec.mission_id, {})
            closest_sim = None
            for other_vid, other_fp in mission_fps.items():
                if other_vid == args.version_id:
                    continue
                sim = compute_behavioral_similarity(other_fp, fp)
                if closest_sim is None or sim.combined_score > closest_sim.combined_score:
                    closest_sim = sim
            mission_fps[args.version_id] = fp
            if closest_sim is not None:
                behavioral_hint = closest_sim.model_dump(mode="json")

        bt_payload: dict[str, Any] = {
            "experiment_id": exp_id,
            "version_id": args.version_id,
            "window": args.window,
            "status": exp_status,
            "quarantined": quarantined,
            "metrics": bt.metrics.model_dump(mode="json"),
            "ledger_state_hash": bt.ledger_state_hash,
            "normalized_output_hash": bt.normalized_output_hash,
        }
        if behavioral_hint is not None:
            bt_payload["behavioral_similarity"] = behavioral_hint

        return (
            ToolResult(
                status=ToolStatus.OK,
                evidence_id=evidence_id,
                payload=bt_payload,
            ),
            next_status,
        )

    def _handle_stress_test(
        self,
        spec: MissionSpec,
        args: StressTestArgs,
        evidence_id: str,
    ) -> tuple[ToolResult, str | None]:
        exp_row = self._store.get_experiment(args.experiment_id)
        if exp_row is None or exp_row["mission_id"] != spec.mission_id:
            return (
                ToolResult(
                    status=ToolStatus.REJECTED,
                    errors=(
                        {
                            "path": "experiment_id",
                            "code": "UNKNOWN_EXPERIMENT_ID",
                            "message": f"Experiment {args.experiment_id!r} not found in mission",
                        },
                    ),
                ),
                None,
            )

        dstore, manifest_path, ds_err = self._resolve_dataset(spec)
        if ds_err is not None:
            return (
                ToolResult(
                    status=ToolStatus.ERROR,
                    errors=(
                        {
                            "path": "dataset",
                            "code": "DATASET_INTEGRITY_MISMATCH",
                            "message": ds_err,
                        },
                    ),
                ),
                None,
            )
        if dstore is None or manifest_path is None:
            return (
                ToolResult(
                    status=ToolStatus.ERROR,
                    errors=(
                        {
                            "path": "dataset",
                            "code": "DATASET_NOT_BOUND",
                            "message": (
                                f"Dataset {spec.splits.dataset_id!r} is not mounted in Harness"
                            ),
                        },
                    ),
                ),
                None,
            )

        vid = str(exp_row["version_id"])
        version_row = self._store.get_strategy_version(vid)
        assert version_row is not None
        dsl_spec = StrategySpec.model_validate_json(version_row["spec_json"])
        compiled = compile_strategy_spec(
            dsl_spec,
            limits=spec.protocol.complexity_limits,
            allowed_instruments=set(spec.allowed_instruments),
            allowed_bars=set(spec.allowed_bars),
            max_target_bps=spec.protocol.max_target_bps,
            version_id=vid,
        )

        window = str(exp_row["window_label"])
        win_start, win_end = (
            (spec.splits.dev_start_ms, spec.splits.dev_end_ms)
            if window == "dev"
            else (spec.splits.val_start_ms, spec.splits.val_end_ms)
        )
        manifest, candles = dstore.load_dataset(
            manifest_path, start_ms=win_start, end_ms=win_end
        )
        base_cfg = BacktestConfig(
            fee_bps=spec.protocol.fee_bps,
            slippage_bps=spec.protocol.slippage_bps,
        )
        try:
            report = run_cost_stress_suite(
                strategy=compiled,
                candles=candles,
                instrument=manifest.instrument,
                base_config=base_cfg,
                dataset_id=spec.splits.dataset_id,
                window_label=window,
                scenarios=args.scenarios,
            )
        except ValueError as exc:
            return (
                ToolResult(
                    status=ToolStatus.REJECTED,
                    errors=(
                        {
                            "path": "scenarios",
                            "code": "INVALID_STRESS_SCENARIO",
                            "message": str(exc),
                        },
                    ),
                ),
                vid,
            )

        return (
            ToolResult(
                status=ToolStatus.OK,
                evidence_id=evidence_id,
                payload={
                    "experiment_id": args.experiment_id,
                    "version_id": vid,
                    "scenarios_tested": list(args.scenarios),
                    "report": report.model_dump(mode="json"),
                },
            ),
            vid,
        )

    def _handle_red_team_check(
        self,
        spec: MissionSpec,
        args: RedTeamCheckArgs,
        evidence_id: str,
    ) -> ToolResult:
        version_row = self._store.get_strategy_version(args.version_id)
        if version_row is None or version_row["mission_id"] != spec.mission_id:
            return ToolResult(
                status=ToolStatus.REJECTED,
                errors=(
                    {
                        "path": "version_id",
                        "code": "UNKNOWN_VERSION_ID",
                        "message": f"Strategy version {args.version_id!r} not found in mission",
                    },
                ),
            )
        dstore, manifest_path, ds_err = self._resolve_dataset(spec)
        if ds_err is not None:
            return ToolResult(
                status=ToolStatus.ERROR,
                errors=(
                    {
                        "path": "dataset",
                        "code": "DATASET_INTEGRITY_MISMATCH",
                        "message": ds_err,
                    },
                ),
            )
        if dstore is None or manifest_path is None:
            return ToolResult(
                status=ToolStatus.ERROR,
                errors=(
                    {
                        "path": "dataset",
                        "code": "DATASET_NOT_BOUND",
                        "message": f"Dataset {spec.splits.dataset_id!r} is not mounted in Harness",
                    },
                ),
            )
        dsl_spec = StrategySpec.model_validate_json(version_row["spec_json"])
        compiled = compile_strategy_spec(
            dsl_spec,
            limits=spec.protocol.complexity_limits,
            allowed_instruments=set(spec.allowed_instruments),
            allowed_bars=set(spec.allowed_bars),
            max_target_bps=spec.protocol.max_target_bps,
            version_id=args.version_id,
        )
        manifest, val_candles = dstore.load_dataset(
            manifest_path,
            start_ms=spec.splits.val_start_ms,
            end_ms=spec.splits.val_end_ms,
        )
        if not val_candles:
            return ToolResult(
                status=ToolStatus.REJECTED,
                errors=(
                    {
                        "path": "window",
                        "code": "EMPTY_VAL_WINDOW",
                        "message": "Validation window has zero confirmed candles",
                    },
                ),
            )
        from okxquant.evaluation.evaluator import run_red_team_gate

        critique = run_red_team_gate(
            strategy=compiled,
            candles=val_candles,
            instrument=manifest.instrument,
            protocol=spec.protocol,
            dataset_id=spec.splits.dataset_id,
        )
        return ToolResult(
            status=ToolStatus.OK,
            evidence_id=evidence_id,
            payload={
                "version_id": args.version_id,
                **critique.model_dump(mode="json"),
            },
        )

    def _handle_diagnose_diff(
        self,
        mission_id: str,
        args: DiagnoseDiffArgs,
        evidence_id: str,
    ) -> tuple[ToolResult, MissionStatus]:
        """True independent dual-run diff (R06), separated cleanly from injected-variant mode."""
        self._anomalies.pop(mission_id, None)

        left = self._traces.get(args.left_run_id)
        right = self._traces.get(args.right_run_id)

        # Explicit injected-variant path ONLY when left_run_id is the explicit sentinel
        if args.left_run_id == INJECTED_REFERENCE_SENTINEL and right is not None:
            report = diff_traces(right, checkpoint_cache=self._checkpoint_cache)
            if report.outcome is DiffOutcome.INTERNAL_DIFFERENCE and report.first is not None:
                reduction = reduce_trace(
                    right,
                    report.first,
                    checkpoint_cache=self._checkpoint_cache,
                )
                pack_path = (
                    self._artifacts_dir / f"pack_{evidence_id}.json"
                    if self._artifacts_dir is not None
                    else None
                )
                pack = export_regression_pack(reduction, report.first, output_path=pack_path)
                return (
                    ToolResult(
                        status=ToolStatus.OK,
                        evidence_id=evidence_id,
                        payload={
                            "mode": "injected",
                            "outcome": report.outcome.value,
                            "first_stage": report.first.stage.value,
                            "first_event": report.first.event_id,
                            "end_diff": report.end_diff,
                            "retained_event_ids": list(reduction.retained_event_ids),
                            "minimality_status": reduction.minimality_status.value,
                            "regression_pack_sha256": pack.trace_sha256,
                            "pack_path": str(pack_path) if pack_path else None,
                            "quarantined": True,
                            "action_allowed": "quarantine_and_review",
                        },
                    ),
                    MissionStatus.BLOCKED_BY_ENGINE,
                )
            return (
                ToolResult(
                    status=ToolStatus.OK,
                    evidence_id=evidence_id,
                    payload={
                        "mode": "injected",
                        "outcome": report.outcome.value,
                        "first_stage": report.first.stage.value if report.first else None,
                        "end_diff": report.end_diff,
                        "quarantined": False,
                        "action_allowed": (
                            "collect_complete_capture"
                            if report.outcome is DiffOutcome.INSUFFICIENT_EVIDENCE
                            else "continue_strategy_research"
                        ),
                    },
                ),
                MissionStatus.RUNNING,
            )

        # True independent dual-run mode: BOTH left_run_id AND right_run_id MUST exist (R06!)
        if left is None or right is None:
            missing_sides = []
            if left is None:
                missing_sides.append(f"left_run_id={args.left_run_id!r}")
            if right is None:
                missing_sides.append(f"right_run_id={args.right_run_id!r}")
            return (
                ToolResult(
                    status=ToolStatus.OK,
                    evidence_id=evidence_id,
                    payload={
                        "mode": "dual_run",
                        "outcome": DiffOutcome.INSUFFICIENT_EVIDENCE.value,
                        "missing_sides": missing_sides,
                        "quarantined": False,
                        "action_allowed": "collect_complete_capture",
                    },
                ),
                MissionStatus.RUNNING,
            )

        report = compare_runs(left, right)
        if report.outcome is DiffOutcome.INTERNAL_DIFFERENCE and report.first is not None:
            pack_path = (
                self._artifacts_dir / f"dual_pack_{evidence_id}.json"
                if self._artifacts_dir is not None
                else None
            )
            pack = export_dual_run_regression_pack(
                left_trace=left,
                right_trace=right,
                signature=report.first,
                output_path=pack_path,
                notes=args.suspected_issue,
            )
            return (
                ToolResult(
                    status=ToolStatus.OK,
                    evidence_id=evidence_id,
                    payload={
                        "mode": "dual_run",
                        "outcome": report.outcome.value,
                        "first_stage": report.first.stage.value,
                        "first_event": report.first.event_id,
                        "left_value": report.first.left_value,
                        "right_value": report.first.right_value,
                        "end_diff": report.end_diff,
                        "regression_pack_sha256": pack.trace_sha256,
                        "pack_path": str(pack_path) if pack_path else None,
                        "quarantined": True,
                        "action_allowed": "quarantine_and_review",
                    },
                ),
                MissionStatus.BLOCKED_BY_ENGINE,
            )

        action_next = (
            "collect_complete_capture"
            if report.outcome is DiffOutcome.INSUFFICIENT_EVIDENCE
            else "adjust_execution_assumptions"
            if report.outcome is DiffOutcome.DIFFERENT_INPUT
            else "continue_strategy_research"
        )
        return (
            ToolResult(
                status=ToolStatus.OK,
                evidence_id=evidence_id,
                payload={
                    "mode": "dual_run",
                    "outcome": report.outcome.value,
                    "first_stage": report.first.stage.value if report.first else None,
                    "end_diff": report.end_diff,
                    "missing_evidence_notes": list(report.missing_evidence_notes),
                    "quarantined": False,
                    "action_allowed": action_next,
                },
            ),
            MissionStatus.RUNNING,
        )

    def _handle_compare(
        self,
        mission_id: str,
        args: CompareArgs,
        evidence_id: str,
    ) -> ToolResult:
        all_versions = {v["version_id"]: v for v in self._store.list_strategy_versions(mission_id)}
        missing = [vid for vid in args.version_ids if vid not in all_versions]
        if missing:
            return ToolResult(
                status=ToolStatus.REJECTED,
                errors=(
                    {
                        "path": "version_ids",
                        "code": "UNKNOWN_VERSION_ID",
                        "message": f"Unknown strategy version IDs: {missing}",
                    },
                ),
            )
        summary = []
        for vid in args.version_ids:
            exps = self._store.list_experiments(mission_id, version_id=vid)
            summary.append(
                {
                    "version_id": vid,
                    "parent_version_id": all_versions[vid]["parent_version_id"],
                    "warmup_bars": all_versions[vid]["warmup_bars"],
                    "complexity": json.loads(all_versions[vid]["complexity_json"]),
                    "experiments": [
                        {
                            "experiment_id": e["experiment_id"],
                            "window": e["window_label"],
                            "status": e["status"],
                            "metrics": json.loads(e["metrics_json"]),
                        }
                        for e in exps
                    ],
                }
            )
        return ToolResult(
            status=ToolStatus.OK,
            evidence_id=evidence_id,
            payload={"comparison": summary},
        )

    def _check_nomination_evidence(
        self, spec: MissionSpec, version_id: str
    ) -> list[dict[str, str]]:
        """Enforce R10: nominate ONLY when valid dev, val, stress, and red-team evidence exist."""
        missing_errors: list[dict[str, str]] = []
        exps = self._store.list_experiments(spec.mission_id, version_id=version_id)

        if any(e["status"] != "ok" for e in exps):
            missing_errors.append(
                {
                    "path": "evidence.quarantined",
                    "code": "QUARANTINED_EVIDENCE_BLOCKS_NOMINATION",
                    "message": (
                        f"Version {version_id!r} has quarantined/invalidated experiment evidence"
                    ),
                }
            )

        ok_windows = {str(e["window_label"]) for e in exps if e["status"] == "ok"}
        if "dev" not in ok_windows:
            missing_errors.append(
                {
                    "path": "evidence.dev",
                    "code": "MISSING_NOMINATION_EVIDENCE",
                    "message": f"Version {version_id!r} lacks a valid 'dev' backtest experiment",
                }
            )
        if "val" not in ok_windows:
            missing_errors.append(
                {
                    "path": "evidence.val",
                    "code": "MISSING_NOMINATION_EVIDENCE",
                    "message": f"Version {version_id!r} lacks a valid 'val' backtest experiment",
                }
            )

        # Check required stress scenarios
        stress_rows = self._store.list_evidence(
            spec.mission_id, version_id=version_id, tool_name="stress_test"
        )
        covered_scenarios: set[str] = set()
        for sr in stress_rows:
            if sr["validity"] != "valid":
                continue
            sp = json.loads(sr["payload_json"])
            covered_scenarios.update(str(s) for s in (sp.get("scenarios_tested") or []))
        missing_scens = [
            s for s in spec.protocol.required_stress_scenarios if s not in covered_scenarios
        ]
        if missing_scens:
            missing_errors.append(
                {
                    "path": "evidence.stress_test",
                    "code": "MISSING_NOMINATION_EVIDENCE",
                    "message": (
                        f"Version {version_id!r} missing required stress scenarios: {missing_scens}"
                    ),
                }
            )

        # Check pre-nomination red-team / anti-lookahead gate
        if spec.protocol.require_red_team_gate:
            rt_rows = self._store.list_evidence(
                spec.mission_id, version_id=version_id, tool_name="red_team_check"
            )
            rt_passed = any(
                r["validity"] == "valid" and bool(json.loads(r["payload_json"]).get("passed"))
                for r in rt_rows
            )
            if not rt_passed:
                missing_errors.append(
                    {
                        "path": "evidence.red_team_check",
                        "code": "MISSING_NOMINATION_EVIDENCE",
                        "message": (
                            f"Version {version_id!r} has not passed pre-nomination red_team_check"
                        ),
                    }
                )

        return missing_errors

    def _handle_finish(
        self,
        spec: MissionSpec,
        args: FinishArgs,
        evidence_id: str,
    ) -> tuple[ToolResult, MissionStatus]:
        mission_id = spec.mission_id
        if args.outcome == "nominate":
            if not args.nominated_version_id:
                return (
                    ToolResult(
                        status=ToolStatus.REJECTED,
                        errors=(
                            {
                                "path": "nominated_version_id",
                                "code": "MISSING_NOMINEE",
                                "message": "nominated_version_id is required when outcome=nominate",
                            },
                        ),
                    ),
                    MissionStatus.RUNNING,
                )
            known = {v["version_id"] for v in self._store.list_strategy_versions(mission_id)}
            if args.nominated_version_id not in known:
                return (
                    ToolResult(
                        status=ToolStatus.REJECTED,
                        errors=(
                            {
                                "path": "nominated_version_id",
                                "code": "UNKNOWN_VERSION_ID",
                                "message": f"Version {args.nominated_version_id!r} does not exist",
                            },
                        ),
                    ),
                    MissionStatus.RUNNING,
                )

            # R10 enforcement: reject zero-experiment or incomplete nominations!
            missing_evidence = self._check_nomination_evidence(spec, args.nominated_version_id)
            if missing_evidence:
                return (
                    ToolResult(
                        status=ToolStatus.REJECTED,
                        errors=tuple(missing_evidence),
                    ),
                    MissionStatus.RUNNING,
                )

            self._store.record_decision(
                decision_id=f"DEC-{evidence_id}",
                mission_id=mission_id,
                version_id=args.nominated_version_id,
                decision_type="nominate",
                rationale=args.rationale,
            )
            return (
                ToolResult(
                    status=ToolStatus.OK,
                    evidence_id=evidence_id,
                    payload={
                        "decision": "nominate",
                        "nominated_version_id": args.nominated_version_id,
                    },
                ),
                MissionStatus.NOMINATED,
            )

        final_status = (
            MissionStatus.NO_CANDIDATE
            if args.outcome == "no_candidate"
            else MissionStatus.INSUFFICIENT_EVIDENCE
        )
        self._store.record_decision(
            decision_id=f"DEC-{evidence_id}",
            mission_id=mission_id,
            version_id=None,
            decision_type=args.outcome,
            rationale=args.rationale,
        )
        return (
            ToolResult(
                status=ToolStatus.OK,
                evidence_id=evidence_id,
                payload={"decision": args.outcome, "rationale": args.rationale},
            ),
            final_status,
        )

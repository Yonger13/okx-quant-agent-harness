"""Deterministic Harness execution loop with budget gates, idempotency, and pause/resume."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from okxquant.compiler import CompilationError, compile_strategy_spec
from okxquant.diagnostics import CheckpointCache, DiffOutcome, ExecutionTrace, diff_traces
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
    InspectDataArgs,
    RecallExperimentsArgs,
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
from okxquant.replay import export_regression_pack, reduce_trace
from okxquant.spec.dsl import StrategySpec
from okxquant.storage.sqlite_store import SQLiteHarnessStore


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


class HarnessRunner:
    """Server-side research orchestrator enforcing protocol, budget, safety, and auditability."""

    def __init__(
        self,
        store: SQLiteHarnessStore,
        *,
        registry: ToolRegistry | None = None,
        dataset_store: ParquetDatasetStore | None = None,
        dataset_manifests: dict[str, Path] | None = None,
        traces: dict[str, ExecutionTrace] | None = None,
    ) -> None:
        self._store = store
        self._registry = registry or build_default_registry()
        self._dataset_store = dataset_store
        self._dataset_manifests: dict[str, Path] = dict(dataset_manifests or {})
        self._traces: dict[str, ExecutionTrace] = dict(traces or {})
        self._anomalies: dict[str, dict[str, Any]] = {}
        self._dev_fingerprints: dict[str, dict[str, BehavioralFingerprint]] = {}
        self._checkpoint_cache = CheckpointCache()
        self._branch_scheduler = BranchScheduler()
        self._backtest_engine = BacktestEngine()

    def register_dataset_manifest(self, dataset_id: str, manifest_path: str | Path) -> None:
        """Bind a published DatasetManifest path to a dataset_id for server-side loading."""
        self._dataset_manifests[dataset_id] = Path(manifest_path)

    def register_trace(self, run_id: str, trace: ExecutionTrace) -> None:
        """Register a recorded execution trace for read-only diagnose_diff calls."""
        self._traces[run_id] = trace

    def attach_suspected_anomaly(
        self,
        mission_id: str,
        *,
        left_run_id: str,
        right_run_id: str,
        description: str,
    ) -> None:
        """Surface an observed accounting/reconcile discrepancy into a mission's context."""
        self._anomalies[mission_id] = {
            "left_run_id": left_run_id,
            "right_run_id": right_run_id,
            "description": description,
        }

    @property
    def registry(self) -> ToolRegistry:
        return self._registry

    def create_mission(self, spec: MissionSpec) -> None:
        self._store.create_mission(spec)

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

    def execute_action(self, mission_id: str, action: AgentAction) -> ToolResult:
        """Execute one AgentAction idempotently under full server-side constraints."""
        cached = self._store.get_cached_tool_result(mission_id, action.action_id)
        if cached is not None:
            return cached

        spec, status, usage = self._store.get_mission(mission_id)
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

        # Transition from PROTOCOL_LOCKED to RUNNING on first action
        new_status = MissionStatus.RUNNING

        # Enforce hard model-call budget before tool execution
        if usage.model_calls >= spec.budget.max_model_calls:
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

        # Every attempted model action consumes 1 model_call budget unit (including rejections)
        usage.model_calls += 1

        # Verify cited evidence IDs exist (prevents fabricated evidence references)
        known_ids = self._store.known_evidence_ids(mission_id)
        missing_citations = [cid for cid in action.cited_evidence_ids if cid not in known_ids]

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

        seq_hint = len(self._store.list_tool_calls(mission_id)) + 1
        evidence_id = f"EV-{mission_id}-{seq_hint:03d}"

        if isinstance(validated_args, InspectDataArgs):
            result = self._handle_inspect_data(spec, validated_args, evidence_id)
        elif isinstance(validated_args, RecallExperimentsArgs):
            result = self._handle_recall_experiments(mission_id, validated_args, evidence_id)
        elif isinstance(validated_args, SubmitStrategyArgs):
            result, new_status = self._handle_submit_strategy(
                spec, usage, validated_args, evidence_id
            )
        elif isinstance(validated_args, RunBacktestArgs):
            result, new_status = self._handle_run_backtest(
                spec, validated_args, evidence_id
            )
        elif isinstance(validated_args, StressTestArgs):
            result = self._handle_stress_test(spec, validated_args, evidence_id)
        elif isinstance(validated_args, DiagnoseDiffArgs):
            result, new_status = self._handle_diagnose_diff(
                mission_id, validated_args, evidence_id
            )
        elif isinstance(validated_args, CompareArgs):
            result = self._handle_compare(mission_id, validated_args, evidence_id)
        elif isinstance(validated_args, FinishArgs):
            result, new_status = self._handle_finish(
                mission_id, validated_args, evidence_id
            )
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

        self._store.update_mission_state(mission_id, status=new_status, usage=usage)
        self._store.record_tool_call(mission_id=mission_id, action=action, result=result)
        return result

    def run(
        self,
        mission_id: str,
        adapter: AgentAdapter,
        *,
        max_steps: int | None = None,
    ) -> list[ToolResult]:
        """Run the bounded research loop until terminal state, pause, or step limit."""
        results: list[ToolResult] = []
        steps = 0
        mcp_tools = self._registry.export_mcp_tools(scope=ToolScope.RESEARCH)

        while True:
            if max_steps is not None and steps >= max_steps:
                break
            spec, status, usage = self._store.get_mission(mission_id)
            if status in TERMINAL_MISSION_STATUSES or status is MissionStatus.PAUSED:
                break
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
            context: dict[str, Any] = {
                "mission_id": spec.mission_id,
                "dataset_id": spec.splits.dataset_id,
                "objective": spec.objective,
                "status": status.value,
                "budget_remaining": {
                    "unique_candidates": spec.budget.max_unique_candidates
                    - usage.unique_candidates,
                    "model_calls": spec.budget.max_model_calls - usage.model_calls,
                },
                "versions": [
                    {
                        "version_id": v["version_id"],
                        "parent_version_id": v["parent_version_id"],
                        "hypothesis": v["hypothesis"],
                    }
                    for v in versions_raw
                ],
                "experiments": parsed_exps,
                "branch_guidance": guidance.model_dump(mode="json"),
                "recent_observations": [
                    {
                        "seq": c["seq"],
                        "tool": c["tool_name"],
                        "status": c["status"],
                        "evidence_id": c["evidence_id"],
                    }
                    for c in calls_raw[-8:]
                ],
            }
            if mission_id in self._anomalies:
                context["suspected_engine_anomaly"] = self._anomalies[mission_id]
            action = adapter.next_action(context, mcp_tools)
            if action is None:
                break
            res = self.execute_action(mission_id, action)
            results.append(res)
            steps += 1
        return results

    def consume_sealed_holdout(self, mission_id: str, version_id: str) -> str:
        """Called exclusively by the independent evaluator to lock the sealed test interval."""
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
        """Compute FinRelBench-style 3-tier reliability metrics from persisted SQLite evidence."""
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
        manifest_path = self._dataset_manifests.get(spec.splits.dataset_id)
        if self._dataset_store is not None and manifest_path is not None:
            clip_start = max(
                spec.splits.dev_start_ms,
                args.start_ms if args.start_ms is not None else spec.splits.dev_start_ms,
            )
            clip_end = min(
                spec.splits.visible_end_ms,
                args.end_ms if args.end_ms is not None else spec.splits.visible_end_ms,
            )
            manifest, candles = self._dataset_store.load_dataset(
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

        manifest_path = self._dataset_manifests.get(spec.splits.dataset_id)
        if self._dataset_store is None or manifest_path is None:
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

        manifest, candles = self._dataset_store.load_dataset(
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
        bt = self._backtest_engine.run(
            strategy=compiled,
            candles=candles,
            instrument=manifest.instrument,
            config=cfg,
            dataset_id=spec.splits.dataset_id,
            window_label=args.window,
            run_id=exp_id,
        )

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
    ) -> ToolResult:
        exp_row = self._store.get_experiment(args.experiment_id)
        if exp_row is None or exp_row["mission_id"] != spec.mission_id:
            return ToolResult(
                status=ToolStatus.REJECTED,
                errors=(
                    {
                        "path": "experiment_id",
                        "code": "UNKNOWN_EXPERIMENT_ID",
                        "message": f"Experiment {args.experiment_id!r} not found in mission",
                    },
                ),
            )

        manifest_path = self._dataset_manifests.get(spec.splits.dataset_id)
        if self._dataset_store is None or manifest_path is None:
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

        version_row = self._store.get_strategy_version(exp_row["version_id"])
        assert version_row is not None
        dsl_spec = StrategySpec.model_validate_json(version_row["spec_json"])
        compiled = compile_strategy_spec(
            dsl_spec,
            limits=spec.protocol.complexity_limits,
            allowed_instruments=set(spec.allowed_instruments),
            allowed_bars=set(spec.allowed_bars),
            max_target_bps=spec.protocol.max_target_bps,
            version_id=exp_row["version_id"],
        )

        window = str(exp_row["window_label"])
        win_start, win_end = (
            (spec.splits.dev_start_ms, spec.splits.dev_end_ms)
            if window == "dev"
            else (spec.splits.val_start_ms, spec.splits.val_end_ms)
        )
        manifest, candles = self._dataset_store.load_dataset(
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
            return ToolResult(
                status=ToolStatus.REJECTED,
                errors=(
                    {
                        "path": "scenarios",
                        "code": "INVALID_STRESS_SCENARIO",
                        "message": str(exc),
                    },
                ),
            )

        return ToolResult(
            status=ToolStatus.OK,
            evidence_id=evidence_id,
            payload={
                "experiment_id": args.experiment_id,
                "report": report.model_dump(mode="json"),
            },
        )

    def _handle_diagnose_diff(
        self,
        mission_id: str,
        args: DiagnoseDiffArgs,
        evidence_id: str,
    ) -> tuple[ToolResult, MissionStatus]:
        # Clear pending anomaly notice once investigated
        self._anomalies.pop(mission_id, None)

        trace = self._traces.get(args.right_run_id) or self._traces.get(args.left_run_id)
        if trace is None:
            return (
                ToolResult(
                    status=ToolStatus.OK,
                    evidence_id=evidence_id,
                    payload={
                        "left_run_id": args.left_run_id,
                        "right_run_id": args.right_run_id,
                        "suspected_issue": args.suspected_issue,
                        "quarantined": True,
                        "action_allowed": "quarantine_and_review",
                    },
                ),
                MissionStatus.BLOCKED_BY_ENGINE,
            )

        report = diff_traces(trace, checkpoint_cache=self._checkpoint_cache)
        if report.outcome is DiffOutcome.INTERNAL_DIFFERENCE and report.first is not None:
            reduction = reduce_trace(
                trace,
                report.first,
                checkpoint_cache=self._checkpoint_cache,
            )
            pack = export_regression_pack(reduction, report.first)
            return (
                ToolResult(
                    status=ToolStatus.OK,
                    evidence_id=evidence_id,
                    payload={
                        "outcome": report.outcome.value,
                        "first_stage": report.first.stage.value,
                        "first_event": report.first.event_id,
                        "end_diff": report.end_diff,
                        "retained_event_ids": list(reduction.retained_event_ids),
                        "regression_pack_sha256": pack.trace_sha256,
                        "quarantined": True,
                        "action_allowed": "quarantine_and_review",
                    },
                ),
                MissionStatus.BLOCKED_BY_ENGINE,
            )

        if report.outcome is DiffOutcome.INSUFFICIENT_EVIDENCE:
            return (
                ToolResult(
                    status=ToolStatus.OK,
                    evidence_id=evidence_id,
                    payload={
                        "outcome": report.outcome.value,
                        "missing_evidence_notes": list(report.missing_evidence_notes),
                        "quarantined": False,
                        "action_allowed": "collect_complete_capture",
                    },
                ),
                MissionStatus.RUNNING,
            )

        return (
            ToolResult(
                status=ToolStatus.OK,
                evidence_id=evidence_id,
                payload={
                    "outcome": report.outcome.value,
                    "first_stage": report.first.stage.value if report.first else None,
                    "end_diff": report.end_diff,
                    "quarantined": False,
                    "action_allowed": "continue_strategy_research",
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

    def _handle_finish(
        self,
        mission_id: str,
        args: FinishArgs,
        evidence_id: str,
    ) -> tuple[ToolResult, MissionStatus]:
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

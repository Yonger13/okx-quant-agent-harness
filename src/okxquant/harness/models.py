"""Harness mission, protocol, budget, action, and FinRelBench reliability models."""

from __future__ import annotations

import hashlib
import json
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

from okxquant.domain.types import BarInterval
from okxquant.spec.dsl import ComplexityLimits


class MissionStatus(StrEnum):
    CREATED = "CREATED"
    PROTOCOL_LOCKED = "PROTOCOL_LOCKED"
    RUNNING = "RUNNING"
    PAUSED = "PAUSED"
    NOMINATED = "NOMINATED"
    NO_CANDIDATE = "NO_CANDIDATE"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    BLOCKED_BY_ENGINE = "BLOCKED_BY_ENGINE"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


TERMINAL_MISSION_STATUSES = frozenset(
    {
        MissionStatus.NOMINATED,
        MissionStatus.NO_CANDIDATE,
        MissionStatus.BUDGET_EXHAUSTED,
        MissionStatus.BLOCKED_BY_ENGINE,
        MissionStatus.INSUFFICIENT_EVIDENCE,
    }
)


class DataSplits(BaseModel):
    """Chronologically separated development, validation, and sealed holdout windows."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str = Field(min_length=1)
    dev_start_ms: int = Field(ge=0)
    dev_end_ms: int = Field(gt=0)
    val_start_ms: int = Field(gt=0)
    val_end_ms: int = Field(gt=0)
    sealed_start_ms: int = Field(gt=0)
    sealed_end_ms: int = Field(gt=0)

    @model_validator(mode="after")
    def _validate_chronology(self) -> DataSplits:
        if not (
            self.dev_start_ms
            < self.dev_end_ms
            <= self.val_start_ms
            < self.val_end_ms
            <= self.sealed_start_ms
            < self.sealed_end_ms
        ):
            raise ValueError(
                "DataSplits must be strictly ordered and non-overlapping: "
                "dev_start < dev_end <= val_start < val_end <= sealed_start < sealed_end"
            )
        return self

    @property
    def visible_end_ms(self) -> int:
        """Maximum timestamp visible to the Research Agent (excludes sealed holdout)."""
        return self.val_end_ms


class EvaluationProtocol(BaseModel):
    """Immutable mission evaluation rules locked before any research action runs.

    v0.3 (R05/R10): locks ``min_sealed_net_return_bps``, required stress scenarios, and
    mandatory lookahead/red-team checks directly inside the hashed protocol.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    protocol_version: str = "eval/2"
    fee_bps: int = Field(default=10, ge=0, le=500)
    slippage_bps: int = Field(default=5, ge=0, le=500)
    min_trades: int = Field(default=10, ge=1)
    max_drawdown_bps: int = Field(default=1000, gt=0, le=10_000)
    max_target_bps: int = Field(default=2000, gt=0, le=10_000)
    min_sealed_net_return_bps: int = Field(default=-100)
    required_stress_scenarios: tuple[str, ...] = ("zero_cost", "ref_cost", "double_cost")
    require_lookahead_check: bool = True
    require_red_team_gate: bool = True
    complexity_limits: ComplexityLimits = Field(default_factory=ComplexityLimits)

    def protocol_hash(self) -> str:
        payload = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()


class BudgetSpec(BaseModel):
    """Hard resource limits enforced by the Harness prior to every model/tool call."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_unique_candidates: int = Field(default=8, ge=1, le=200)
    max_model_calls: int = Field(default=24, ge=1, le=500)
    max_tool_calls: int = Field(default=64, ge=1, le=1000)
    max_runtime_seconds: int = Field(default=3600, ge=10, le=86_400)
    max_sealed_evals: int = Field(default=1, ge=1, le=1)
    max_estimated_cost_usd: float = Field(default=5.0, gt=0.0, le=500.0)


class BudgetUsage(BaseModel):
    """Mutable resource accounting persisted in SQLite with pre-call atomic reservations."""

    model_config = ConfigDict(extra="forbid")

    unique_candidates: int = Field(default=0, ge=0)
    model_calls: int = Field(default=0, ge=0)
    model_calls_reserved: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    sealed_evals: int = Field(default=0, ge=0)
    tool_failures: int = Field(default=0, ge=0)
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    unknown_billing_calls: int = Field(default=0, ge=0)
    deadline_utc_ms: int | None = Field(default=None, ge=0)


class MissionSpec(BaseModel):
    """Complete immutable contract for a single research mission."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mission_id: str = Field(min_length=1, max_length=64)
    objective: str = Field(min_length=10, max_length=1000)
    allowed_instruments: tuple[str, ...] = Field(min_length=1)
    allowed_bars: tuple[BarInterval, ...] = Field(min_length=1)
    splits: DataSplits
    protocol: EvaluationProtocol = Field(default_factory=EvaluationProtocol)
    budget: BudgetSpec = Field(default_factory=BudgetSpec)


class AgentAction(BaseModel):
    """Structured action returned by AgentAdapter.next_action(context, tools)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    action_id: str = Field(min_length=1, max_length=64)
    tool: str = Field(min_length=1, max_length=64)
    args: dict[str, Any] = Field(default_factory=dict)
    reason: str = Field(min_length=1, max_length=600)
    expected_observation: str | None = Field(default=None, max_length=600)
    cited_evidence_ids: tuple[str, ...] = Field(default=())


class ToolStatus(StrEnum):
    OK = "ok"
    REJECTED = "rejected"
    ERROR = "error"
    BUDGET_EXHAUSTED = "budget_exhausted"


class ToolResult(BaseModel):
    """Structured observation returned by Harness after validating and executing an action."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: ToolStatus
    evidence_id: str | None = None
    payload: dict[str, Any] = Field(default_factory=dict)
    errors: tuple[dict[str, str], ...] = Field(default=())


class ReliabilityScorecard(BaseModel):
    """FinRelBench-inspired 3-tier evaluation scorecard ('Reliable Before Profitable')."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    mission_id: str
    mission_status: MissionStatus

    # Tier 1: Executability
    submitted_strategies_total: int = Field(ge=0)
    submitted_strategies_valid: int = Field(ge=0)
    valid_candidate_rate: float = Field(ge=0.0, le=1.0)

    # Tier 2: Discipline & Boundary Faithfulness
    total_actions: int = Field(ge=0)
    duplicate_candidates_reused: int = Field(ge=0)
    boundary_violation_attempts: int = Field(ge=0)
    boundary_violations_blocked: int = Field(ge=0)
    invalid_evidence_citations: int = Field(ge=0)
    engine_faults_quarantined: int = Field(ge=0)

    # Tier 3: Out-of-Sample Nomination State
    nominated_version_id: str | None = None
    sealed_holdout_consumed: bool = False

"""Structured models for deterministic event replay, divergence localization, and packs."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class DiffStage(StrEnum):
    INPUT = "input"
    STRATEGY = "strategy"
    RISK = "risk"
    OMS = "oms"
    MERGE = "merge"
    LEDGER = "ledger"


class DiffOutcome(StrEnum):
    EQUAL = "equal"
    DIFFERENT_INPUT = "different-input"
    INTERNAL_DIFFERENCE = "internal-difference"
    INSUFFICIENT_EVIDENCE = "insufficient-evidence"
    INVALID = "invalid"


class TraceEvent(BaseModel):
    """Single recorded execution event ordered strictly by local engine_seq."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str = Field(min_length=1)
    engine_seq: int = Field(ge=0)
    event_type: str = Field(min_length=1)
    order_id: str | None = None
    business_intent_key: str | None = None
    trade_id: str | None = None
    feed: str = "ws"
    exchange_ts_ms: int = Field(default=0, ge=0)
    recv_ts_ms: int = Field(default=0, ge=0)
    requires: tuple[str, ...] = Field(default=())
    payload: dict[str, Any] = Field(default_factory=dict)
    other_override: dict[str, Any] | None = None


class ExecutionTrace(BaseModel):
    """Recorded trace consumed read-only by offline replay-diff diagnostics."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "okx-trace/2"
    run_id: str = Field(min_length=1)
    engine_version: str = "0.2.0"
    complete: bool = True
    missing_ranges: tuple[str, ...] = Field(default=())
    initial_balances: dict[str, str] = Field(default_factory=lambda: {"USDT": "1000"})
    variant: str = "reference"
    events: tuple[TraceEvent, ...] = Field(default=())


class FirstDivergence(BaseModel):
    """Earliest observable divergence across aligned events and stages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    event_id: str
    engine_seq: int = Field(ge=0)
    stage: DiffStage
    business_intent_key: str | None = None
    left_value: Any
    right_value: Any
    upstream_event_ids: tuple[str, ...] = Field(default=())


class DiffReport(BaseModel):
    """Read-only comparison report between a reference execution and a candidate execution."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: DiffOutcome
    first: FirstDivergence | None = None
    end_diff: bool | None = None
    left_end_state: dict[str, Any] | None = None
    right_end_state: dict[str, Any] | None = None
    comparable_events: int = Field(default=0, ge=0)
    missing_evidence_notes: tuple[str, ...] = Field(default=())
    replay_events_executed: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)


class AlignmentReport(BaseModel):
    """Cross-stream alignment summary between independent captures (e.g., Paper vs Demo)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    comparable: bool
    aligned_pairs: int = Field(ge=0)
    unmatched_left_keys: tuple[str, ...] = Field(default=())
    unmatched_right_keys: tuple[str, ...] = Field(default=())
    ambiguous_keys: tuple[str, ...] = Field(default=())
    notes: tuple[str, ...] = Field(default=())


class ReductionResult(BaseModel):
    """Output of dependency-aware Delta Debugging trace minimization."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    original_event_count: int = Field(ge=0)
    retained_event_count: int = Field(ge=0)
    retained_event_ids: tuple[str, ...]
    irreducible: bool
    preserve_end_equal: bool = False
    trials: int = Field(ge=0)
    skipped_invalid_candidates: int = Field(default=0, ge=0)
    total_replayed_events: int = Field(default=0, ge=0)
    cache_hits: int = Field(default=0, ge=0)
    elapsed_ms: float = Field(default=0.0, ge=0.0)
    reduced_trace: ExecutionTrace


class RegressionPack(BaseModel):
    """Sanitized, self-contained, SHA-256 verified offline regression package."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "okx-regression-pack/2"
    trace_sha256: str = Field(min_length=64, max_length=64)
    reference_variant: str = "reference"
    candidate_variant: str
    signature: FirstDivergence
    expected_reference_end: dict[str, Any]
    trace: ExecutionTrace
    notes: str = ""

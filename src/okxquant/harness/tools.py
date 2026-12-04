"""Centralized server-side tool registry with strict validation and MCP schema export."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class ToolScope(StrEnum):
    RESEARCH = "research"
    EVALUATOR = "evaluator"


class InspectDataArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    dataset_id: str = Field(min_length=1)
    instrument: str = Field(min_length=3)
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, gt=0)


class RecallExperimentsArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    query: str = Field(min_length=1, max_length=300)
    limit: int = Field(default=5, ge=1, le=20)


class GetEvidenceArgs(BaseModel):
    """Read-only tool allowing Agent or MCP client to fetch full authorized evidence (R07)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str = Field(min_length=1, max_length=80)


class SubmitStrategyArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    spec: dict[str, Any]


class RunBacktestArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version_id: str = Field(min_length=1)
    window: str = Field(pattern="^(dev|val)$")


class StressTestArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    experiment_id: str = Field(min_length=1)
    scenarios: tuple[str, ...] = Field(default=("zero_cost", "ref_cost", "double_cost"))


class RedTeamCheckArgs(BaseModel):
    """Pre-nomination adversarial screening on visible validation data (R10)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version_id: str = Field(min_length=1)


class DiagnoseDiffArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    left_run_id: str = Field(min_length=1)
    right_run_id: str = Field(min_length=1)
    suspected_issue: str = Field(min_length=3, max_length=300)


class CompareArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    version_ids: tuple[str, ...] = Field(min_length=1, max_length=10)


class FinishArgs(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    outcome: str = Field(pattern="^(nominate|no_candidate|insufficient_evidence)$")
    nominated_version_id: str | None = None
    rationale: str = Field(min_length=5, max_length=1000)


@dataclass(frozen=True)
class ToolDefinition:
    """Single source of truth for a Harness tool, reused across LLM loops and MCP servers."""

    name: str
    description: str
    input_model: type[BaseModel]
    scope: ToolScope = ToolScope.RESEARCH
    timeout_seconds: int = 30


class ToolRegistry:
    """Validates tool calls, rejects extra/unauthorized fields, and exports MCP tool specs."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolDefinition] = {}

    def register(self, definition: ToolDefinition) -> None:
        if definition.name in self._tools:
            raise ValueError(f"Tool already registered: {definition.name!r}")
        self._tools[definition.name] = definition

    def get(self, name: str) -> ToolDefinition | None:
        return self._tools.get(name)

    def list_tools(self, *, scope: ToolScope | None = None) -> list[ToolDefinition]:
        defs = list(self._tools.values())
        if scope is not None:
            defs = [d for d in defs if d.scope is scope]
        return sorted(defs, key=lambda d: d.name)

    def validate_call(
        self,
        *,
        tool_name: str,
        raw_args: dict[str, Any],
        caller_scope: ToolScope = ToolScope.RESEARCH,
    ) -> tuple[BaseModel | None, list[dict[str, str]]]:
        """Strictly validate tool existence, authorization scope, and Pydantic input schema."""
        definition = self._tools.get(tool_name)
        if definition is None:
            return None, [
                {
                    "path": "tool",
                    "code": "UNKNOWN_TOOL",
                    "message": f"Tool {tool_name!r} is not registered",
                }
            ]
        if definition.scope is not caller_scope:
            return None, [
                {
                    "path": "tool",
                    "code": "UNAUTHORIZED_SCOPE",
                    "message": (
                        f"Tool {tool_name!r} requires scope {definition.scope.value!r}, "
                        f"not {caller_scope.value!r}"
                    ),
                }
            ]
        try:
            validated = definition.input_model.model_validate(raw_args)
        except ValidationError as exc:
            errors = [
                {
                    "path": ".".join(str(loc) for loc in err["loc"]) or "args",
                    "code": str(err["type"]),
                    "message": str(err["msg"]),
                }
                for err in exc.errors()
            ]
            return None, errors
        return validated, []

    def export_mcp_tools(self, *, scope: ToolScope = ToolScope.RESEARCH) -> list[dict[str, Any]]:
        """Export standard Model Context Protocol (MCP) tool definitions."""
        return [
            {
                "name": definition.name,
                "description": definition.description,
                "inputSchema": definition.input_model.model_json_schema(),
            }
            for definition in self.list_tools(scope=scope)
        ]


def build_default_registry() -> ToolRegistry:
    """Create the default v0.3 Research Agent toolset."""
    registry = ToolRegistry()
    for definition in (
        ToolDefinition(
            name="inspect_data",
            description=(
                "Inspect coverage, gaps, and summary statistics for visible dev/val market data "
                "(server-clipped; sealed holdout is never readable)."
            ),
            input_model=InspectDataArgs,
        ),
        ToolDefinition(
            name="recall_experiments",
            description="Retrieve prior strategy versions, failure categories, and evidence IDs.",
            input_model=RecallExperimentsArgs,
        ),
        ToolDefinition(
            name="get_evidence",
            description=(
                "Read-only lookup returning full structured payload and validity status for a "
                "prior authorized evidence_id within the current mission."
            ),
            input_model=GetEvidenceArgs,
        ),
        ToolDefinition(
            name="submit_strategy",
            description=(
                "Validate, complexity-check, canonical-hash, and register a strategy/1 DSL "
                "candidate. Duplicate canonical rules reuse the existing version ID."
            ),
            input_model=SubmitStrategyArgs,
        ),
        ToolDefinition(
            name="run_backtest",
            description="Run deterministic backtest on a registered candidate inside dev or val.",
            input_model=RunBacktestArgs,
        ),
        ToolDefinition(
            name="stress_test",
            description="Run cost, slippage, and latency stress scenarios on an experiment.",
            input_model=StressTestArgs,
        ),
        ToolDefinition(
            name="red_team_check",
            description=(
                "Run pre-nomination adversarial stress & anti-lookahead checks on validation data."
            ),
            input_model=RedTeamCheckArgs,
        ),
        ToolDefinition(
            name="diagnose_diff",
            description=(
                "Read-only offline dual-run diff between left_run_id and right_run_id to separate "
                "execution/ledger faults from genuine strategy failure."
            ),
            input_model=DiagnoseDiffArgs,
        ),
        ToolDefinition(
            name="compare",
            description="Compare registered strategy versions and their recorded evidence.",
            input_model=CompareArgs,
        ),
        ToolDefinition(
            name="finish",
            description=(
                "Nominate one frozen candidate (requires valid dev, val, stress, and red-team "
                "evidence) or conclude mission with no_candidate / insufficient_evidence."
            ),
            input_model=FinishArgs,
        ),
    ):
        registry.register(definition)
    return registry

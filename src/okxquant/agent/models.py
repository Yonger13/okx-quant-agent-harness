"""Model routing configuration and immutable LLM invocation archival models."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ModelRole(StrEnum):
    REASONING = "reasoning"
    SUMMARIZER = "summarizer"


class ModelEndpointConfig(BaseModel):
    """Non-secret LLM endpoint config (API keys are resolved exclusively via env var)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    provider: str = Field(default="openai_compatible", min_length=1)
    base_url: str = Field(default="https://api.openai.com/v1", min_length=1)
    model_name: str = Field(min_length=1)
    api_key_env: str = Field(default="OPENAI_API_KEY", min_length=1)
    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1200, ge=64, le=16_384)
    timeout_seconds: float = Field(default=45.0, gt=0.0, le=300.0)
    input_cost_per_1k_usd: float = Field(default=0.002, ge=0.0)
    output_cost_per_1k_usd: float = Field(default=0.006, ge=0.0)


class ModelRoutingConfig(BaseModel):
    """Strong/light model routing: reasoning model for decisions, light model for summaries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reasoning: ModelEndpointConfig
    summarizer: ModelEndpointConfig | None = None
    summarize_history_threshold: int = Field(default=8, ge=2, le=100)


class LlmCallArchive(BaseModel):
    """Section 03 auditable LLM call record for exact replay and cost accounting."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    call_id: str = Field(min_length=1)
    mission_id: str = Field(min_length=1)
    role: ModelRole
    provider: str
    model_name: str
    prompt_template_hash: str
    sampling_params: dict[str, Any]
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: float = Field(default=0.0, ge=0.0)
    raw_response: str = ""
    parsed_action_id: str | None = None
    error: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())

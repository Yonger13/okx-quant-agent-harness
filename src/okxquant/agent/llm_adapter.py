"""OpenAI-compatible LLM adapter with model routing, JSON validation, and call archival."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Callable
from typing import Any

import httpx
from pydantic import ValidationError

from okxquant.agent.models import (
    LlmCallArchive,
    ModelEndpointConfig,
    ModelRole,
    ModelRoutingConfig,
)
from okxquant.harness.models import AgentAction

RESEARCH_SYSTEM_PROMPT = (
    "You are an autonomous quantitative strategy researcher operating inside a strict "
    "governed Harness. You MUST respond with a single valid JSON object matching:\n"
    '{"action_id":"...","tool":"<tool_name>","args":{...},"reason":"...",'
    '"expected_observation":"...","cited_evidence_ids":[...]}\n'
    "Rules:\n"
    "1. Only call registered tools with exact schema fields (extra fields are rejected).\n"
    "2. Never request sealed holdout ranges or fabricate evidence IDs.\n"
    "3. If accounting/ledger invariants fail or two runs diverge on identical input, "
    "call diagnose_diff BEFORE modifying strategy rules.\n"
    "4. Every strategy/1 proposal must obey complexity bounds and avoid negative lag.\n"
    "5. Returning no_candidate is a valid research conclusion when no candidate survives costs."
)


class LlmAdapterError(RuntimeError):
    """Raised when an LLM endpoint fails or produces unrecoverable malformed JSON."""


def build_research_system_prompt() -> tuple[str, str]:
    """Return (system_prompt, sha256_hash) so prompt template versions are archived."""
    digest = hashlib.sha256(RESEARCH_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
    return RESEARCH_SYSTEM_PROMPT, digest


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("LLM response JSON must be an object")
    return parsed


class OpenAICompatibleLlmAdapter:
    """Real LLM adapter supporting OpenAI/DeepSeek/Qwen/Gemini-compat/Ollama endpoints.

    Implements ``AgentAdapter.next_action(context, tools) -> AgentAction | None`` with:
    - Strong/light model routing (reasoning vs history compression)
    - Structured JSON repair retry (bounded)
    - Full call archival (model, prompt hash, sampling params, tokens, cost, latency)
    - Injectable ``httpx.BaseTransport`` for 100% offline deterministic contract testing
    """

    def __init__(
        self,
        routing: ModelRoutingConfig,
        *,
        transport: httpx.BaseTransport | None = None,
        api_key_override: str | None = None,
        max_parse_retries: int = 1,
        on_archive: Callable[[LlmCallArchive], None] | None = None,
    ) -> None:
        self._routing = routing
        self._transport = transport
        self._api_key_override = api_key_override
        self._max_parse_retries = max_parse_retries
        self._on_archive = on_archive
        self._archives: list[LlmCallArchive] = []
        self._step_counter = 0
        self._reserve_fn: Callable[[str], str | None] | None = None
        self._settle_fn: Callable[[str, int, int, float, str], None] | None = None

    def bind_budget_gate(
        self,
        *,
        reserve_fn: Callable[[str], str | None],
        settle_fn: Callable[[str, int, int, float, str], None],
    ) -> None:
        """Bind Harness atomic pre-request budget reservation to reasoning/summarizer/retries."""
        self._reserve_fn = reserve_fn
        self._settle_fn = settle_fn

    @property
    def archives(self) -> tuple[LlmCallArchive, ...]:
        return tuple(self._archives)

    @property
    def total_estimated_cost_usd(self) -> float:
        return sum(a.estimated_cost_usd for a in self._archives)

    def _resolve_api_key(self, cfg: ModelEndpointConfig) -> str:
        if self._api_key_override is not None:
            return self._api_key_override
        token = os.environ.get(cfg.api_key_env, "")
        if not token and "localhost" not in cfg.base_url and "127.0.0.1" not in cfg.base_url:
            raise LlmAdapterError(
                f"Missing API key in environment variable {cfg.api_key_env!r} "
                f"for provider {cfg.provider!r}"
            )
        return token

    def _invoke_chat(
        self,
        *,
        mission_id: str,
        role: ModelRole,
        cfg: ModelEndpointConfig,
        messages: list[dict[str, str]],
        prompt_hash: str,
    ) -> tuple[str, LlmCallArchive]:
        api_key = self._resolve_api_key(cfg)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        body: dict[str, Any] = {
            "model": cfg.model_name,
            "temperature": cfg.temperature,
            "max_tokens": cfg.max_tokens,
            "messages": messages,
        }
        sampling = {"temperature": cfg.temperature, "max_tokens": cfg.max_tokens}
        t0 = time.perf_counter()
        call_id = f"LLM-{uuid.uuid4().hex[:10]}"
        budget_req_id: str | None = None
        if self._reserve_fn is not None:
            budget_req_id = self._reserve_fn(role.value)
            if budget_req_id is None:
                raise LlmAdapterError("BUDGET_EXHAUSTED: model call quota reached before request")

        try:
            with httpx.Client(
                base_url=cfg.base_url,
                timeout=cfg.timeout_seconds,
                transport=self._transport,
            ) as client:
                resp = client.post("/chat/completions", headers=headers, json=body)
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if self._settle_fn is not None and budget_req_id is not None:
                st = "unknown" if isinstance(exc, httpx.TimeoutException) else "failed"
                self._settle_fn(budget_req_id, 0, 0, 0.0, st)
            record = LlmCallArchive(
                call_id=call_id,
                mission_id=mission_id,
                role=role,
                provider=cfg.provider,
                model_name=cfg.model_name,
                prompt_template_hash=prompt_hash,
                sampling_params=sampling,
                latency_ms=latency_ms,
                error=str(exc),
            )
            self._record_archive(record)
            raise LlmAdapterError(f"LLM HTTP request failed: {exc}") from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        choices = data.get("choices") or []
        content = ""
        if choices:
            content = str(choices[0].get("message", {}).get("content") or "")
        usage = data.get("usage") or {}
        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        est_cost = (
            (prompt_tokens / 1000.0) * cfg.input_cost_per_1k_usd
            + (completion_tokens / 1000.0) * cfg.output_cost_per_1k_usd
        )
        if self._settle_fn is not None and budget_req_id is not None:
            self._settle_fn(
                budget_req_id, prompt_tokens, completion_tokens, round(est_cost, 6), "settled"
            )
        record = LlmCallArchive(
            call_id=call_id,
            mission_id=mission_id,
            role=role,
            provider=cfg.provider,
            model_name=cfg.model_name,
            prompt_template_hash=prompt_hash,
            sampling_params=sampling,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            estimated_cost_usd=round(est_cost, 6),
            latency_ms=round(latency_ms, 2),
            raw_response=content,
        )
        self._record_archive(record)
        return content, record

    def _record_archive(self, record: LlmCallArchive) -> None:
        self._archives.append(record)
        if self._on_archive is not None:
            self._on_archive(record)

    def _maybe_compress_context(
        self, mission_id: str, context: dict[str, Any]
    ) -> dict[str, Any]:
        """Route long observation histories to the cheaper summarizer model when configured."""
        history = context.get("recent_observations")
        if (
            self._routing.summarizer is None
            or not isinstance(history, list)
            or len(history) < self._routing.summarize_history_threshold
        ):
            return context

        sum_prompt = (
            "Summarize prior quant research observations in <= 120 words, "
            "strictly preserving every evidence_id and numeric metric."
        )
        sum_hash = hashlib.sha256(sum_prompt.encode("utf-8")).hexdigest()
        content, _ = self._invoke_chat(
            mission_id=mission_id,
            role=ModelRole.SUMMARIZER,
            cfg=self._routing.summarizer,
            messages=[
                {"role": "system", "content": sum_prompt},
                {"role": "user", "content": json.dumps(history, ensure_ascii=False)},
            ],
            prompt_hash=sum_hash,
        )
        compressed = dict(context)
        compressed["history_summary"] = content
        compressed["recent_observations"] = history[-3:]
        return compressed

    def next_action(
        self,
        context: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> AgentAction | None:
        mission_id = str(context.get("mission_id", "unknown"))
        try:
            compact_ctx = self._maybe_compress_context(mission_id, context)
        except LlmAdapterError as exc:
            if "BUDGET_EXHAUSTED" in str(exc):
                return None
            raise
        sys_prompt, sys_hash = build_research_system_prompt()
        self._step_counter += 1

        messages: list[dict[str, str]] = [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": json.dumps(
                    {
                        "context": compact_ctx,
                        "available_tools": tools,
                    },
                    ensure_ascii=False,
                ),
            },
        ]

        last_err: Exception | None = None
        for attempt in range(self._max_parse_retries + 1):
            try:
                raw_content, record = self._invoke_chat(
                    mission_id=mission_id,
                    role=ModelRole.REASONING,
                    cfg=self._routing.reasoning,
                    messages=messages,
                    prompt_hash=sys_hash,
                )
            except LlmAdapterError as exc:
                if "BUDGET_EXHAUSTED" in str(exc):
                    return None
                raise
            try:
                parsed = _extract_json_object(raw_content)
                if "action_id" not in parsed or not parsed["action_id"]:
                    parsed["action_id"] = f"LLM-ACT-{self._step_counter:03d}"
                action = AgentAction.model_validate(parsed)
                # Update latest archive record with parsed_action_id
                self._archives[-1] = record.model_copy(
                    update={"parsed_action_id": action.action_id}
                )
                return action
            except (ValueError, ValidationError) as exc:
                last_err = exc
                if attempt < self._max_parse_retries:
                    messages.append({"role": "assistant", "content": raw_content})
                    messages.append(
                        {
                            "role": "user",
                            "content": (
                                f"Malformed action JSON ({exc}). Return ONLY a valid JSON "
                                "object with action_id, tool, args, and reason."
                            ),
                        }
                    )
                    continue
        raise LlmAdapterError(f"Failed to parse valid AgentAction after retries: {last_err}")

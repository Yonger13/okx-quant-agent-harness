"""Unit tests for LLM model routing/archival, behavioral dedup, alignment, and scheduler."""

from __future__ import annotations

import json
from decimal import Decimal

import httpx
import pytest

from okxquant.agent import (
    LlmAdapterError,
    ModelEndpointConfig,
    ModelRole,
    ModelRoutingConfig,
    OpenAICompatibleLlmAdapter,
)
from okxquant.compiler import compile_strategy_spec
from okxquant.domain import BarInterval
from okxquant.engine import BacktestConfig, BacktestEngine
from okxquant.market import default_btc_usdt_spec, generate_synthetic_candles
from okxquant.memory import (
    BranchScheduler,
    check_hypothesis_rule_alignment,
    compute_behavioral_similarity,
    extract_behavioral_fingerprint,
)
from okxquant.spec import StrategySpec
from okxquant.storage import SQLiteHarnessStore


def test_llm_adapter_routing_malformed_json_retry_and_sqlite_archival() -> None:
    calls_seen: list[str] = []

    def mock_llm(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        model = str(body["model"])
        calls_seen.append(model)
        if model == "light-summarizer":
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "Summary: EV-001 showed high turnover on V01."}}
                    ],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30},
                },
            )
        # First reasoning call returns malformed text; retry returns valid fenced JSON action
        reasoning_count = sum(1 for m in calls_seen if m == "strong-reasoner")
        if reasoning_count == 1:
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "NOT JSON AT ALL"}}],
                    "usage": {"prompt_tokens": 200, "completion_tokens": 10},
                },
            )
        action_json = json.dumps(
            {
                "action_id": "LLM-01",
                "tool": "inspect_data",
                "args": {"dataset_id": "ds1", "instrument": "BTC-USDT"},
                "reason": "Inspect visible dev/val bars first",
            }
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": f"```json\n{action_json}\n```"}}],
                "usage": {"prompt_tokens": 250, "completion_tokens": 60},
            },
        )

    store = SQLiteHarnessStore(":memory:")
    routing = ModelRoutingConfig(
        reasoning=ModelEndpointConfig(model_name="strong-reasoner"),
        summarizer=ModelEndpointConfig(model_name="light-summarizer"),
        summarize_history_threshold=3,
    )
    adapter = OpenAICompatibleLlmAdapter(
        routing,
        transport=httpx.MockTransport(mock_llm),
        api_key_override="test-key",
        on_archive=lambda rec: store.record_llm_call(
            call_id=rec.call_id,
            mission_id=rec.mission_id,
            role=rec.role.value,
            provider=rec.provider,
            model_name=rec.model_name,
            prompt_template_hash=rec.prompt_template_hash,
            payload_json=rec.model_dump_json(),
        ),
    )

    ctx = {
        "mission_id": "M_LLM",
        "recent_observations": [{"seq": 1}, {"seq": 2}, {"seq": 3}],
    }
    action = adapter.next_action(ctx, tools=[])
    assert action is not None
    assert action.tool == "inspect_data"
    assert calls_seen == ["light-summarizer", "strong-reasoner", "strong-reasoner"]
    assert len(adapter.archives) == 3
    assert adapter.archives[0].role is ModelRole.SUMMARIZER
    assert adapter.archives[-1].parsed_action_id == "LLM-01"
    assert adapter.total_estimated_cost_usd > 0.0
    assert len(store.list_llm_calls("M_LLM")) == 3
    store.close()

    # Missing API key for non-local endpoint raises LlmAdapterError cleanly
    no_key_adapter = OpenAICompatibleLlmAdapter(
        ModelRoutingConfig(
            reasoning=ModelEndpointConfig(
                model_name="strong-reasoner",
                api_key_env="NON_EXISTENT_KEY_VAR_XYZ",
            )
        )
    )
    with pytest.raises(LlmAdapterError, match="Missing API key"):
        no_key_adapter.next_action({"mission_id": "M_NO_KEY"}, tools=[])


def test_behavioral_dedup_hypothesis_alignment_and_branch_scheduler() -> None:
    candles = generate_synthetic_candles(bar=BarInterval.M15, count=140)
    instrument = default_btc_usdt_spec()
    engine = BacktestEngine()
    cfg = BacktestConfig(initial_quote=Decimal("1000"), fee_bps=10, slippage_bps=5)

    spec_a = StrategySpec.model_validate(
        {
            "schema": "strategy/1",
            "hypothesis": "10-bar breakout with volume confirmation.",
            "instrument": "BTC-USDT",
            "bar": "15m",
            "enter": [
                "and",
                ["gt", "close", ["lag", ["max", "high", 10], 1]],
                ["gt", "volume", ["lag", ["mean", "volume", 10], 1]],
            ],
            "exit": ["lt", "close", ["lag", ["mean", "close", 6], 1]],
            "target_bps": 1500,
            "cooldown_bars": 2,
            "execution_policy": {"limit_offset_bps": 120, "order_ttl_bars": 3},
        }
    )
    # Near-duplicate behavior: trivially wraps positive close in abs(close)
    spec_a_dup = spec_a.model_copy(
        update={
            "enter": [
                "and",
                ["gt", ["abs", "close"], ["lag", ["max", "high", 10], 1]],
                ["gt", "volume", ["lag", ["mean", "volume", 10], 1]],
            ],
            "change_reason": "Add cooldown buffer to cut turnover",
        }
    )
    bt_a = engine.run(
        strategy=compile_strategy_spec(spec_a),
        candles=candles,
        instrument=instrument,
        config=cfg,
        window_label="dev",
    )
    bt_dup = engine.run(
        strategy=compile_strategy_spec(spec_a_dup),
        candles=candles,
        instrument=instrument,
        config=cfg,
        window_label="dev",
    )
    fp_a = extract_behavioral_fingerprint("V01", bt_a)
    fp_dup = extract_behavioral_fingerprint("V02", bt_dup)
    sim = compute_behavioral_similarity(fp_a, fp_dup)
    assert sim.is_near_duplicate is True
    assert sim.combined_score >= 0.99

    # Refuses sealed holdout window for deduplication
    sealed_bt = bt_a.model_copy(update={"window_label": "sealed_holdout"})
    with pytest.raises(ValueError, match="sealed"):
        extract_behavioral_fingerprint("V01", sealed_bt)

    # Hypothesis-rule alignment catches claimed cooldown change when cooldown_bars untouched
    align = check_hypothesis_rule_alignment(spec_a, spec_a_dup)
    assert align.aligned is False
    assert any("cooldown" in w.lower() for w in align.warnings)

    # BranchScheduler detects 2 consecutive non-improving revisions and recommends family pivot
    scheduler = BranchScheduler(stagnation_limit=2)
    versions = [
        {"version_id": "V01", "parent_version_id": None},
        {"version_id": "V02", "parent_version_id": "V01"},
        {"version_id": "V03", "parent_version_id": "V02"},
    ]
    experiments = [
        {
            "version_id": "V01",
            "window": "val",
            "status": "ok",
            "metrics": {"net_return_bps": 120, "max_drawdown_bps": 40},
        },
        {
            "version_id": "V02",
            "window": "val",
            "status": "ok",
            "metrics": {"net_return_bps": 80, "max_drawdown_bps": 50},
        },
        {
            "version_id": "V03",
            "window": "val",
            "status": "ok",
            "metrics": {"net_return_bps": 60, "max_drawdown_bps": 60},
        },
    ]
    guidance = scheduler.analyze(versions, experiments)
    assert guidance.should_pivot_family is True
    assert "Pivot" in guidance.recommended_action

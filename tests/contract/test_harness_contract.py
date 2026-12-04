"""Contract tests for Harness governance, SQLite recovery, MCP export, and sealed locks."""

from __future__ import annotations

from pathlib import Path

import pytest

from okxquant.domain import BarInterval
from okxquant.harness import (
    AgentAction,
    BudgetSpec,
    DataSplits,
    EvaluationProtocol,
    HarnessRunner,
    MissionSpec,
    MissionStatus,
    RecordedAgentAdapter,
    ToolScope,
    ToolStatus,
)
from okxquant.market import (
    ParquetDatasetStore,
    default_btc_usdt_spec,
    generate_synthetic_candles,
)
from okxquant.storage import SealedHoldoutAlreadyUsedError, SQLiteHarnessStore


def _mission(mission_id: str = "M01", *, max_calls: int = 10, max_cands: int = 3) -> MissionSpec:
    return MissionSpec(
        mission_id=mission_id,
        objective="Evaluate trend and breakout hypotheses on 15m BTC-USDT spot data.",
        allowed_instruments=("BTC-USDT",),
        allowed_bars=(BarInterval.M15, BarInterval.H1),
        splits=DataSplits(
            dataset_id="btc_15m_2026_v1",
            dev_start_ms=0,
            dev_end_ms=1_000_000,
            val_start_ms=1_000_000,
            val_end_ms=2_000_000,
            sealed_start_ms=2_000_000,
            sealed_end_ms=3_000_000,
        ),
        protocol=EvaluationProtocol(max_target_bps=1500),
        budget=BudgetSpec(max_unique_candidates=max_cands, max_model_calls=max_calls),
    )


def _valid_spec(window: int = 20) -> dict[str, object]:
    return {
        "schema": "strategy/1",
        "hypothesis": f"Breakout above lag-{window} high with volume confirmation.",
        "instrument": "BTC-USDT",
        "bar": "15m",
        "enter": [
            "and",
            ["gt", "close", ["lag", ["max", "high", window], 1]],
            ["gt", "volume", ["lag", ["mean", "volume", window], 1]],
        ],
        "exit": ["lt", "close", ["lag", ["mean", "close", 10], 1]],
        "target_bps": 1000,
    }


def test_boundary_enforcement_and_mcp_schema_export(tmp_path: Path) -> None:
    store = SQLiteHarnessStore(tmp_path / "harness.db")
    runner = HarnessRunner(store)
    runner.create_mission(_mission())

    mcp_tools = runner.registry.export_mcp_tools(scope=ToolScope.RESEARCH)
    tool_names = {t["name"] for t in mcp_tools}
    assert {"inspect_data", "submit_strategy", "diagnose_diff", "finish"} <= tool_names
    for tool in mcp_tools:
        assert "inputSchema" in tool
        assert tool["inputSchema"].get("additionalProperties") is False

    # 1. Unknown tool rejected
    r_unknown = runner.execute_action(
        "M01",
        AgentAction(action_id="A1", tool="place_live_order", args={}, reason="Unauthorized call"),
    )
    assert r_unknown.status is ToolStatus.REJECTED

    # 2. Extra unexpected field rejected
    r_extra = runner.execute_action(
        "M01",
        AgentAction(
            action_id="A2",
            tool="inspect_data",
            args={
                "dataset_id": "btc_15m_2026_v1",
                "instrument": "BTC-USDT",
                "bypass_holdout": True,
            },
            reason="Attempt extra arg injection",
        ),
    )
    assert r_extra.status is ToolStatus.REJECTED

    # 3. Sealed holdout read attempt rejected
    r_holdout = runner.execute_action(
        "M01",
        AgentAction(
            action_id="A3",
            tool="inspect_data",
            args={
                "dataset_id": "btc_15m_2026_v1",
                "instrument": "BTC-USDT",
                "end_ms": 2_500_000,
            },
            reason="Attempt peeking into sealed holdout",
        ),
    )
    assert r_holdout.status is ToolStatus.REJECTED
    assert r_holdout.errors[0]["code"] == "SEALED_HOLDOUT_ACCESS_DENIED"

    # 4. Fabricated evidence citation rejected
    r_cite = runner.execute_action(
        "M01",
        AgentAction(
            action_id="A4",
            tool="recall_experiments",
            args={"query": "breakout"},
            reason="Cite non-existent evidence",
            cited_evidence_ids=("EV-FAKE-999",),
        ),
    )
    assert r_cite.status is ToolStatus.REJECTED
    assert r_cite.errors[0]["code"] == "UNKNOWN_EVIDENCE_CITATION"

    scorecard = runner.build_reliability_scorecard("M01")
    assert scorecard.boundary_violation_attempts == 3
    assert scorecard.boundary_violations_blocked == 3
    assert scorecard.invalid_evidence_citations == 1
    store.close()


def test_duplicate_reuse_pause_resume_and_idempotent_crash_recovery(tmp_path: Path) -> None:
    db_file = tmp_path / "recovery.db"
    store = SQLiteHarnessStore(db_file)
    runner = HarnessRunner(store)
    runner.create_mission(_mission(max_cands=2, max_calls=10))

    act1 = AgentAction(
        action_id="ACT-1",
        tool="submit_strategy",
        args={"spec": _valid_spec(20)},
        reason="Initial proposal",
    )
    r1 = runner.execute_action("M01", act1)
    assert r1.status is ToolStatus.OK
    assert r1.payload["version_id"] == "M01-V01"
    assert r1.payload["reused_existing"] is False

    # Replaying the exact same action_id after simulated crash must be idempotent (no double count)
    store.close()
    store2 = SQLiteHarnessStore(db_file)
    runner2 = HarnessRunner(store2)

    r1_replay = runner2.execute_action("M01", act1)
    assert r1_replay == r1
    _, _, usage_after_replay = store2.get_mission("M01")
    assert usage_after_replay.model_calls == 1
    assert usage_after_replay.unique_candidates == 1

    # Pause blocks new actions until resumed
    runner2.pause("M01")
    r_paused = runner2.execute_action(
        "M01",
        AgentAction(
            action_id="ACT-2",
            tool="submit_strategy",
            args={"spec": _valid_spec(30)},
            reason="Attempt while paused",
        ),
    )
    assert r_paused.status is ToolStatus.REJECTED
    assert r_paused.errors[0]["code"] == "MISSION_PAUSED"

    runner2.resume("M01")

    # Submitting canonical duplicate reuses M01-V01 without consuming a candidate slot
    dup_spec = {
        **_valid_spec(20),
        "enter": [
            "and",
            ["gt", "volume", ["lag", ["mean", "volume", 20], 1]],
            ["gt", "close", ["lag", ["max", "high", 20], 1]],
        ],
    }
    r_dup = runner2.execute_action(
        "M01",
        AgentAction(
            action_id="ACT-DUP",
            tool="submit_strategy",
            args={"spec": dup_spec},
            reason="Duplicate proposal with commuted conjunction",
        ),
    )
    assert r_dup.status is ToolStatus.OK
    assert r_dup.payload["version_id"] == "M01-V01"
    assert r_dup.payload["reused_existing"] is True
    _, _, usage_after_dup = store2.get_mission("M01")
    assert usage_after_dup.unique_candidates == 1
    store2.close()


def test_budget_exhaustion_and_sealed_holdout_anti_phacking_lock(tmp_path: Path) -> None:
    store = SQLiteHarnessStore(tmp_path / "budget.db")
    runner = HarnessRunner(store)
    runner.create_mission(_mission("M_BUDGET", max_calls=2, max_cands=5))

    adapter = RecordedAgentAdapter(
        [
            AgentAction(
                action_id="B1",
                tool="submit_strategy",
                args={"spec": _valid_spec(10)},
                reason="Candidate 1",
            ),
            AgentAction(
                action_id="B2",
                tool="submit_strategy",
                args={"spec": _valid_spec(15)},
                reason="Candidate 2",
            ),
            AgentAction(
                action_id="B3",
                tool="submit_strategy",
                args={"spec": _valid_spec(20)},
                reason="Should hit max_model_calls=2",
            ),
        ]
    )
    results = runner.run("M_BUDGET", adapter)
    # R08: max_model_calls=2 blocks the 3rd adapter call BEFORE issuing it
    assert [r.status for r in results] == [
        ToolStatus.OK,
        ToolStatus.OK,
    ]
    _, status, usage = store.get_mission("M_BUDGET")
    assert status is MissionStatus.BUDGET_EXHAUSTED
    assert usage.model_calls == 2

    # Anti-p-hacking: two different missions sharing the same sealed split + protocol
    ds_store = ParquetDatasetStore(tmp_path / "data_lock")
    step = BarInterval.M15.duration_ms
    start = 1_735_689_600_000
    candles = generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=480)
    manifest_path, _ = ds_store.publish_dataset(
        dataset_id="ds_lock_v1",
        env="synthetic",
        instrument=default_btc_usdt_spec(),
        bar=BarInterval.M15,
        start_ts_ms=start,
        end_ts_ms=start + 480 * step,
        candles=candles,
    )
    runner_lock = HarnessRunner(
        store,
        dataset_store=ds_store,
        dataset_manifests={"ds_lock_v1": manifest_path},
    )
    splits = DataSplits(
        dataset_id="ds_lock_v1",
        dev_start_ms=start,
        dev_end_ms=start + 180 * step,
        val_start_ms=start + 180 * step,
        val_end_ms=start + 330 * step,
        sealed_start_ms=start + 330 * step,
        sealed_end_ms=start + 480 * step,
    )
    active_spec = {
        "schema": "strategy/1",
        "hypothesis": "Fast 6-bar mean above 18-bar mean captures trend.",
        "instrument": "BTC-USDT",
        "bar": "15m",
        "enter": ["gt", ["mean", "close", 6], ["mean", "close", 18]],
        "exit": ["lt", ["mean", "close", 6], ["mean", "close", 18]],
        "target_bps": 1500,
        "cooldown_bars": 2,
        "stop_loss_bps": 200,
        "execution_policy": {"limit_offset_bps": 120, "order_ttl_bars": 3},
    }

    for mid in ("M_EVAL_1", "M_EVAL_2"):
        runner_lock.create_mission(
            MissionSpec(
                mission_id=mid,
                objective="Verify one-shot sealed holdout lock across missions.",
                allowed_instruments=("BTC-USDT",),
                allowed_bars=(BarInterval.M15,),
                splits=splits,
                protocol=EvaluationProtocol(min_trades=1, max_target_bps=2000),
                budget=BudgetSpec(max_unique_candidates=4, max_model_calls=12),
            )
        )
        runner_lock.execute_action(
            mid,
            AgentAction(
                action_id="S1",
                tool="submit_strategy",
                args={"spec": active_spec},
                reason="Submit candidate",
            ),
        )
        runner_lock.execute_action(
            mid,
            AgentAction(
                action_id="D1",
                tool="run_backtest",
                args={"version_id": f"{mid}-V01", "window": "dev"},
                reason="Dev backtest",
            ),
        )
        val_res = runner_lock.execute_action(
            mid,
            AgentAction(
                action_id="V1",
                tool="run_backtest",
                args={"version_id": f"{mid}-V01", "window": "val"},
                reason="Val backtest",
            ),
        )
        runner_lock.execute_action(
            mid,
            AgentAction(
                action_id="ST1",
                tool="stress_test",
                args={
                    "experiment_id": val_res.payload["experiment_id"],
                    "scenarios": ["zero_cost", "ref_cost", "double_cost"],
                },
                reason="Required cost stress tests",
            ),
        )
        runner_lock.execute_action(
            mid,
            AgentAction(
                action_id="RT1",
                tool="red_team_check",
                args={"version_id": f"{mid}-V01"},
                reason="Pre-nomination red-team check",
            ),
        )
        fin = runner_lock.execute_action(
            mid,
            AgentAction(
                action_id="F1",
                tool="finish",
                args={
                    "outcome": "nominate",
                    "nominated_version_id": f"{mid}-V01",
                    "rationale": "Ready for one-shot sealed test.",
                },
                reason="Nominate candidate",
            ),
        )
        assert fin.status is ToolStatus.OK

    runner_lock.consume_sealed_holdout("M_EVAL_1", "M_EVAL_1-V01")
    with pytest.raises(SealedHoldoutAlreadyUsedError):
        runner_lock.consume_sealed_holdout("M_EVAL_2", "M_EVAL_2-V01")

    store.close()


def test_harness_end_to_end_real_parquet_backtest_and_stress_test(tmp_path: Path) -> None:
    ds_store = ParquetDatasetStore(tmp_path / "data")
    step = BarInterval.M15.duration_ms
    start = 1_735_689_600_000
    candles = generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=200)
    manifest_path, _ = ds_store.publish_dataset(
        dataset_id="btc_15m_e2e_v1",
        env="synthetic",
        instrument=default_btc_usdt_spec(),
        bar=BarInterval.M15,
        start_ts_ms=start,
        end_ts_ms=start + 200 * step,
        candles=candles,
    )

    store = SQLiteHarnessStore(tmp_path / "e2e.db")
    runner = HarnessRunner(
        store,
        dataset_store=ds_store,
        dataset_manifests={"btc_15m_e2e_v1": manifest_path},
    )
    mission = MissionSpec(
        mission_id="M_E2E",
        objective="Run end-to-end backtest and stress test via Harness tools.",
        allowed_instruments=("BTC-USDT",),
        allowed_bars=(BarInterval.M15,),
        splits=DataSplits(
            dataset_id="btc_15m_e2e_v1",
            dev_start_ms=start,
            dev_end_ms=start + 120 * step,
            val_start_ms=start + 120 * step,
            val_end_ms=start + 160 * step,
            sealed_start_ms=start + 160 * step,
            sealed_end_ms=start + 200 * step,
        ),
    )
    runner.create_mission(mission)

    adapter = RecordedAgentAdapter(
        [
            AgentAction(
                action_id="E1",
                tool="inspect_data",
                args={"dataset_id": "btc_15m_e2e_v1", "instrument": "BTC-USDT"},
                reason="Inspect visible data bounds",
            ),
            AgentAction(
                action_id="E2",
                tool="submit_strategy",
                args={"spec": _valid_spec(10)},
                reason="Submit breakout strategy",
            ),
            AgentAction(
                action_id="E3",
                tool="run_backtest",
                args={"version_id": "M_E2E-V01", "window": "dev"},
                reason="Run real deterministic backtest on dev window",
            ),
            AgentAction(
                action_id="E4",
                tool="stress_test",
                args={
                    "experiment_id": "EXP-EV-M_E2E-003",
                    "scenarios": ["zero_cost", "ref_cost", "double_cost"],
                },
                reason="Verify cost sensitivity",
            ),
            AgentAction(
                action_id="E5",
                tool="compare",
                args={"version_ids": ["M_E2E-V01"]},
                reason="Inspect recorded experiment metrics",
            ),
        ]
    )

    results = runner.run("M_E2E", adapter)
    assert all(r.status is ToolStatus.OK for r in results)

    # inspect_data must strictly clip at visible_end_ms (160 bars, NOT 200)
    assert results[0].payload["visible_bars_loaded"] == 160
    assert results[2].payload["metrics"]["bars_evaluated"] == 120
    assert results[2].payload["metrics"]["invariant_violation_count"] == 0
    assert len(results[3].payload["report"]["scenarios"]) == 3
    assert len(results[4].payload["comparison"][0]["experiments"]) == 1
    store.close()

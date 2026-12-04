"""Contract tests for sealed evaluator, release registry, MCP server, and FastAPI UI."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from okxquant.compiler import compile_strategy_spec
from okxquant.domain import BarInterval
from okxquant.evaluation import SealedHoldoutEvaluator, run_red_team_gate
from okxquant.harness import (
    AgentAction,
    BudgetSpec,
    DataSplits,
    EvaluationProtocol,
    HarnessRunner,
    MissionSpec,
    ToolStatus,
)
from okxquant.market import (
    ParquetDatasetStore,
    default_btc_usdt_spec,
    generate_synthetic_candles,
)
from okxquant.mcp import HarnessMcpServer
from okxquant.registry import ReleaseEnv, ReleaseIntegrityError, ReleaseRegistry
from okxquant.spec import StrategySpec
from okxquant.storage import SealedHoldoutAlreadyUsedError, SQLiteHarnessStore
from okxquant.ui import create_app


def _breakout_spec() -> dict[str, object]:
    return {
        "schema": "strategy/1",
        "hypothesis": "10-bar breakout with volume confirmation <script>alert(1)</script>.",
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
        "execution_policy": {"limit_offset_bps": 150, "order_ttl_bars": 3},
    }


def test_sealed_evaluator_red_team_gate_and_release_promotion(tmp_path: Path) -> None:
    ds_store = ParquetDatasetStore(tmp_path / "data")
    step = BarInterval.M15.duration_ms
    start = 1_735_689_600_000
    candles = generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=480)
    manifest_path, manifest = ds_store.publish_dataset(
        dataset_id="btc_15m_eval_v1",
        env="synthetic",
        instrument=default_btc_usdt_spec(),
        bar=BarInterval.M15,
        start_ts_ms=start,
        end_ts_ms=start + 480 * step,
        candles=candles,
    )

    spec_obj = StrategySpec.model_validate(_breakout_spec())
    compiled = compile_strategy_spec(spec_obj)
    protocol = EvaluationProtocol(
        min_trades=1,
        max_target_bps=2000,
        max_drawdown_bps=2000,
        min_sealed_net_return_bps=-500,
    )

    # Pre-nomination red-team gate on validation slice
    redteam = run_red_team_gate(
        strategy=compiled,
        candles=candles[180:330],
        instrument=manifest.instrument,
        protocol=protocol,
    )
    assert redteam.lookahead_passed is True
    assert redteam.passed is True

    db_path = tmp_path / "eval.db"
    store = SQLiteHarnessStore(db_path)
    runner = HarnessRunner(
        store,
        dataset_store=ds_store,
        dataset_manifests={"btc_15m_eval_v1": manifest_path},
    )
    splits = DataSplits(
        dataset_id="btc_15m_eval_v1",
        dev_start_ms=start,
        dev_end_ms=start + 180 * step,
        val_start_ms=start + 180 * step,
        val_end_ms=start + 330 * step,
        sealed_start_ms=start + 330 * step,
        sealed_end_ms=start + 480 * step,
    )
    for mid in ("M_EVAL_A", "M_EVAL_B"):
        runner.create_mission(
            MissionSpec(
                mission_id=mid,
                objective="Test independent sealed evaluation and promotion gates.",
                allowed_instruments=("BTC-USDT",),
                allowed_bars=(BarInterval.M15,),
                splits=splits,
                protocol=protocol,
                budget=BudgetSpec(max_unique_candidates=4, max_model_calls=10),
            )
        )
        runner.execute_action(
            mid,
            AgentAction(
                action_id="S1",
                tool="submit_strategy",
                args={"spec": _breakout_spec()},
                reason="Submit candidate",
            ),
        )
        runner.execute_action(
            mid,
            AgentAction(
                action_id="BT-DEV",
                tool="run_backtest",
                args={"version_id": f"{mid}-V01", "window": "dev"},
                reason="Dev backtest required by R10",
            ),
        )
        val_res = runner.execute_action(
            mid,
            AgentAction(
                action_id="BT-VAL",
                tool="run_backtest",
                args={"version_id": f"{mid}-V01", "window": "val"},
                reason="Val backtest required by R10",
            ),
        )
        runner.execute_action(
            mid,
            AgentAction(
                action_id="ST-1",
                tool="stress_test",
                args={
                    "experiment_id": val_res.payload["experiment_id"],
                    "scenarios": ["zero_cost", "ref_cost", "double_cost"],
                },
                reason="Stress scenarios required by R10",
            ),
        )
        rt_res = runner.execute_action(
            mid,
            AgentAction(
                action_id="RT-1",
                tool="red_team_check",
                args={"version_id": f"{mid}-V01"},
                reason="Pre-nomination red team check required by R10",
            ),
        )
        assert rt_res.payload["passed"] is True
        fin_res = runner.execute_action(
            mid,
            AgentAction(
                action_id="F1",
                tool="finish",
                args={
                    "outcome": "nominate",
                    "nominated_version_id": f"{mid}-V01",
                    "rationale": "Ready for one-shot sealed holdout.",
                },
                reason="Nominate candidate",
            ),
        )
        assert fin_res.status is ToolStatus.OK

    evaluator = SealedHoldoutEvaluator(store, ds_store)
    cert = evaluator.evaluate_nominated(
        mission_id="M_EVAL_A",
        manifest_path=manifest_path,
    )
    assert cert.eligible_for_paper is True
    assert cert.verdict == "PAPER_ELIGIBLE"

    # Cross-mission second attempt on identical sealed interval must fail
    with pytest.raises(SealedHoldoutAlreadyUsedError):
        evaluator.evaluate_nominated(mission_id="M_EVAL_B", manifest_path=manifest_path)

    # Freeze PAPER release & test tamper detection + DEMO promotion guards
    registry = ReleaseRegistry(tmp_path / "releases")
    paper_path, paper_rel = registry.freeze_for_paper(spec=spec_obj, certificate=cert)
    loaded_rel, loaded_strat = registry.load_and_verify(paper_path, required_env=ReleaseEnv.PAPER)
    assert loaded_rel.package_sha256 == paper_rel.package_sha256
    assert loaded_strat.version_id == "M_EVAL_A-V01"

    with pytest.raises(ReleaseIntegrityError, match="user Demo auth"):
        registry.promote_to_demo(
            paper_rel,
            paper_soak_passed=True,
            reconcile_clean=True,
            user_demo_authorized=False,
        )

    demo_path, demo_rel = registry.promote_to_demo(
        paper_rel,
        paper_soak_passed=True,
        reconcile_clean=True,
        user_demo_authorized=True,
    )
    assert demo_rel.approved_env is ReleaseEnv.DEMO
    assert demo_rel.rollback_release_id == paper_rel.release_id

    # Tampering with release JSON must fail package_sha256 check
    tampered = json.loads(demo_path.read_text(encoding="utf-8"))
    tampered["spec"]["target_bps"] = 9999
    demo_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(ReleaseIntegrityError, match="package_sha256"):
        registry.load_and_verify(demo_path)

    store.close()


def test_mcp_server_and_readonly_fastapi_ui(tmp_path: Path) -> None:
    db_path = tmp_path / "mcp_ui.db"
    store = SQLiteHarnessStore(db_path)
    runner = HarnessRunner(store)
    runner.create_mission(
        MissionSpec(
            mission_id="M_MCP",
            objective="Verify MCP JSON-RPC tool boundary and FastAPI read-only workbench.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=DataSplits(
                dataset_id="ds_mcp",
                dev_start_ms=0,
                dev_end_ms=1000,
                val_start_ms=1000,
                val_end_ms=2000,
                sealed_start_ms=2000,
                sealed_end_ms=3000,
            ),
        )
    )

    mcp = HarnessMcpServer(runner, mission_id="M_MCP")
    init_resp = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "okx-quant-agent-harness"

    list_resp = mcp.handle_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert {"inspect_data", "submit_strategy", "diagnose_diff", "finish"} <= names

    # Valid submit_strategy via MCP
    call_ok = mcp.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "submit_strategy", "arguments": {"spec": _breakout_spec()}},
        }
    )
    assert call_ok is not None
    assert call_ok["result"]["isError"] is False

    # Out-of-bounds sealed holdout read via MCP must be blocked by identical server rules
    call_blocked = mcp.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "inspect_data",
                "arguments": {"dataset_id": "ds_mcp", "instrument": "BTC-USDT", "end_ms": 2500},
            },
        }
    )
    assert call_blocked is not None
    assert call_blocked["result"]["isError"] is True
    assert "SEALED_HOLDOUT_ACCESS_DENIED" in call_blocked["result"]["content"][0]["text"]
    store.close()

    # Verify read-only FastAPI workbench & XSS escaping
    app = create_app(db_path)
    client = TestClient(app)
    assert client.get("/api/health").json()["read_only"] is True
    assert client.get("/").status_code == 200
    assert "M_MCP" in client.get("/").text

    mission_page = client.get("/missions/M_MCP")
    assert mission_page.status_code == 200
    assert "<script>alert(1)</script>" not in mission_page.text
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in mission_page.text

    card_resp = client.get("/api/missions/M_MCP/versions/M_MCP-V01")
    assert card_resp.status_code == 200
    assert card_resp.json()["version_id"] == "M_MCP-V01"
    assert client.get("/missions/M_MCP/versions/M_MCP-V01").status_code == 200
    assert client.get("/api/missions/DOES_NOT_EXIST").status_code == 404

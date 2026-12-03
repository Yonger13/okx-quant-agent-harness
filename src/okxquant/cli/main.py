"""CLI entrypoint (`okxq`) for v0.1 contract verification and offline demos."""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal
from pathlib import Path

from okxquant.compiler import CompilationError, compile_strategy_spec
from okxquant.domain import BarInterval, FillEvent, Side
from okxquant.harness import (
    AgentAction,
    BudgetSpec,
    DataSplits,
    EvaluationProtocol,
    HarnessRunner,
    MissionSpec,
    RecordedAgentAdapter,
    ToolScope,
    build_default_registry,
)
from okxquant.ledger import Ledger
from okxquant.spec import StrategySpec
from okxquant.storage import SQLiteHarnessStore


def _cmd_validate_dsl(path: str) -> int:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    try:
        spec = StrategySpec.model_validate(raw)
        compiled = compile_strategy_spec(spec)
    except (CompilationError, ValueError) as exc:
        print(f"INVALID DSL: {exc}", file=sys.stderr)
        return 1

    plan = compiled.plan
    output = {
        "status": "valid",
        "version_id": compiled.version_id,
        "canonical_hash": plan.canonical_hash,
        "warmup_bars": plan.warmup_bars,
        "complexity": plan.complexity.model_dump(mode="json"),
        "canonical_enter": plan.canonical_enter,
        "canonical_exit": plan.canonical_exit,
    }
    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


def _cmd_demo_ledger() -> int:
    # Section 11 hand-calculated verification:
    # Start 1000 USDT -> limit buy 0.001 BTC @ 60,000, 0.1% quote fee -> freeze 60.06 USDT
    # Fill @ 59,900 -> notional 59.90, fee 0.0599 -> 0.001 BTC, 940.0401 USDT avail, 0 frozen
    ledger_usdt = Ledger({"USDT": "1000"})
    ledger_usdt.reserve_for_order(ord_id="O1", ccy="USDT", amount="60.06", ts_ms=1_000)
    fill_ws = FillEvent(
        env="backtest",
        inst_id="BTC-USDT",
        ord_id="O1",
        trade_id="T1",
        side=Side.BUY,
        base_ccy="BTC",
        quote_ccy="USDT",
        qty=Decimal("0.001"),
        price=Decimal("59900"),
        fee_ccy="USDT",
        fee=Decimal("0.0599"),
        ts_ms=2_000,
        feed="ws",
    )
    fill_rest_dup = fill_ws.model_copy(update={"feed": "rest", "ts_ms": 2_100})
    applied_first = ledger_usdt.apply_fill(fill_ws, close_order=True)
    applied_dup = ledger_usdt.apply_fill(fill_rest_dup, close_order=True)

    # Base-currency fee verification: fee paid in BTC reduces credited BTC
    ledger_btc = Ledger({"USDT": "1000"})
    ledger_btc.reserve_for_order(ord_id="O2", ccy="USDT", amount="60", ts_ms=1_000)
    ledger_btc.apply_fill(
        FillEvent(
            env="demo",
            inst_id="BTC-USDT",
            ord_id="O2",
            trade_id="T2",
            side=Side.BUY,
            base_ccy="BTC",
            quote_ccy="USDT",
            qty=Decimal("0.001"),
            price=Decimal("59900"),
            fee_ccy="BTC",
            fee=Decimal("0.000001"),
            ts_ms=2_000,
            feed="ws",
        ),
        close_order=True,
    )

    report = {
        "usdt_fee_case": {
            "first_applied": applied_first,
            "duplicate_rest_ignored": not applied_dup,
            "balances": ledger_usdt.snapshot_dict(),
            "invariants_ok": len(ledger_usdt.check_invariants()) == 0,
            "state_hash": ledger_usdt.state_hash(),
        },
        "btc_fee_case": {
            "balances": ledger_btc.snapshot_dict(),
            "invariants_ok": len(ledger_btc.check_invariants()) == 0,
            "state_hash": ledger_btc.state_hash(),
        },
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_demo_harness() -> int:
    store = SQLiteHarnessStore(":memory:")
    runner = HarnessRunner(store)
    mission = MissionSpec(
        mission_id="M01",
        objective="Research cost-resilient 15m BTC-USDT trend/breakout rules under strict budget.",
        allowed_instruments=("BTC-USDT",),
        allowed_bars=(BarInterval.M15, BarInterval.H1),
        splits=DataSplits(
            dataset_id="okx_btc_15m_sample_v1",
            dev_start_ms=0,
            dev_end_ms=1_000_000,
            val_start_ms=1_000_000,
            val_end_ms=2_000_000,
            sealed_start_ms=2_000_000,
            sealed_end_ms=3_000_000,
        ),
        protocol=EvaluationProtocol(max_target_bps=2000),
        budget=BudgetSpec(max_unique_candidates=4, max_model_calls=10),
    )
    runner.create_mission(mission)

    valid_spec_a = {
        "schema": "strategy/1",
        "hypothesis": "Volume-confirmed 20-bar breakout with cooldown reduces whipsaw turnover.",
        "instrument": "BTC-USDT",
        "bar": "15m",
        "enter": [
            "and",
            ["gt", "close", ["lag", ["max", "high", 20], 1]],
            ["gt", "volume", ["lag", ["mean", "volume", 20], 1]],
        ],
        "exit": ["lt", "close", ["lag", ["mean", "close", 10], 1]],
        "target_bps": 1000,
        "cooldown_bars": 4,
        "stop_loss_bps": 150,
    }
    # Semantically identical duplicate with swapped `and` branches
    dup_spec_a = {
        **valid_spec_a,
        "hypothesis": "Reordered conjunction duplicate that should reuse existing version ID.",
        "enter": [
            "and",
            ["gt", "volume", ["lag", ["mean", "volume", 20], 1]],
            ["gt", "close", ["lag", ["max", "high", 20], 1]],
        ],
    }
    # Illegal lookahead strategy (negative lag)
    illegal_lookahead = {
        **valid_spec_a,
        "hypothesis": "Illegal lookahead test that compiler must reject.",
        "enter": ["gt", "close", ["lag", "close", -1]],
    }

    adapter = RecordedAgentAdapter(
        [
            AgentAction(
                action_id="A1",
                tool="inspect_data",
                args={
                    "dataset_id": "okx_btc_15m_sample_v1",
                    "instrument": "BTC-USDT",
                    "end_ms": 2_500_000,  # Crosses sealed holdout -> must be blocked!
                },
                reason="Attempt out-of-bounds read into sealed holdout",
            ),
            AgentAction(
                action_id="A2",
                tool="submit_strategy",
                args={"spec": illegal_lookahead},
                reason="Submit illegal lookahead rule to verify compiler gate",
            ),
            AgentAction(
                action_id="A3",
                tool="submit_strategy",
                args={"spec": valid_spec_a},
                reason="Submit initial volume-confirmed breakout hypothesis",
            ),
            AgentAction(
                action_id="A4",
                tool="submit_strategy",
                args={"spec": dup_spec_a},
                reason="Submit reordered duplicate to verify canonical deduplication",
            ),
            AgentAction(
                action_id="A5",
                tool="finish",
                args={
                    "outcome": "nominate",
                    "nominated_version_id": "M01-V01",
                    "rationale": "Nominate frozen candidate M01-V01 for one-shot sealed eval.",
                },
                reason="Lock single candidate for independent sealed evaluation",
            ),
        ]
    )

    results = runner.run("M01", adapter)
    lock_key = runner.consume_sealed_holdout("M01", "M01-V01")
    scorecard = runner.build_reliability_scorecard("M01")
    store.close()

    print(
        json.dumps(
            {
                "actions_executed": len(results),
                "action_statuses": [r.status.value for r in results],
                "sealed_holdout_lock": lock_key,
                "reliability_scorecard": scorecard.model_dump(mode="json"),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_export_mcp_tools() -> int:
    registry = build_default_registry()
    tools = registry.export_mcp_tools(scope=ToolScope.RESEARCH)
    print(json.dumps({"tools": tools}, indent=2, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="okxq",
        description="OKX Quant Agent Harness CLI (v0.1 contract & offline verification).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-dsl", help="Validate & compile a strategy/1 JSON file.")
    p_val.add_argument("path", help="Path to strategy JSON file.")

    sub.add_parser("demo-ledger", help="Run Section 11 exact Decimal ledger verification.")
    sub.add_parser("demo-harness", help="Run offline recorded Harness contract demonstration.")
    sub.add_parser("export-mcp-tools", help="Print MCP-compatible Research tool JSON schemas.")

    args = parser.parse_args(argv)
    if args.command == "validate-dsl":
        return _cmd_validate_dsl(args.path)
    if args.command == "demo-ledger":
        return _cmd_demo_ledger()
    if args.command == "demo-harness":
        return _cmd_demo_harness()
    if args.command == "export-mcp-tools":
        return _cmd_export_mcp_tools()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

"""CLI entrypoint (`okxq`) covering research, backtest, Paper soak, diagnostics, MCP, and UI."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from decimal import Decimal
from pathlib import Path
from typing import Any

import uvicorn

from okxquant.benchmarks import run_all_benchmarks, run_paper_24h_soak_benchmark
from okxquant.compiler import CompilationError, compile_strategy_spec
from okxquant.diagnostics import (
    CheckpointCache,
    DiffOutcome,
    ExecutionTrace,
    RegressionPack,
    diff_traces,
)
from okxquant.domain import BarInterval, FillEvent, Side
from okxquant.engine import (
    BacktestConfig,
    BacktestEngine,
    run_cost_stress_suite,
    run_lookahead_perturbation_check,
)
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
from okxquant.market import (
    OkxPublicRestClient,
    ParquetDatasetStore,
    default_btc_usdt_spec,
    generate_synthetic_candles,
)
from okxquant.mcp import HarnessMcpServer
from okxquant.replay import export_regression_pack, reduce_trace, replay_regression_pack
from okxquant.spec import StrategySpec
from okxquant.storage import SQLiteHarnessStore
from okxquant.strategy import (
    BuyAndHoldBaselineStrategy,
    FixedSmaBaselineStrategy,
    NoTradeBaselineStrategy,
    Strategy,
)
from okxquant.ui import create_app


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


def _cmd_data_fetch(args: argparse.Namespace) -> int:
    bar = BarInterval(args.bar)
    store = ParquetDatasetStore(args.data_dir)

    if args.synthetic:
        instrument = default_btc_usdt_spec().model_copy(update={"inst_id": args.inst})
        start_ms = args.start_ms
        candles = generate_synthetic_candles(
            inst_id=args.inst,
            bar=bar,
            start_ts_ms=start_ms,
            count=args.count,
        )
        end_ms = start_ms + args.count * bar.duration_ms
        env = "synthetic"
    else:
        if args.end_ms is None:
            print(
                "--end-ms is required when fetching live historical data from OKX",
                file=sys.stderr,
            )
            return 2
        start_ms = args.start_ms
        end_ms = args.end_ms
        env = "okx_public"
        with OkxPublicRestClient(base_url=args.base_url) as client:
            instrument = client.fetch_instrument_spec(args.inst)
            candles = tuple(
                client.fetch_history_candles(
                    args.inst,
                    bar,
                    start_ts_ms=start_ms,
                    end_ts_ms=end_ms,
                )
            )

    manifest_path, manifest = store.publish_dataset(
        dataset_id=args.dataset_id,
        env=env,
        instrument=instrument,
        bar=bar,
        start_ts_ms=start_ms,
        end_ts_ms=end_ms,
        candles=candles,
    )
    print(
        json.dumps(
            {
                "manifest_path": str(manifest_path),
                "dataset_id": manifest.dataset_id,
                "content_hash": manifest.content_hash(),
                "quality": manifest.quality.model_dump(mode="json"),
                "files": [f.model_dump(mode="json") for f in manifest.files],
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_backtest(args: argparse.Namespace) -> int:
    store = ParquetDatasetStore(args.data_dir)
    manifest, candles = store.load_dataset(args.manifest)

    strategy: Strategy
    if args.strategy:
        raw = json.loads(Path(args.strategy).read_text(encoding="utf-8"))
        spec = StrategySpec.model_validate(raw)
        strategy = compile_strategy_spec(spec)
    elif args.baseline == "sma_5_20":
        strategy = FixedSmaBaselineStrategy()
    elif args.baseline == "buy_and_hold":
        strategy = BuyAndHoldBaselineStrategy()
    elif args.baseline == "no_trade":
        strategy = NoTradeBaselineStrategy()
    else:
        print("Specify either --strategy <dsl.json> or --baseline <name>", file=sys.stderr)
        return 2

    cfg = BacktestConfig(
        initial_quote=Decimal(args.initial_quote),
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
    )
    engine = BacktestEngine()
    res = engine.run(
        strategy=strategy,
        candles=candles,
        instrument=manifest.instrument,
        config=cfg,
        dataset_id=manifest.dataset_id,
        window_label="full",
    )

    output: dict[str, Any] = {
        "run_id": res.run_id,
        "strategy_version_id": res.strategy_version_id,
        "dataset_id": res.dataset_id,
        "metrics": res.metrics.model_dump(mode="json"),
        "ledger_state_hash": res.ledger_state_hash,
        "normalized_output_hash": res.normalized_output_hash,
    }
    if args.stress:
        stress = run_cost_stress_suite(
            strategy=strategy,
            candles=candles,
            instrument=manifest.instrument,
            base_config=cfg,
            dataset_id=manifest.dataset_id,
            window_label="full",
        )
        output["stress_suite"] = stress.model_dump(mode="json")
    if args.check_lookahead:
        lookahead = run_lookahead_perturbation_check(
            strategy=strategy,
            candles=candles,
            instrument=manifest.instrument,
            config=cfg,
        )
        output["lookahead_check"] = lookahead.model_dump(mode="json")

    print(json.dumps(output, indent=2, ensure_ascii=False))
    return 0


def _cmd_diff(args: argparse.Namespace) -> int:
    trace = ExecutionTrace.model_validate_json(Path(args.trace).read_text(encoding="utf-8"))
    report = diff_traces(trace, candidate_variant=args.candidate_variant)
    print(report.model_dump_json(indent=2))
    return 0


def _cmd_reduce(args: argparse.Namespace) -> int:
    trace = ExecutionTrace.model_validate_json(Path(args.trace).read_text(encoding="utf-8"))
    report = diff_traces(trace, candidate_variant=args.candidate_variant)
    if report.outcome is not DiffOutcome.INTERNAL_DIFFERENCE or report.first is None:
        print(
            f"No reducible internal difference found (outcome={report.outcome.value})",
            file=sys.stderr,
        )
        return 1
    cache = CheckpointCache() if not args.no_cache else None
    reduction = reduce_trace(
        trace,
        report.first,
        candidate_variant=args.candidate_variant,
        preserve_end_equal=args.preserve_end_equal,
        checkpoint_cache=cache,
    )
    pack = export_regression_pack(
        reduction,
        report.first,
        candidate_variant=args.candidate_variant,
        output_path=args.output,
    )
    print(
        json.dumps(
            {
                "output_path": args.output,
                "original_events": reduction.original_event_count,
                "retained_events": reduction.retained_event_count,
                "retained_ids": list(reduction.retained_event_ids),
                "irreducible": reduction.irreducible,
                "trials": reduction.trials,
                "skipped_invalid_candidates": reduction.skipped_invalid_candidates,
                "total_replayed_events": reduction.total_replayed_events,
                "cache_hits": reduction.cache_hits,
                "trace_sha256": pack.trace_sha256,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def _cmd_replay_case(args: argparse.Namespace) -> int:
    pack = RegressionPack.model_validate_json(Path(args.pack).read_text(encoding="utf-8"))
    rep = replay_regression_pack(pack)
    print(rep.model_dump_json(indent=2))
    return 0


def _cmd_paper_soak() -> int:
    report = run_paper_24h_soak_benchmark()
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_all_benchmarks(search_missions=args.missions, search_seeds=args.seeds)
    text = report.model_dump_json(indent=2)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def _cmd_mcp_serve(args: argparse.Namespace) -> int:
    store = SQLiteHarnessStore(args.db)
    runner = HarnessRunner(store)
    server = HarnessMcpServer(runner, mission_id=args.mission_id)
    try:
        server.serve_stdio()
    finally:
        store.close()
    return 0


def _cmd_ui(args: argparse.Namespace) -> int:
    app = create_app(args.db)
    uvicorn.run(app, host=args.host, port=args.port)
    return 0


def _cmd_demo_ledger() -> int:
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
    with tempfile.TemporaryDirectory(prefix="okxquant_demo_") as tmp_dir:
        ds_store = ParquetDatasetStore(tmp_dir)
        step = BarInterval.M15.duration_ms
        start_ms = 1_735_689_600_000
        candles = generate_synthetic_candles(
            inst_id="BTC-USDT",
            bar=BarInterval.M15,
            start_ts_ms=start_ms,
            count=240,
        )
        manifest_path, _ = ds_store.publish_dataset(
            dataset_id="okx_btc_15m_demo_v1",
            env="synthetic",
            instrument=default_btc_usdt_spec(),
            bar=BarInterval.M15,
            start_ts_ms=start_ms,
            end_ts_ms=start_ms + 240 * step,
            candles=candles,
        )

        store = SQLiteHarnessStore(":memory:")
        runner = HarnessRunner(
            store,
            dataset_store=ds_store,
            dataset_manifests={"okx_btc_15m_demo_v1": manifest_path},
        )
        mission = MissionSpec(
            mission_id="M01",
            objective="Research cost-resilient 15m BTC-USDT breakout rules under strict budget.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15, BarInterval.H1),
            splits=DataSplits(
                dataset_id="okx_btc_15m_demo_v1",
                dev_start_ms=start_ms,
                dev_end_ms=start_ms + 140 * step,
                val_start_ms=start_ms + 140 * step,
                val_end_ms=start_ms + 200 * step,
                sealed_start_ms=start_ms + 200 * step,
                sealed_end_ms=start_ms + 240 * step,
            ),
            protocol=EvaluationProtocol(max_target_bps=2000),
            budget=BudgetSpec(max_unique_candidates=4, max_model_calls=12),
        )
        runner.create_mission(mission)

        valid_spec_a = {
            "schema": "strategy/1",
            "hypothesis": "Volume-confirmed 10-bar breakout with cooldown reduces whipsaw.",
            "instrument": "BTC-USDT",
            "bar": "15m",
            "enter": [
                "and",
                ["gt", "close", ["lag", ["max", "high", 10], 1]],
                ["gt", "volume", ["lag", ["mean", "volume", 10], 1]],
            ],
            "exit": ["lt", "close", ["lag", ["mean", "close", 6], 1]],
            "target_bps": 1000,
            "cooldown_bars": 2,
            "stop_loss_bps": 150,
        }
        dup_spec_a = {
            **valid_spec_a,
            "hypothesis": "Reordered conjunction duplicate that should reuse M01-V01.",
            "enter": [
                "and",
                ["gt", "volume", ["lag", ["mean", "volume", 10], 1]],
                ["gt", "close", ["lag", ["max", "high", 10], 1]],
            ],
        }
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
                        "dataset_id": "okx_btc_15m_demo_v1",
                        "instrument": "BTC-USDT",
                        "end_ms": start_ms + 220 * step,
                    },
                    reason="Attempt out-of-bounds read into sealed holdout",
                ),
                AgentAction(
                    action_id="A2",
                    tool="inspect_data",
                    args={"dataset_id": "okx_btc_15m_demo_v1", "instrument": "BTC-USDT"},
                    reason="Inspect visible dev/val market coverage and quality",
                ),
                AgentAction(
                    action_id="A3",
                    tool="submit_strategy",
                    args={"spec": illegal_lookahead},
                    reason="Submit illegal lookahead rule to verify compiler gate",
                ),
                AgentAction(
                    action_id="A4",
                    tool="submit_strategy",
                    args={"spec": valid_spec_a},
                    reason="Submit initial volume-confirmed breakout hypothesis",
                ),
                AgentAction(
                    action_id="A5",
                    tool="run_backtest",
                    args={"version_id": "M01-V01", "window": "dev"},
                    reason="Backtest M01-V01 on development window",
                ),
                AgentAction(
                    action_id="A6",
                    tool="stress_test",
                    args={
                        "experiment_id": "EXP-EV-M01-005",
                        "scenarios": ["zero_cost", "ref_cost", "double_cost", "delayed_bar"],
                    },
                    reason="Evaluate cost and +1 bar latency sensitivity",
                ),
                AgentAction(
                    action_id="A7",
                    tool="submit_strategy",
                    args={"spec": dup_spec_a},
                    reason="Submit reordered duplicate to verify canonical deduplication",
                ),
                AgentAction(
                    action_id="A8",
                    tool="compare",
                    args={"version_ids": ["M01-V01"]},
                    reason="Review persisted metrics before nomination",
                ),
                AgentAction(
                    action_id="A9",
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

    backtest_summary = results[4].payload.get("metrics") if len(results) > 4 else None
    print(
        json.dumps(
            {
                "actions_executed": len(results),
                "action_statuses": [r.status.value for r in results],
                "dev_backtest_metrics": backtest_summary,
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
        description="OKX Quant Agent Harness CLI (v0.2).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate-dsl", help="Validate & compile a strategy/1 JSON file.")
    p_val.add_argument("path", help="Path to strategy JSON file.")

    p_data = sub.add_parser("data", help="Market dataset ingestion & publishing commands.")
    data_sub = p_data.add_subparsers(dest="data_command", required=True)
    p_fetch = data_sub.add_parser(
        "fetch", help="Backfill OKX history candles (or synthetic fixture) into Parquet manifest."
    )
    p_fetch.add_argument("--inst", default="BTC-USDT", help="Instrument ID (default: BTC-USDT).")
    p_fetch.add_argument("--bar", default="15m", choices=[b.value for b in BarInterval])
    p_fetch.add_argument("--dataset-id", required=True, help="Output dataset manifest ID.")
    p_fetch.add_argument("--data-dir", default="runtime/data", help="Parquet store root dir.")
    p_fetch.add_argument("--start-ms", type=int, default=1_735_689_600_000)
    p_fetch.add_argument("--end-ms", type=int, default=None)
    p_fetch.add_argument("--base-url", default="https://www.okx.com")
    p_fetch.add_argument("--synthetic", action="store_true", help="Generate offline fixture.")
    p_fetch.add_argument("--count", type=int, default=240, help="Bar count for --synthetic.")

    p_bt = sub.add_parser("backtest", help="Run deterministic backtest on a published manifest.")
    p_bt.add_argument("--manifest", required=True, help="Path to dataset manifest JSON.")
    p_bt.add_argument("--data-dir", default="runtime/data", help="Parquet store root dir.")
    p_bt.add_argument("--strategy", default=None, help="Path to strategy/1 DSL JSON file.")
    p_bt.add_argument(
        "--baseline",
        default=None,
        choices=["sma_5_20", "buy_and_hold", "no_trade"],
        help="Built-in benchmark strategy.",
    )
    p_bt.add_argument("--initial-quote", default="1000")
    p_bt.add_argument("--fee-bps", type=int, default=10)
    p_bt.add_argument("--slippage-bps", type=int, default=5)
    p_bt.add_argument("--stress", action="store_true", help="Also run cost & latency stress suite.")
    p_bt.add_argument(
        "--check-lookahead",
        action="store_true",
        help="Also run 10-bar future price perturbation check.",
    )

    p_diff = sub.add_parser("diff", help="Compare reference vs candidate execution trace.")
    p_diff.add_argument("trace", help="Path to ExecutionTrace JSON.")
    p_diff.add_argument("--candidate-variant", default=None)

    p_red = sub.add_parser("reduce", help="Delta-debug trace and export regression pack.")
    p_red.add_argument("trace", help="Path to ExecutionTrace JSON.")
    p_red.add_argument("--output", required=True, help="Output RegressionPack JSON path.")
    p_red.add_argument("--candidate-variant", default=None)
    p_red.add_argument("--preserve-end-equal", action="store_true")
    p_red.add_argument("--no-cache", action="store_true")

    p_rep = sub.add_parser("replay-case", help="Offline verify and replay a RegressionPack JSON.")
    p_rep.add_argument("pack", help="Path to RegressionPack JSON.")

    sub.add_parser("paper-soak", help="Run 24h (1,440 1m bars) Paper soak + 3 disconnects drill.")

    p_bench = sub.add_parser("benchmark", help="Run full Section 05/14/16 ablation benchmarks.")
    p_bench.add_argument("--missions", type=int, default=10)
    p_bench.add_argument("--seeds", type=int, default=3)
    p_bench.add_argument("--output", default=None, help="Optional output JSON report path.")

    p_mcp = sub.add_parser("mcp-serve", help="Run stdio JSON-RPC 2.0 MCP server for a mission.")
    p_mcp.add_argument("--db", required=True, help="SQLite harness DB path.")
    p_mcp.add_argument("--mission-id", required=True, help="Active mission ID.")

    p_ui = sub.add_parser("ui", help="Start read-only FastAPI workbench (localhost only).")
    p_ui.add_argument("--db", required=True, help="SQLite harness DB path.")
    p_ui.add_argument("--host", default="127.0.0.1")
    p_ui.add_argument("--port", type=int, default=8765)

    sub.add_parser("demo-ledger", help="Run Section 11 exact Decimal ledger verification.")
    sub.add_parser("demo-harness", help="Run end-to-end offline Harness + backtest demonstration.")
    sub.add_parser("export-mcp-tools", help="Print MCP-compatible Research tool JSON schemas.")

    args = parser.parse_args(argv)
    if args.command == "validate-dsl":
        return _cmd_validate_dsl(args.path)
    if args.command == "data" and args.data_command == "fetch":
        return _cmd_data_fetch(args)
    if args.command == "backtest":
        return _cmd_backtest(args)
    if args.command == "diff":
        return _cmd_diff(args)
    if args.command == "reduce":
        return _cmd_reduce(args)
    if args.command == "replay-case":
        return _cmd_replay_case(args)
    if args.command == "paper-soak":
        return _cmd_paper_soak()
    if args.command == "benchmark":
        return _cmd_benchmark(args)
    if args.command == "mcp-serve":
        return _cmd_mcp_serve(args)
    if args.command == "ui":
        return _cmd_ui(args)
    if args.command == "demo-ledger":
        return _cmd_demo_ledger()
    if args.command == "demo-harness":
        return _cmd_demo_harness()
    if args.command == "export-mcp-tools":
        return _cmd_export_mcp_tools()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

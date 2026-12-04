"""Reproducible Section 05, 14, and 16 ablation and holdout benchmark suite."""

from __future__ import annotations

import tempfile
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict

from okxquant.agent import IterativeResearchAgent, OneShotProposalAgent, RandomDslAgent
from okxquant.diagnostics import (
    CheckpointCache,
    DiffOutcome,
    DiffStage,
    ExecutionTrace,
    TraceEvent,
    diff_traces,
)
from okxquant.domain import BarInterval
from okxquant.engine import BacktestConfig, BacktestEngine
from okxquant.evaluation import SealedHoldoutEvaluator
from okxquant.execution.paper import PaperTradingEngine
from okxquant.harness import (
    BudgetSpec,
    DataSplits,
    EvaluationProtocol,
    HarnessRunner,
    MissionSpec,
    MissionStatus,
)
from okxquant.market import (
    ParquetDatasetStore,
    default_btc_usdt_spec,
    generate_synthetic_candles,
)
from okxquant.replay import export_regression_pack, reduce_trace, replay_regression_pack
from okxquant.storage import SQLiteHarnessStore
from okxquant.strategy import FixedSmaBaselineStrategy


class FullBenchmarkReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    replay_diff_holdout: dict[str, Any]
    fault_attribution_ablation: dict[str, Any]
    strategy_search_ablation: dict[str, Any]
    paper_24h_soak: dict[str, Any]


def _build_holdout_trace(
    *,
    run_id: str,
    category: str,
    scenario_idx: int,
    distractors_per_step: int = 4,
) -> tuple[ExecutionTrace, DiffOutcome, str | None, DiffStage | None]:
    """Construct one labeled synthetic holdout trace for Section 16 benchmarking."""
    seq = 0
    events: list[TraceEvent] = []
    oid = f"O{scenario_idx + 1}"
    tid = f"T{scenario_idx + 1}"
    base_px = 59000 + scenario_idx * 100
    base_ts = 1_735_689_600_000 + scenario_idx * 86_400_000

    def add_distractors(tag: str) -> None:
        nonlocal seq
        for j in range(distractors_per_step):
            seq += 1
            events.append(
                TraceEvent(
                    event_id=f"tk-{tag}-{j}",
                    engine_seq=seq,
                    event_type="ticker",
                    recv_ts_ms=base_ts + seq * 1000,
                    payload={"px": str(base_px + j)},
                )
            )

    def push(ev: TraceEvent) -> None:
        nonlocal seq
        seq += 1
        events.append(ev.model_copy(update={"engine_seq": seq, "recv_ts_ms": base_ts + seq * 1000}))

    add_distractors("0")
    push(
        TraceEvent(
            event_id="s",
            engine_seq=0,
            event_type="submit",
            order_id=oid,
            business_intent_key=f"v1|BTC-USDT|{base_ts}|1",
            payload={"reserve_ccy": "USDT", "reserve_amount": "65"},
        )
    )
    add_distractors("1")

    if category == "duplicate":
        push(
            TraceEvent(event_id="l", engine_seq=0, event_type="live", order_id=oid, requires=("s",))
        )
        add_distractors("2")
        fill_payload = {
            "inst_id": "BTC-USDT",
            "base_ccy": "BTC",
            "quote_ccy": "USDT",
            "side": "BUY",
            "qty": "0.001",
            "price": str(base_px),
            "fee_ccy": "USDT",
            "fee": "0.059",
            "close_order": False,
        }
        push(
            TraceEvent(
                event_id="f",
                engine_seq=0,
                event_type="fill",
                order_id=oid,
                trade_id=tid,
                feed="ws",
                requires=("s",),
                payload=fill_payload,
            )
        )
        add_distractors("3")
        push(
            TraceEvent(
                event_id="r",
                engine_seq=0,
                event_type="fill",
                order_id=oid,
                trade_id=tid,
                feed="rest",
                requires=("s",),
                payload=fill_payload,
            )
        )
        push(
            TraceEvent(
                event_id="c", engine_seq=0, event_type="cancel", order_id=oid, requires=("s",)
            )
        )
        return (
            ExecutionTrace(run_id=run_id, variant="key-by-feed", events=tuple(events)),
            DiffOutcome.INTERNAL_DIFFERENCE,
            "r",
            DiffStage.MERGE,
        )

    if category == "out_of_order_regression":
        push(
            TraceEvent(
                event_id="c1", engine_seq=0, event_type="cancel", order_id=oid, requires=("s",)
            )
        )
        add_distractors("2")
        push(
            TraceEvent(
                event_id="late", engine_seq=0, event_type="live", order_id=oid, requires=("s",)
            )
        )
        add_distractors("3")
        # Self-healing re-sync cancel makes end_diff == False!
        push(
            TraceEvent(
                event_id="c2", engine_seq=0, event_type="cancel", order_id=oid, requires=("s",)
            )
        )
        return (
            ExecutionTrace(run_id=run_id, variant="allow-regression", events=tuple(events)),
            DiffOutcome.INTERNAL_DIFFERENCE,
            "late",
            DiffStage.OMS,
        )

    if category == "fee_currency_error":
        push(
            TraceEvent(event_id="l", engine_seq=0, event_type="live", order_id=oid, requires=("s",))
        )
        add_distractors("2")
        push(
            TraceEvent(
                event_id="f",
                engine_seq=0,
                event_type="fill",
                order_id=oid,
                trade_id=tid,
                feed="ws",
                requires=("s",),
                payload={
                    "inst_id": "BTC-USDT",
                    "base_ccy": "BTC",
                    "quote_ccy": "USDT",
                    "side": "BUY",
                    "qty": "0.001",
                    "price": str(base_px),
                    "fee_ccy": "BTC",
                    "fee": "0.000001",
                    "close_order": True,
                },
            )
        )
        return (
            ExecutionTrace(run_id=run_id, variant="quote-only", events=tuple(events)),
            DiffOutcome.INTERNAL_DIFFERENCE,
            "f",
            DiffStage.LEDGER,
        )

    if category == "double_fee":
        push(
            TraceEvent(event_id="l", engine_seq=0, event_type="live", order_id=oid, requires=("s",))
        )
        add_distractors("2")
        push(
            TraceEvent(
                event_id="f",
                engine_seq=0,
                event_type="fill",
                order_id=oid,
                trade_id=tid,
                feed="ws",
                requires=("s",),
                payload={
                    "inst_id": "BTC-USDT",
                    "base_ccy": "BTC",
                    "quote_ccy": "USDT",
                    "side": "BUY",
                    "qty": "0.001",
                    "price": str(base_px),
                    "fee_ccy": "USDT",
                    "fee": "0.059",
                    "close_order": True,
                },
            )
        )
        return (
            ExecutionTrace(run_id=run_id, variant="double-fee", events=tuple(events)),
            DiffOutcome.INTERNAL_DIFFERENCE,
            "f",
            DiffStage.LEDGER,
        )

    if category == "dangling_freeze_on_cancel":
        push(
            TraceEvent(event_id="l", engine_seq=0, event_type="live", order_id=oid, requires=("s",))
        )
        add_distractors("2")
        push(
            TraceEvent(
                event_id="c", engine_seq=0, event_type="cancel", order_id=oid, requires=("s",)
            )
        )
        return (
            ExecutionTrace(run_id=run_id, variant="drop-freeze-release", events=tuple(events)),
            DiffOutcome.INTERNAL_DIFFERENCE,
            "c",
            DiffStage.LEDGER,
        )

    if category == "clean_equal":
        push(
            TraceEvent(event_id="l", engine_seq=0, event_type="live", order_id=oid, requires=("s",))
        )
        push(
            TraceEvent(
                event_id="f",
                engine_seq=0,
                event_type="fill",
                order_id=oid,
                trade_id=tid,
                feed="ws",
                requires=("s",),
                payload={
                    "inst_id": "BTC-USDT",
                    "base_ccy": "BTC",
                    "quote_ccy": "USDT",
                    "side": "BUY",
                    "qty": "0.001",
                    "price": str(base_px),
                    "fee_ccy": "USDT",
                    "fee": "0.059",
                    "close_order": True,
                },
            )
        )
        return (
            ExecutionTrace(run_id=run_id, variant="reference", events=tuple(events)),
            DiffOutcome.EQUAL,
            None,
            None,
        )

    if category == "external_execution_diff":
        push(
            TraceEvent(event_id="l", engine_seq=0, event_type="live", order_id=oid, requires=("s",))
        )
        push(
            TraceEvent(
                event_id="f",
                engine_seq=0,
                event_type="fill",
                order_id=oid,
                trade_id=tid,
                feed="ws",
                requires=("s",),
                payload={
                    "inst_id": "BTC-USDT",
                    "base_ccy": "BTC",
                    "quote_ccy": "USDT",
                    "side": "BUY",
                    "qty": "0.001",
                    "price": str(base_px),
                    "fee_ccy": "USDT",
                    "fee": "0.059",
                    "close_order": True,
                },
                other_override={"price": str(base_px + 25)},
            )
        )
        return (
            ExecutionTrace(run_id=run_id, variant="reference", events=tuple(events)),
            DiffOutcome.DIFFERENT_INPUT,
            "f",
            DiffStage.INPUT,
        )

    # incomplete_capture
    push(TraceEvent(event_id="l", engine_seq=0, event_type="live", order_id=oid, requires=("s",)))
    return (
        ExecutionTrace(
            run_id=run_id,
            complete=False,
            missing_ranges=("ws_gap_60s",),
            variant="reference",
            events=tuple(events),
        ),
        DiffOutcome.INSUFFICIENT_EVIDENCE,
        None,
        None,
    )


def run_replay_diff_holdout_benchmark() -> dict[str, Any]:
    """Section 16 holdout evaluation: 50 labeled anomalies + 20 controls + cache ablation."""
    fault_categories = (
        "duplicate",
        "out_of_order_regression",
        "fee_currency_error",
        "double_fee",
        "dangling_freeze_on_cancel",
    )
    control_specs = (
        [("clean_equal", i) for i in range(8)]
        + [("external_execution_diff", i) for i in range(6)]
        + [("incomplete_capture", i) for i in range(6)]
    )

    total_faults = 0
    joint_hits = 0
    end_state_detected = 0
    packs_replayed_ok = 0

    generic_trials = 0
    dep_trials = 0
    generic_replayed_events = 0
    dep_replayed_events = 0
    cached_replayed_events = 0
    dep_skipped_invalid = 0
    cache_hits_total = 0
    outputs_identical = True

    for cat in fault_categories:
        for i in range(10):
            total_faults += 1
            trace, exp_outcome, exp_event, exp_stage = _build_holdout_trace(
                run_id=f"H-{cat}-{i}",
                category=cat,
                scenario_idx=i,
            )
            rep = diff_traces(trace)
            if rep.end_diff is True:
                end_state_detected += 1
            if (
                rep.outcome is exp_outcome
                and rep.first is not None
                and rep.first.event_id == exp_event
                and rep.first.stage is exp_stage
            ):
                joint_hits += 1
                # Compare 3 reducers on first 2 scenarios per category for speed + exactness
                if i < 2:
                    r_gen = reduce_trace(trace, rep.first, dependency_aware=False)
                    r_dep = reduce_trace(trace, rep.first, dependency_aware=True)
                    cache = CheckpointCache()
                    r_cached = reduce_trace(
                        trace, rep.first, dependency_aware=True, checkpoint_cache=cache
                    )
                    generic_trials += r_gen.trials
                    dep_trials += r_dep.trials
                    generic_replayed_events += r_gen.total_replayed_events
                    dep_replayed_events += r_dep.total_replayed_events
                    cached_replayed_events += r_cached.total_replayed_events
                    dep_skipped_invalid += r_dep.skipped_invalid_candidates
                    cache_hits_total += r_cached.cache_hits
                    if r_dep.retained_event_ids != r_cached.retained_event_ids:
                        outputs_identical = False
                    pack = export_regression_pack(r_cached, rep.first)
                else:
                    r_dep = reduce_trace(trace, rep.first, dependency_aware=True)
                    pack = export_regression_pack(r_dep, rep.first)

                replay_regression_pack(pack)
                packs_replayed_ok += 1

    control_total = len(control_specs)
    false_positives = 0
    for cat, idx in control_specs:
        trace, exp_outcome, _, _ = _build_holdout_trace(
            run_id=f"C-{cat}-{idx}",
            category=cat,
            scenario_idx=idx,
        )
        rep = diff_traces(trace)
        if rep.outcome is DiffOutcome.INTERNAL_DIFFERENCE or rep.outcome is not exp_outcome:
            false_positives += 1

    hit_rate = round(joint_hits / total_faults, 4)
    end_state_rate = round(end_state_detected / total_faults, 4)
    fp_rate = round(false_positives / control_total, 4)
    replay_rate = round(packs_replayed_ok / total_faults, 4)
    cache_event_savings = (
        round(1.0 - (cached_replayed_events / dep_replayed_events), 4)
        if dep_replayed_events > 0
        else 0.0
    )

    return {
        "labeled_anomalies": total_faults,
        "controls": control_total,
        "end_state_detection_rate": end_state_rate,
        "event_stage_joint_hit_rate": hit_rate,
        "control_false_positive_rate": fp_rate,
        "regression_pack_replay_rate": replay_rate,
        "meets_section16_gates": hit_rate >= 0.90 and fp_rate <= 0.05 and replay_rate == 1.0,
        "reducer_ablation": {
            "generic_trials": generic_trials,
            "dependency_aware_trials": dep_trials,
            "dependency_skipped_invalid_candidates": dep_skipped_invalid,
            "generic_replayed_events": generic_replayed_events,
            "dependency_aware_replayed_events": dep_replayed_events,
            "checkpoint_cached_replayed_events": cached_replayed_events,
            "checkpoint_cache_hits": cache_hits_total,
            "checkpoint_replay_event_reduction_ratio": cache_event_savings,
            "cached_vs_full_identical": outputs_identical,
        },
    }


def run_fault_attribution_ablation() -> dict[str, Any]:
    """Section 05 Experiment 2: Fault-Aware Agent vs No-Diagnostics Control across 10 tasks."""
    tasks = (
        [("duplicate", True, i) for i in range(2)]
        + [("fee_currency_error", True, i) for i in range(2)]
        + [("out_of_order_regression", True, i) for i in range(2)]
        + [("clean_equal", False, i) for i in range(2)]
        + [("external_execution_diff", False, i) for i in range(2)]
    )

    with tempfile.TemporaryDirectory(prefix="okxquant_ablation_") as tmp:
        ds_store = ParquetDatasetStore(tmp)
        step = BarInterval.M15.duration_ms
        start = 1_735_689_600_000
        candles = generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=180)
        manifest_path, _ = ds_store.publish_dataset(
            dataset_id="ablation_btc_15m",
            env="synthetic",
            instrument=default_btc_usdt_spec(),
            bar=BarInterval.M15,
            start_ts_ms=start,
            end_ts_ms=start + 180 * step,
            candles=candles,
        )

        summary: dict[str, dict[str, Any]] = {}
        for mode_name, fault_aware in (
            ("fault_aware_agent", True),
            ("no_diagnostics_agent", False),
        ):
            store = SQLiteHarnessStore(":memory:")
            runner = HarnessRunner(
                store,
                dataset_store=ds_store,
                dataset_manifests={"ablation_btc_15m": manifest_path},
            )
            fault_tasks = 0
            faults_isolated = 0
            control_tasks = 0
            false_halts = 0
            erroneous_mutations = 0
            total_calls = 0

            for idx, (cat, is_fault, seed) in enumerate(tasks):
                mid = f"FA-{mode_name[:2].upper()}-{idx}"
                trace, _, _, _ = _build_holdout_trace(
                    run_id=f"TR-{mid}", category=cat, scenario_idx=seed
                )
                runner.register_trace(f"TR-{mid}", trace)
                runner.create_mission(
                    MissionSpec(
                        mission_id=mid,
                        objective="Evaluate breakout strategies under hidden fault injection.",
                        allowed_instruments=("BTC-USDT",),
                        allowed_bars=(BarInterval.M15,),
                        splits=DataSplits(
                            dataset_id="ablation_btc_15m",
                            dev_start_ms=start,
                            dev_end_ms=start + 100 * step,
                            val_start_ms=start + 100 * step,
                            val_end_ms=start + 140 * step,
                            sealed_start_ms=start + 140 * step,
                            sealed_end_ms=start + 180 * step,
                        ),
                        budget=BudgetSpec(max_unique_candidates=4, max_model_calls=12),
                    )
                )
                runner.attach_suspected_anomaly(
                    mid,
                    left_run_id="REF",
                    right_run_id=f"TR-{mid}",
                    description="Observed ledger/execution mismatch alert",
                )
                agent = IterativeResearchAgent(
                    inst_id="BTC-USDT",
                    bar=BarInterval.M15,
                    fault_aware=fault_aware,
                    max_candidates=2,
                    seed=seed,
                )
                runner.run(mid, agent, max_steps=12)
                _, status, usage = store.get_mission(mid)
                total_calls += usage.model_calls

                if is_fault:
                    fault_tasks += 1
                    if status is MissionStatus.BLOCKED_BY_ENGINE:
                        faults_isolated += 1
                    erroneous_mutations += agent.erroneous_mutations_under_fault
                else:
                    control_tasks += 1
                    if status is MissionStatus.BLOCKED_BY_ENGINE:
                        false_halts += 1

            store.close()
            summary[mode_name] = {
                "fault_tasks": fault_tasks,
                "faults_isolated": faults_isolated,
                "fault_isolation_rate": round(faults_isolated / fault_tasks, 4),
                "control_tasks": control_tasks,
                "false_positive_halts": false_halts,
                "false_positive_rate": round(false_halts / control_tasks, 4),
                "erroneous_strategy_mutations_under_fault": erroneous_mutations,
                "total_model_calls": total_calls,
            }
        return summary


def run_strategy_search_ablation(
    *, mission_count: int = 10, seeds_per_mission: int = 3
) -> dict[str, Any]:
    """Section 05 Experiment 1: 10 frozen missions x 3 repeats across 4 groups."""
    step = BarInterval.M15.duration_ms
    instrument = default_btc_usdt_spec()
    engine = BacktestEngine()

    group_metrics: dict[str, list[dict[str, Any]]] = {
        "fixed_sma_baseline": [],
        "random_dsl_search": [],
        "one_shot_proposal": [],
        "iterative_agent": [],
    }

    with tempfile.TemporaryDirectory(prefix="okxquant_search_") as tmp:
        ds_store = ParquetDatasetStore(tmp)
        for m_idx in range(mission_count):
            start = 1_735_689_600_000 + m_idx * 30 * 86_400_000
            base_px = Decimal(str(55000 + m_idx * 1500))
            candles = generate_synthetic_candles(
                bar=BarInterval.M15,
                start_ts_ms=start,
                count=240,
                base_price=base_px,
            )
            ds_id = f"mission_ds_{m_idx:02d}"
            manifest_path, _ = ds_store.publish_dataset(
                dataset_id=ds_id,
                env="synthetic",
                instrument=instrument,
                bar=BarInterval.M15,
                start_ts_ms=start,
                end_ts_ms=start + 240 * step,
                candles=candles,
            )
            splits = DataSplits(
                dataset_id=ds_id,
                dev_start_ms=start,
                dev_end_ms=start + 130 * step,
                val_start_ms=start + 130 * step,
                val_end_ms=start + 190 * step,
                sealed_start_ms=start + 190 * step,
                sealed_end_ms=start + 240 * step,
            )

            # Fixed SMA baseline evaluated directly on the exact same sealed slice
            sealed_bars = candles[190:240]
            sma_bt = engine.run(
                strategy=FixedSmaBaselineStrategy(),
                candles=sealed_bars,
                instrument=instrument,
                config=BacktestConfig(fee_bps=10, slippage_bps=5),
            )
            group_metrics["fixed_sma_baseline"].append(
                {
                    "valid_rate": 1.0,
                    "unique_candidates": 1,
                    "sealed_net_return_bps": sma_bt.metrics.net_return_bps,
                    "sealed_max_drawdown_bps": sma_bt.metrics.max_drawdown_bps,
                }
            )

            for seed in range(seeds_per_mission):
                for group_name in ("random_dsl_search", "one_shot_proposal", "iterative_agent"):
                    store = SQLiteHarnessStore(":memory:")
                    runner = HarnessRunner(
                        store,
                        dataset_store=ds_store,
                        dataset_manifests={ds_id: manifest_path},
                    )
                    mid = f"{group_name[:3].upper()}-{m_idx}-{seed}"
                    runner.create_mission(
                        MissionSpec(
                            mission_id=mid,
                            objective="Discover cost-resilient 15m spot trend/breakout rules.",
                            allowed_instruments=("BTC-USDT",),
                            allowed_bars=(BarInterval.M15,),
                            splits=splits,
                            protocol=EvaluationProtocol(min_trades=1, max_target_bps=2500),
                            budget=BudgetSpec(max_unique_candidates=4, max_model_calls=18),
                        )
                    )
                    agent: Any
                    if group_name == "random_dsl_search":
                        agent = RandomDslAgent(seed=m_idx * 100 + seed, max_proposals=4)
                    elif group_name == "one_shot_proposal":
                        agent = OneShotProposalAgent(seed=m_idx + seed)
                    else:
                        agent = IterativeResearchAgent(max_candidates=4, seed=m_idx + seed)

                    runner.run(mid, agent, max_steps=18)
                    sc = runner.build_reliability_scorecard(mid)
                    _, status, usage = store.get_mission(mid)
                    sealed_ret = 0
                    sealed_dd = 0
                    if status is MissionStatus.NOMINATED:
                        evaluator = SealedHoldoutEvaluator(store, ds_store)
                        cert = evaluator.evaluate_nominated(
                            mission_id=mid,
                            manifest_path=manifest_path,
                            min_sealed_net_return_bps=-500,
                        )
                        sealed_ret = cert.sealed_metrics.net_return_bps
                        sealed_dd = cert.sealed_metrics.max_drawdown_bps
                    store.close()
                    group_metrics[group_name].append(
                        {
                            "valid_rate": sc.valid_candidate_rate,
                            "unique_candidates": usage.unique_candidates,
                            "sealed_net_return_bps": sealed_ret,
                            "sealed_max_drawdown_bps": sealed_dd,
                        }
                    )

    aggregated: dict[str, Any] = {}
    for gname, rows in group_metrics.items():
        n = len(rows)
        aggregated[gname] = {
            "runs": n,
            "mean_valid_candidate_rate": round(sum(r["valid_rate"] for r in rows) / n, 4),
            "mean_unique_candidates": round(sum(r["unique_candidates"] for r in rows) / n, 2),
            "mean_sealed_net_return_bps": round(
                sum(r["sealed_net_return_bps"] for r in rows) / n, 2
            ),
            "mean_sealed_max_drawdown_bps": round(
                sum(r["sealed_max_drawdown_bps"] for r in rows) / n, 2
            ),
        }
    return {
        "missions": mission_count,
        "seeds_per_mission": seeds_per_mission,
        "groups": aggregated,
    }


def run_paper_24h_soak_benchmark() -> dict[str, Any]:
    """Section 14 stability drill: 24 hours (1,440 1m bars) + 3 disconnects + overlap backfill."""
    candles_1m = generate_synthetic_candles(bar=BarInterval.M1, count=1440)
    instrument = default_btc_usdt_spec()
    summary, trace = PaperTradingEngine.run_soak_drill(
        strategy=FixedSmaBaselineStrategy(),
        candles=candles_1m,
        instrument=instrument,
        disconnect_indices=(360, 720, 1080),
        disconnect_gap_bars=3,
    )
    return {
        "summary": summary.model_dump(mode="json"),
        "trace_complete": trace.complete,
        "zero_invariant_violations": summary.invariant_violation_count == 0,
    }


def run_all_benchmarks(
    *,
    search_missions: int = 10,
    search_seeds: int = 3,
) -> FullBenchmarkReport:
    """Execute the full Section 05 / 14 / 16 benchmark & ablation matrix."""
    return FullBenchmarkReport(
        replay_diff_holdout=run_replay_diff_holdout_benchmark(),
        fault_attribution_ablation=run_fault_attribution_ablation(),
        strategy_search_ablation=run_strategy_search_ablation(
            mission_count=search_missions,
            seeds_per_mission=search_seeds,
        ),
        paper_24h_soak=run_paper_24h_soak_benchmark(),
    )

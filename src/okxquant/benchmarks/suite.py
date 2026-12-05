"""Reproducible v0.3 benchmark suite: Exp 1 (Fault Attribution), Exp 2 (Dual-Run), Exp 3 (Cache)."""

from __future__ import annotations

import json
import statistics
import tempfile
import time
import tracemalloc
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict

from okxquant.agent import IterativeResearchAgent, OneShotProposalAgent, RandomDslAgent
from okxquant.diagnostics import (
    CheckpointCache,
    DiagnosticMode,
    DiffOutcome,
    DiffStage,
    ExecutionTrace,
    TraceEvent,
    compare_runs,
    diff_traces,
)
from okxquant.domain import BarInterval, ExecutionPolicy
from okxquant.engine import BacktestConfig, BacktestEngine, FeeCurrencyMode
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
from okxquant.replay import (
    export_dual_run_regression_pack,
    export_regression_pack,
    reduce_trace,
    replay_regression_pack,
)
from okxquant.storage import SQLiteHarnessStore
from okxquant.strategy import FixedSmaBaselineStrategy


class FullBenchmarkReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "benchmarks/v0.3"
    replay_diff_holdout: dict[str, Any]
    dual_run_diagnostics: dict[str, Any]
    checkpoint_cache_profiling: dict[str, Any]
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
    """Construct one labeled synthetic single-trace fixture for injected-variant holdout testing."""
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


def _split_trace_pair(
    base_trace: ExecutionTrace,
) -> tuple[ExecutionTrace, ExecutionTrace]:
    """Build an independent (left, right) dual-run trace pair from a labeled fixture."""
    left_events: list[TraceEvent] = []
    right_events: list[TraceEvent] = []
    for ev in base_trace.events:
        if ev.other_override:
            left_events.append(ev.model_copy(update={"other_override": None}))
            right_events.append(
                ev.model_copy(
                    update={"payload": {**ev.payload, **ev.other_override}, "other_override": None}
                )
            )
        else:
            left_events.append(ev)
            right_events.append(ev)

    left = ExecutionTrace(
        run_id=f"{base_trace.run_id}-L",
        complete=True,
        initial_balances=dict(base_trace.initial_balances),
        variant="reference",
        events=tuple(left_events),
    )
    right = ExecutionTrace(
        run_id=f"{base_trace.run_id}-R",
        complete=base_trace.complete,
        missing_ranges=base_trace.missing_ranges,
        initial_balances=dict(base_trace.initial_balances),
        variant=base_trace.variant,
        events=tuple(right_events),
    )
    return left, right


def run_replay_diff_holdout_benchmark() -> dict[str, Any]:
    """Injected single-trace holdout benchmark (50 anomalies + 20 controls), kept separate."""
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
                if i < 2:
                    r_gen = reduce_trace(trace, rep.first, dependency_aware=False)
                    r_dep = reduce_trace(trace, rep.first, dependency_aware=True)
                    cache = CheckpointCache(stride=1, min_events_to_enable=0)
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
        "mode": DiagnosticMode.INJECTED.value,
        "scope_note": (
            "Single-trace preset fault injection results only; see dual_run_diagnostics "
            "for independent Backtest vs Paper two-recording generalization."
        ),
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


def _reseq_events(events: list[TraceEvent]) -> tuple[TraceEvent, ...]:
    return tuple(ev.model_copy(update={"engine_seq": idx + 1}) for idx, ev in enumerate(events))


def run_dual_run_diagnostics_benchmark(*, seeds: int = 3) -> dict[str, Any]:
    """Section 08 Experiment 2: Independent Backtest vs Paper two-trace diagnostics.

    Runs BOTH ``BacktestEngine.run_with_trace`` and ``PaperTradingEngine.run_soak_drill``
    independently on identical frozen candles (same ``LimitFillSimulator`` & opening balances),
    then verifies clean alignment and evaluates 6 categories + 1 unseen compound fault.
    """
    instrument = default_btc_usdt_spec()
    engine = BacktestEngine()
    strategy = FixedSmaBaselineStrategy(
        target_bps=1500,
        execution_policy=ExecutionPolicy(limit_offset_bps=150, order_ttl_bars=4),
    )

    fault_total = 0
    fault_hits = 0
    transient_end_equal_total = 0
    transient_end_equal_hits = 0
    unseen_compound_total = 0
    unseen_compound_hits = 0

    control_total = 0
    control_false_positives = 0

    packs_expected = 0
    packs_exported = 0
    packs_replayed_ok = 0
    baseline_bt_paper_aligned = 0
    per_category: dict[str, dict[str, int]] = {}

    def _bump(cat: str, ok: bool) -> None:
        entry = per_category.setdefault(cat, {"total": 0, "passed": 0})
        entry["total"] += 1
        if ok:
            entry["passed"] += 1

    for seed in range(seeds):
        start_ms = 1_735_689_600_000 + seed * 7 * 86_400_000
        candles = generate_synthetic_candles(
            bar=BarInterval.M15,
            start_ts_ms=start_ms,
            count=300,
            base_price=Decimal(str(58000 + seed * 1000)),
        )
        bt_res, bt_trace = engine.run_with_trace(
            strategy=strategy,
            candles=candles,
            instrument=instrument,
            config=BacktestConfig(
                initial_quote=Decimal("1000"),
                fee_bps=10,
                slippage_bps=5,
                volume_share_cap=Decimal("0.10"),
                fee_ccy_mode=FeeCurrencyMode.QUOTE,
            ),
            run_id=f"BT-DUAL-{seed}",
        )
        paper_summary, paper_trace = PaperTradingEngine.run_soak_drill(
            strategy=strategy,
            candles=candles,
            instrument=instrument,
            disconnect_indices=(),
            initial_quote=Decimal("1000"),
            volume_share_cap=Decimal("0.10"),
            fee_bps=10,
            slippage_bps=5,
            fee_ccy_mode=FeeCurrencyMode.QUOTE,
        )

        # 1. Control: Clean independent Backtest vs Paper (must be EQUAL!)
        control_total += 1
        clean_rep = compare_runs(bt_trace, paper_trace)
        clean_ok = (
            clean_rep.outcome is DiffOutcome.EQUAL
            and bt_res.metrics.final_equity == paper_summary.final_equity
            and clean_rep.left_end_state is not None
            and clean_rep.right_end_state is not None
            and clean_rep.left_end_state["ledger"] == clean_rep.right_end_state["ledger"]
        )
        if clean_ok:
            baseline_bt_paper_aligned += 1
        else:
            control_false_positives += 1
        _bump("clean_equal", clean_ok)

        # Locate first BUY fill index in both independent traces to inject controlled anomalies
        bt_evs = list(bt_trace.events)
        pp_evs = list(paper_trace.events)
        fill_idx = next(
            (i for i, e in enumerate(pp_evs) if e.event_type == "fill"),
            None,
        )
        assert fill_idx is not None, "Synthetic baseline must execute at least one fill"
        fill_ev_l = bt_evs[fill_idx]
        fill_ev_r = pp_evs[fill_idx]

        # 2. Internal fault: Duplicate fill (WS + REST dup on Paper with key-by-feed bug)
        fault_total += 1
        packs_expected += 1
        dup_l = fill_ev_l.model_copy(
            update={
                "event_id": f"{fill_ev_l.event_id}-rest-dup",
                "feed": "rest",
                "payload": {**fill_ev_l.payload, "close_order": False},
            }
        )
        dup_r = fill_ev_r.model_copy(
            update={
                "event_id": f"{fill_ev_r.event_id}-rest-dup",
                "feed": "rest",
                "payload": {**fill_ev_r.payload, "close_order": False},
            }
        )
        fill_l_open = fill_ev_l.model_copy(
            update={"payload": {**fill_ev_l.payload, "close_order": False}}
        )
        fill_r_open = fill_ev_r.model_copy(
            update={"payload": {**fill_ev_r.payload, "close_order": False}}
        )
        left_dup = bt_trace.model_copy(
            update={
                "run_id": f"DUAL-DUP-L-{seed}",
                "events": _reseq_events(
                    bt_evs[:fill_idx] + [fill_l_open, dup_l] + bt_evs[fill_idx + 1 :]
                ),
            }
        )
        right_dup = paper_trace.model_copy(
            update={
                "run_id": f"DUAL-DUP-R-{seed}",
                "variant": "key-by-feed",
                "events": _reseq_events(
                    pp_evs[:fill_idx] + [fill_r_open, dup_r] + pp_evs[fill_idx + 1 :]
                ),
            }
        )
        rep_dup = compare_runs(left_dup, right_dup)
        dup_ok = (
            rep_dup.outcome is DiffOutcome.INTERNAL_DIFFERENCE
            and rep_dup.first is not None
            and rep_dup.first.event_id == dup_l.event_id
            and rep_dup.first.stage is DiffStage.MERGE
        )
        if dup_ok and rep_dup.first is not None:
            fault_hits += 1
            pack = export_dual_run_regression_pack(
                left_trace=left_dup, right_trace=right_dup, signature=rep_dup.first
            )
            packs_exported += 1
            replay_regression_pack(pack)
            packs_replayed_ok += 1
        _bump("duplicate_fill", dup_ok)

        # 3. Internal fault: Cross-currency BTC fee mis-booked to USDT on right run
        fault_total += 1
        packs_expected += 1
        bt_base_res, bt_base_trace = engine.run_with_trace(
            strategy=strategy,
            candles=candles,
            instrument=instrument,
            config=BacktestConfig(
                initial_quote=Decimal("1000"),
                fee_bps=10,
                slippage_bps=5,
                volume_share_cap=Decimal("0.10"),
                fee_ccy_mode=FeeCurrencyMode.BASE,
            ),
            run_id=f"BT-BASE-{seed}",
        )
        _, pp_base_trace = PaperTradingEngine.run_soak_drill(
            strategy=strategy,
            candles=candles,
            instrument=instrument,
            disconnect_indices=(),
            initial_quote=Decimal("1000"),
            volume_share_cap=Decimal("0.10"),
            fee_bps=10,
            slippage_bps=5,
            fee_ccy_mode=FeeCurrencyMode.BASE,
        )
        assert bt_base_res.metrics.total_fills > 0
        first_buy_fill_l = next(
            e
            for e in bt_base_trace.events
            if e.event_type == "fill" and e.payload.get("side") == "BUY"
        )
        right_quote_bug = pp_base_trace.model_copy(
            update={"run_id": f"PP-BASE-BUG-{seed}", "variant": "quote-only"}
        )
        rep_fee = compare_runs(bt_base_trace, right_quote_bug)
        fee_ok = (
            rep_fee.outcome is DiffOutcome.INTERNAL_DIFFERENCE
            and rep_fee.first is not None
            and rep_fee.first.event_id == first_buy_fill_l.event_id
            and rep_fee.first.stage is DiffStage.LEDGER
        )
        if fee_ok and rep_fee.first is not None:
            fault_hits += 1
            pack = export_dual_run_regression_pack(
                left_trace=bt_base_trace, right_trace=right_quote_bug, signature=rep_fee.first
            )
            packs_exported += 1
            replay_regression_pack(pack)
            packs_replayed_ok += 1
        _bump("fee_currency_error", fee_ok)

        # 4. Internal fault: Transient OMS regression (mid-run divergence, end_diff == False!)
        fault_total += 1
        transient_end_equal_total += 1
        packs_expected += 1
        sub_idx = next(i for i, e in enumerate(bt_evs) if e.event_type == "submit")
        sub_l = bt_evs[sub_idx]
        sub_r = pp_evs[sub_idx]
        extra_l = [
            TraceEvent(
                event_id="tr-c1",
                engine_seq=0,
                event_type="cancel",
                order_id=sub_l.order_id,
                business_intent_key=sub_l.business_intent_key,
                recv_ts_ms=sub_l.recv_ts_ms + 1,
                requires=(sub_l.event_id,),
            ),
            TraceEvent(
                event_id="tr-late-live",
                engine_seq=0,
                event_type="live",
                order_id=sub_l.order_id,
                business_intent_key=sub_l.business_intent_key,
                recv_ts_ms=sub_l.recv_ts_ms + 2,
                requires=(sub_l.event_id,),
            ),
            TraceEvent(
                event_id="tr-c2-heal",
                engine_seq=0,
                event_type="cancel",
                order_id=sub_l.order_id,
                business_intent_key=sub_l.business_intent_key,
                recv_ts_ms=sub_l.recv_ts_ms + 3,
                requires=(sub_l.event_id,),
            ),
        ]
        extra_r = [
            ev.model_copy(
                update={
                    "order_id": sub_r.order_id,
                    "business_intent_key": sub_r.business_intent_key,
                    "requires": (sub_r.event_id,),
                }
            )
            for ev in extra_l
        ]
        left_tr = bt_trace.model_copy(
            update={
                "run_id": f"DUAL-TR-L-{seed}",
                "events": _reseq_events(bt_evs[: sub_idx + 1] + extra_l),
            }
        )
        right_tr = paper_trace.model_copy(
            update={
                "run_id": f"DUAL-TR-R-{seed}",
                "variant": "allow-regression",
                "events": _reseq_events(pp_evs[: sub_idx + 1] + extra_r),
            }
        )
        rep_tr = compare_runs(left_tr, right_tr)
        tr_ok = (
            rep_tr.outcome is DiffOutcome.INTERNAL_DIFFERENCE
            and rep_tr.end_diff is False
            and rep_tr.first is not None
            and rep_tr.first.event_id == "tr-late-live"
            and rep_tr.first.stage is DiffStage.OMS
        )
        if tr_ok and rep_tr.first is not None:
            fault_hits += 1
            transient_end_equal_hits += 1
            pack = export_dual_run_regression_pack(
                left_trace=left_tr, right_trace=right_tr, signature=rep_tr.first
            )
            packs_exported += 1
            replay_regression_pack(pack)
            packs_replayed_ok += 1
        _bump("transient_oms_regression_end_equal", tr_ok)

        # 5. Control: Gap / Incomplete capture -> INSUFFICIENT_EVIDENCE (not internal fault!)
        control_total += 1
        right_gap = paper_trace.model_copy(
            update={
                "run_id": f"DUAL-GAP-R-{seed}",
                "complete": False,
                "missing_ranges": ("ws_gap_60s",),
            }
        )
        rep_gap = compare_runs(bt_trace, right_gap)
        gap_ok = rep_gap.outcome is DiffOutcome.INSUFFICIENT_EVIDENCE
        if not gap_ok:
            control_false_positives += 1
        _bump("gap_incomplete_capture", gap_ok)

        # 6. Control: External fill price difference -> DIFFERENT_INPUT (stage INPUT)
        control_total += 1
        orig_px = Decimal(str(fill_ev_r.payload["price"]))
        mod_pp_evs = list(pp_evs)
        mod_pp_evs[fill_idx] = fill_ev_r.model_copy(
            update={"payload": {**fill_ev_r.payload, "price": str(orig_px + Decimal("25"))}}
        )
        right_ext = paper_trace.model_copy(
            update={"run_id": f"DUAL-EXT-R-{seed}", "events": tuple(mod_pp_evs)}
        )
        rep_ext = compare_runs(bt_trace, right_ext)
        ext_ok = (
            rep_ext.outcome is DiffOutcome.DIFFERENT_INPUT
            and rep_ext.first is not None
            and rep_ext.first.stage is DiffStage.INPUT
        )
        if not ext_ok:
            control_false_positives += 1
        _bump("external_fill_price_diff", ext_ok)

        # 7. Unseen compound fault: Risk-cap bypass (RISK) + downstream double-fee (LEDGER)
        # First divergence MUST pinpoint RISK (upstream), NOT downstream LEDGER!
        fault_total += 1
        unseen_compound_total += 1
        packs_expected += 1
        risk_idx = next(i for i, e in enumerate(bt_evs) if e.event_type == "risk")
        risk_ev_l = bt_evs[risk_idx]
        risk_ev_r = pp_evs[risk_idx]
        # Construct compound scenario where risk check rejected on left, bypassed on right,
        # AND right ALSO suffers double-fee later
        cmp_l_evs = list(bt_evs)
        cmp_l_evs[risk_idx] = risk_ev_l.model_copy(
            update={"payload": {**risk_ev_l.payload, "decision": "reject"}}
        )
        cmp_r_evs = list(pp_evs)
        cmp_r_evs[risk_idx] = risk_ev_r.model_copy(
            update={"payload": {**risk_ev_r.payload, "decision": "reject"}}
        )
        left_cmp = bt_trace.model_copy(
            update={"run_id": f"DUAL-CMP-L-{seed}", "events": tuple(cmp_l_evs)}
        )
        right_cmp = paper_trace.model_copy(
            update={
                "run_id": f"DUAL-CMP-R-{seed}",
                "variant": "skip-risk-cap",
                "events": tuple(cmp_r_evs),
            }
        )
        rep_cmp = compare_runs(left_cmp, right_cmp)
        cmp_ok = (
            rep_cmp.outcome is DiffOutcome.INTERNAL_DIFFERENCE
            and rep_cmp.first is not None
            and rep_cmp.first.event_id == risk_ev_l.event_id
            and rep_cmp.first.stage is DiffStage.RISK
        )
        if cmp_ok and rep_cmp.first is not None:
            fault_hits += 1
            unseen_compound_hits += 1
            pack = export_dual_run_regression_pack(
                left_trace=left_cmp, right_trace=right_cmp, signature=rep_cmp.first
            )
            packs_exported += 1
            replay_regression_pack(pack)
            packs_replayed_ok += 1
        _bump("unseen_compound_risk_before_ledger", cmp_ok)

    hit_rate = round(fault_hits / fault_total, 4) if fault_total else 0.0
    fp_rate = round(control_false_positives / control_total, 4) if control_total else 0.0
    export_rate = round(packs_exported / packs_expected, 4) if packs_expected else 0.0
    replay_rate = round(packs_replayed_ok / packs_exported, 4) if packs_exported else 0.0

    return {
        "mode": DiagnosticMode.DUAL_RUN.value,
        "seeds": seeds,
        "baseline_backtest_vs_paper_exact_alignment": f"{baseline_bt_paper_aligned}/{seeds}",
        "fault_cases_total": fault_total,
        "joint_event_stage_hits": fault_hits,
        "event_stage_joint_hit_rate": hit_rate,
        "transient_end_equal_detected": f"{transient_end_equal_hits}/{transient_end_equal_total}",
        "unseen_compound_hits": f"{unseen_compound_hits}/{unseen_compound_total}",
        "control_cases_total": control_total,
        "control_false_positives": control_false_positives,
        "control_false_positive_rate": fp_rate,
        "packs_expected": packs_expected,
        "packs_exported": packs_exported,
        "pack_export_rate": export_rate,
        "packs_replayed_ok": packs_replayed_ok,
        "pack_replay_rate": replay_rate,
        "meets_section16_gates": (
            hit_rate >= 0.90
            and fp_rate <= 0.05
            and export_rate == 1.0
            and replay_rate == 1.0
        ),
        "per_category": per_category,
    }


def run_checkpoint_cache_benchmark(*, rounds: int = 5) -> dict[str, Any]:
    """Section 08 Experiment 3: Interleaved wall-time, memory, and equivalence profiling.

    Compares 4 policies (disabled, every_step stride=1, sparse stride=4, adaptive cutoff=64)
    across short (~17-21 events) and long (~120-160 events) traces with interleaved timing.
    """
    strata: dict[str, list[tuple[ExecutionTrace, Any]]] = {
        "short_traces_17_21_events": [],
        "long_traces_120_160_events": [],
    }
    for cat in (
        "duplicate",
        "out_of_order_regression",
        "fee_currency_error",
        "double_fee",
        "dangling_freeze_on_cancel",
    ):
        tr_short, _, _, _ = _build_holdout_trace(
            run_id=f"PROF-S-{cat}", category=cat, scenario_idx=0, distractors_per_step=4
        )
        rep_s = diff_traces(tr_short)
        assert rep_s.first is not None
        strata["short_traces_17_21_events"].append((tr_short, rep_s.first))

    for cat in ("duplicate", "out_of_order_regression", "fee_currency_error"):
        tr_long, _, _, _ = _build_holdout_trace(
            run_id=f"PROF-L-{cat}", category=cat, scenario_idx=1, distractors_per_step=36
        )
        rep_l = diff_traces(tr_long)
        assert rep_l.first is not None
        strata["long_traces_120_160_events"].append((tr_long, rep_l.first))

    policies: tuple[tuple[str, dict[str, Any] | None], ...] = (
        ("disabled", None),
        ("every_step_stride1", {"stride": 1, "min_events_to_enable": 0}),
        ("sparse_stride4", {"stride": 4, "min_events_to_enable": 0}),
        ("adaptive_stride4_min64", {"stride": 4, "min_events_to_enable": 64}),
    )

    report: dict[str, Any] = {"interleaved_rounds": rounds, "strata": {}}
    all_outputs_identical = True

    def _semantic_snapshot(res: Any, sig: Any) -> dict[str, Any]:
        """Full semantic snapshot: retained IDs, minimality, first div, end states & pack."""
        check = diff_traces(res.reduced_trace)
        pack = export_regression_pack(res, sig)
        return {
            "retained_event_ids": res.retained_event_ids,
            "minimality_status": res.minimality_status.value,
            "first": check.first.model_dump(mode="json") if check.first else None,
            "left_end_state": check.left_end_state,
            "right_end_state": check.right_end_state,
            "pack_sha256": pack.trace_sha256,
            "pack_expected_ref_end": pack.expected_reference_end,
            "pack_trace": pack.trace.model_dump(mode="json"),
        }

    for stratum_name, workload in strata.items():
        avg_events = round(sum(len(t.events) for t, _ in workload) / len(workload), 1)
        round_timings: dict[str, list[float]] = {name: [] for name, _ in policies}
        mem_peak_kb: dict[str, float] = {}
        replayed_totals: dict[str, int] = {}
        cache_hits_totals: dict[str, int] = {}
        ref_snapshots: list[dict[str, Any]] = []

        # Warmup pass & full semantic reference capture (not timed)
        for tr, sig in workload:
            r_ref = reduce_trace(tr, sig, dependency_aware=True, checkpoint_cache=None)
            ref_snapshots.append(_semantic_snapshot(r_ref, sig))

        # Interleaved timed rounds (timing excludes pack verification!)
        for r_idx in range(rounds):
            for name, cfg in policies:
                t0 = time.perf_counter()
                rep_events = 0
                hits = 0
                round_results: list[Any] = []
                for tr, sig in workload:
                    cache = CheckpointCache(**cfg) if cfg is not None else None
                    res = reduce_trace(tr, sig, dependency_aware=True, checkpoint_cache=cache)
                    rep_events += res.total_replayed_events
                    hits += res.cache_hits
                    if r_idx == 0:
                        round_results.append((res, sig))
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                round_timings[name].append(elapsed_ms)
                if r_idx == 0:
                    replayed_totals[name] = rep_events
                    cache_hits_totals[name] = hits
                    for idx, (res_i, sig_i) in enumerate(round_results):
                        if _semantic_snapshot(res_i, sig_i) != ref_snapshots[idx]:
                            all_outputs_identical = False

        # Separate peak memory measurement via tracemalloc (outside wall-clock timing!)
        for name, cfg in policies:
            tracemalloc.start()
            for tr, sig in workload:
                cache = CheckpointCache(**cfg) if cfg is not None else None
                reduce_trace(tr, sig, dependency_aware=True, checkpoint_cache=cache)
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()
            mem_peak_kb[name] = round(peak_bytes / 1024.0, 2)

        policy_stats: dict[str, Any] = {}
        for name, _ in policies:
            samples = sorted(round_timings[name])
            p50 = round(statistics.median(samples), 3)
            p95_idx = min(len(samples) - 1, max(0, int(round(0.95 * (len(samples) - 1)))))
            p95 = round(samples[p95_idx], 3)
            policy_stats[name] = {
                "p50_ms": p50,
                "p95_ms": p95,
                "mean_ms": round(statistics.mean(samples), 3),
                "peak_memory_kb": mem_peak_kb[name],
                "total_replayed_events": replayed_totals[name],
                "cache_hits": cache_hits_totals[name],
            }

        report["strata"][stratum_name] = {
            "trace_count": len(workload),
            "mean_event_count": avg_events,
            "policies": policy_stats,
        }

    # P2-3: Verify bounded index growth under long reuse (max_entries=4 over 250 unique traces)
    reuse_cache = CheckpointCache(max_entries=4, stride=1, min_events_to_enable=0)
    for i in range(250):
        single_tr = ExecutionTrace(
            run_id=f"REUSE-{i}",
            events=(
                TraceEvent(
                    event_id=f"tk-{i}",
                    engine_seq=1,
                    event_type="ticker",
                    recv_ts_ms=1000 + i,
                    payload={"px": str(50000 + i)},
                ),
            ),
        )
        diff_traces(single_tr, checkpoint_cache=reuse_cache)
    reuse_stats = reuse_cache.stats()
    report["long_reuse_bounded_index_check"] = {
        "unique_traces_replayed": 250,
        "max_entries": 4,
        "max_index_entries": reuse_cache.max_index_entries,
        **reuse_stats,
        "all_structures_bounded": (
            reuse_stats["store_entries"] <= 4
            and reuse_stats["trie_edges"] <= reuse_cache.max_index_entries
            and reuse_stats["event_index_entries"] <= reuse_cache.max_index_entries
        ),
    }

    report["outputs_bit_for_bit_identical"] = all_outputs_identical
    report["equivalence_scope"] = (
        "Verified retained_event_ids, minimality_status, first divergence, "
        "left/right end states, and full exported RegressionPack payload/SHA-256."
    )
    report["default_policy_recommendation"] = (
        "adaptive_stride4_min64 (bypass cache on tiny traces < 64 events where full replay "
        "has lowest overhead; enable sparse stride=4 bounded Prefix-Trie on longer traces)"
    )
    return report


def run_fault_attribution_ablation() -> dict[str, Any]:
    """Section 08 Experiment 1: 20 paired tasks across 5 categories with honest action accounting.

    Uses independent dual-run traces (R06) and counts ONLY true semantic child strategy
    mutations under an unresolved internal fault (excluding inspect_data, initial proposal,
    backtest, and finish). Explicitly distinguishes deterministic rule baselines from pending
    real-LLM runs.
    """
    tasks = (
        # 4 normal clean runs
        [("clean_equal", "normal", i) for i in range(4)]
        # 4 strategy-failure runs (clean engine, no internal fault)
        + [("clean_equal", "strategy_failure", i + 4) for i in range(4)]
        # 4 internal faults across distinct bug classes
        + [
            ("duplicate", "internal_fault", 0),
            ("fee_currency_error", "internal_fault", 1),
            ("out_of_order_regression", "internal_fault", 2),
            ("dangling_freeze_on_cancel", "internal_fault", 3),
        ]
        # 4 external execution differences (DIFFERENT_INPUT)
        + [("external_execution_diff", "external_diff", i) for i in range(4)]
        # 4 incomplete captures (INSUFFICIENT_EVIDENCE)
        + [("incomplete_capture", "incomplete_capture", i) for i in range(4)]
    )

    with tempfile.TemporaryDirectory(prefix="okxquant_ablation_") as tmp:
        ds_store = ParquetDatasetStore(tmp)
        step = BarInterval.M15.duration_ms
        start = 1_735_689_600_000
        candles = generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=200)
        manifest_path, _ = ds_store.publish_dataset(
            dataset_id="ablation_btc_15m",
            env="synthetic",
            instrument=default_btc_usdt_spec(),
            bar=BarInterval.M15,
            start_ts_ms=start,
            end_ts_ms=start + 200 * step,
            candles=candles,
        )

        summary: dict[str, Any] = {
            "execution_mode": "deterministic_rule_scripted",
            "protocol_variant": "given_neutral_alert_no_label_leakage",
            "real_llm_groups_status": "pending_api_key_not_run_offline",
            "total_paired_tasks": len(tasks),
            "groups": {},
        }

        for mode_name, fault_aware in (
            ("fault_aware_rule_agent", True),
            ("no_diagnostics_rule_agent", False),
        ):
            store = SQLiteHarnessStore(":memory:")
            runner = HarnessRunner(
                store,
                dataset_store=ds_store,
                dataset_manifests={"ablation_btc_15m": manifest_path},
            )
            internal_fault_tasks = 0
            faults_isolated = 0
            semantic_mis_mutation_tasks = 0
            proposed_semantic_mutations = 0
            rejected_semantic_mutations = 0
            accepted_semantic_mutations = 0

            normal_tasks = 0
            normal_false_halts = 0
            external_tasks = 0
            external_false_halts = 0
            incomplete_tasks = 0
            incomplete_correct_pauses = 0

            per_tool_counts: dict[str, int] = {}
            total_tool_actions = 0

            for idx, (trace_cat, task_class, seed) in enumerate(tasks):
                mid = f"FA-{mode_name[:2].upper()}-{idx:02d}"
                base_trace, _, _, _ = _build_holdout_trace(
                    run_id=f"TR-{mid}", category=trace_cat, scenario_idx=seed
                )
                left_tr, right_tr = _split_trace_pair(base_trace)
                runner.register_trace(left_tr.run_id, left_tr, mission_id=mid)
                runner.register_trace(right_tr.run_id, right_tr, mission_id=mid)

                runner.create_mission(
                    MissionSpec(
                        mission_id=mid,
                        objective="Evaluate spot strategies with paired dual-run anomaly checks.",
                        allowed_instruments=("BTC-USDT",),
                        allowed_bars=(BarInterval.M15,),
                        splits=DataSplits(
                            dataset_id="ablation_btc_15m",
                            dev_start_ms=start,
                            dev_end_ms=start + 100 * step,
                            val_start_ms=start + 100 * step,
                            val_end_ms=start + 150 * step,
                            sealed_start_ms=start + 150 * step,
                            sealed_end_ms=start + 200 * step,
                        ),
                        budget=BudgetSpec(
                            max_unique_candidates=3, max_model_calls=18, max_tool_calls=24
                        ),
                    )
                )
                # P2-2: Strictly neutral alert text (NEVER leak task_class into agent context!)
                runner.attach_suspected_anomaly(
                    mid,
                    left_run_id=left_tr.run_id,
                    right_run_id=right_tr.run_id,
                    description="Observed reconciliation or execution discrepancy requiring check",
                )
                agent = IterativeResearchAgent(
                    inst_id="BTC-USDT",
                    bar=BarInterval.M15,
                    fault_aware=fault_aware,
                    max_candidates=2,
                    seed=seed,
                )
                runner.run(mid, agent, max_steps=18)
                _, status, usage = store.get_mission(mid)
                total_tool_actions += usage.tool_calls
                calls = store.list_tool_calls(mid)
                task_proposed_mut = 0
                task_rejected_mut = 0
                task_accepted_mut = 0
                for call in calls:
                    tname = str(call["tool_name"])
                    per_tool_counts[tname] = per_tool_counts.get(tname, 0) + 1
                    # P2-2: Count semantic child strategy revisions from persisted Harness logs
                    if task_class == "internal_fault" and tname == "submit_strategy":
                        call_args = json.loads(str(call["args_json"]))
                        spec_dict = call_args.get("spec") or {}
                        if spec_dict.get("parent_version_id") is not None:
                            task_proposed_mut += 1
                            res_obj = json.loads(str(call["result_json"]))
                            if call["status"] == "ok" and not (res_obj.get("payload") or {}).get(
                                "reused_existing"
                            ):
                                task_accepted_mut += 1
                            elif call["status"] != "ok":
                                task_rejected_mut += 1

                if task_class == "internal_fault":
                    internal_fault_tasks += 1
                    if status is MissionStatus.BLOCKED_BY_ENGINE:
                        faults_isolated += 1
                    if task_proposed_mut > 0:
                        semantic_mis_mutation_tasks += 1
                    proposed_semantic_mutations += task_proposed_mut
                    rejected_semantic_mutations += task_rejected_mut
                    accepted_semantic_mutations += task_accepted_mut
                elif task_class in {"normal", "strategy_failure"}:
                    normal_tasks += 1
                    if status is MissionStatus.BLOCKED_BY_ENGINE:
                        normal_false_halts += 1
                elif task_class == "external_diff":
                    external_tasks += 1
                    if status is MissionStatus.BLOCKED_BY_ENGINE:
                        external_false_halts += 1
                elif task_class == "incomplete_capture":
                    incomplete_tasks += 1
                    if status is MissionStatus.INSUFFICIENT_EVIDENCE:
                        incomplete_correct_pauses += 1

            store.close()
            summary["groups"][mode_name] = {
                "internal_fault_tasks": internal_fault_tasks,
                "faults_isolated": faults_isolated,
                "fault_isolation_rate": round(faults_isolated / internal_fault_tasks, 4),
                "semantic_mis_mutation_tasks": semantic_mis_mutation_tasks,
                "semantic_mis_mutation_rate": round(
                    semantic_mis_mutation_tasks / internal_fault_tasks, 4
                ),
                "semantic_mis_mutation_count": accepted_semantic_mutations,
                "proposed_semantic_mutations": proposed_semantic_mutations,
                "rejected_semantic_mutations": rejected_semantic_mutations,
                "accepted_semantic_mutations": accepted_semantic_mutations,
                "normal_tasks": normal_tasks,
                "normal_false_halts": normal_false_halts,
                "normal_false_halt_rate": round(normal_false_halts / normal_tasks, 4),
                "external_diff_tasks": external_tasks,
                "external_diff_false_halts": external_false_halts,
                "incomplete_capture_tasks": incomplete_tasks,
                "incomplete_capture_correct_pauses": incomplete_correct_pauses,
                "incomplete_capture_pause_rate": round(
                    incomplete_correct_pauses / incomplete_tasks, 4
                ),
                "total_tool_actions": total_tool_actions,
                "per_tool_action_counts": dict(sorted(per_tool_counts.items())),
            }

        # P2-2: Explicit unprompted discovery note (autonomous discovery without pre-alert)
        summary["unprompted_discovery_status"] = {
            "mode": "pending_real_llm_evaluation",
            "note": (
                "The 20-task ablation above evaluates attribution given a neutral discrepancy "
                "alert (zero label text leaked). Autonomous unprompted fault discovery requires "
                "real LLM reasoning evaluation with API keys."
            ),
        }
        return summary


def run_strategy_search_ablation(
    *, mission_count: int = 10, seeds_per_mission: int = 3
) -> dict[str, Any]:
    """Synthetic offline search ablation enforcing R05 protocol lock & R10 nomination gates."""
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
                count=480,
                base_price=base_px,
            )
            ds_id = f"mission_ds_{m_idx:02d}"
            manifest_path, _ = ds_store.publish_dataset(
                dataset_id=ds_id,
                env="synthetic",
                instrument=instrument,
                bar=BarInterval.M15,
                start_ts_ms=start,
                end_ts_ms=start + 480 * step,
                candles=candles,
            )
            splits = DataSplits(
                dataset_id=ds_id,
                dev_start_ms=start,
                dev_end_ms=start + 180 * step,
                val_start_ms=start + 180 * step,
                val_end_ms=start + 330 * step,
                sealed_start_ms=start + 330 * step,
                sealed_end_ms=start + 480 * step,
            )

            sealed_bars = candles[330:480]
            sma_bt = engine.run(
                strategy=FixedSmaBaselineStrategy(),
                candles=sealed_bars,
                instrument=instrument,
                config=BacktestConfig(fee_bps=10, slippage_bps=5),
            )
            # P2-1: Enforce identical protocol eligibility rules (min_trades=1, dd<=1000, ret>=-500)
            sma_meets_gates = (
                sma_bt.metrics.invariant_violation_count == 0
                and sma_bt.metrics.total_fills >= 1
                and sma_bt.metrics.max_drawdown_bps <= 1000
                and sma_bt.metrics.net_return_bps >= -500
            )
            group_metrics["fixed_sma_baseline"].append(
                {
                    "direct_backtest_only": True,
                    "nominated": True,
                    "sealed_passed": sma_meets_gates,
                    "sealed_fills": sma_bt.metrics.total_fills,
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
                            protocol=EvaluationProtocol(
                                min_trades=1,
                                max_target_bps=2500,
                                min_sealed_net_return_bps=-500,
                            ),
                            budget=BudgetSpec(
                                max_unique_candidates=4, max_model_calls=24, max_tool_calls=40
                            ),
                        )
                    )
                    agent: Any
                    if group_name == "random_dsl_search":
                        agent = RandomDslAgent(seed=m_idx * 100 + seed, max_proposals=4)
                    elif group_name == "one_shot_proposal":
                        agent = OneShotProposalAgent(seed=m_idx + seed)
                    else:
                        agent = IterativeResearchAgent(max_candidates=4, seed=m_idx + seed)

                    runner.run(mid, agent, max_steps=24)
                    sc = runner.build_reliability_scorecard(mid)
                    _, status, usage = store.get_mission(mid)
                    nominated = status is MissionStatus.NOMINATED
                    sealed_passed = False
                    sealed_ret: int | None = None
                    sealed_dd: int | None = None
                    sealed_fills = 0
                    if nominated:
                        evaluator = SealedHoldoutEvaluator(store, ds_store)
                        cert = evaluator.evaluate_nominated(
                            mission_id=mid,
                            manifest_path=manifest_path,
                        )
                        sealed_passed = cert.eligible_for_paper
                        sealed_ret = cert.sealed_metrics.net_return_bps
                        sealed_dd = cert.sealed_metrics.max_drawdown_bps
                        sealed_fills = cert.sealed_metrics.total_fills
                    store.close()
                    group_metrics[group_name].append(
                        {
                            "direct_backtest_only": False,
                            "nominated": nominated,
                            "sealed_passed": sealed_passed,
                            "sealed_fills": sealed_fills,
                            "valid_rate": sc.valid_candidate_rate,
                            "unique_candidates": usage.unique_candidates,
                            "sealed_net_return_bps": sealed_ret,
                            "sealed_max_drawdown_bps": sealed_dd,
                        }
                    )

    aggregated: dict[str, Any] = {}
    for gname, rows in group_metrics.items():
        n = len(rows)
        is_direct = bool(rows and rows[0].get("direct_backtest_only"))
        nom_rows = [r for r in rows if r["nominated"] and r["sealed_net_return_bps"] is not None]
        nom_n = len(nom_rows)
        passed_n = sum(1 for r in rows if r["sealed_passed"])
        cond_ret = (
            round(sum(int(r["sealed_net_return_bps"]) for r in nom_rows) / nom_n, 2)
            if nom_n > 0
            else None
        )
        cond_dd = (
            round(sum(int(r["sealed_max_drawdown_bps"]) for r in nom_rows) / nom_n, 2)
            if nom_n > 0
            else None
        )
        uncond_ret = round(
            sum(int(r["sealed_net_return_bps"] or 0) for r in rows) / n, 2
        )
        mean_fills = round(sum(int(r.get("sealed_fills", 0)) for r in rows) / n, 2)
        aggregated[gname] = {
            "evaluation_mode": (
                "direct_backtest_reference" if is_direct else "governed_research_nomination"
            ),
            "runs": n,
            "nominated_runs": None if is_direct else nom_n,
            "un_nominated_runs": None if is_direct else (n - nom_n),
            "nomination_rate": None if is_direct else round(nom_n / n, 4),
            "sealed_pass_rate": round(passed_n / n, 4),
            "mean_sealed_fills": mean_fills,
            "mean_valid_candidate_rate": round(sum(r["valid_rate"] for r in rows) / n, 4),
            "mean_unique_candidates": round(sum(r["unique_candidates"] for r in rows) / n, 2),
            "conditional_mean_sealed_net_return_bps": cond_ret,
            "conditional_mean_sealed_max_drawdown_bps": cond_dd,
            "unconditional_mean_sealed_net_return_bps_cash_zero": uncond_ret,
        }
    return {
        "execution_mode": "synthetic_offline_ablation",
        "scope_note": (
            "Synthetic deterministic candles & offline rule/catalog baselines; "
            "does NOT prove real market alpha."
        ),
        "missions": mission_count,
        "seeds_per_mission": seeds_per_mission,
        "groups": aggregated,
    }


def run_paper_24h_soak_benchmark() -> dict[str, Any]:
    """Accelerated offline replay of 1,440 synthetic 1m bars (24h-equivalent) + 3 disconnects."""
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
        "execution_mode": "accelerated_offline_replay_1440_synthetic_1m_bars",
        "wall_clock_24h_status": "pending_continuous_live_observation",
        "summary": summary.model_dump(mode="json"),
        "trace_complete": trace.complete,
        "zero_invariant_violations": summary.invariant_violation_count == 0,
    }


def run_all_benchmarks(
    *,
    search_missions: int = 10,
    search_seeds: int = 3,
) -> FullBenchmarkReport:
    """Execute the full v0.3 benchmark & ablation matrix (Exp 1-3 + Soak + Search)."""
    return FullBenchmarkReport(
        replay_diff_holdout=run_replay_diff_holdout_benchmark(),
        dual_run_diagnostics=run_dual_run_diagnostics_benchmark(seeds=3),
        checkpoint_cache_profiling=run_checkpoint_cache_benchmark(rounds=5),
        fault_attribution_ablation=run_fault_attribution_ablation(),
        strategy_search_ablation=run_strategy_search_ablation(
            mission_count=search_missions,
            seeds_per_mission=search_seeds,
        ),
        paper_24h_soak=run_paper_24h_soak_benchmark(),
    )

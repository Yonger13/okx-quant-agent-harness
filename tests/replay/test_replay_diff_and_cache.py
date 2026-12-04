"""Replay-diff, Delta Debugging, CheckpointCache, alignment, and Section 16 holdout tests."""

from __future__ import annotations

from pathlib import Path

import pytest

from okxquant.benchmarks import run_replay_diff_holdout_benchmark
from okxquant.diagnostics import (
    CheckpointCache,
    DiffOutcome,
    DiffStage,
    ExecutionTrace,
    TraceEvent,
    align_traces,
    diff_traces,
)
from okxquant.replay import export_regression_pack, reduce_trace, replay_regression_pack


def _transient_regression_trace() -> ExecutionTrace:
    events = [
        TraceEvent(event_id="tk0", engine_seq=1, event_type="ticker", payload={"px": "60000"}),
        TraceEvent(
            event_id="s",
            engine_seq=2,
            event_type="submit",
            order_id="O1",
            business_intent_key="v1|BTC-USDT|1000|1",
            payload={"reserve_ccy": "USDT", "reserve_amount": "65"},
        ),
        TraceEvent(event_id="tk1", engine_seq=3, event_type="ticker", payload={"px": "60001"}),
        TraceEvent(
            event_id="c1",
            engine_seq=4,
            event_type="cancel",
            order_id="O1",
            requires=("s",),
        ),
        TraceEvent(event_id="tk2", engine_seq=5, event_type="ticker", payload={"px": "60002"}),
        TraceEvent(
            event_id="late",
            engine_seq=6,
            event_type="live",
            order_id="O1",
            requires=("s",),
        ),
        TraceEvent(event_id="tk3", engine_seq=7, event_type="ticker", payload={"px": "60003"}),
        TraceEvent(
            event_id="c2",
            engine_seq=8,
            event_type="cancel",
            order_id="O1",
            requires=("s",),
        ),
    ]
    return ExecutionTrace(
        run_id="transient-reg",
        variant="allow-regression",
        events=tuple(events),
    )


def test_transient_oms_regression_reduction_and_preserve_end_equal(tmp_path: Path) -> None:
    trace = _transient_regression_trace()
    rep = diff_traces(trace)

    # End-state comparison misses the bug (end_diff == False), event-by-event catches it!
    assert rep.outcome is DiffOutcome.INTERNAL_DIFFERENCE
    assert rep.end_diff is False
    assert rep.first is not None
    assert rep.first.event_id == "late"
    assert rep.first.stage is DiffStage.OMS

    # Standard reduction keeps [s, c1, late]
    red_std = reduce_trace(trace, rep.first, dependency_aware=True, preserve_end_equal=False)
    assert red_std.retained_event_ids == ("s", "c1", "late")
    assert red_std.irreducible is True

    # preserve_end_equal=True retains c2 so end_diff==False self-healing property stays intact
    red_self_heal = reduce_trace(trace, rep.first, dependency_aware=True, preserve_end_equal=True)
    assert red_self_heal.retained_event_ids == ("s", "c1", "late", "c2")
    assert diff_traces(red_self_heal.reduced_trace).end_diff is False

    # CheckpointCache produces bit-identical reduction with fewer replayed events
    cache = CheckpointCache()
    red_cached = reduce_trace(
        trace,
        rep.first,
        dependency_aware=True,
        checkpoint_cache=cache,
    )
    assert red_cached.retained_event_ids == red_std.retained_event_ids
    assert red_cached.cache_hits > 0
    assert red_cached.total_replayed_events < red_std.total_replayed_events

    # RegressionPack SHA-256 verification and offline replay
    pack_path = tmp_path / "transient_pack.json"
    pack = export_regression_pack(red_cached, rep.first, output_path=pack_path)
    replayed = replay_regression_pack(pack)
    assert replayed.first == rep.first

    tampered = pack.model_copy(update={"trace_sha256": "0" * 64})
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        replay_regression_pack(tampered)


def test_cross_stream_business_intent_alignment() -> None:
    ev1 = TraceEvent(
        event_id="e1",
        engine_seq=1,
        event_type="submit",
        order_id="PAPER-1",
        business_intent_key="v1|BTC-USDT|1000|1",
    )
    ev2 = TraceEvent(
        event_id="e1",
        engine_seq=1,
        event_type="submit",
        order_id="DEMO-999",
        business_intent_key="v1|BTC-USDT|1000|1",
    )
    t_left = ExecutionTrace(run_id="paper", events=(ev1,))
    t_right = ExecutionTrace(run_id="demo", events=(ev2,))
    aligned = align_traces(t_left, t_right)
    assert aligned.comparable is True
    assert aligned.aligned_pairs == 1

    # Missing intent in right capture reports non-comparable with explicit unmatched key
    t_empty = ExecutionTrace(run_id="demo2", events=())
    unmatched = align_traces(t_left, t_empty)
    assert unmatched.comparable is False
    assert len(unmatched.unmatched_left_keys) == 1

    # Incomplete capture is never falsely marked comparable
    t_inc = ExecutionTrace(run_id="demo3", complete=False, events=(ev2,))
    assert align_traces(t_left, t_inc).comparable is False


def test_section16_holdout_benchmark_meets_all_release_gates() -> None:
    report = run_replay_diff_holdout_benchmark()
    assert report["labeled_anomalies"] == 50
    assert report["controls"] == 20
    assert report["end_state_detection_rate"] < report["event_stage_joint_hit_rate"]
    assert report["event_stage_joint_hit_rate"] >= 0.90
    assert report["control_false_positive_rate"] <= 0.05
    assert report["regression_pack_replay_rate"] == 1.0
    assert report["meets_section16_gates"] is True
    assert report["reducer_ablation"]["cached_vs_full_identical"] is True
    assert report["reducer_ablation"]["checkpoint_replay_event_reduction_ratio"] > 0.0

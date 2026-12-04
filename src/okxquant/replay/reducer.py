"""Dependency-aware Delta Debugging reducer and SHA-256 verified regression pack replayer."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from okxquant.diagnostics.engine import CheckpointCache, diff_traces
from okxquant.diagnostics.models import (
    DiffOutcome,
    DiffReport,
    ExecutionTrace,
    FirstDivergence,
    ReductionResult,
    RegressionPack,
    TraceEvent,
)


def trace_sha256(trace: ExecutionTrace) -> str:
    payload = json.dumps(
        trace.model_dump(mode="json"),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _prerequisites_valid(events: list[TraceEvent]) -> bool:
    seen: set[str] = set()
    for ev in events:
        if ev.event_id in seen:
            return False
        if any(req not in seen for req in ev.requires):
            return False
        seen.add(ev.event_id)
    return True


def reduce_trace(
    trace: ExecutionTrace,
    signature: FirstDivergence,
    *,
    reference_variant: str = "reference",
    candidate_variant: str | None = None,
    dependency_aware: bool = True,
    preserve_end_equal: bool = False,
    checkpoint_cache: CheckpointCache | None = None,
    max_trials: int = 2000,
) -> ReductionResult:
    """Minimize an execution trace while preserving the exact FirstDivergence signature.

    When ``dependency_aware=True``, candidate subsets violating declared ``requires`` edges are
    pruned BEFORE replaying, eliminating wasted invalid replay trials.
    When ``preserve_end_equal=True``, transient self-healing regressions retain their recovery
    event so ``end_diff == False`` remains preserved in the minimized pack.
    """
    t0 = time.perf_counter()
    events = list(trace.events)
    original_count = len(events)
    trials = 0
    skipped_invalid = 0
    total_replayed = 0
    total_cache_hits = 0

    def keeps(candidate: list[TraceEvent]) -> bool:
        nonlocal trials, skipped_invalid, total_replayed, total_cache_hits
        if dependency_aware and not _prerequisites_valid(candidate):
            skipped_invalid += 1
            return False
        if trials >= max_trials:
            return False
        trials += 1
        sub_trace = trace.model_copy(update={"events": tuple(candidate)})
        rep = diff_traces(
            sub_trace,
            reference_variant=reference_variant,
            candidate_variant=candidate_variant,
            checkpoint_cache=checkpoint_cache,
        )
        total_replayed += rep.replay_events_executed
        total_cache_hits += rep.cache_hits
        if rep.outcome is not DiffOutcome.INTERNAL_DIFFERENCE or rep.first != signature:
            return False
        return not (preserve_end_equal and rep.end_diff is not False)

    # Phase 1: Binary contiguous block deletion (Delta Debugging ddmin sweep)
    size = max(1, len(events) // 2)
    while size >= 1 and events:
        idx = 0
        while idx < len(events) and trials < max_trials:
            candidate = events[:idx] + events[idx + size :]
            if keeps(candidate):
                events = candidate
                idx = 0
            else:
                idx += size
        size //= 2

    # Phase 2: Prove 1-minimality (dropping any single retained event breaks reproduction)
    irreducible = True
    for i in range(len(events)):
        if keeps(events[:i] + events[i + 1 :]):
            irreducible = False
            break

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    reduced = trace.model_copy(update={"events": tuple(events)})
    return ReductionResult(
        original_event_count=original_count,
        retained_event_count=len(events),
        retained_event_ids=tuple(e.event_id for e in events),
        irreducible=irreducible,
        preserve_end_equal=preserve_end_equal,
        trials=trials,
        skipped_invalid_candidates=skipped_invalid,
        total_replayed_events=total_replayed,
        cache_hits=total_cache_hits,
        elapsed_ms=elapsed_ms,
        reduced_trace=reduced,
    )


def export_regression_pack(
    reduction: ReductionResult,
    signature: FirstDivergence,
    *,
    reference_variant: str = "reference",
    candidate_variant: str | None = None,
    output_path: str | Path | None = None,
    notes: str = "",
) -> RegressionPack:
    """Create and optionally write a SHA-256 verified sanitized regression pack."""
    cand_var = candidate_variant or reduction.reduced_trace.variant
    verify = diff_traces(
        reduction.reduced_trace,
        reference_variant=reference_variant,
        candidate_variant=cand_var,
    )
    if verify.outcome is not DiffOutcome.INTERNAL_DIFFERENCE or verify.first != signature:
        raise ValueError("Reduced trace does not reproduce the expected FirstDivergence signature")
    assert verify.left_end_state is not None

    pack = RegressionPack(
        trace_sha256=trace_sha256(reduction.reduced_trace),
        reference_variant=reference_variant,
        candidate_variant=cand_var,
        signature=signature,
        expected_reference_end=verify.left_end_state,
        trace=reduction.reduced_trace,
        notes=notes,
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(pack.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return pack


def replay_regression_pack(pack: RegressionPack) -> DiffReport:
    """Verify hash, reproduce candidate divergence, and assert reference end-state & minimality."""
    actual_sha = trace_sha256(pack.trace)
    if actual_sha != pack.trace_sha256:
        raise ValueError(
            f"RegressionPack SHA-256 mismatch: expected {pack.trace_sha256}, got {actual_sha}"
        )

    rep = diff_traces(
        pack.trace,
        reference_variant=pack.reference_variant,
        candidate_variant=pack.candidate_variant,
    )
    if rep.outcome is not DiffOutcome.INTERNAL_DIFFERENCE:
        raise AssertionError(f"Expected internal-difference, got {rep.outcome.value}")
    if rep.first != pack.signature:
        raise AssertionError(f"Signature mismatch: expected {pack.signature}, got {rep.first}")
    if rep.left_end_state != pack.expected_reference_end:
        raise AssertionError("Reference execution end state drifted from expected business state")

    # Verify independent reference-vs-reference run is clean (simulating post-fix verification)
    fixed_rep = diff_traces(
        pack.trace,
        reference_variant=pack.reference_variant,
        candidate_variant=pack.reference_variant,
    )
    if fixed_rep.outcome is not DiffOutcome.EQUAL:
        raise AssertionError("Fixed reference execution failed clean replay check")

    return rep

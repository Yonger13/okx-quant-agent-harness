"""Dependency-aware Delta Debugging reducer with honest minimality status (R13) and replay."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from okxquant.diagnostics.engine import CheckpointCache, compare_runs, diff_traces
from okxquant.diagnostics.models import (
    DiagnosticMode,
    DiffOutcome,
    DiffReport,
    ExecutionTrace,
    FirstDivergence,
    MinimalityStatus,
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


def _dual_sha256(left: ExecutionTrace, right: ExecutionTrace) -> str:
    payload = {
        "left": left.model_dump(mode="json"),
        "right": right.model_dump(mode="json"),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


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
    """Minimize an execution trace with honest budget/minimality status (fixes R13).

    - ``VERIFIED_1_MINIMAL``: ONLY returned after every single-event deletion in Phase 2 was
      checked within ``max_trials`` and proven not to preserve ``signature``.
    - ``UNVERIFIED_BUDGET_EXHAUSTED``: returned whenever ``max_trials`` stopped Phase 1 or
      Phase 2 before full single-event verification completed (``irreducible=False``!).
    - ``REDUCIBLE``: returned if a single-event deletion still preserved ``signature``.
    """
    t0 = time.perf_counter()
    events = list(trace.events)
    original_count = len(events)
    active_cache = (
        checkpoint_cache
        if (checkpoint_cache is not None and checkpoint_cache.should_use(original_count))
        else None
    )
    trials = 0
    skipped_invalid = 0
    total_replayed = 0
    total_cache_hits = 0
    budget_exhausted = False

    def keeps(candidate: list[TraceEvent]) -> bool | None:
        """Returns True/False if evaluated, or None if trial budget was exhausted."""
        nonlocal trials, skipped_invalid, total_replayed, total_cache_hits, budget_exhausted
        if dependency_aware and not _prerequisites_valid(candidate):
            skipped_invalid += 1
            return False
        if trials >= max_trials:
            budget_exhausted = True
            return None
        trials += 1
        sub_trace = trace.model_copy(update={"events": tuple(candidate)})
        rep = diff_traces(
            sub_trace,
            reference_variant=reference_variant,
            candidate_variant=candidate_variant,
            checkpoint_cache=active_cache,
            bypass_min_events=active_cache is not None,
        )
        total_replayed += rep.replay_events_executed
        total_cache_hits += rep.cache_hits
        if rep.outcome is not DiffOutcome.INTERNAL_DIFFERENCE or rep.first != signature:
            return False
        return not (preserve_end_equal and rep.end_diff is not False)

    # Phase 1: Binary contiguous block deletion (ddmin)
    size = max(1, len(events) // 2)
    while size >= 1 and events and not budget_exhausted:
        idx = 0
        while idx < len(events):
            candidate = events[:idx] + events[idx + size :]
            ok = keeps(candidate)
            if ok is None:
                break
            if ok:
                events = candidate
                idx = 0
            else:
                idx += size
        size //= 2

    # Phase 2: Exhaustive 1-minimality verification (only claim VERIFIED_1_MINIMAL if complete!)
    found_reducible = False
    verified_all_singles = not budget_exhausted
    if not budget_exhausted:
        for i in range(len(events)):
            ok = keeps(events[:i] + events[i + 1 :])
            if ok is None:
                verified_all_singles = False
                break
            if ok:
                found_reducible = True
                verified_all_singles = False
                break

    if found_reducible:
        status = MinimalityStatus.REDUCIBLE
        stop_reason = "reducible_event_found"
        irreducible = False
    elif not verified_all_singles or budget_exhausted:
        status = MinimalityStatus.UNVERIFIED_BUDGET_EXHAUSTED
        stop_reason = "budget_exhausted"
        irreducible = False
    else:
        status = MinimalityStatus.VERIFIED_1_MINIMAL
        stop_reason = "verified_1_minimal"
        irreducible = True

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    reduced = trace.model_copy(update={"events": tuple(events)})
    return ReductionResult(
        original_event_count=original_count,
        retained_event_count=len(events),
        retained_event_ids=tuple(e.event_id for e in events),
        irreducible=irreducible,
        minimality_status=status,
        stop_reason=stop_reason,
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
    """Create and optionally write a SHA-256 verified injected-mode regression pack."""
    cand_var = candidate_variant or reduction.reduced_trace.variant
    verify = diff_traces(
        reduction.reduced_trace,
        reference_variant=reference_variant,
        candidate_variant=cand_var,
    )
    if verify.outcome is not DiffOutcome.INTERNAL_DIFFERENCE or verify.first != signature:
        raise ValueError("Reduced trace does not reproduce the expected FirstDivergence signature")
    assert verify.left_end_state is not None

    replay_cmd = (
        f"okxq replay-case {output_path}" if output_path else "okxq replay-case <pack.json>"
    )
    pack = RegressionPack(
        mode=DiagnosticMode.INJECTED,
        trace_sha256=trace_sha256(reduction.reduced_trace),
        reference_variant=reference_variant,
        candidate_variant=cand_var,
        signature=signature,
        expected_reference_end=verify.left_end_state,
        trace=reduction.reduced_trace,
        right_trace=None,
        replay_command=replay_cmd,
        notes=notes,
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(pack.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return pack


def export_dual_run_regression_pack(
    *,
    left_trace: ExecutionTrace,
    right_trace: ExecutionTrace,
    signature: FirstDivergence,
    output_path: str | Path | None = None,
    notes: str = "",
) -> RegressionPack:
    """Export a self-contained dual-run regression pack replayable in any clean process."""
    verify = compare_runs(left_trace, right_trace)
    if verify.outcome is not DiffOutcome.INTERNAL_DIFFERENCE or verify.first != signature:
        raise ValueError("Dual traces do not reproduce the expected FirstDivergence signature")
    assert verify.left_end_state is not None

    replay_cmd = (
        f"okxq replay-case {output_path}" if output_path else "okxq replay-case <pack.json>"
    )
    pack = RegressionPack(
        mode=DiagnosticMode.DUAL_RUN,
        trace_sha256=_dual_sha256(left_trace, right_trace),
        reference_variant=left_trace.variant,
        candidate_variant=right_trace.variant,
        signature=signature,
        expected_reference_end=verify.left_end_state,
        trace=left_trace,
        right_trace=right_trace,
        replay_command=replay_cmd,
        notes=notes,
    )
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(pack.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return pack


def replay_regression_pack(pack: RegressionPack) -> DiffReport:
    """Offline verify SHA-256, reproduce exact divergence, and validate reference state."""
    if pack.mode is DiagnosticMode.DUAL_RUN:
        if pack.right_trace is None:
            raise ValueError("DUAL_RUN RegressionPack missing right_trace")
        actual_sha = _dual_sha256(pack.trace, pack.right_trace)
        if actual_sha != pack.trace_sha256:
            raise ValueError(
                f"RegressionPack SHA-256 mismatch: expected {pack.trace_sha256}, got {actual_sha}"
            )
        rep = compare_runs(pack.trace, pack.right_trace)
        if rep.outcome is not DiffOutcome.INTERNAL_DIFFERENCE:
            raise AssertionError(f"Expected internal-difference, got {rep.outcome.value}")
        if rep.first != pack.signature:
            raise AssertionError(f"Signature mismatch: expected {pack.signature}, got {rep.first}")
        if rep.left_end_state != pack.expected_reference_end:
            raise AssertionError("Left reference end state drifted from expected business state")
        # Independent left-vs-left replay proves post-fix clean convergence
        fixed_rep = compare_runs(pack.trace, pack.trace)
        if fixed_rep.outcome is not DiffOutcome.EQUAL:
            raise AssertionError("Reference self-comparison failed clean replay check")
        return rep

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

    fixed_rep = diff_traces(
        pack.trace,
        reference_variant=pack.reference_variant,
        candidate_variant=pack.reference_variant,
    )
    if fixed_rep.outcome is not DiffOutcome.EQUAL:
        raise AssertionError("Fixed reference execution failed clean replay check")

    return rep

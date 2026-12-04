"""Multi-stage replay-diff, true dual-run compare_runs (R06), alignment, and fast cache."""

from okxquant.diagnostics.engine import (
    CheckpointCache,
    align_traces,
    compare_runs,
    diff_traces,
    replay_single_trace,
)
from okxquant.diagnostics.models import (
    AlignmentReport,
    DiagnosticMode,
    DiffOutcome,
    DiffReport,
    DiffStage,
    ExecutionTrace,
    FirstDivergence,
    MinimalityStatus,
    ReductionResult,
    RegressionPack,
    TraceEvent,
)

__all__ = [
    "AlignmentReport",
    "CheckpointCache",
    "DiagnosticMode",
    "DiffOutcome",
    "DiffReport",
    "DiffStage",
    "ExecutionTrace",
    "FirstDivergence",
    "MinimalityStatus",
    "ReductionResult",
    "RegressionPack",
    "TraceEvent",
    "align_traces",
    "compare_runs",
    "diff_traces",
    "replay_single_trace",
]

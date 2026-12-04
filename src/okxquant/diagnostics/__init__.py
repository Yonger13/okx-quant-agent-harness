"""Multi-stage replay-diff diagnostics, cross-stream alignment, and prefix checkpoint cache."""

from okxquant.diagnostics.engine import (
    CheckpointCache,
    align_traces,
    diff_traces,
)
from okxquant.diagnostics.models import (
    AlignmentReport,
    DiffOutcome,
    DiffReport,
    DiffStage,
    ExecutionTrace,
    FirstDivergence,
    ReductionResult,
    RegressionPack,
    TraceEvent,
)

__all__ = [
    "AlignmentReport",
    "CheckpointCache",
    "DiffOutcome",
    "DiffReport",
    "DiffStage",
    "ExecutionTrace",
    "FirstDivergence",
    "ReductionResult",
    "RegressionPack",
    "TraceEvent",
    "align_traces",
    "diff_traces",
]

"""Executable ablation, dual-run fault-localization, cache profiling, and Paper soak benchmarks."""

from okxquant.benchmarks.suite import (
    FullBenchmarkReport,
    run_all_benchmarks,
    run_checkpoint_cache_benchmark,
    run_dual_run_diagnostics_benchmark,
    run_fault_attribution_ablation,
    run_paper_24h_soak_benchmark,
    run_replay_diff_holdout_benchmark,
    run_strategy_search_ablation,
)

__all__ = [
    "FullBenchmarkReport",
    "run_all_benchmarks",
    "run_checkpoint_cache_benchmark",
    "run_dual_run_diagnostics_benchmark",
    "run_fault_attribution_ablation",
    "run_paper_24h_soak_benchmark",
    "run_replay_diff_holdout_benchmark",
    "run_strategy_search_ablation",
]

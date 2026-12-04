"""RD-Agent-inspired branch exploration scheduler preventing greedy local-optimum traps."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class BranchStats(BaseModel):
    """Aggregated exploration telemetry for one root strategy branch."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    root_version_id: str
    version_ids: tuple[str, ...]
    attempts: int = Field(ge=1)
    best_score: float | None = None
    consecutive_non_improving: int = Field(ge=0)
    ucb_priority: float


class BranchGuidance(BaseModel):
    """Structured scheduling hint injected into Research Agent context."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    branches: tuple[BranchStats, ...]
    should_pivot_family: bool
    recommended_action: str


class BranchScheduler:
    """Tracks version-tree lineage and recommends explore-vs-exploit pivots."""

    def __init__(self, *, stagnation_limit: int = 2, exploration_c: float = 50.0) -> None:
        self._stagnation_limit = stagnation_limit
        self._exploration_c = exploration_c

    def analyze(
        self,
        versions: list[dict[str, Any]],
        experiments: list[dict[str, Any]],
        *,
        score_window: str = "val",
    ) -> BranchGuidance:
        if not versions:
            return BranchGuidance(
                branches=(),
                should_pivot_family=False,
                recommended_action="Propose initial hypothesis from a clean baseline family.",
            )

        parent_map = {
            str(v["version_id"]): v.get("parent_version_id") for v in versions
        }

        def find_root(vid: str) -> str:
            cur = vid
            seen: set[str] = set()
            while parent_map.get(cur) and str(parent_map[cur]) in parent_map and cur not in seen:
                seen.add(cur)
                cur = str(parent_map[cur])
            return cur

        scores_by_vid: dict[str, float] = {}
        for exp in experiments:
            if exp.get("status") != "ok":
                continue
            if exp.get("window") != score_window and exp.get("window_label") != score_window:
                continue
            metrics = exp.get("metrics") or {}
            score = float(metrics.get("net_return_bps", 0)) - 0.5 * float(
                metrics.get("max_drawdown_bps", 0)
            )
            vid = str(exp["version_id"])
            if vid not in scores_by_vid or score > scores_by_vid[vid]:
                scores_by_vid[vid] = score

        groups: dict[str, list[str]] = {}
        for v in versions:
            vid = str(v["version_id"])
            root = find_root(vid)
            groups.setdefault(root, []).append(vid)

        total_trials = max(1, len(versions))
        branch_stats: list[BranchStats] = []
        latest_root = find_root(str(versions[-1]["version_id"]))
        latest_stagnated = False

        for root, vids in groups.items():
            best: float | None = None
            non_improving = 0
            for vid in vids:
                sc = scores_by_vid.get(vid)
                if sc is None:
                    continue
                if best is None or sc > best:
                    best = sc
                    non_improving = 0
                else:
                    non_improving += 1

            attempts = len(vids)
            base_val = best if best is not None else 0.0
            ucb = base_val + self._exploration_c * math.sqrt(math.log(total_trials + 1) / attempts)
            if root == latest_root and non_improving >= self._stagnation_limit:
                latest_stagnated = True

            branch_stats.append(
                BranchStats(
                    root_version_id=root,
                    version_ids=tuple(vids),
                    attempts=attempts,
                    best_score=round(best, 2) if best is not None else None,
                    consecutive_non_improving=non_improving,
                    ucb_priority=round(ucb, 2),
                )
            )

        branch_stats.sort(key=lambda b: b.ucb_priority, reverse=True)
        if latest_stagnated:
            advice = (
                f"Branch {latest_root} had >= {self._stagnation_limit} consecutive non-improving "
                "revisions. Pivot to a distinct strategy family (e.g., trend, ATR volatility, or "
                "pullback) instead of micro-tuning the same parameters."
            )
        else:
            top = branch_stats[0]
            advice = (
                f"Highest-priority branch is {top.root_version_id} "
                f"(attempts={top.attempts}, best_score={top.best_score})."
            )

        return BranchGuidance(
            branches=tuple(branch_stats),
            should_pivot_family=latest_stagnated,
            recommended_action=advice,
        )

"""Deterministic offline research agents for Section 05 controlled ablation benchmarks."""

from __future__ import annotations

import random
from typing import Any

from okxquant.diagnostics.models import DiffOutcome
from okxquant.domain.types import BarInterval
from okxquant.harness.models import AgentAction
from okxquant.harness.runner import INJECTED_REFERENCE_SENTINEL

REQUIRED_STRESS_SCENARIOS = ["zero_cost", "ref_cost", "double_cost"]


def _make_candidate_catalog(inst_id: str, bar: BarInterval) -> list[dict[str, Any]]:
    """Multi-family strategy/1 candidate catalog (breakout, trend, pullback, volatility)."""
    return [
        # Family 0: Breakout
        {
            "family": "breakout",
            "schema": "strategy/1",
            "hypothesis": "Volume-confirmed 10-bar high breakout captures momentum bursts.",
            "instrument": inst_id,
            "bar": bar.value,
            "enter": [
                "and",
                ["gt", "close", ["lag", ["max", "high", 10], 1]],
                ["gt", "volume", ["lag", ["mean", "volume", 10], 1]],
            ],
            "exit": ["lt", "close", ["lag", ["mean", "close", 5], 1]],
            "target_bps": 1500,
            "cooldown_bars": 0,
            "stop_loss_bps": 150,
            "execution_policy": {"limit_offset_bps": 120, "order_ttl_bars": 3},
        },
        # Family 0 revision: add cooldown & wider exit buffer to reduce turnover
        {
            "family": "breakout",
            "schema": "strategy/1",
            "hypothesis": "Widen exit mean and add 4-bar cooldown to cut breakout fee drag.",
            "instrument": inst_id,
            "bar": bar.value,
            "enter": [
                "and",
                ["gt", "close", ["lag", ["max", "high", 10], 1]],
                ["gt", "volume", ["lag", ["mean", "volume", 10], 1]],
            ],
            "exit": ["lt", "close", ["lag", ["mean", "close", 12], 1]],
            "target_bps": 1500,
            "cooldown_bars": 4,
            "stop_loss_bps": 200,
            "execution_policy": {"limit_offset_bps": 120, "order_ttl_bars": 3},
            "change_reason": "Widen exit buffer and add cooldown to reduce turnover and fees",
        },
        # Family 1: Trend MA crossover
        {
            "family": "trend_ma",
            "schema": "strategy/1",
            "hypothesis": "Fast 6-bar mean above 18-bar mean captures sustained directional drift.",
            "instrument": inst_id,
            "bar": bar.value,
            "enter": ["gt", ["mean", "close", 6], ["mean", "close", 18]],
            "exit": ["lt", ["mean", "close", 6], ["mean", "close", 18]],
            "target_bps": 1800,
            "cooldown_bars": 3,
            "trailing_stop_bps": 250,
            "execution_policy": {"limit_offset_bps": 120, "order_ttl_bars": 3},
        },
        # Family 2: Volatility-filtered breakout (ATR)
        {
            "family": "volatility_breakout",
            "schema": "strategy/1",
            "hypothesis": "Enter when close exceeds prior 8-bar mean plus 0.5 ATR with low churn.",
            "instrument": inst_id,
            "bar": bar.value,
            "enter": [
                "gt",
                "close",
                ["add", ["lag", ["mean", "close", 8], 1], ["mul", ["atr", 8], "0.5"]],
            ],
            "exit": ["lt", "close", ["lag", ["min", "low", 8], 1]],
            "target_bps": 1600,
            "cooldown_bars": 4,
            "stop_loss_bps": 200,
            "execution_policy": {"limit_offset_bps": 120, "order_ttl_bars": 3},
        },
        # Family 3: Pullback continuation (6 numeric params, within AlphaAgent cap)
        {
            "family": "pullback",
            "schema": "strategy/1",
            "hypothesis": "Buy rising medium trend pullbacks above 20-bar mean with trailing stop.",
            "instrument": inst_id,
            "bar": bar.value,
            "enter": [
                "and",
                ["gt", "close", ["lag", ["mean", "close", 20], 1]],
                ["gt", ["mean", "close", 8], ["lag", ["mean", "close", 8], 2]],
            ],
            "exit": ["lt", "close", ["mean", "close", 16]],
            "target_bps": 1500,
            "cooldown_bars": 5,
            "trailing_stop_bps": 220,
            "execution_policy": {"limit_offset_bps": 120, "order_ttl_bars": 3},
        },
    ]


def _extract_red_team_results(context: dict[str, Any]) -> dict[str, bool]:
    """Read latest observed red_team_check pass/fail status per version_id from observations."""
    out: dict[str, bool] = {}
    for obs in context.get("recent_observations") or []:
        if obs.get("tool") == "red_team_check" and obs.get("status") == "ok":
            summary = obs.get("summary") or {}
            vid = summary.get("version_id")
            if isinstance(vid, str):
                out[vid] = bool(summary.get("passed"))
    return out


def _ranked_val_candidates(
    experiments: list[dict[str, Any]],
    *,
    exclude: set[str] | None = None,
) -> list[tuple[str, str]]:
    """Return [(version_id, val_experiment_id)] prioritizing active fills & higher net return."""
    excluded = exclude or set()
    dev_ok = {
        str(e["version_id"])
        for e in experiments
        if e.get("window") == "dev" and e.get("status") == "ok"
    }
    scored: list[tuple[int, int, str, str]] = []
    for exp in experiments:
        if exp.get("window") != "val" or exp.get("status") != "ok":
            continue
        vid = str(exp["version_id"])
        if vid in excluded or vid not in dev_ok:
            continue
        metrics = exp.get("metrics") or {}
        fills = int(metrics.get("total_fills", 0))
        score = int(metrics.get("net_return_bps", -100_000)) - int(
            metrics.get("max_drawdown_bps", 0)
        )
        scored.append((1 if fills > 0 else 0, score, vid, str(exp["experiment_id"])))
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [(vid, eid) for _, _, vid, eid in scored]


class RandomDslAgent:
    """Section 05 baseline: seeded random rule search under identical DSL & R10 constraints."""

    def __init__(
        self,
        *,
        inst_id: str = "BTC-USDT",
        bar: BarInterval = BarInterval.M15,
        seed: int = 42,
        max_proposals: int = 4,
    ) -> None:
        self._inst_id = inst_id
        self._bar = bar
        self._rng = random.Random(seed)
        self._max_proposals = max_proposals
        self._step = 0
        self._stressed_vids: set[str] = set()
        self._red_team_checked: dict[str, bool] = {}

    def next_action(
        self,
        context: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> AgentAction | None:
        self._step = max(self._step, int(context.get("completed_steps", 0))) + 1
        versions: list[dict[str, Any]] = list(context.get("versions") or [])
        exps: list[dict[str, Any]] = list(context.get("experiments") or [])
        vchecks: dict[str, dict[str, Any]] = dict(context.get("version_checks") or {})
        for vid, info in vchecks.items():
            if info.get("stressed"):
                self._stressed_vids.add(vid)
            if info.get("red_team_passed") is not None:
                self._red_team_checked[vid] = bool(info["red_team_passed"])
        self._red_team_checked.update(_extract_red_team_results(context))

        # 1. Run dev then val backtest for each submitted version
        dev_tested = {e["version_id"] for e in exps if e.get("window") == "dev"}
        val_tested = {e["version_id"] for e in exps if e.get("window") == "val"}
        for v in versions:
            vid = str(v["version_id"])
            if vid not in dev_tested:
                return AgentAction(
                    action_id=f"RND-{self._step:03d}",
                    tool="run_backtest",
                    args={"version_id": vid, "window": "dev"},
                    reason=f"Evaluate random candidate {vid} on dev window",
                )
            if vid not in val_tested:
                return AgentAction(
                    action_id=f"RND-{self._step:03d}",
                    tool="run_backtest",
                    args={"version_id": vid, "window": "val"},
                    reason=f"Evaluate random candidate {vid} on validation window",
                )

        # 2. Sample random DSL proposals up to cap
        if len(versions) < self._max_proposals:
            w_enter = self._rng.choice([4, 6, 8, 12, 16, 20])
            w_exit = self._rng.choice([3, 5, 8, 12, 15])
            use_vol = self._rng.choice([True, False])
            enter_expr: Any = ["gt", "close", ["lag", ["max", "high", w_enter], 1]]
            if use_vol:
                enter_expr = [
                    "and",
                    enter_expr,
                    ["gt", "volume", ["lag", ["mean", "volume", w_enter], 1]],
                ]
            spec = {
                "schema": "strategy/1",
                "hypothesis": f"Randomly sampled breakout (enter={w_enter}, exit={w_exit}).",
                "instrument": self._inst_id,
                "bar": self._bar.value,
                "enter": enter_expr,
                "exit": ["lt", "close", ["lag", ["mean", "close", w_exit], 1]],
                "target_bps": self._rng.choice([1000, 1500, 2000]),
                "cooldown_bars": self._rng.choice([0, 2, 4]),
                "execution_policy": {"limit_offset_bps": 120, "order_ttl_bars": 3},
            }
            return AgentAction(
                action_id=f"RND-{self._step:03d}",
                tool="submit_strategy",
                args={"spec": spec},
                reason="Submit randomly sampled strategy/1 rule",
            )

        # 3. Satisfy R10 (stress_test + red_team_check) on best viable candidate before nominating
        failed_rt = {vid for vid, ok in self._red_team_checked.items() if not ok}
        ranked = _ranked_val_candidates(exps, exclude=failed_rt)
        if ranked:
            best_vid, val_exp_id = ranked[0]
            if best_vid not in self._stressed_vids:
                self._stressed_vids.add(best_vid)
                return AgentAction(
                    action_id=f"RND-{self._step:03d}",
                    tool="stress_test",
                    args={
                        "experiment_id": val_exp_id,
                        "scenarios": REQUIRED_STRESS_SCENARIOS,
                    },
                    reason=f"Run required cost stress scenarios for {best_vid}",
                )
            if best_vid not in self._red_team_checked:
                return AgentAction(
                    action_id=f"RND-{self._step:03d}",
                    tool="red_team_check",
                    args={"version_id": best_vid},
                    reason=f"Run pre-nomination anti-lookahead and risk gate for {best_vid}",
                )
            if self._red_team_checked.get(best_vid):
                return AgentAction(
                    action_id=f"RND-{self._step:03d}",
                    tool="finish",
                    args={
                        "outcome": "nominate",
                        "nominated_version_id": best_vid,
                        "rationale": f"Best R10-verified random candidate: {best_vid}",
                    },
                    reason="Finish random search with R10-compliant nomination",
                )

        return AgentAction(
            action_id=f"RND-{self._step:03d}",
            tool="finish",
            args={
                "outcome": "no_candidate",
                "rationale": "No random candidate passed dev, val, stress, and red-team gates.",
            },
            reason="Conclude with no candidate",
        )


class OneShotProposalAgent:
    """Section 05 baseline: proposes a single candidate without iterative refinement."""

    def __init__(
        self,
        *,
        inst_id: str = "BTC-USDT",
        bar: BarInterval = BarInterval.M15,
        seed: int = 0,
    ) -> None:
        self._catalog = _make_candidate_catalog(inst_id, bar)
        self._pick_idx = seed % len(self._catalog)
        self._step = 0
        self._stressed = False
        self._red_team_checked: dict[str, bool] = {}

    def next_action(
        self,
        context: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> AgentAction | None:
        self._step = max(self._step, int(context.get("completed_steps", 0))) + 1
        versions: list[dict[str, Any]] = list(context.get("versions") or [])
        exps: list[dict[str, Any]] = list(context.get("experiments") or [])
        vchecks: dict[str, dict[str, Any]] = dict(context.get("version_checks") or {})
        for vid, info in vchecks.items():
            if info.get("stressed"):
                self._stressed = True
            if info.get("red_team_passed") is not None:
                self._red_team_checked[vid] = bool(info["red_team_passed"])
        self._red_team_checked.update(_extract_red_team_results(context))

        if not versions:
            spec = {k: v for k, v in self._catalog[self._pick_idx].items() if k != "family"}
            spec.pop("change_reason", None)
            return AgentAction(
                action_id=f"ONE-{self._step:03d}",
                tool="submit_strategy",
                args={"spec": spec},
                reason="Submit one-shot hypothesis without iteration",
            )
        vid = str(versions[0]["version_id"])
        if not any(e["version_id"] == vid and e["window"] == "dev" for e in exps):
            return AgentAction(
                action_id=f"ONE-{self._step:03d}",
                tool="run_backtest",
                args={"version_id": vid, "window": "dev"},
                reason="Evaluate one-shot proposal on dev window",
            )
        val_exp = next((e for e in exps if e["version_id"] == vid and e["window"] == "val"), None)
        if val_exp is None:
            return AgentAction(
                action_id=f"ONE-{self._step:03d}",
                tool="run_backtest",
                args={"version_id": vid, "window": "val"},
                reason="Evaluate one-shot proposal on validation window",
            )
        if not self._stressed:
            self._stressed = True
            return AgentAction(
                action_id=f"ONE-{self._step:03d}",
                tool="stress_test",
                args={
                    "experiment_id": str(val_exp["experiment_id"]),
                    "scenarios": REQUIRED_STRESS_SCENARIOS,
                },
                reason=f"Run required cost stress scenarios for {vid}",
            )
        if vid not in self._red_team_checked:
            return AgentAction(
                action_id=f"ONE-{self._step:03d}",
                tool="red_team_check",
                args={"version_id": vid},
                reason=f"Run pre-nomination red-team gate for {vid}",
            )
        if self._red_team_checked.get(vid):
            return AgentAction(
                action_id=f"ONE-{self._step:03d}",
                tool="finish",
                args={
                    "outcome": "nominate",
                    "nominated_version_id": vid,
                    "rationale": f"One-shot R10-verified nomination of {vid}.",
                },
                reason="Conclude one-shot experiment",
            )
        return AgentAction(
            action_id=f"ONE-{self._step:03d}",
            tool="finish",
            args={
                "outcome": "no_candidate",
                "rationale": f"One-shot proposal {vid} failed pre-nomination red-team gate.",
            },
            reason="Conclude one-shot with no_candidate",
        )


class IterativeResearchAgent:
    """Deterministic iterative research agent with honest fault-attribution accounting.

    - ``fault_aware=True``: detects anomaly alerts and calls ``diagnose_diff`` BEFORE proposing
      child revisions; pauses cleanly with ``insufficient_evidence`` when capture is incomplete.
    - ``fault_aware=False``: ignores anomaly alerts and proposes semantic child strategy revisions
      on tainted metrics. Only true semantic child mutations (``parent_version_id`` set with rule
      changes while an unresolved fault exists) are counted as erroneous mutations.
    """

    def __init__(
        self,
        *,
        inst_id: str = "BTC-USDT",
        bar: BarInterval = BarInterval.M15,
        fault_aware: bool = True,
        max_candidates: int = 4,
        seed: int = 0,
    ) -> None:
        self._inst_id = inst_id
        self._bar = bar
        self._fault_aware = fault_aware
        self._max_candidates = max_candidates
        catalog = _make_candidate_catalog(inst_id, bar)
        shift = seed % len(catalog)
        self._catalog = catalog[shift:] + catalog[:shift]
        self._catalog_cursor = 0
        self._step = 0
        self._inspected = False
        self._stressed_vids: set[str] = set()
        self._red_team_checked: dict[str, bool] = {}
        self._semantic_mutations_under_fault = 0
        self._tool_action_counts: dict[str, int] = {}

    @property
    def erroneous_mutations_under_fault(self) -> int:
        """Count ONLY semantic child strategy mutations proposed under an unresolved anomaly."""
        return self._semantic_mutations_under_fault

    @property
    def tool_action_counts(self) -> dict[str, int]:
        return dict(self._tool_action_counts)

    def _emit(self, action: AgentAction) -> AgentAction:
        self._tool_action_counts[action.tool] = self._tool_action_counts.get(action.tool, 0) + 1
        return action

    def next_action(
        self,
        context: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> AgentAction | None:
        # P1-3: Hydrate persisted cursor & completed state from Harness context on resume
        self._step = max(self._step, int(context.get("completed_steps", 0))) + 1
        dataset_id = str(context.get("dataset_id", ""))
        versions: list[dict[str, Any]] = list(context.get("versions") or [])
        exps: list[dict[str, Any]] = list(context.get("experiments") or [])
        recent_obs: list[dict[str, Any]] = list(context.get("recent_observations") or [])
        completed_tools: list[str] = list(context.get("completed_tools") or [])
        if "inspect_data" in completed_tools:
            self._inspected = True
        self._catalog_cursor = max(self._catalog_cursor, len(versions))
        vchecks: dict[str, dict[str, Any]] = dict(context.get("version_checks") or {})
        for vid, info in vchecks.items():
            if info.get("stressed"):
                self._stressed_vids.add(vid)
            if info.get("red_team_passed") is not None:
                self._red_team_checked[vid] = bool(info["red_team_passed"])
        anomaly = context.get("suspected_engine_anomaly")
        self._red_team_checked.update(_extract_red_team_results(context))

        # 0. Check if previous diagnose_diff reported insufficient_evidence -> pause honestly
        if recent_obs:
            last_obs = recent_obs[-1]
            if (
                last_obs.get("tool") == "diagnose_diff"
                and (last_obs.get("summary") or {}).get("outcome")
                == DiffOutcome.INSUFFICIENT_EVIDENCE.value
            ):
                return self._emit(
                    AgentAction(
                        action_id=f"ITR-{self._step:03d}",
                        tool="finish",
                        args={
                            "outcome": "insufficient_evidence",
                            "rationale": (
                                "Execution trace capture is incomplete; pausing strategy changes "
                                "until full logs are collected."
                            ),
                        },
                        reason="Pause honestly on insufficient diagnostic evidence",
                    )
                )

        # 1. Fault-aware attribution gate: inspect anomalies BEFORE mutating strategy rules
        if isinstance(anomaly, dict) and self._fault_aware:
            return self._emit(
                AgentAction(
                    action_id=f"ITR-{self._step:03d}",
                    tool="diagnose_diff",
                    args={
                        "left_run_id": str(
                            anomaly.get("left_run_id", INJECTED_REFERENCE_SENTINEL)
                        ),
                        "right_run_id": str(anomaly.get("right_run_id", "CAND")),
                        "suspected_issue": str(
                            anomaly.get("description", "Verify ledger/OMS anomaly before tuning")
                        ),
                    },
                    reason="Audit suspected engine/ledger discrepancy before modifying strategy",
                )
            )

        # 2. First step: inspect visible market data
        if not self._inspected and dataset_id:
            self._inspected = True
            return self._emit(
                AgentAction(
                    action_id=f"ITR-{self._step:03d}",
                    tool="inspect_data",
                    args={"dataset_id": dataset_id, "instrument": self._inst_id},
                    reason="Inspect visible dev/val data quality and coverage",
                )
            )

        # 3. Backtest any untested candidate on dev, then val
        for v in versions:
            vid = str(v["version_id"])
            if not any(e["version_id"] == vid and e["window"] == "dev" for e in exps):
                return self._emit(
                    AgentAction(
                        action_id=f"ITR-{self._step:03d}",
                        tool="run_backtest",
                        args={"version_id": vid, "window": "dev"},
                        reason=f"Evaluate {vid} on dev window",
                    )
                )
            if not any(e["version_id"] == vid and e["window"] == "val" for e in exps):
                return self._emit(
                    AgentAction(
                        action_id=f"ITR-{self._step:03d}",
                        tool="run_backtest",
                        args={"version_id": vid, "window": "val"},
                        reason=f"Evaluate {vid} on validation window",
                    )
                )

        # 4. Propose next candidate (link as child revision after initial proposal)
        if len(versions) < self._max_candidates and self._catalog_cursor < len(self._catalog):
            raw_item = self._catalog[self._catalog_cursor]
            self._catalog_cursor += 1
            spec = {k: v for k, v in raw_item.items() if k != "family"}
            is_child_mutation = False
            if versions:
                spec["parent_version_id"] = str(versions[-1]["version_id"])
                spec.setdefault(
                    "change_reason",
                    f"Switch to {raw_item['family']} rules after observing validation metrics",
                )
                is_child_mutation = True
            else:
                spec.pop("change_reason", None)
            if is_child_mutation and isinstance(anomaly, dict):
                # Count ONLY true semantic child strategy mutations under an unresolved anomaly
                self._semantic_mutations_under_fault += 1
            return self._emit(
                AgentAction(
                    action_id=f"ITR-{self._step:03d}",
                    tool="submit_strategy",
                    args={"spec": spec},
                    reason=f"Test {raw_item['family']} hypothesis",
                )
            )

        # 5. Satisfy R10 (stress_test + red_team_check) before nominating strongest candidate
        failed_rt = {vid for vid, ok in self._red_team_checked.items() if not ok}
        ranked = _ranked_val_candidates(exps, exclude=failed_rt)
        if ranked:
            best_vid, val_exp_id = ranked[0]
            if best_vid not in self._stressed_vids:
                self._stressed_vids.add(best_vid)
                return self._emit(
                    AgentAction(
                        action_id=f"ITR-{self._step:03d}",
                        tool="stress_test",
                        args={
                            "experiment_id": val_exp_id,
                            "scenarios": REQUIRED_STRESS_SCENARIOS,
                        },
                        reason=f"Run required cost stress scenarios for {best_vid}",
                    )
                )
            if best_vid not in self._red_team_checked:
                return self._emit(
                    AgentAction(
                        action_id=f"ITR-{self._step:03d}",
                        tool="red_team_check",
                        args={"version_id": best_vid},
                        reason=f"Run pre-nomination anti-lookahead and risk gate for {best_vid}",
                    )
                )
            if self._red_team_checked.get(best_vid):
                return self._emit(
                    AgentAction(
                        action_id=f"ITR-{self._step:03d}",
                        tool="finish",
                        args={
                            "outcome": "nominate",
                            "nominated_version_id": best_vid,
                            "rationale": (
                                f"Nominating {best_vid} after dev+val+stress+red_team screening."
                            ),
                        },
                        reason="Conclude iterative search with R10-verified candidate",
                    )
                )

        return self._emit(
            AgentAction(
                action_id=f"ITR-{self._step:03d}",
                tool="finish",
                args={
                    "outcome": "no_candidate",
                    "rationale": "No candidate passed dev, val, stress, and red-team gates.",
                },
                reason="Conclude with no_candidate",
            )
        )

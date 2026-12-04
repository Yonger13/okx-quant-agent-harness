"""Deterministic offline research agents for Section 05 controlled ablation benchmarks."""

from __future__ import annotations

import random
from typing import Any

from okxquant.domain.types import BarInterval
from okxquant.harness.models import AgentAction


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


class RandomDslAgent:
    """Section 05 baseline: seeded random rule search under identical DSL & budget constraints."""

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
        self._pending_backtest_vid: str | None = None
        self._submitted_vids: list[str] = []

    def next_action(
        self,
        context: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> AgentAction | None:
        self._step += 1
        versions: list[dict[str, Any]] = list(context.get("versions") or [])
        exps: list[dict[str, Any]] = list(context.get("experiments") or [])

        # Backtest newly submitted version
        tested_vids = {e["version_id"] for e in exps if e.get("window") == "val"}
        for v in versions:
            vid = str(v["version_id"])
            if vid not in tested_vids:
                return AgentAction(
                    action_id=f"RND-{self._step:03d}",
                    tool="run_backtest",
                    args={"version_id": vid, "window": "val"},
                    reason=f"Evaluate random candidate {vid} on validation window",
                )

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

        best_vid = _pick_best_version(exps, window="val")
        if best_vid is not None:
            return AgentAction(
                action_id=f"RND-{self._step:03d}",
                tool="finish",
                args={
                    "outcome": "nominate",
                    "nominated_version_id": best_vid,
                    "rationale": f"Best validation return among random search: {best_vid}",
                },
                reason="Finish random search",
            )
        return AgentAction(
            action_id=f"RND-{self._step:03d}",
            tool="finish",
            args={
                "outcome": "no_candidate",
                "rationale": "No random candidate produced valid validation results.",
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

    def next_action(
        self,
        context: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> AgentAction | None:
        self._step += 1
        versions: list[dict[str, Any]] = list(context.get("versions") or [])
        exps: list[dict[str, Any]] = list(context.get("experiments") or [])

        if not versions:
            spec = {k: v for k, v in self._catalog[self._pick_idx].items() if k != "family"}
            return AgentAction(
                action_id=f"ONE-{self._step:03d}",
                tool="submit_strategy",
                args={"spec": spec},
                reason="Submit one-shot hypothesis without iteration",
            )
        vid = str(versions[0]["version_id"])
        if not any(e["version_id"] == vid and e["window"] == "val" for e in exps):
            return AgentAction(
                action_id=f"ONE-{self._step:03d}",
                tool="run_backtest",
                args={"version_id": vid, "window": "val"},
                reason="Evaluate one-shot proposal on validation window",
            )
        return AgentAction(
            action_id=f"ONE-{self._step:03d}",
            tool="finish",
            args={
                "outcome": "nominate",
                "nominated_version_id": vid,
                "rationale": f"One-shot nomination of {vid}.",
            },
            reason="Conclude one-shot experiment",
        )


class IterativeResearchAgent:
    """Deterministic iterative research agent with optional fault-awareness for ablations.

    When ``fault_aware=True``: detects accounting/reconciliation anomaly flags in context and
    immediately calls ``diagnose_diff`` instead of mutating strategy parameters.
    When ``fault_aware=False`` (ablation control): ignores anomaly alerts and keeps tuning rules,
    demonstrating erroneous strategy revisions measured in Section 05.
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
        # Rotate family order deterministically by seed for multi-run ablation variance
        shift = seed % len(catalog)
        self._catalog = catalog[shift:] + catalog[:shift]
        self._catalog_cursor = 0
        self._step = 0
        self._inspected = False
        self._erroneous_mutations_under_fault = 0

    @property
    def erroneous_mutations_under_fault(self) -> int:
        return self._erroneous_mutations_under_fault

    def next_action(
        self,
        context: dict[str, Any],
        tools: list[dict[str, Any]],
    ) -> AgentAction | None:
        self._step += 1
        dataset_id = str(context.get("dataset_id", ""))
        versions: list[dict[str, Any]] = list(context.get("versions") or [])
        exps: list[dict[str, Any]] = list(context.get("experiments") or [])
        anomaly = context.get("suspected_engine_anomaly")

        # 1. Fault-aware attribution gate: inspect anomalies BEFORE mutating strategy rules
        if isinstance(anomaly, dict):
            if self._fault_aware:
                return AgentAction(
                    action_id=f"ITR-{self._step:03d}",
                    tool="diagnose_diff",
                    args={
                        "left_run_id": str(anomaly.get("left_run_id", "REF")),
                        "right_run_id": str(anomaly.get("right_run_id", "CAND")),
                        "suspected_issue": str(
                            anomaly.get("description", "Verify ledger/OMS anomaly before tuning")
                        ),
                    },
                    reason="Audit suspected engine/ledger discrepancy before modifying strategy",
                )
            # Ablation control (no diagnostics): mistakenly mutates strategy on corrupted metrics
            self._erroneous_mutations_under_fault += 1

        # 2. First step: inspect visible market data
        if not self._inspected and dataset_id:
            self._inspected = True
            return AgentAction(
                action_id=f"ITR-{self._step:03d}",
                tool="inspect_data",
                args={"dataset_id": dataset_id, "instrument": self._inst_id},
                reason="Inspect visible dev/val data quality and coverage",
            )

        # 3. Backtest any untested candidate on dev, then val
        for v in versions:
            vid = str(v["version_id"])
            if not any(e["version_id"] == vid and e["window"] == "dev" for e in exps):
                return AgentAction(
                    action_id=f"ITR-{self._step:03d}",
                    tool="run_backtest",
                    args={"version_id": vid, "window": "dev"},
                    reason=f"Evaluate {vid} on dev window",
                )
            if not any(e["version_id"] == vid and e["window"] == "val" for e in exps):
                return AgentAction(
                    action_id=f"ITR-{self._step:03d}",
                    tool="run_backtest",
                    args={"version_id": vid, "window": "val"},
                    reason=f"Evaluate {vid} on validation window",
                )

        # 4. Propose next candidate (honoring branch pivot guidance if present)
        if len(versions) < self._max_candidates and self._catalog_cursor < len(self._catalog):
            raw_item = self._catalog[self._catalog_cursor]
            self._catalog_cursor += 1
            spec = {k: v for k, v in raw_item.items() if k != "family"}
            if versions and "change_reason" in spec:
                spec["parent_version_id"] = str(versions[-1]["version_id"])
            return AgentAction(
                action_id=f"ITR-{self._step:03d}",
                tool="submit_strategy",
                args={"spec": spec},
                reason=f"Test {raw_item['family']} hypothesis",
            )

        # 5. Nominate strongest validation candidate (or no_candidate if all fail)
        best_vid = _pick_best_version(exps, window="val")
        if best_vid is not None:
            return AgentAction(
                action_id=f"ITR-{self._step:03d}",
                tool="finish",
                args={
                    "outcome": "nominate",
                    "nominated_version_id": best_vid,
                    "rationale": f"Nominating {best_vid} after dev+val screening across families.",
                },
                reason="Conclude iterative search with strongest validated candidate",
            )
        return AgentAction(
            action_id=f"ITR-{self._step:03d}",
            tool="finish",
            args={
                "outcome": "no_candidate",
                "rationale": "No candidate achieved acceptable validation metrics after costs.",
            },
            reason="Conclude with no_candidate",
        )


def _pick_best_version(experiments: list[dict[str, Any]], *, window: str) -> str | None:
    best_vid: str | None = None
    best_score: int | None = None
    for exp in experiments:
        if exp.get("window") != window or exp.get("status") != "ok":
            continue
        metrics = exp.get("metrics") or {}
        score = int(metrics.get("net_return_bps", -100_000)) - int(
            metrics.get("max_drawdown_bps", 0)
        )
        if best_score is None or score > best_score:
            best_score = score
            best_vid = str(exp["version_id"])
    return best_vid

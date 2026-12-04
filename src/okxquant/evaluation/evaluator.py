"""Independent sealed holdout evaluation and pre-nomination red-team risk screening."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from okxquant.compiler import compile_strategy_spec
from okxquant.domain.types import Candle, InstrumentSpec
from okxquant.engine import (
    BacktestConfig,
    BacktestEngine,
    BacktestMetrics,
    StressSuiteReport,
    run_cost_stress_suite,
    run_lookahead_perturbation_check,
)
from okxquant.harness.models import EvaluationProtocol, MissionStatus
from okxquant.market import ParquetDatasetStore
from okxquant.spec.dsl import StrategySpec
from okxquant.storage.sqlite_store import SQLiteHarnessStore
from okxquant.strategy.protocol import Strategy


class RedTeamCritique(BaseModel):
    """Cheap pre-nomination devil's-advocate check run before consuming sealed holdout."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    lookahead_passed: bool
    worst_stress_scenario: str
    worst_net_return_bps: int
    risks: tuple[str, ...] = Field(default=())
    recommendation: str


class EvaluationCertificate(BaseModel):
    """Immutable, independently computed verdict on the one-shot sealed holdout interval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    certificate_id: str
    mission_id: str
    version_id: str
    dataset_id: str
    sealed_lock_key: str
    protocol_hash: str
    eligible_for_paper: bool
    verdict: str
    reasons: tuple[str, ...]
    sealed_metrics: BacktestMetrics
    stress_report: StressSuiteReport
    lookahead_passed: bool
    ledger_state_hash: str
    normalized_output_hash: str
    certificate_sha256: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def run_red_team_gate(
    *,
    strategy: Strategy,
    candles: Sequence[Candle],
    instrument: InstrumentSpec,
    protocol: EvaluationProtocol,
    dataset_id: str = "inline",
) -> RedTeamCritique:
    """Adversarial self-check on visible validation data before burning sealed holdout."""
    base_cfg = BacktestConfig(fee_bps=protocol.fee_bps, slippage_bps=protocol.slippage_bps)
    stress = run_cost_stress_suite(
        strategy=strategy,
        candles=candles,
        instrument=instrument,
        base_config=base_cfg,
        dataset_id=dataset_id,
        window_label="val_redteam",
    )
    lookahead_ok = True
    if len(candles) >= 20:
        lookahead_ok = run_lookahead_perturbation_check(
            strategy=strategy,
            candles=candles,
            instrument=instrument,
            config=base_cfg,
            perturb_tail_bars=min(10, len(candles) // 4),
        ).passed

    risks: list[str] = []
    worst_scen = stress.scenarios[0]
    for s in stress.scenarios:
        if s.metrics.net_return_bps < worst_scen.metrics.net_return_bps:
            worst_scen = s
        if s.metrics.invariant_violation_count > 0:
            risks.append(f"Ledger invariant violation in stress scenario {s.scenario!r}")
        if s.metrics.max_drawdown_bps > protocol.max_drawdown_bps:
            risks.append(
                f"Scenario {s.scenario!r} drawdown {s.metrics.max_drawdown_bps}bps "
                f"exceeds limit {protocol.max_drawdown_bps}bps"
            )

    ref_scen = next((s for s in stress.scenarios if s.scenario == "ref_cost"), stress.scenarios[0])
    if ref_scen.metrics.total_fills == 0:
        risks.append("Zero fills in validation window (insufficient evidence of active edge)")
    if not lookahead_ok:
        risks.append("Failed future-price perturbation anti-lookahead check")

    passed = len(risks) == 0
    rec = (
        "Proceed to independent one-shot sealed holdout evaluation."
        if passed
        else "Hold nomination; address identified stress/risk vulnerabilities first."
    )
    return RedTeamCritique(
        passed=passed,
        lookahead_passed=lookahead_ok,
        worst_stress_scenario=worst_scen.scenario,
        worst_net_return_bps=worst_scen.metrics.net_return_bps,
        risks=tuple(risks),
        recommendation=rec,
    )


class SealedHoldoutEvaluator:
    """Isolated evaluator that alone reads sealed holdout data and issues Paper certificates."""

    def __init__(
        self,
        store: SQLiteHarnessStore,
        dataset_store: ParquetDatasetStore,
    ) -> None:
        self._store = store
        self._dataset_store = dataset_store
        self._engine = BacktestEngine()

    def evaluate_nominated(
        self,
        *,
        mission_id: str,
        manifest_path: str | Path,
        min_sealed_net_return_bps: int = -100,
    ) -> EvaluationCertificate:
        """Consume one-shot sealed holdout lock, run deterministic eval, and issue certificate."""
        spec, status, usage = self._store.get_mission(mission_id)
        if status is not MissionStatus.NOMINATED:
            raise ValueError(
                f"Independent evaluation requires NOMINATED status, got {status.value}"
            )
        if usage.sealed_evals >= spec.budget.max_sealed_evals:
            raise ValueError("Mission already exhausted max_sealed_evals")

        decision = self._store.get_latest_decision(mission_id)
        if decision is None or not decision.get("version_id"):
            raise ValueError(f"No nominated version found for mission {mission_id!r}")
        version_id = str(decision["version_id"])

        version_row = self._store.get_strategy_version(version_id)
        if version_row is None:
            raise KeyError(f"Nominated strategy version not found: {version_id!r}")

        # Acquire one-shot cross-mission sealed lock BEFORE reading sealed data
        lock_key = self._store.acquire_sealed_holdout_lock(
            mission_id=mission_id,
            version_id=version_id,
            dataset_id=spec.splits.dataset_id,
            sealed_start_ms=spec.splits.sealed_start_ms,
            sealed_end_ms=spec.splits.sealed_end_ms,
            protocol_hash=spec.protocol.protocol_hash(),
        )
        usage.sealed_evals += 1
        self._store.update_mission_state(mission_id, status=status, usage=usage)

        dsl_spec = StrategySpec.model_validate_json(version_row["spec_json"])
        compiled = compile_strategy_spec(
            dsl_spec,
            limits=spec.protocol.complexity_limits,
            allowed_instruments=set(spec.allowed_instruments),
            allowed_bars=set(spec.allowed_bars),
            max_target_bps=spec.protocol.max_target_bps,
            version_id=version_id,
        )

        manifest, sealed_candles = self._dataset_store.load_dataset(
            manifest_path,
            start_ms=spec.splits.sealed_start_ms,
            end_ms=spec.splits.sealed_end_ms,
        )
        if not sealed_candles:
            raise ValueError("Sealed holdout slice contains zero confirmed candles")

        cfg = BacktestConfig(
            fee_bps=spec.protocol.fee_bps,
            slippage_bps=spec.protocol.slippage_bps,
        )
        bt = self._engine.run(
            strategy=compiled,
            candles=sealed_candles,
            instrument=manifest.instrument,
            config=cfg,
            dataset_id=spec.splits.dataset_id,
            window_label="sealed_holdout",
            run_id=f"SEALED-{mission_id}-{version_id}",
        )
        stress = run_cost_stress_suite(
            strategy=compiled,
            candles=sealed_candles,
            instrument=manifest.instrument,
            base_config=cfg,
            dataset_id=spec.splits.dataset_id,
            window_label="sealed_holdout",
        )
        lookahead_ok = True
        if len(sealed_candles) >= 20:
            lookahead_ok = run_lookahead_perturbation_check(
                strategy=compiled,
                candles=sealed_candles,
                instrument=manifest.instrument,
                config=cfg,
                perturb_tail_bars=min(10, len(sealed_candles) // 4),
            ).passed

        reasons: list[str] = []
        if bt.metrics.invariant_violation_count > 0:
            reasons.append("Ledger invariant violations detected during sealed run")
        if not lookahead_ok:
            reasons.append("Failed future-price perturbation anti-lookahead check")
        if bt.metrics.total_fills < spec.protocol.min_trades:
            reasons.append(
                f"Sealed fills {bt.metrics.total_fills} < protocol min_trades "
                f"{spec.protocol.min_trades}"
            )
        if bt.metrics.max_drawdown_bps > spec.protocol.max_drawdown_bps:
            reasons.append(
                f"Sealed max drawdown {bt.metrics.max_drawdown_bps}bps > limit "
                f"{spec.protocol.max_drawdown_bps}bps"
            )
        if bt.metrics.net_return_bps < min_sealed_net_return_bps:
            reasons.append(
                f"Sealed net return {bt.metrics.net_return_bps}bps < floor "
                f"{min_sealed_net_return_bps}bps"
            )

        eligible = len(reasons) == 0
        verdict = "PAPER_ELIGIBLE" if eligible else "REJECTED_AT_SEALED"
        if eligible:
            reasons.append("Passed all sealed protocol, drawdown, cost, and anti-lookahead gates")

        cert_id = f"CERT-{mission_id}-{version_id}"
        sign_body = {
            "certificate_id": cert_id,
            "mission_id": mission_id,
            "version_id": version_id,
            "sealed_lock_key": lock_key,
            "verdict": verdict,
            "ledger_state_hash": bt.ledger_state_hash,
            "normalized_output_hash": bt.normalized_output_hash,
        }
        cert_sha = hashlib.sha256(
            json.dumps(sign_body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        cert = EvaluationCertificate(
            certificate_id=cert_id,
            mission_id=mission_id,
            version_id=version_id,
            dataset_id=spec.splits.dataset_id,
            sealed_lock_key=lock_key,
            protocol_hash=spec.protocol.protocol_hash(),
            eligible_for_paper=eligible,
            verdict=verdict,
            reasons=tuple(reasons),
            sealed_metrics=bt.metrics,
            stress_report=stress,
            lookahead_passed=lookahead_ok,
            ledger_state_hash=bt.ledger_state_hash,
            normalized_output_hash=bt.normalized_output_hash,
            certificate_sha256=cert_sha,
        )
        self._store.record_decision(
            decision_id=cert_id,
            mission_id=mission_id,
            version_id=version_id,
            decision_type=verdict,
            rationale="; ".join(reasons),
        )
        return cert

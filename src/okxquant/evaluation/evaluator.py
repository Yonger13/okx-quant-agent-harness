"""Independent sealed holdout evaluator with strict digest binding (R05) and check statuses."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from okxquant import __version__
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
from okxquant.harness.models import EvaluationProtocol, MissionSpec, MissionStatus
from okxquant.market import DatasetManifest, DatasetTamperError, ParquetDatasetStore
from okxquant.spec.dsl import StrategySpec
from okxquant.storage.sqlite_store import SQLiteHarnessStore
from okxquant.strategy.protocol import Strategy


class CheckStatus(StrEnum):
    PASSED = "passed"
    FAILED = "failed"
    NOT_RUN = "not_run"


class CheckOutcome(BaseModel):
    """Explicit per-check result; mandatory checks with status=not_run NEVER pass."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    mandatory: bool
    status: CheckStatus
    detail: str


class RedTeamCritique(BaseModel):
    """Pre-nomination adversarial check run on visible validation data before sealed eval."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    passed: bool
    lookahead_status: CheckStatus
    lookahead_passed: bool
    worst_stress_scenario: str
    worst_net_return_bps: int
    checks: tuple[CheckOutcome, ...] = Field(default=())
    risks: tuple[str, ...] = Field(default=())
    recommendation: str


class EvaluationCertificate(BaseModel):
    """Immutable verdict binding strategy, dataset, protocol, engine, and evidence hashes."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    certificate_id: str
    mission_id: str
    version_id: str
    dataset_id: str
    sealed_lock_key: str
    strategy_hash: str = Field(min_length=64, max_length=64)
    dataset_hash: str = Field(min_length=64, max_length=64)
    protocol_hash: str = Field(min_length=64, max_length=64)
    engine_revision: str = Field(min_length=1)
    evidence_ids: tuple[str, ...] = Field(default=())
    checks: tuple[CheckOutcome, ...] = Field(default=())
    eligible_for_paper: bool
    verdict: str
    reasons: tuple[str, ...]
    sealed_metrics: BacktestMetrics
    stress_report: StressSuiteReport
    lookahead_passed: bool
    ledger_state_hash: str
    normalized_output_hash: str
    certificate_sha256: str = Field(min_length=64, max_length=64)
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


def current_engine_revision() -> str:
    """Deterministic engine revision tag combining package version and core contract tag."""
    return f"okxquant/{__version__}:fill-v2"


def _compute_certificate_sha256(cert_fields: dict[str, object]) -> str:
    encoded = json.dumps(cert_fields, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_certificate_integrity(cert: EvaluationCertificate) -> None:
    """Recompute certificate_sha256 over all bound inputs and reject any tampering."""
    body: dict[str, object] = {
        "certificate_id": cert.certificate_id,
        "mission_id": cert.mission_id,
        "version_id": cert.version_id,
        "dataset_id": cert.dataset_id,
        "sealed_lock_key": cert.sealed_lock_key,
        "strategy_hash": cert.strategy_hash,
        "dataset_hash": cert.dataset_hash,
        "protocol_hash": cert.protocol_hash,
        "engine_revision": cert.engine_revision,
        "evidence_ids": list(cert.evidence_ids),
        "checks": [c.model_dump(mode="json") for c in cert.checks],
        "eligible_for_paper": cert.eligible_for_paper,
        "verdict": cert.verdict,
        "ledger_state_hash": cert.ledger_state_hash,
        "normalized_output_hash": cert.normalized_output_hash,
    }
    expected = _compute_certificate_sha256(body)
    if expected != cert.certificate_sha256:
        raise ValueError(
            f"Certificate {cert.certificate_id!r} failed certificate_sha256 verification"
        )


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
        scenarios=protocol.required_stress_scenarios,
    )

    checks: list[CheckOutcome] = []
    risks: list[str] = []

    # Lookahead check: if sample is too short, status is NOT_RUN (never silently passed!)
    if len(candles) >= 20:
        la_res = run_lookahead_perturbation_check(
            strategy=strategy,
            candles=candles,
            instrument=instrument,
            config=base_cfg,
            perturb_tail_bars=min(10, len(candles) // 4),
        )
        la_status = CheckStatus.PASSED if la_res.passed else CheckStatus.FAILED
        la_detail = "Future perturbation prefix matched" if la_res.passed else "Prefix drifted"
    else:
        la_status = CheckStatus.NOT_RUN
        la_detail = f"Sample too short ({len(candles)} < 20 bars) to run perturbation check"

    checks.append(
        CheckOutcome(
            name="anti_lookahead",
            mandatory=protocol.require_lookahead_check,
            status=la_status,
            detail=la_detail,
        )
    )
    if protocol.require_lookahead_check and la_status is not CheckStatus.PASSED:
        risks.append(f"Mandatory anti_lookahead check {la_status.value}: {la_detail}")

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
    dd_ok = all(s.metrics.max_drawdown_bps <= protocol.max_drawdown_bps for s in stress.scenarios)
    checks.append(
        CheckOutcome(
            name="stress_drawdown_cap",
            mandatory=True,
            status=CheckStatus.PASSED if dd_ok else CheckStatus.FAILED,
            detail=(
                f"Worst stress scenario={worst_scen.scenario} "
                f"({worst_scen.metrics.net_return_bps}bps)"
            ),
        )
    )
    has_fills = ref_scen.metrics.total_fills >= protocol.min_trades
    checks.append(
        CheckOutcome(
            name="active_validation_fills",
            mandatory=protocol.min_trades > 0,
            status=CheckStatus.PASSED if has_fills else CheckStatus.FAILED,
            detail=(
                f"ref_cost validation fills={ref_scen.metrics.total_fills} "
                f"(required >= {protocol.min_trades})"
            ),
        )
    )
    if protocol.min_trades > 0 and not has_fills:
        risks.append(
            f"Validation fills ({ref_scen.metrics.total_fills}) below protocol.min_trades "
            f"({protocol.min_trades})"
        )

    passed = len(risks) == 0 and all(
        c.status is CheckStatus.PASSED for c in checks if c.mandatory
    )
    rec = (
        "Proceed to independent one-shot sealed holdout evaluation."
        if passed
        else "Hold nomination; address identified stress/risk/lookahead gaps first."
    )
    return RedTeamCritique(
        passed=passed,
        lookahead_status=la_status,
        lookahead_passed=la_status is CheckStatus.PASSED,
        worst_stress_scenario=worst_scen.scenario,
        worst_net_return_bps=worst_scen.metrics.net_return_bps,
        checks=tuple(checks),
        risks=tuple(risks),
        recommendation=rec,
    )


def validate_mission_dataset_manifest(
    *,
    store: SQLiteHarnessStore,
    spec: MissionSpec,
    dataset_store: ParquetDatasetStore,
    manifest_path: str | Path,
) -> DatasetManifest:
    """Validate dataset ID, content hash, instrument, bar, window, and Parquet file hashes.

    Runs BEFORE acquiring any one-shot sealed holdout lock so wrong/tampered manifests fail fast
    without burning the mission's sealed evaluation opportunity.
    """
    try:
        manifest = dataset_store.verify_manifest_files(manifest_path)
    except DatasetTamperError as exc:
        raise ValueError(f"Dataset integrity check failed: {exc}") from exc

    if manifest.dataset_id != spec.splits.dataset_id:
        raise ValueError(
            f"Manifest dataset_id {manifest.dataset_id!r} does not match mission "
            f"splits.dataset_id {spec.splits.dataset_id!r}"
        )
    if manifest.instrument.inst_id not in spec.allowed_instruments:
        raise ValueError(
            f"Manifest instrument {manifest.instrument.inst_id!r} not in mission "
            f"allowed_instruments {spec.allowed_instruments}"
        )
    if manifest.bar not in spec.allowed_bars:
        raise ValueError(
            f"Manifest bar {manifest.bar.value!r} not in mission allowed_bars"
        )
    if (
        manifest.start_ts_ms > spec.splits.sealed_start_ms
        or manifest.end_ts_ms < spec.splits.sealed_end_ms
    ):
        raise ValueError(
            "Manifest coverage does not span mission sealed window "
            f"[{spec.splits.sealed_start_ms}, {spec.splits.sealed_end_ms}]"
        )

    binding = store.get_mission_binding(spec.mission_id)
    if binding is not None:
        if str(binding["dataset_id"]) != manifest.dataset_id:
            raise ValueError(
                f"Manifest dataset_id {manifest.dataset_id!r} does not match frozen mission "
                f"binding {binding['dataset_id']!r}"
            )
        actual_hash = manifest.content_hash()
        expected_hash = str(binding["dataset_content_hash"])
        if actual_hash != expected_hash:
            raise ValueError(
                f"Manifest content hash {actual_hash!r} does not match frozen mission binding "
                f"{expected_hash!r}; refusing to evaluate against altered or substituted dataset"
            )
    return manifest


class SealedHoldoutEvaluator:
    """Isolated evaluator that alone reads sealed holdout data and issues bound certificates."""

    def __init__(
        self,
        store: SQLiteHarnessStore,
        dataset_store: ParquetDatasetStore,
        *,
        engine_revision: str | None = None,
    ) -> None:
        self._store = store
        self._dataset_store = dataset_store
        self._engine_revision = engine_revision or current_engine_revision()
        self._engine = BacktestEngine()

    def _verify_nomination_evidence_intact(
        self, spec: MissionSpec, version_id: str
    ) -> None:
        """Re-verify R10 evidence validity & non-quarantine before consuming sealed lock."""
        quarantined_reason = self._store.is_version_quarantined_or_revoked(
            spec.mission_id, version_id
        )
        if quarantined_reason is not None:
            raise ValueError(
                f"Cannot certify {version_id!r}: {quarantined_reason}"
            )
        exps = self._store.list_experiments(spec.mission_id, version_id=version_id)
        ok_windows = {str(e["window_label"]) for e in exps if e["status"] == "ok"}
        if "dev" not in ok_windows or "val" not in ok_windows:
            raise ValueError(
                f"Cannot certify {version_id!r}: missing valid dev/val experiments ({ok_windows})"
            )
        stress_rows = self._store.list_evidence(
            spec.mission_id, version_id=version_id, tool_name="stress_test"
        )
        covered: set[str] = set()
        for sr in stress_rows:
            if sr["validity"] != "valid":
                continue
            sp = json.loads(sr["payload_json"])
            covered.update(str(s) for s in (sp.get("scenarios_tested") or []))
        missing_scens = [s for s in spec.protocol.required_stress_scenarios if s not in covered]
        if missing_scens:
            raise ValueError(
                f"Cannot certify {version_id!r}: missing valid stress scenarios {missing_scens}"
            )
        if spec.protocol.require_red_team_gate:
            rt_rows = self._store.list_evidence(
                spec.mission_id, version_id=version_id, tool_name="red_team_check"
            )
            if not any(
                r["validity"] == "valid" and bool(json.loads(r["payload_json"]).get("passed"))
                for r in rt_rows
            ):
                raise ValueError(
                    f"Cannot certify {version_id!r}: missing valid passed red_team_check"
                )

    def evaluate_nominated(
        self,
        *,
        mission_id: str,
        manifest_path: str | Path,
    ) -> EvaluationCertificate:
        """Validate binding & evidence BEFORE acquiring one-shot lock, then evaluate."""
        spec, status, usage = self._store.get_mission(mission_id)
        if status is not MissionStatus.NOMINATED:
            raise ValueError(
                f"Independent evaluation requires NOMINATED status, got {status.value}"
            )
        if usage.sealed_evals >= spec.budget.max_sealed_evals:
            raise ValueError("Mission already exhausted max_sealed_evals")

        decision = self._store.get_latest_decision(mission_id)
        if (
            decision is None
            or str(decision.get("decision_type")) != "nominate"
            or not decision.get("version_id")
        ):
            raise ValueError(f"No active nomination found for mission {mission_id!r}")
        version_id = str(decision["version_id"])

        version_row = self._store.get_strategy_version(version_id)
        if version_row is None:
            raise KeyError(f"Nominated strategy version not found: {version_id!r}")

        # P0-4 & P0-3 pre-lock validation: failure MUST NOT waste the one-shot sealed lock!
        self._verify_nomination_evidence_intact(spec, version_id)
        validate_mission_dataset_manifest(
            store=self._store,
            spec=spec,
            dataset_store=self._dataset_store,
            manifest_path=manifest_path,
        )

        # Acquire one-shot cross-mission sealed lock ONLY AFTER metadata & evidence verify cleanly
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
        strategy_hash = compiled.plan.canonical_hash

        manifest, sealed_candles = self._dataset_store.load_dataset(
            manifest_path,
            start_ms=spec.splits.sealed_start_ms,
            end_ms=spec.splits.sealed_end_ms,
        )
        if not sealed_candles:
            raise ValueError("Sealed holdout slice contains zero confirmed candles")

        # Bind actual manifest content + instrument rules + chronological splits into dataset_hash
        ds_digest_payload = {
            "manifest_hash": manifest.content_hash(),
            "instrument": manifest.instrument.model_dump(mode="json"),
            "splits": spec.splits.model_dump(mode="json"),
        }
        dataset_hash = hashlib.sha256(
            json.dumps(ds_digest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        cfg = BacktestConfig(
            fee_bps=spec.protocol.fee_bps,
            slippage_bps=spec.protocol.slippage_bps,
        )
        sealed_run_id = f"SEALED-{mission_id}-{version_id}"
        bt = self._engine.run(
            strategy=compiled,
            candles=sealed_candles,
            instrument=manifest.instrument,
            config=cfg,
            dataset_id=spec.splits.dataset_id,
            window_label="sealed_holdout",
            run_id=sealed_run_id,
        )
        stress = run_cost_stress_suite(
            strategy=compiled,
            candles=sealed_candles,
            instrument=manifest.instrument,
            base_config=cfg,
            dataset_id=spec.splits.dataset_id,
            window_label="sealed_holdout",
            scenarios=spec.protocol.required_stress_scenarios,
        )

        checks: list[CheckOutcome] = []

        # 1. Ledger invariants
        inv_ok = bt.metrics.invariant_violation_count == 0
        checks.append(
            CheckOutcome(
                name="ledger_invariants",
                mandatory=True,
                status=CheckStatus.PASSED if inv_ok else CheckStatus.FAILED,
                detail=f"violations={bt.metrics.invariant_violation_count}",
            )
        )

        # 2. Anti-lookahead perturbation (mandatory NOT_RUN -> fails eligibility!)
        if len(sealed_candles) >= 20:
            la = run_lookahead_perturbation_check(
                strategy=compiled,
                candles=sealed_candles,
                instrument=manifest.instrument,
                config=cfg,
                perturb_tail_bars=min(10, len(sealed_candles) // 4),
            )
            la_status = CheckStatus.PASSED if la.passed else CheckStatus.FAILED
            la_detail = (
                "Prefix identical under tail perturbation" if la.passed else "Lookahead leak"
            )
        else:
            la_status = CheckStatus.NOT_RUN
            la_detail = f"Sealed window too short ({len(sealed_candles)} < 20 bars)"
        checks.append(
            CheckOutcome(
                name="anti_lookahead",
                mandatory=spec.protocol.require_lookahead_check,
                status=la_status,
                detail=la_detail,
            )
        )

        # 3. Minimum trades
        trades_ok = bt.metrics.total_fills >= spec.protocol.min_trades
        checks.append(
            CheckOutcome(
                name="min_trades",
                mandatory=True,
                status=CheckStatus.PASSED if trades_ok else CheckStatus.FAILED,
                detail=f"fills={bt.metrics.total_fills}, min_trades={spec.protocol.min_trades}",
            )
        )

        # 4. Drawdown cap
        dd_ok = bt.metrics.max_drawdown_bps <= spec.protocol.max_drawdown_bps
        checks.append(
            CheckOutcome(
                name="max_drawdown",
                mandatory=True,
                status=CheckStatus.PASSED if dd_ok else CheckStatus.FAILED,
                detail=(
                    f"drawdown={bt.metrics.max_drawdown_bps}bps, "
                    f"cap={spec.protocol.max_drawdown_bps}bps"
                ),
            )
        )

        # 5. Locked protocol minimum sealed net return (no ad-hoc caller override!)
        ret_floor = spec.protocol.min_sealed_net_return_bps
        ret_ok = bt.metrics.net_return_bps >= ret_floor
        checks.append(
            CheckOutcome(
                name="min_sealed_net_return",
                mandatory=True,
                status=CheckStatus.PASSED if ret_ok else CheckStatus.FAILED,
                detail=f"net_return={bt.metrics.net_return_bps}bps, floor={ret_floor}bps",
            )
        )

        # 6. Stress scenarios must have zero invariant violations & stay within drawdown cap
        stress_ok = all(
            s.metrics.invariant_violation_count == 0
            and s.metrics.max_drawdown_bps <= spec.protocol.max_drawdown_bps
            for s in stress.scenarios
        )
        checks.append(
            CheckOutcome(
                name="stress_suite_gates",
                mandatory=True,
                status=CheckStatus.PASSED if stress_ok else CheckStatus.FAILED,
                detail=f"checked scenarios={[s.scenario for s in stress.scenarios]}",
            )
        )

        failed_mandatory = [c for c in checks if c.mandatory and c.status is not CheckStatus.PASSED]
        eligible = len(failed_mandatory) == 0
        verdict = "PAPER_ELIGIBLE" if eligible else "REJECTED_AT_SEALED"
        reasons = (
            ("Passed all mandatory protocol, drawdown, stress, and anti-lookahead checks",)
            if eligible
            else tuple(f"{c.name} [{c.status.value}]: {c.detail}" for c in failed_mandatory)
        )

        prior_exps = self._store.list_experiments(mission_id, version_id=version_id)
        evidence_ids = tuple([e["experiment_id"] for e in prior_exps] + [sealed_run_id])

        cert_id = f"CERT-{mission_id}-{version_id}"
        protocol_hash = spec.protocol.protocol_hash()
        sign_body: dict[str, object] = {
            "certificate_id": cert_id,
            "mission_id": mission_id,
            "version_id": version_id,
            "dataset_id": spec.splits.dataset_id,
            "sealed_lock_key": lock_key,
            "strategy_hash": strategy_hash,
            "dataset_hash": dataset_hash,
            "protocol_hash": protocol_hash,
            "engine_revision": self._engine_revision,
            "evidence_ids": list(evidence_ids),
            "checks": [c.model_dump(mode="json") for c in checks],
            "eligible_for_paper": eligible,
            "verdict": verdict,
            "ledger_state_hash": bt.ledger_state_hash,
            "normalized_output_hash": bt.normalized_output_hash,
        }
        cert_sha = _compute_certificate_sha256(sign_body)

        cert = EvaluationCertificate(
            certificate_id=cert_id,
            mission_id=mission_id,
            version_id=version_id,
            dataset_id=spec.splits.dataset_id,
            sealed_lock_key=lock_key,
            strategy_hash=strategy_hash,
            dataset_hash=dataset_hash,
            protocol_hash=protocol_hash,
            engine_revision=self._engine_revision,
            evidence_ids=evidence_ids,
            checks=tuple(checks),
            eligible_for_paper=eligible,
            verdict=verdict,
            reasons=reasons,
            sealed_metrics=bt.metrics,
            stress_report=stress,
            lookahead_passed=la_status is CheckStatus.PASSED,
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

"""Tamper-verified immutable StrategyRelease packages with strict certificate binding (R05)."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from okxquant.compiler import CompiledDslStrategy, compile_strategy_spec
from okxquant.evaluation.evaluator import (
    CheckStatus,
    EvaluationCertificate,
    current_engine_revision,
    verify_certificate_integrity,
)
from okxquant.spec.dsl import StrategySpec
from okxquant.storage.sqlite_store import SQLiteHarnessStore


class ReleaseEnv(StrEnum):
    """Only simulated environments are permitted in v0.3 (no live real-money env)."""

    PAPER = "paper"
    DEMO = "demo"


class ReleaseIntegrityError(RuntimeError):
    """Raised when a StrategyRelease package hash, certificate, or version binding fails."""


class DemoPromotionEvidence(BaseModel):
    """Explicit binding of Paper soak, reconciliation, and operator auth to one release."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    paper_release_id: str = Field(min_length=1)
    paper_run_id: str = Field(min_length=1)
    reconcile_report_hash: str = Field(min_length=8)
    authorized_by: str = Field(min_length=1)
    authorization_note: str = Field(min_length=3)


class StrategyRelease(BaseModel):
    """Immutable frozen strategy package loaded by Paper/Demo trading engines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "release/2"
    release_id: str = Field(min_length=1)
    mission_id: str = Field(min_length=1)
    version_id: str = Field(min_length=1)
    spec: StrategySpec
    canonical_hash: str = Field(min_length=64, max_length=64)
    dataset_hash: str = Field(min_length=64, max_length=64)
    protocol_hash: str = Field(min_length=64, max_length=64)
    engine_revision: str = Field(min_length=1)
    evidence_ids: tuple[str, ...] = Field(default=())
    certificate_id: str = Field(min_length=1)
    certificate_sha256: str = Field(min_length=64, max_length=64)
    approved_env: ReleaseEnv
    demo_promotion: DemoPromotionEvidence | None = None
    rollback_release_id: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    package_sha256: str = Field(min_length=64, max_length=64)


def _compute_package_hash(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ReleaseRegistry:
    """Persists, promotes, and verifies immutable frozen strategy packages (R05)."""

    def __init__(
        self,
        root_dir: str | Path,
        *,
        expected_engine_revision: str | None = None,
    ) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)
        self._expected_engine_revision = expected_engine_revision or current_engine_revision()

    def freeze_for_paper(
        self,
        *,
        certificate: EvaluationCertificate,
        spec: StrategySpec | None = None,
        store: SQLiteHarnessStore | None = None,
        rollback_release_id: str | None = None,
    ) -> tuple[Path, StrategyRelease]:
        """Issue an immutable PAPER release strictly matching the evaluated certificate (R05).

        Caller may pass ``store`` to resolve the frozen evaluated strategy directly by
        ``certificate.version_id``, or pass ``spec`` — in BOTH cases the recomputed canonical
        DSL hash MUST match ``certificate.strategy_hash`` byte-for-byte.
        """
        try:
            verify_certificate_integrity(certificate)
        except ValueError as exc:
            raise ReleaseIntegrityError(str(exc)) from exc

        if not certificate.eligible_for_paper or certificate.verdict != "PAPER_ELIGIBLE":
            raise ReleaseIntegrityError(
                f"Cannot freeze release without PAPER_ELIGIBLE certificate "
                f"(got {certificate.verdict!r})"
            )

        unmet = [
            c.name
            for c in certificate.checks
            if c.mandatory and c.status is not CheckStatus.PASSED
        ]
        if unmet:
            raise ReleaseIntegrityError(
                f"Certificate {certificate.certificate_id!r} has unmet mandatory checks: {unmet}"
            )

        if certificate.engine_revision != self._expected_engine_revision:
            raise ReleaseIntegrityError(
                f"Engine revision mismatch: certificate={certificate.engine_revision!r}, "
                f"registry={self._expected_engine_revision!r}"
            )

        resolved_spec = spec
        if store is not None:
            revoked_reason = store.is_version_quarantined_or_revoked(
                certificate.mission_id, certificate.version_id
            )
            if revoked_reason is not None:
                raise ReleaseIntegrityError(
                    f"Cannot freeze {certificate.version_id!r}: {revoked_reason}"
                )
            row = store.get_strategy_version(certificate.version_id)
            if row is None or row["mission_id"] != certificate.mission_id:
                raise ReleaseIntegrityError(
                    f"Version {certificate.version_id!r} not found for mission "
                    f"{certificate.mission_id!r}"
                )
            stored_spec = StrategySpec.model_validate_json(row["spec_json"])
            if resolved_spec is not None and stored_spec != resolved_spec:
                raise ReleaseIntegrityError(
                    "Provided working-copy StrategySpec diverges from frozen store version"
                )
            resolved_spec = stored_spec

        if resolved_spec is None:
            raise ReleaseIntegrityError(
                "Either frozen store or matching StrategySpec must be supplied"
            )

        compiled = compile_strategy_spec(resolved_spec, version_id=certificate.version_id)
        if compiled.plan.canonical_hash != certificate.strategy_hash:
            raise ReleaseIntegrityError(
                f"Strategy canonical_hash {compiled.plan.canonical_hash!r} does NOT match "
                f"certificate.strategy_hash {certificate.strategy_hash!r}; "
                "refusing to publish un-evaluated strategy modification"
            )

        release_id = f"REL-PAPER-{certificate.version_id}-{compiled.plan.canonical_hash[:8]}"
        return self._write_release(
            release_id=release_id,
            mission_id=certificate.mission_id,
            version_id=certificate.version_id,
            spec=resolved_spec,
            canonical_hash=compiled.plan.canonical_hash,
            dataset_hash=certificate.dataset_hash,
            protocol_hash=certificate.protocol_hash,
            engine_revision=certificate.engine_revision,
            evidence_ids=certificate.evidence_ids,
            certificate_id=certificate.certificate_id,
            certificate_sha256=certificate.certificate_sha256,
            approved_env=ReleaseEnv.PAPER,
            demo_promotion=None,
            rollback_release_id=rollback_release_id,
        )

    def promote_to_demo(
        self,
        paper_release: StrategyRelease,
        *,
        paper_soak_passed: bool,
        reconcile_clean: bool,
        user_demo_authorized: bool,
        paper_run_id: str = "paper-verified",
        reconcile_report_hash: str = "reconcile-clean",
        authorized_by: str = "operator",
        authorization_note: str = "Approved for simulated Demo environment",
    ) -> tuple[Path, StrategyRelease]:
        """Enforce Section 05: Demo promotion binds Paper run, clean reconcile, and operator."""
        if paper_release.approved_env is not ReleaseEnv.PAPER:
            raise ReleaseIntegrityError("Demo promotion requires an existing PAPER release")
        if not paper_soak_passed:
            raise ReleaseIntegrityError("Demo promotion blocked: Paper soak test not passed")
        if not reconcile_clean:
            raise ReleaseIntegrityError("Demo promotion blocked: Reconciliation not clean")
        if not user_demo_authorized:
            raise ReleaseIntegrityError("Demo promotion blocked: Explicit user Demo auth required")

        self.verify_release(paper_release)
        promo = DemoPromotionEvidence(
            paper_release_id=paper_release.release_id,
            paper_run_id=paper_run_id,
            reconcile_report_hash=reconcile_report_hash,
            authorized_by=authorized_by,
            authorization_note=authorization_note,
        )
        release_id = f"REL-DEMO-{paper_release.version_id}-{paper_release.canonical_hash[:8]}"
        return self._write_release(
            release_id=release_id,
            mission_id=paper_release.mission_id,
            version_id=paper_release.version_id,
            spec=paper_release.spec,
            canonical_hash=paper_release.canonical_hash,
            dataset_hash=paper_release.dataset_hash,
            protocol_hash=paper_release.protocol_hash,
            engine_revision=paper_release.engine_revision,
            evidence_ids=paper_release.evidence_ids,
            certificate_id=paper_release.certificate_id,
            certificate_sha256=paper_release.certificate_sha256,
            approved_env=ReleaseEnv.DEMO,
            demo_promotion=promo,
            rollback_release_id=paper_release.release_id,
        )

    def _write_release(
        self,
        *,
        release_id: str,
        mission_id: str,
        version_id: str,
        spec: StrategySpec,
        canonical_hash: str,
        dataset_hash: str,
        protocol_hash: str,
        engine_revision: str,
        evidence_ids: tuple[str, ...],
        certificate_id: str,
        certificate_sha256: str,
        approved_env: ReleaseEnv,
        demo_promotion: DemoPromotionEvidence | None,
        rollback_release_id: str | None,
    ) -> tuple[Path, StrategyRelease]:
        created_at = datetime.now(UTC).isoformat()
        body: dict[str, object] = {
            "schema_version": "release/2",
            "release_id": release_id,
            "mission_id": mission_id,
            "version_id": version_id,
            "spec": spec.model_dump(mode="json", by_alias=True),
            "canonical_hash": canonical_hash,
            "dataset_hash": dataset_hash,
            "protocol_hash": protocol_hash,
            "engine_revision": engine_revision,
            "evidence_ids": list(evidence_ids),
            "certificate_id": certificate_id,
            "certificate_sha256": certificate_sha256,
            "approved_env": approved_env.value,
            "demo_promotion": (
                demo_promotion.model_dump(mode="json") if demo_promotion is not None else None
            ),
            "rollback_release_id": rollback_release_id,
            "created_at": created_at,
        }
        pkg_hash = _compute_package_hash(body)
        release = StrategyRelease(
            release_id=release_id,
            mission_id=mission_id,
            version_id=version_id,
            spec=spec,
            canonical_hash=canonical_hash,
            dataset_hash=dataset_hash,
            protocol_hash=protocol_hash,
            engine_revision=engine_revision,
            evidence_ids=evidence_ids,
            certificate_id=certificate_id,
            certificate_sha256=certificate_sha256,
            approved_env=approved_env,
            demo_promotion=demo_promotion,
            rollback_release_id=rollback_release_id,
            created_at=created_at,
            package_sha256=pkg_hash,
        )
        out_path = self._root / f"{release_id}.json"
        tmp_path = self._root / f".{release_id}.{os.getpid()}.tmp.json"
        tmp_path.write_text(
            release.model_dump_json(indent=2, by_alias=True) + "\n", encoding="utf-8"
        )
        os.replace(tmp_path, out_path)
        return out_path, release

    def verify_release(
        self,
        release: StrategyRelease,
        *,
        expected_dataset_hash: str | None = None,
        expected_engine_revision: str | None = None,
    ) -> CompiledDslStrategy:
        """Verify SHA-256 package integrity, DSL canonical hash, and optional dataset/engine."""
        body: dict[str, object] = {
            "schema_version": release.schema_version,
            "release_id": release.release_id,
            "mission_id": release.mission_id,
            "version_id": release.version_id,
            "spec": release.spec.model_dump(mode="json", by_alias=True),
            "canonical_hash": release.canonical_hash,
            "dataset_hash": release.dataset_hash,
            "protocol_hash": release.protocol_hash,
            "engine_revision": release.engine_revision,
            "evidence_ids": list(release.evidence_ids),
            "certificate_id": release.certificate_id,
            "certificate_sha256": release.certificate_sha256,
            "approved_env": release.approved_env.value,
            "demo_promotion": (
                release.demo_promotion.model_dump(mode="json")
                if release.demo_promotion is not None
                else None
            ),
            "rollback_release_id": release.rollback_release_id,
            "created_at": release.created_at,
        }
        expected_pkg = _compute_package_hash(body)
        if expected_pkg != release.package_sha256:
            raise ReleaseIntegrityError(
                f"Release {release.release_id!r} failed package_sha256 integrity check"
            )
        if expected_dataset_hash is not None and release.dataset_hash != expected_dataset_hash:
            raise ReleaseIntegrityError(
                f"Release {release.release_id!r} dataset_hash mismatch"
            )
        if (
            expected_engine_revision is not None
            and release.engine_revision != expected_engine_revision
        ):
            raise ReleaseIntegrityError(
                f"Release {release.release_id!r} engine_revision mismatch"
            )
        compiled = compile_strategy_spec(release.spec, version_id=release.version_id)
        if compiled.plan.canonical_hash != release.canonical_hash:
            raise ReleaseIntegrityError(
                f"Release {release.release_id!r} DSL canonical_hash mismatch"
            )
        return compiled

    def load_and_verify(
        self,
        release_path: str | Path,
        *,
        required_env: ReleaseEnv | None = None,
        expected_dataset_hash: str | None = None,
        expected_engine_revision: str | None = None,
    ) -> tuple[StrategyRelease, CompiledDslStrategy]:
        release = StrategyRelease.model_validate_json(
            Path(release_path).read_text(encoding="utf-8")
        )
        if required_env is not None and release.approved_env is not required_env:
            raise ReleaseIntegrityError(
                f"Release {release.release_id!r} approved for {release.approved_env.value!r}, "
                f"not {required_env.value!r}"
            )
        compiled = self.verify_release(
            release,
            expected_dataset_hash=expected_dataset_hash,
            expected_engine_revision=expected_engine_revision,
        )
        return release, compiled

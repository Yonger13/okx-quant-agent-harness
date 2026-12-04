"""Tamper-verified immutable StrategyRelease packages for Paper and OKX Demo handoff."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from okxquant.compiler import CompiledDslStrategy, compile_strategy_spec
from okxquant.evaluation.evaluator import EvaluationCertificate
from okxquant.spec.dsl import StrategySpec


class ReleaseEnv(StrEnum):
    """Only simulated environments are permitted in v0.1/v0.2 (no live real-money env)."""

    PAPER = "paper"
    DEMO = "demo"


class ReleaseIntegrityError(RuntimeError):
    """Raised when a StrategyRelease package hash or eligibility gate fails."""


class StrategyRelease(BaseModel):
    """Immutable frozen strategy package loaded by Paper/Demo trading engines."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "release/1"
    release_id: str = Field(min_length=1)
    mission_id: str = Field(min_length=1)
    version_id: str = Field(min_length=1)
    spec: StrategySpec
    canonical_hash: str = Field(min_length=64, max_length=64)
    certificate_id: str = Field(min_length=1)
    certificate_sha256: str = Field(min_length=64, max_length=64)
    approved_env: ReleaseEnv
    rollback_release_id: str | None = None
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    package_sha256: str = Field(min_length=64, max_length=64)


def _compute_package_hash(payload: dict[str, object]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class ReleaseRegistry:
    """Persists, promotes, and verifies immutable frozen strategy packages."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    def freeze_for_paper(
        self,
        *,
        spec: StrategySpec,
        certificate: EvaluationCertificate,
        rollback_release_id: str | None = None,
    ) -> tuple[Path, StrategyRelease]:
        """Issue an immutable PAPER release strictly after a PAPER_ELIGIBLE certificate."""
        if not certificate.eligible_for_paper or certificate.verdict != "PAPER_ELIGIBLE":
            raise ReleaseIntegrityError(
                f"Cannot freeze release without PAPER_ELIGIBLE certificate "
                f"(got {certificate.verdict!r})"
            )
        compiled = compile_strategy_spec(spec, version_id=certificate.version_id)
        release_id = f"REL-PAPER-{certificate.version_id}-{compiled.plan.canonical_hash[:8]}"
        return self._write_release(
            release_id=release_id,
            mission_id=certificate.mission_id,
            version_id=certificate.version_id,
            spec=spec,
            canonical_hash=compiled.plan.canonical_hash,
            certificate_id=certificate.certificate_id,
            certificate_sha256=certificate.certificate_sha256,
            approved_env=ReleaseEnv.PAPER,
            rollback_release_id=rollback_release_id,
        )

    def promote_to_demo(
        self,
        paper_release: StrategyRelease,
        *,
        paper_soak_passed: bool,
        reconcile_clean: bool,
        user_demo_authorized: bool,
    ) -> tuple[Path, StrategyRelease]:
        """Enforce Section 05 Rule 4: Demo requires Paper soak + clean reconcile + user auth."""
        if paper_release.approved_env is not ReleaseEnv.PAPER:
            raise ReleaseIntegrityError("Demo promotion requires an existing PAPER release")
        if not paper_soak_passed:
            raise ReleaseIntegrityError("Demo promotion blocked: Paper soak test not passed")
        if not reconcile_clean:
            raise ReleaseIntegrityError("Demo promotion blocked: Reconciliation not clean")
        if not user_demo_authorized:
            raise ReleaseIntegrityError("Demo promotion blocked: Explicit user Demo auth required")

        self.verify_release(paper_release)
        release_id = f"REL-DEMO-{paper_release.version_id}-{paper_release.canonical_hash[:8]}"
        return self._write_release(
            release_id=release_id,
            mission_id=paper_release.mission_id,
            version_id=paper_release.version_id,
            spec=paper_release.spec,
            canonical_hash=paper_release.canonical_hash,
            certificate_id=paper_release.certificate_id,
            certificate_sha256=paper_release.certificate_sha256,
            approved_env=ReleaseEnv.DEMO,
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
        certificate_id: str,
        certificate_sha256: str,
        approved_env: ReleaseEnv,
        rollback_release_id: str | None,
    ) -> tuple[Path, StrategyRelease]:
        created_at = datetime.now(UTC).isoformat()
        body: dict[str, object] = {
            "schema_version": "release/1",
            "release_id": release_id,
            "mission_id": mission_id,
            "version_id": version_id,
            "spec": spec.model_dump(mode="json", by_alias=True),
            "canonical_hash": canonical_hash,
            "certificate_id": certificate_id,
            "certificate_sha256": certificate_sha256,
            "approved_env": approved_env.value,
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
            certificate_id=certificate_id,
            certificate_sha256=certificate_sha256,
            approved_env=approved_env,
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

    def verify_release(self, release: StrategyRelease) -> CompiledDslStrategy:
        """Verify SHA-256 package integrity and canonical DSL hash before engine execution."""
        body: dict[str, object] = {
            "schema_version": release.schema_version,
            "release_id": release.release_id,
            "mission_id": release.mission_id,
            "version_id": release.version_id,
            "spec": release.spec.model_dump(mode="json", by_alias=True),
            "canonical_hash": release.canonical_hash,
            "certificate_id": release.certificate_id,
            "certificate_sha256": release.certificate_sha256,
            "approved_env": release.approved_env.value,
            "rollback_release_id": release.rollback_release_id,
            "created_at": release.created_at,
        }
        expected_pkg = _compute_package_hash(body)
        if expected_pkg != release.package_sha256:
            raise ReleaseIntegrityError(
                f"Release {release.release_id!r} failed package_sha256 integrity check"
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
    ) -> tuple[StrategyRelease, CompiledDslStrategy]:
        release = StrategyRelease.model_validate_json(
            Path(release_path).read_text(encoding="utf-8")
        )
        if required_env is not None and release.approved_env is not required_env:
            raise ReleaseIntegrityError(
                f"Release {release.release_id!r} approved for {release.approved_env.value!r}, "
                f"not {required_env.value!r}"
            )
        compiled = self.verify_release(release)
        return release, compiled

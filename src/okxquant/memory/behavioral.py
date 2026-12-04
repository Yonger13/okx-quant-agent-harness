"""Dev-window behavioral similarity deduplication and hypothesis-rule alignment checks."""

from __future__ import annotations

import math
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from okxquant.domain.types import ZERO, StrictDecimal
from okxquant.engine.models import BacktestResult
from okxquant.spec.dsl import StrategySpec


class BehavioralFingerprint(BaseModel):
    """Behavior signature captured strictly on the fixed development window (never sealed)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version_id: str
    window_label: str
    exposure_series_bps: tuple[int, ...]
    trigger_timestamps: tuple[int, ...]
    turnover_quote: StrictDecimal
    fill_count: int = Field(ge=0)


class BehavioralSimilarity(BaseModel):
    """Pairwise behavioral proximity between two candidates on the same dev window."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    left_version_id: str
    right_version_id: str
    exposure_cosine: float = Field(ge=0.0, le=1.0)
    trigger_jaccard: float = Field(ge=0.0, le=1.0)
    turnover_proximity: float = Field(ge=0.0, le=1.0)
    combined_score: float = Field(ge=0.0, le=1.0)
    is_near_duplicate: bool
    caveat: str = (
        "Measured strictly on dev window; does not guarantee equivalence in unseen regimes."
    )


class AlignmentReport(BaseModel):
    """AlphaAgent-inspired check verifying stated change_reason matches actual rule diff."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    aligned: bool
    changed_fields: tuple[str, ...]
    warnings: tuple[str, ...] = Field(default=())


def extract_behavioral_fingerprint(
    version_id: str,
    result: BacktestResult,
) -> BehavioralFingerprint:
    """Derive exposure trajectory, trigger timestamps, and turnover from a dev BacktestResult."""
    if result.window_label.startswith("sealed"):
        raise ValueError("Behavioral deduplication must never consume sealed holdout results")

    exposure_bps: list[int] = []
    for pt in result.equity_curve:
        if pt.equity_quote > ZERO:
            pos_val = pt.base_total * pt.close_price
            bps = int((pos_val / pt.equity_quote) * Decimal("10000"))
        else:
            bps = 0
        exposure_bps.append(max(0, min(10_000, bps)))

    triggers = tuple(sorted({o.created_bar_ts_ms for o in result.orders}))
    return BehavioralFingerprint(
        version_id=version_id,
        window_label=result.window_label,
        exposure_series_bps=tuple(exposure_bps),
        trigger_timestamps=triggers,
        turnover_quote=result.metrics.turnover_quote,
        fill_count=result.metrics.total_fills,
    )


def compute_behavioral_similarity(
    left: BehavioralFingerprint,
    right: BehavioralFingerprint,
    *,
    near_duplicate_threshold: float = 0.90,
) -> BehavioralSimilarity:
    """Measure exposure cosine, trigger Jaccard, and turnover proximity on aligned dev bars."""
    n = min(len(left.exposure_series_bps), len(right.exposure_series_bps))
    if n == 0:
        exp_cos = 1.0
    else:
        lv = left.exposure_series_bps[:n]
        rv = right.exposure_series_bps[:n]
        dot = sum(a * b for a, b in zip(lv, rv, strict=True))
        norm_l = math.sqrt(sum(a * a for a in lv))
        norm_r = math.sqrt(sum(b * b for b in rv))
        if norm_l == 0.0 and norm_r == 0.0:
            exp_cos = 1.0
        elif norm_l == 0.0 or norm_r == 0.0:
            exp_cos = 0.0
        else:
            exp_cos = max(0.0, min(1.0, dot / (norm_l * norm_r)))

    set_l = set(left.trigger_timestamps)
    set_r = set(right.trigger_timestamps)
    trig_jaccard = 1.0 if not set_l and not set_r else len(set_l & set_r) / len(set_l | set_r)

    max_turn = max(left.turnover_quote, right.turnover_quote)
    if max_turn == ZERO:
        turn_prox = 1.0
    else:
        diff = abs(left.turnover_quote - right.turnover_quote)
        turn_prox = max(0.0, min(1.0, float(Decimal("1") - (diff / max_turn))))

    combined = round(0.50 * exp_cos + 0.30 * trig_jaccard + 0.20 * turn_prox, 4)
    return BehavioralSimilarity(
        left_version_id=left.version_id,
        right_version_id=right.version_id,
        exposure_cosine=round(exp_cos, 4),
        trigger_jaccard=round(trig_jaccard, 4),
        turnover_proximity=round(turn_prox, 4),
        combined_score=combined,
        is_near_duplicate=combined >= near_duplicate_threshold,
    )


def check_hypothesis_rule_alignment(
    parent: StrategySpec,
    child: StrategySpec,
) -> AlignmentReport:
    """Verify claimed change_reason / hypothesis corresponds to actual modified rule fields."""
    changed: list[str] = []
    for field in (
        "enter",
        "exit",
        "target_bps",
        "cooldown_bars",
        "stop_loss_bps",
        "trailing_stop_bps",
        "execution_policy",
    ):
        if getattr(parent, field) != getattr(child, field):
            changed.append(field)

    warnings: list[str] = []
    text = f"{child.hypothesis} {child.change_reason or ''}".lower()

    if not changed:
        warnings.append("No structural or parameter differences relative to parent version.")
    if ("cooldown" in text or "冷却" in text) and "cooldown_bars" not in changed:
        warnings.append("Claimed cooldown adjustment, but cooldown_bars was unchanged.")
    if ("stop" in text or "止损" in text) and not (
        {"stop_loss_bps", "trailing_stop_bps", "exit"} & set(changed)
    ):
        warnings.append(
            "Claimed stop/exit risk adjustment, but stop and exit rules were unchanged."
        )
    if ("exit" in text or "退出" in text) and not (
        {"exit", "stop_loss_bps", "trailing_stop_bps", "cooldown_bars"} & set(changed)
    ):
        warnings.append("Claimed exit modification, but exit-related fields were unchanged.")
    if ("volume" in text or "放量" in text) and "enter" not in changed:
        warnings.append("Claimed volume/entry filter update, but enter expression was unchanged.")

    return AlignmentReport(
        aligned=len(warnings) == 0,
        changed_fields=tuple(changed),
        warnings=tuple(warnings),
    )

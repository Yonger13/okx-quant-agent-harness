"""Market candle validation, conflict detection, gap reporting, and dataset manifests."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field

from okxquant.domain.types import BarInterval, Candle, InstrumentSpec


class CandleConflictError(ValueError):
    """Raised when two confirmed candles at the same timestamp carry conflicting OHLCV values."""

    def __init__(self, *, open_ts_ms: int, existing: Candle, incoming: Candle) -> None:
        self.open_ts_ms = open_ts_ms
        self.existing = existing
        self.incoming = incoming
        super().__init__(
            f"Conflicting confirmed candles at open_ts_ms={open_ts_ms}: "
            f"existing close={existing.close}, incoming close={incoming.close}"
        )


class GapRange(BaseModel):
    """Explicit missing timestamp range (never silently forward-filled)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    start_ts_ms: int = Field(ge=0)
    end_ts_ms: int = Field(gt=0)
    missing_bars: int = Field(ge=1)


class DataQualityReport(BaseModel):
    """Machine-readable market coverage and integrity audit."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    expected_bars: int = Field(ge=0)
    actual_bars: int = Field(ge=0)
    duplicate_count: int = Field(ge=0)
    unconfirmed_dropped: int = Field(ge=0)
    gaps: tuple[GapRange, ...] = Field(default=())

    @property
    def missing_bars_total(self) -> int:
        return sum(g.missing_bars for g in self.gaps)

    @property
    def is_complete(self) -> bool:
        return self.expected_bars > 0 and self.actual_bars == self.expected_bars and not self.gaps


class DatasetFileEntry(BaseModel):
    """SHA-256 verified Parquet partition reference inside a DatasetManifest."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rel_path: str = Field(min_length=1)
    sha256: str = Field(min_length=64, max_length=64)
    row_count: int = Field(ge=0)
    start_ts_ms: int = Field(ge=0)
    end_ts_ms: int = Field(gt=0)


class DatasetManifest(BaseModel):
    """Immutable published dataset manifest bound to backtest runs."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    schema_version: str = "dataset/1"
    dataset_id: str = Field(min_length=1)
    env: str = Field(min_length=1)
    inst_id: str = Field(min_length=3)
    bar: BarInterval
    start_ts_ms: int = Field(ge=0)
    end_ts_ms: int = Field(gt=0)
    instrument: InstrumentSpec
    quality: DataQualityReport
    files: tuple[DatasetFileEntry, ...] = Field(default=())
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    virtual_visibility_assumption: str = "bar_close_ts_ms"

    def content_hash(self) -> str:
        payload = {
            "dataset_id": self.dataset_id,
            "env": self.env,
            "inst_id": self.inst_id,
            "bar": self.bar.value,
            "start_ts_ms": self.start_ts_ms,
            "end_ts_ms": self.end_ts_ms,
            "files": [f.model_dump(mode="json") for f in self.files],
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


def _ohlcv_equal(a: Candle, b: Candle) -> bool:
    return (
        a.open == b.open
        and a.high == b.high
        and a.low == b.low
        and a.close == b.close
        and a.volume == b.volume
        and a.close_ts_ms == b.close_ts_ms
    )


def validate_and_deduplicate_candles(
    candles: Iterable[Candle],
    *,
    inst_id: str,
    bar: BarInterval,
    start_ts_ms: int,
    end_ts_ms: int,
) -> tuple[tuple[Candle, ...], DataQualityReport]:
    """Validate, deduplicate, detect conflicts, and report gaps across [start_ts_ms, end_ts_ms)."""
    step = bar.duration_ms
    if end_ts_ms <= start_ts_ms:
        raise ValueError("end_ts_ms must be strictly greater than start_ts_ms")
    if start_ts_ms % step != 0 or end_ts_ms % step != 0:
        raise ValueError(
            f"Interval [{start_ts_ms}, {end_ts_ms}) must align to bar duration {step}ms"
        )

    by_open_ts: dict[int, Candle] = {}
    duplicates = 0
    unconfirmed_dropped = 0

    for candle in candles:
        if not candle.confirm:
            unconfirmed_dropped += 1
            continue
        if candle.inst_id != inst_id or candle.bar != bar:
            raise ValueError(
                f"Unexpected candle ({candle.inst_id}, {candle.bar.value}); "
                f"expected ({inst_id}, {bar.value})"
            )
        if candle.open_ts_ms < start_ts_ms or candle.open_ts_ms >= end_ts_ms:
            continue
        if candle.open_ts_ms % step != 0 or candle.close_ts_ms != candle.open_ts_ms + step:
            raise ValueError(
                f"Unaligned candle timestamps: open={candle.open_ts_ms}, close={candle.close_ts_ms}"
            )

        existing = by_open_ts.get(candle.open_ts_ms)
        if existing is not None:
            if _ohlcv_equal(existing, candle):
                duplicates += 1
                continue
            raise CandleConflictError(
                open_ts_ms=candle.open_ts_ms,
                existing=existing,
                incoming=candle,
            )
        by_open_ts[candle.open_ts_ms] = candle

    expected_bars = (end_ts_ms - start_ts_ms) // step
    ordered = tuple(by_open_ts[ts] for ts in sorted(by_open_ts))

    # Build explicit gap ranges without silently inventing prices
    gaps: list[GapRange] = []
    gap_start: int | None = None
    gap_count = 0
    for idx in range(expected_bars):
        ts = start_ts_ms + idx * step
        if ts not in by_open_ts:
            if gap_start is None:
                gap_start = ts
            gap_count += 1
        elif gap_start is not None:
            gaps.append(
                GapRange(
                    start_ts_ms=gap_start,
                    end_ts_ms=ts,
                    missing_bars=gap_count,
                )
            )
            gap_start = None
            gap_count = 0

    if gap_start is not None:
        gaps.append(
            GapRange(
                start_ts_ms=gap_start,
                end_ts_ms=end_ts_ms,
                missing_bars=gap_count,
            )
        )

    report = DataQualityReport(
        expected_bars=expected_bars,
        actual_bars=len(ordered),
        duplicate_count=duplicates,
        unconfirmed_dropped=unconfirmed_dropped,
        gaps=tuple(gaps),
    )
    return ordered, report

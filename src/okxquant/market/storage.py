"""Atomic daily-partitioned Parquet storage with SHA-256 manifest verification."""

from __future__ import annotations

import hashlib
import os
from collections import defaultdict
from collections.abc import Iterable
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from okxquant.domain.types import BarInterval, Candle, InstrumentSpec
from okxquant.market.manifest import (
    DatasetFileEntry,
    DatasetManifest,
    validate_and_deduplicate_candles,
)

CANDLE_ARROW_SCHEMA = pa.schema(
    [
        ("inst_id", pa.string()),
        ("bar", pa.string()),
        ("open_ts_ms", pa.int64()),
        ("close_ts_ms", pa.int64()),
        ("open", pa.string()),
        ("high", pa.string()),
        ("low", pa.string()),
        ("close", pa.string()),
        ("volume", pa.string()),
        ("confirm", pa.bool_()),
        ("source", pa.string()),
    ]
)


class DatasetTamperError(RuntimeError):
    """Raised when a Parquet partition's SHA-256 fails to match its published manifest."""


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65_536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _utc_day_str(ts_ms: int) -> str:
    return datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")


class ParquetDatasetStore:
    """Publishes and loads tamper-verified daily Parquet partitions for backtests."""

    def __init__(self, root_dir: str | Path) -> None:
        self._root = Path(root_dir)
        self._root.mkdir(parents=True, exist_ok=True)

    @property
    def root_dir(self) -> Path:
        return self._root

    def publish_dataset(
        self,
        *,
        dataset_id: str,
        env: str,
        instrument: InstrumentSpec,
        bar: BarInterval,
        start_ts_ms: int,
        end_ts_ms: int,
        candles: Iterable[Candle],
    ) -> tuple[Path, DatasetManifest]:
        """Validate candles, write atomic daily Parquet files, and publish manifest.json."""
        ordered, quality = validate_and_deduplicate_candles(
            candles,
            inst_id=instrument.inst_id,
            bar=bar,
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
        )

        by_day: dict[str, list[Candle]] = defaultdict(list)
        for candle in ordered:
            by_day[_utc_day_str(candle.open_ts_ms)].append(candle)

        file_entries: list[DatasetFileEntry] = []
        part_dir = self._root / env / instrument.inst_id / bar.value / dataset_id
        part_dir.mkdir(parents=True, exist_ok=True)

        for day in sorted(by_day):
            day_candles = by_day[day]
            target_path = part_dir / f"{day}.parquet"
            tmp_path = part_dir / f".{day}.{os.getpid()}.tmp.parquet"

            table = pa.table(
                {
                    "inst_id": [c.inst_id for c in day_candles],
                    "bar": [c.bar.value for c in day_candles],
                    "open_ts_ms": [c.open_ts_ms for c in day_candles],
                    "close_ts_ms": [c.close_ts_ms for c in day_candles],
                    "open": [str(c.open) for c in day_candles],
                    "high": [str(c.high) for c in day_candles],
                    "low": [str(c.low) for c in day_candles],
                    "close": [str(c.close) for c in day_candles],
                    "volume": [str(c.volume) for c in day_candles],
                    "confirm": [c.confirm for c in day_candles],
                    "source": [c.source for c in day_candles],
                },
                schema=CANDLE_ARROW_SCHEMA,
            )
            pq.write_table(table, tmp_path, compression="zstd")  # type: ignore[no-untyped-call]
            os.replace(tmp_path, target_path)

            rel_path = target_path.relative_to(self._root).as_posix()
            file_entries.append(
                DatasetFileEntry(
                    rel_path=rel_path,
                    sha256=_file_sha256(target_path),
                    row_count=len(day_candles),
                    start_ts_ms=day_candles[0].open_ts_ms,
                    end_ts_ms=day_candles[-1].close_ts_ms,
                )
            )

        manifest = DatasetManifest(
            dataset_id=dataset_id,
            env=env,
            inst_id=instrument.inst_id,
            bar=bar,
            start_ts_ms=start_ts_ms,
            end_ts_ms=end_ts_ms,
            instrument=instrument,
            quality=quality,
            files=tuple(file_entries),
        )

        manifest_dir = self._root / "manifests"
        manifest_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = manifest_dir / f"{dataset_id}.json"
        tmp_manifest = manifest_dir / f".{dataset_id}.{os.getpid()}.tmp.json"
        tmp_manifest.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_manifest, manifest_path)
        return manifest_path, manifest

    def load_manifest(self, manifest_path: str | Path) -> DatasetManifest:
        return DatasetManifest.model_validate_json(
            Path(manifest_path).read_text(encoding="utf-8")
        )

    def verify_manifest_files(self, manifest_path: str | Path) -> DatasetManifest:
        """Verify manifest metadata AND every Parquet partition SHA-256 without loading rows."""
        manifest = self.load_manifest(manifest_path)
        for entry in manifest.files:
            full_path = self._root / entry.rel_path
            if not full_path.exists():
                raise DatasetTamperError(f"Missing Parquet partition: {entry.rel_path}")
            actual_hash = _file_sha256(full_path)
            if actual_hash != entry.sha256:
                raise DatasetTamperError(
                    f"SHA-256 mismatch for {entry.rel_path}: "
                    f"expected {entry.sha256}, got {actual_hash}"
                )
        return manifest

    def load_dataset(
        self,
        manifest_path: str | Path,
        *,
        start_ms: int | None = None,
        end_ms: int | None = None,
        verify_hashes: bool = True,
    ) -> tuple[DatasetManifest, tuple[Candle, ...]]:
        """Load confirmed candles from a verified manifest, optionally clipped to [start, end)."""
        manifest = self.load_manifest(manifest_path)
        loaded: list[Candle] = []

        for entry in manifest.files:
            if end_ms is not None and entry.start_ts_ms >= end_ms:
                continue
            if start_ms is not None and entry.end_ts_ms <= start_ms:
                continue

            full_path = self._root / entry.rel_path
            if not full_path.exists():
                raise DatasetTamperError(f"Missing Parquet partition: {entry.rel_path}")
            if verify_hashes:
                actual_hash = _file_sha256(full_path)
                if actual_hash != entry.sha256:
                    raise DatasetTamperError(
                        f"SHA-256 mismatch for {entry.rel_path}: "
                        f"expected {entry.sha256}, got {actual_hash}"
                    )

            table = pq.read_table(full_path)  # type: ignore[no-untyped-call]
            rows = table.to_pylist()
            for row in rows:
                open_ts = int(row["open_ts_ms"])
                if start_ms is not None and open_ts < start_ms:
                    continue
                if end_ms is not None and open_ts >= end_ms:
                    continue
                loaded.append(
                    Candle(
                        inst_id=str(row["inst_id"]),
                        bar=BarInterval(str(row["bar"])),
                        open_ts_ms=open_ts,
                        close_ts_ms=int(row["close_ts_ms"]),
                        open=Decimal(str(row["open"])),
                        high=Decimal(str(row["high"])),
                        low=Decimal(str(row["low"])),
                        close=Decimal(str(row["close"])),
                        volume=Decimal(str(row["volume"])),
                        confirm=bool(row["confirm"]),
                        source=str(row["source"]),
                    )
                )

        loaded.sort(key=lambda c: c.open_ts_ms)
        return manifest, tuple(loaded)

"""Unit tests for OKX REST pagination, validation, conflict/gap checks, and Parquet manifests."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path

import httpx
import pytest

from okxquant.domain import BarInterval, Candle
from okxquant.market import (
    CandleConflictError,
    DatasetTamperError,
    OkxPublicRestClient,
    PaginationCursorError,
    ParquetDatasetStore,
    default_btc_usdt_spec,
    generate_synthetic_candles,
    validate_and_deduplicate_candles,
)


def test_validate_deduplicates_identical_detects_gaps_and_rejects_conflicts() -> None:
    step = BarInterval.M1.duration_ms
    start = 1_735_689_600_000
    full_day = generate_synthetic_candles(bar=BarInterval.M1, start_ts_ms=start, count=1440)

    # Complete UTC day: 1,440 unique 1m bars -> complete
    ordered, quality = validate_and_deduplicate_candles(
        [*full_day, full_day[0], full_day[10]],  # 2 exact duplicates
        inst_id="BTC-USDT",
        bar=BarInterval.M1,
        start_ts_ms=start,
        end_ts_ms=start + 1440 * step,
    )
    assert len(ordered) == 1440
    assert quality.duplicate_count == 2
    assert quality.is_complete is True
    assert quality.gaps == ()

    # Drop 2 bars -> explicit gap reported, never marked complete
    with_gap = [*full_day[:50], *full_day[52:]]
    ordered_gap, quality_gap = validate_and_deduplicate_candles(
        with_gap,
        inst_id="BTC-USDT",
        bar=BarInterval.M1,
        start_ts_ms=start,
        end_ts_ms=start + 1440 * step,
    )
    assert len(ordered_gap) == 1438
    assert quality_gap.is_complete is False
    assert len(quality_gap.gaps) == 1
    assert quality_gap.gaps[0].missing_bars == 2

    # Conflicting confirmed candle at same timestamp -> raises CandleConflictError
    conflicting = full_day[5].model_copy(
        update={
            "close": full_day[5].close + Decimal("1.0"),
            "high": full_day[5].high + Decimal("2.0"),
        }
    )
    with pytest.raises(CandleConflictError):
        validate_and_deduplicate_candles(
            [*full_day, conflicting],
            inst_id="BTC-USDT",
            bar=BarInterval.M1,
            start_ts_ms=start,
            end_ts_ms=start + 1440 * step,
        )


def test_parquet_publish_exact_decimal_roundtrip_and_sha256_tamper_detection(
    tmp_path: Path,
) -> None:
    store = ParquetDatasetStore(tmp_path / "data")
    step = BarInterval.M15.duration_ms
    start = 1_735_689_600_000
    candles = generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=120)

    manifest_path, manifest = store.publish_dataset(
        dataset_id="btc_15m_test",
        env="synthetic",
        instrument=default_btc_usdt_spec(),
        bar=BarInterval.M15,
        start_ts_ms=start,
        end_ts_ms=start + 120 * step,
        candles=candles,
    )
    # 120 * 15m = 30 hours -> spans 2 UTC daily Parquet partitions
    assert len(manifest.files) == 2

    loaded_manifest, loaded_candles = store.load_dataset(manifest_path)
    assert loaded_manifest.content_hash() == manifest.content_hash()
    assert loaded_candles == candles

    # Server-side time slicing clips cleanly to [start + 10*step, start + 30*step)
    _, clipped = store.load_dataset(
        manifest_path,
        start_ms=start + 10 * step,
        end_ms=start + 30 * step,
    )
    assert len(clipped) == 20
    assert clipped[0].open_ts_ms == start + 10 * step
    assert clipped[-1].open_ts_ms == start + 29 * step

    # Tampering with a Parquet partition must fail SHA-256 verification
    part_path = store.root_dir / manifest.files[0].rel_path
    part_path.write_bytes(part_path.read_bytes() + b"corrupted")
    with pytest.raises(DatasetTamperError, match="SHA-256 mismatch"):
        store.load_dataset(manifest_path)


def test_okx_public_rest_pagination_and_cursor_guard() -> None:
    step = BarInterval.H1.duration_ms
    start = 1_735_689_600_000
    end = start + 4 * step

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v5/public/instruments":
            return httpx.Response(
                200,
                json={
                    "code": "0",
                    "msg": "",
                    "data": [
                        {
                            "instId": "BTC-USDT",
                            "instType": "SPOT",
                            "baseCcy": "BTC",
                            "quoteCcy": "USDT",
                            "tickSz": "0.1",
                            "lotSz": "0.00001",
                            "minSz": "0.0001",
                            "state": "live",
                        }
                    ],
                },
            )
        if request.url.path == "/api/v5/market/history-candles":
            after = int(request.url.params["after"])
            assert request.url.params["bar"] == "1H"
            if after == end:
                # Page 1: newest 2 bars + 1 unconfirmed bar (must be dropped)
                t3, t2 = str(start + 3 * step), str(start + 2 * step)
                return httpx.Response(
                    200,
                    json={
                        "code": "0",
                        "msg": "",
                        "data": [
                            [t3, "103", "105", "102", "104", "10", "0", "0", "0"],
                            [t2, "102", "104", "101", "103", "12", "0", "0", "1"],
                        ],
                    },
                )
            if after == start + 2 * step:
                # Page 2: oldest 2 bars
                t1, t0 = str(start + step), str(start)
                return httpx.Response(
                    200,
                    json={
                        "code": "0",
                        "msg": "",
                        "data": [
                            [t1, "101", "103", "100", "102", "11", "0", "0", "1"],
                            [t0, "100", "102", "99", "101", "9", "0", "0", "1"],
                        ],
                    },
                )
            return httpx.Response(200, json={"code": "0", "msg": "", "data": []})
        return httpx.Response(404)

    with OkxPublicRestClient(transport=httpx.MockTransport(handler)) as client:
        spec = client.fetch_instrument_spec("BTC-USDT")
        assert spec.tick_sz == Decimal("0.1")
        candles = client.fetch_history_candles(
            "BTC-USDT", BarInterval.H1, start_ts_ms=start, end_ts_ms=end
        )
        assert len(candles) == 3
        assert [c.open_ts_ms for c in candles] == [start, start + step, start + 2 * step]
        assert all(isinstance(c, Candle) and c.confirm for c in candles)

    # Stalled pagination cursor must raise PaginationCursorError
    def bad_cursor_handler(request: httpx.Request) -> httpx.Response:
        after = request.url.params["after"]
        return httpx.Response(
            200,
            json={
                "code": "0",
                "msg": "",
                "data": [[after, "100", "101", "99", "100", "1", "0", "0", "1"]],
            },
        )

    with (
        OkxPublicRestClient(transport=httpx.MockTransport(bad_cursor_handler)) as bad_client,
        pytest.raises(PaginationCursorError),
    ):
        bad_client.fetch_history_candles(
            "BTC-USDT", BarInterval.H1, start_ts_ms=start, end_ts_ms=end
        )

"""Live WS candle1m ingestion with raw JSONL audit capture and overlap gap-fill recovery."""

from __future__ import annotations

import gzip
import json
import time
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from okxquant.domain.types import BarInterval, Candle
from okxquant.market.manifest import CandleConflictError, _ohlcv_equal


@dataclass(frozen=True)
class MarketHealth:
    """Real-time market feed health state checked by RiskEngine before new orders."""

    healthy: bool
    reason: str
    last_confirmed_ts_ms: int | None
    disconnected: bool
    open_gap_count: int


@dataclass(frozen=True)
class IngestedBar:
    """Published confirmed candle tagged with whether it came from historical backfill."""

    candle: Candle
    is_backfill: bool
    recv_seq: int


class LiveCandleIngestor:
    """Manages WS candle frames, gzipped JSONL audit logging, and disconnect overlap recovery.

    Protocol (Section 09):
    - Saves raw WS messages with (source, connection_id, recv_seq, recv_utc_ms, mono_ns).
    - Emits ONLY confirm=1 candles.
    - On disconnect: marks market unhealthy to block new orders.
    - On reconnect: buffers live WS frames first, merges REST overlap backfill from the last
      committed watermark, raises CandleConflictError on conflicting confirmed values, and tags
      replayed historical bars with ``is_backfill=True`` so strategies rebuild state without
      firing stale orders.
    """

    def __init__(
        self,
        *,
        inst_id: str,
        bar: BarInterval = BarInterval.M1,
        env: str = "paper",
        raw_log_path: str | Path | None = None,
        connection_id: str = "ws-001",
    ) -> None:
        self._inst_id = inst_id
        self._bar = bar
        self._env = env
        self._raw_log_path = Path(raw_log_path) if raw_log_path is not None else None
        if self._raw_log_path is not None:
            self._raw_log_path.parent.mkdir(parents=True, exist_ok=True)
        self._connection_id = connection_id
        self._recv_seq = 0
        self._committed: dict[int, Candle] = {}
        self._last_confirmed_ts_ms: int | None = None
        self._disconnected = False
        self._reconnecting = False
        self._ws_buffer: list[Candle] = []
        self._open_gaps: list[tuple[int, int]] = []
        self._disconnect_count = 0

    @property
    def disconnect_count(self) -> int:
        return self._disconnect_count

    @property
    def last_confirmed_ts_ms(self) -> int | None:
        return self._last_confirmed_ts_ms

    def health(self, *, now_ms: int, max_bar_age_ms: int = 120_000) -> MarketHealth:
        if self._disconnected:
            return MarketHealth(
                healthy=False,
                reason="WS_DISCONNECTED",
                last_confirmed_ts_ms=self._last_confirmed_ts_ms,
                disconnected=True,
                open_gap_count=len(self._open_gaps),
            )
        if self._reconnecting:
            return MarketHealth(
                healthy=False,
                reason="RECONNECT_BACKFILL_IN_PROGRESS",
                last_confirmed_ts_ms=self._last_confirmed_ts_ms,
                disconnected=False,
                open_gap_count=len(self._open_gaps),
            )
        if self._open_gaps:
            return MarketHealth(
                healthy=False,
                reason="UNRESOLVED_DATA_GAP",
                last_confirmed_ts_ms=self._last_confirmed_ts_ms,
                disconnected=False,
                open_gap_count=len(self._open_gaps),
            )
        if self._last_confirmed_ts_ms is None:
            return MarketHealth(
                healthy=False,
                reason="NO_CONFIRMED_CANDLE_YET",
                last_confirmed_ts_ms=None,
                disconnected=False,
                open_gap_count=0,
            )
        age_ms = now_ms - (self._last_confirmed_ts_ms + self._bar.duration_ms)
        if age_ms > max_bar_age_ms:
            return MarketHealth(
                healthy=False,
                reason=f"STALE_MARKET_DATA_{age_ms}MS",
                last_confirmed_ts_ms=self._last_confirmed_ts_ms,
                disconnected=False,
                open_gap_count=0,
            )
        return MarketHealth(
            healthy=True,
            reason="OK",
            last_confirmed_ts_ms=self._last_confirmed_ts_ms,
            disconnected=False,
            open_gap_count=0,
        )

    def _append_raw_log(self, raw_msg: dict[str, Any], recv_utc_ms: int) -> None:
        if self._raw_log_path is None:
            return
        record = {
            "env": self._env,
            "source": "okx_ws_business",
            "connection_id": self._connection_id,
            "recv_seq": self._recv_seq,
            "recv_utc_ms": recv_utc_ms,
            "mono_ns": time.monotonic_ns(),
            "raw_msg": raw_msg,
        }
        line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        with gzip.open(self._raw_log_path, "at", encoding="utf-8") as fh:
            fh.write(line)

    def _parse_ws_candles(self, raw_msg: dict[str, Any]) -> list[Candle]:
        rows = raw_msg.get("data") or []
        step = self._bar.duration_ms
        out: list[Candle] = []
        for row in rows:
            if len(row) < 9:
                continue
            if str(row[8]) != "1":
                continue
            open_ts = int(row[0])
            out.append(
                Candle(
                    inst_id=self._inst_id,
                    bar=self._bar,
                    open_ts_ms=open_ts,
                    close_ts_ms=open_ts + step,
                    open=Decimal(str(row[1])),
                    high=Decimal(str(row[2])),
                    low=Decimal(str(row[3])),
                    close=Decimal(str(row[4])),
                    volume=Decimal(str(row[5])),
                    confirm=True,
                    source="okx_ws_live",
                )
            )
        return out

    def on_disconnect(self) -> None:
        """Record WS disconnection and immediately mark market feed unhealthy."""
        self._disconnected = True
        self._reconnecting = False
        self._disconnect_count += 1

    def on_reconnect_start(self, new_connection_id: str) -> int | None:
        """Begin reconnect: buffer incoming live WS frames while REST overlap backfill runs."""
        self._connection_id = new_connection_id
        self._disconnected = False
        self._reconnecting = True
        self._ws_buffer.clear()
        return self._last_confirmed_ts_ms

    def on_ws_frame(self, raw_msg: dict[str, Any], *, recv_utc_ms: int) -> list[IngestedBar]:
        """Process one incoming OKX WS candle message."""
        self._recv_seq += 1
        self._append_raw_log(raw_msg, recv_utc_ms)
        parsed = self._parse_ws_candles(raw_msg)
        if not parsed:
            return []

        if self._reconnecting:
            self._ws_buffer.extend(parsed)
            return []

        emitted: list[IngestedBar] = []
        for candle in sorted(parsed, key=lambda c: c.open_ts_ms):
            bar_out = self._commit_candle(candle, is_backfill=False)
            if bar_out is not None:
                emitted.append(bar_out)
        return emitted

    def complete_reconnect_with_backfill(
        self,
        backfill_candles: Iterable[Candle],
    ) -> list[IngestedBar]:
        """Merge REST overlap backfill + buffered WS frames and verify timestamp continuity."""
        merged: dict[int, tuple[Candle, bool]] = {}
        for candle in backfill_candles:
            if not candle.confirm:
                continue
            existing = merged.get(candle.open_ts_ms)
            if existing is not None:
                if not _ohlcv_equal(existing[0], candle):
                    raise CandleConflictError(
                        open_ts_ms=candle.open_ts_ms,
                        existing=existing[0],
                        incoming=candle,
                    )
                continue
            merged[candle.open_ts_ms] = (candle, True)

        for candle in self._ws_buffer:
            existing = merged.get(candle.open_ts_ms)
            if existing is not None:
                if not _ohlcv_equal(existing[0], candle):
                    raise CandleConflictError(
                        open_ts_ms=candle.open_ts_ms,
                        existing=existing[0],
                        incoming=candle,
                    )
                # Prefer live flag if bar was already received on live WS after backfill overlap
                merged[candle.open_ts_ms] = (candle, False)
            else:
                merged[candle.open_ts_ms] = (candle, False)

        self._ws_buffer.clear()
        self._open_gaps.clear()
        self._reconnecting = False

        emitted: list[IngestedBar] = []
        for ts in sorted(merged):
            candle, is_bf = merged[ts]
            out = self._commit_candle(candle, is_backfill=is_bf)
            if out is not None:
                emitted.append(out)
        return emitted

    def _commit_candle(self, candle: Candle, *, is_backfill: bool) -> IngestedBar | None:
        existing = self._committed.get(candle.open_ts_ms)
        if existing is not None:
            if not _ohlcv_equal(existing, candle):
                raise CandleConflictError(
                    open_ts_ms=candle.open_ts_ms,
                    existing=existing,
                    incoming=candle,
                )
            return None

        step = self._bar.duration_ms
        if (
            self._last_confirmed_ts_ms is not None
            and candle.open_ts_ms > self._last_confirmed_ts_ms + step
        ):
            self._open_gaps.append((self._last_confirmed_ts_ms + step, candle.open_ts_ms))

        self._committed[candle.open_ts_ms] = candle
        if self._last_confirmed_ts_ms is None or candle.open_ts_ms > self._last_confirmed_ts_ms:
            self._last_confirmed_ts_ms = candle.open_ts_ms

        return IngestedBar(candle=candle, is_backfill=is_backfill, recv_seq=self._recv_seq)

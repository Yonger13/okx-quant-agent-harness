"""OKX v5 public REST client for instrument metadata and backwards-paginated history candles."""

from __future__ import annotations

import time
from decimal import Decimal
from typing import Any

import httpx

from okxquant.domain.types import BarInterval, Candle, InstrumentSpec, InstrumentType

OKX_BAR_MAP: dict[BarInterval, str] = {
    BarInterval.M1: "1m",
    BarInterval.M5: "5m",
    BarInterval.M15: "15m",
    BarInterval.H1: "1H",
    BarInterval.H4: "4H",
}


class OkxApiError(RuntimeError):
    """Raised when OKX returns an HTTP error or non-zero v5 response code."""


class PaginationCursorError(RuntimeError):
    """Raised if OKX history-candles pagination fails to move strictly backwards in time."""


class OkxPublicRestClient:
    """Read-only OKX v5 public market data client (no trading credentials required)."""

    def __init__(
        self,
        *,
        base_url: str = "https://www.okx.com",
        timeout_seconds: float = 15.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 0.5,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._max_retries = max_retries
        self._backoff_base = backoff_base_seconds
        self._client = httpx.Client(
            base_url=base_url,
            timeout=timeout_seconds,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OkxPublicRestClient:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _get_json(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                resp = self._client.get(path, params=params)
                if resp.status_code in {429, 500, 502, 503, 504} and attempt < self._max_retries:
                    time.sleep(self._backoff_base * (2**attempt))
                    continue
                resp.raise_for_status()
                body: dict[str, Any] = resp.json()
                code = str(body.get("code", ""))
                if code != "0":
                    raise OkxApiError(
                        f"OKX API error on {path}: code={code!r}, msg={body.get('msg')!r}"
                    )
                return body
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                last_exc = exc
                if attempt < self._max_retries:
                    time.sleep(self._backoff_base * (2**attempt))
                    continue
                raise OkxApiError(f"Network error calling {path}: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                raise OkxApiError(
                    f"HTTP {exc.response.status_code} calling {path}: {exc.response.text}"
                ) from exc
        raise OkxApiError(f"Failed calling {path}: {last_exc}")

    def fetch_instrument_spec(
        self,
        inst_id: str,
        *,
        inst_type: InstrumentType = InstrumentType.SPOT,
    ) -> InstrumentSpec:
        """Fetch tickSz, lotSz, minSz, and trading status from /api/v5/public/instruments."""
        body = self._get_json(
            "/api/v5/public/instruments",
            {"instType": inst_type.value, "instId": inst_id},
        )
        rows = body.get("data") or []
        if not rows:
            raise OkxApiError(f"Instrument not found on OKX: {inst_id!r}")
        item = rows[0]
        return InstrumentSpec(
            inst_id=str(item["instId"]),
            inst_type=InstrumentType(str(item["instType"])),
            base_ccy=str(item["baseCcy"]),
            quote_ccy=str(item["quoteCcy"]),
            tick_sz=Decimal(str(item["tickSz"])),
            lot_sz=Decimal(str(item["lotSz"])),
            min_sz=Decimal(str(item["minSz"])),
            state=str(item.get("state", "live")),
        )

    def fetch_history_candles(
        self,
        inst_id: str,
        bar: BarInterval,
        *,
        start_ts_ms: int,
        end_ts_ms: int,
        limit: int = 100,
        max_pages: int = 500,
    ) -> list[Candle]:
        """Backfill confirmed OHLCV bars in [start_ts_ms, end_ts_ms) walking `after` backwards."""
        if end_ts_ms <= start_ts_ms:
            raise ValueError("end_ts_ms must be strictly greater than start_ts_ms")
        okx_bar = OKX_BAR_MAP[bar]
        step = bar.duration_ms
        cursor_after = end_ts_ms
        collected: list[Candle] = []

        for _ in range(max_pages):
            body = self._get_json(
                "/api/v5/market/history-candles",
                {
                    "instId": inst_id,
                    "bar": okx_bar,
                    "after": str(cursor_after),
                    "limit": str(limit),
                },
            )
            rows = body.get("data") or []
            if not rows:
                break

            page_timestamps: list[int] = []
            for row in rows:
                # OKX format: [ts, o, h, l, c, vol, volCcy, volCcyQuote, confirm]
                open_ts = int(row[0])
                page_timestamps.append(open_ts)
                confirm = str(row[8]) == "1"
                if not confirm:
                    continue
                if start_ts_ms <= open_ts < end_ts_ms:
                    collected.append(
                        Candle(
                            inst_id=inst_id,
                            bar=bar,
                            open_ts_ms=open_ts,
                            close_ts_ms=open_ts + step,
                            open=Decimal(str(row[1])),
                            high=Decimal(str(row[2])),
                            low=Decimal(str(row[3])),
                            close=Decimal(str(row[4])),
                            volume=Decimal(str(row[5])),
                            confirm=True,
                            source="okx_history_rest",
                        )
                    )

            earliest_ts = min(page_timestamps)
            if earliest_ts >= cursor_after:
                raise PaginationCursorError(
                    f"OKX history-candles cursor did not move backwards: "
                    f"earliest={earliest_ts} >= after={cursor_after}"
                )
            cursor_after = earliest_ts
            if earliest_ts <= start_ts_ms:
                break

        collected.sort(key=lambda c: c.open_ts_ms)
        return collected

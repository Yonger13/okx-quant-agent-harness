"""OKX v5 Demo-only REST adapter with hard simulated-trading guard, HMAC signing, and rate limit."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from typing import Any, Literal

import httpx
from pydantic import BaseModel, ConfigDict, Field, model_validator

from okxquant.domain.types import FillEvent, Side

ALLOWED_REGIONAL_REST_HOSTS: dict[str, frozenset[str]] = {
    "global": frozenset({"https://www.okx.com", "https://aws.okx.com"}),
    "eea": frozenset({"https://eea.okx.com"}),
    "us": frozenset({"https://app.okx.com"}),
}

ALLOWED_REGIONAL_DEMO_WS_HOSTS: dict[str, frozenset[str]] = {
    "global": frozenset({"wss://wspap.okx.com:8443/ws/v5/private"}),
    "eea": frozenset({"wss://wseeapap.okx.com:8443/ws/v5/private"}),
    "us": frozenset({"wss://wsuspap.okx.com:8443/ws/v5/private"}),
}


class OkxDemoError(RuntimeError):
    """Raised on OKX Demo safety guard failure, clock skew, or non-zero v5 error codes."""


@dataclass(frozen=True)
class OkxDemoCredentials:
    """In-memory credentials only; never persisted or printed in logs."""

    api_key: str
    secret_key: str
    passphrase: str


class OkxDemoConfig(BaseModel):
    """Section 12 regional + Demo-only isolation configuration."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    region: Literal["global", "eea", "us"] = "global"
    rest_base_url: str = "https://www.okx.com"
    ws_private_url: str = "wss://wspap.okx.com:8443/ws/v5/private"
    simulated_trading: Literal[True] = True
    api_key_env: str = "OKX_DEMO_API_KEY"
    secret_key_env: str = "OKX_DEMO_SECRET_KEY"
    passphrase_env: str = "OKX_DEMO_PASSPHRASE"
    timeout_seconds: float = Field(default=10.0, gt=0.0, le=60.0)
    max_clock_skew_ms: int = Field(default=5_000, ge=500, le=30_000)
    max_retries: int = Field(default=2, ge=0, le=5)

    @model_validator(mode="after")
    def _validate_region_and_demo_isolation(self) -> OkxDemoConfig:
        if self.rest_base_url not in ALLOWED_REGIONAL_REST_HOSTS[self.region]:
            raise ValueError(
                f"REST host {self.rest_base_url!r} not in region {self.region!r} whitelist"
            )
        if self.ws_private_url not in ALLOWED_REGIONAL_DEMO_WS_HOSTS[self.region]:
            raise ValueError(
                f"WS host {self.ws_private_url!r} is not an authorized Demo WS endpoint "
                f"for region {self.region!r}"
            )
        return self


class TokenBucketRateLimiter:
    """Shared rate limiter reserving quota for recovery queries and cancels (Section 12)."""

    def __init__(
        self,
        *,
        capacity: int = 20,
        refill_per_sec: float = 10.0,
        reserved_for_priority: int = 4,
    ) -> None:
        self._capacity = float(capacity)
        self._tokens = float(capacity)
        self._refill_per_sec = refill_per_sec
        self._reserved = float(reserved_for_priority)
        self._last_ts = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = max(0.0, now - self._last_ts)
        self._last_ts = now
        self._tokens = min(self._capacity, self._tokens + elapsed * self._refill_per_sec)

    def acquire(self, *, priority: bool = False) -> bool:
        self._refill()
        floor = 0.0 if priority else self._reserved
        if self._tokens - 1.0 < floor:
            return False
        self._tokens -= 1.0
        return True


def build_okx_sign(
    *,
    timestamp_iso: str,
    method: str,
    request_path: str,
    body: str,
    secret_key: str,
) -> str:
    """Compute official OKX v5 HMAC-SHA256 base64 request signature."""
    prehash = f"{timestamp_iso}{method.upper()}{request_path}{body}"
    digest = hmac.new(
        secret_key.encode("utf-8"),
        prehash.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return base64.b64encode(digest).decode("ascii")


class OkxDemoAdapter:
    """OKX v5 Demo Trading adapter strictly isolated via `x-simulated-trading: 1`."""

    def __init__(
        self,
        config: OkxDemoConfig,
        *,
        credentials: OkxDemoCredentials | None = None,
        rate_limiter: TokenBucketRateLimiter | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._cfg = config
        self._creds = credentials
        self._limiter = rate_limiter or TokenBucketRateLimiter()
        self._clock_synced = False
        self._client = httpx.Client(
            base_url=config.rest_base_url,
            timeout=config.timeout_seconds,
            transport=transport,
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> OkxDemoAdapter:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def _resolve_credentials(self) -> OkxDemoCredentials:
        if self._creds is not None:
            return self._creds
        key = os.environ.get(self._cfg.api_key_env, "")
        secret = os.environ.get(self._cfg.secret_key_env, "")
        passphrase = os.environ.get(self._cfg.passphrase_env, "")
        if not (key and secret and passphrase):
            raise OkxDemoError(
                f"Missing Demo credentials in env vars "
                f"({self._cfg.api_key_env}, {self._cfg.secret_key_env}, {self._cfg.passphrase_env})"
            )
        return OkxDemoCredentials(api_key=key, secret_key=secret, passphrase=passphrase)

    def _signed_headers(self, method: str, request_path: str, body: str) -> dict[str, str]:
        creds = self._resolve_credentials()
        ts = datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
        sign = build_okx_sign(
            timestamp_iso=ts,
            method=method,
            request_path=request_path,
            body=body,
            secret_key=creds.secret_key,
        )
        return {
            "OK-ACCESS-KEY": creds.api_key,
            "OK-ACCESS-SIGN": sign,
            "OK-ACCESS-TIMESTAMP": ts,
            "OK-ACCESS-PASSPHRASE": creds.passphrase,
            "x-simulated-trading": "1",
            "Content-Type": "application/json",
        }

    def check_clock_sync(self, *, local_ts_ms: int | None = None) -> int:
        """Verify local UTC vs OKX /api/v5/public/time before permitting authenticated writes."""
        resp = self._client.get("/api/v5/public/time")
        resp.raise_for_status()
        body = resp.json()
        if str(body.get("code")) != "0" or not body.get("data"):
            raise OkxDemoError(f"Clock sync failed: {body}")
        server_ts = int(body["data"][0]["ts"])
        now_ms = local_ts_ms if local_ts_ms is not None else int(time.time() * 1000)
        skew = abs(now_ms - server_ts)
        if skew > self._cfg.max_clock_skew_ms:
            self._clock_synced = False
            raise OkxDemoError(
                f"Clock skew {skew}ms exceeds max_clock_skew_ms={self._cfg.max_clock_skew_ms}; "
                "authenticated writes suspended"
            )
        self._clock_synced = True
        return skew

    def _request_private(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, str] | None = None,
        json_body: dict[str, Any] | None = None,
        priority: bool = False,
        is_write: bool = False,
    ) -> dict[str, Any]:
        if is_write and not self._clock_synced:
            raise OkxDemoError("Refusing authenticated write before check_clock_sync() succeeds")
        if not self._limiter.acquire(priority=priority):
            raise OkxDemoError(f"Rate limit budget exhausted for {method} {path}")

        query = ""
        if params:
            query = "?" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        req_path = f"{path}{query}"
        body_str = json.dumps(json_body, separators=(",", ":")) if json_body is not None else ""
        headers = self._signed_headers(method, req_path, body_str)

        retries = 0 if is_write else self._cfg.max_retries
        for attempt in range(retries + 1):
            try:
                if method.upper() == "GET":
                    resp = self._client.get(req_path, headers=headers)
                else:
                    resp = self._client.post(req_path, headers=headers, content=body_str)
                resp.raise_for_status()
                data: dict[str, Any] = resp.json()
                if str(data.get("code")) != "0":
                    raise OkxDemoError(
                        f"OKX Demo error on {path}: code={data.get('code')}, msg={data.get('msg')}"
                    )
                return data
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                if attempt < retries:
                    continue
                raise OkxDemoError(f"Network/timeout error on {method} {path}: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                raise OkxDemoError(
                    f"HTTP {exc.response.status_code} on {method} {path}"
                ) from exc
        raise OkxDemoError(f"Unreachable retry exit on {path}")

    def place_limit_order(
        self,
        *,
        cl_ord_id: str,
        inst_id: str,
        side: Side,
        price: Decimal,
        qty: Decimal,
    ) -> dict[str, Any]:
        """Submit SPOT cash limit order and inspect BOTH top-level code and item sCode."""
        payload = {
            "instId": inst_id,
            "tdMode": "cash",
            "clOrdId": cl_ord_id,
            "side": "buy" if side is Side.BUY else "sell",
            "ordType": "limit",
            "px": str(price),
            "sz": str(qty),
        }
        data = self._request_private(
            "POST", "/api/v5/trade/order", json_body=payload, is_write=True
        )
        items = data.get("data") or []
        if not items:
            raise OkxDemoError("Empty response data from /api/v5/trade/order")
        item = items[0]
        if str(item.get("sCode")) != "0":
            raise OkxDemoError(
                f"Order rejected by OKX Demo: sCode={item.get('sCode')}, sMsg={item.get('sMsg')}"
            )
        return dict(item)

    def cancel_order(self, *, inst_id: str, cl_ord_id: str) -> dict[str, Any]:
        payload = {"instId": inst_id, "clOrdId": cl_ord_id}
        data = self._request_private(
            "POST",
            "/api/v5/trade/cancel-order",
            json_body=payload,
            priority=True,
            is_write=True,
        )
        items = data.get("data") or []
        if not items or str(items[0].get("sCode")) != "0":
            raise OkxDemoError(f"Cancel rejected by OKX Demo: {items}")
        return dict(items[0])

    def query_order(self, *, inst_id: str, cl_ord_id: str) -> dict[str, Any] | None:
        data = self._request_private(
            "GET",
            "/api/v5/trade/order",
            params={"instId": inst_id, "clOrdId": cl_ord_id},
            priority=True,
        )
        items = data.get("data") or []
        return None if not items else dict(items[0])

    def fetch_pending_orders(self, *, inst_id: str) -> list[dict[str, Any]]:
        data = self._request_private(
            "GET",
            "/api/v5/trade/orders-pending",
            params={"instType": "SPOT", "instId": inst_id},
            priority=True,
        )
        return [dict(item) for item in (data.get("data") or [])]

    def fetch_recent_fills(self, *, inst_id: str) -> list[FillEvent]:
        data = self._request_private(
            "GET",
            "/api/v5/trade/fills",
            params={"instType": "SPOT", "instId": inst_id},
            priority=True,
        )
        base_ccy, quote_ccy = inst_id.split("-", maxsplit=1)
        fills: list[FillEvent] = []
        for item in data.get("data") or []:
            raw_fee = Decimal(str(item.get("fee", "0")))
            fills.append(
                FillEvent(
                    env="demo",
                    inst_id=str(item["instId"]),
                    ord_id=str(item.get("clOrdId") or item["ordId"]),
                    trade_id=str(item["tradeId"]),
                    side=Side.BUY if str(item["side"]).lower() == "buy" else Side.SELL,
                    base_ccy=base_ccy,
                    quote_ccy=quote_ccy,
                    qty=Decimal(str(item["fillSz"])),
                    price=Decimal(str(item["fillPx"])),
                    fee_ccy=str(item.get("feeCcy") or quote_ccy),
                    fee=abs(raw_fee),
                    ts_ms=int(item["ts"]),
                    feed="rest",
                )
            )
        return fills

    def fetch_account_balance(
        self, *, ccys: tuple[str, ...] = ("BTC", "USDT")
    ) -> dict[str, Decimal]:
        data = self._request_private(
            "GET",
            "/api/v5/account/balance",
            params={"ccy": ",".join(ccys)},
            priority=True,
        )
        out: dict[str, Decimal] = {}
        for acct in data.get("data") or []:
            for detail in acct.get("details") or []:
                ccy = str(detail["ccy"])
                out[ccy] = Decimal(str(detail.get("cashBal") or detail.get("eq") or "0"))
        return out

"""Deterministic synthetic OHLCV fixtures for offline testing and demos."""

from __future__ import annotations

import math
from decimal import Decimal

from okxquant.domain.types import BarInterval, Candle, InstrumentSpec, InstrumentType


def default_btc_usdt_spec() -> InstrumentSpec:
    """Reference BTC-USDT spot instrument rules for offline tests."""
    return InstrumentSpec(
        inst_id="BTC-USDT",
        inst_type=InstrumentType.SPOT,
        base_ccy="BTC",
        quote_ccy="USDT",
        tick_sz=Decimal("0.1"),
        lot_sz=Decimal("0.00001"),
        min_sz=Decimal("0.0001"),
        state="live",
    )


def generate_synthetic_candles(
    *,
    inst_id: str = "BTC-USDT",
    bar: BarInterval = BarInterval.M15,
    start_ts_ms: int = 1_735_689_600_000,  # 2025-01-01T00:00:00Z
    count: int = 240,
    base_price: Decimal = Decimal("60000"),
    source: str = "synthetic_fixture",
) -> tuple[Candle, ...]:
    """Generate deterministic multi-regime OHLCV bars (consolidation -> breakout -> pullback)."""
    step = bar.duration_ms
    candles: list[Candle] = []
    prev_close = base_price

    for idx in range(count):
        # Deterministic composite wave with periodic trend surges & volume spikes
        wave = math.sin(idx / 11.0) * 0.0045 + math.sin(idx / 29.0) * 0.009
        trend = 0.00035 if (idx % 60) < 38 else -0.00045
        pct = Decimal(str(round(wave + trend, 6)))
        open_px = prev_close
        raw_close = open_px * (Decimal("1") + pct)
        close_px = raw_close.quantize(Decimal("0.1"))
        if close_px <= Decimal("1"):
            close_px = Decimal("1.0")

        spread = (abs(close_px - open_px) + Decimal("45.0")).quantize(Decimal("0.1"))
        high_px = (max(open_px, close_px) + spread * Decimal("0.5")).quantize(Decimal("0.1"))
        low_px = (min(open_px, close_px) - spread * Decimal("0.5")).quantize(Decimal("0.1"))
        if low_px <= Decimal("0.1"):
            low_px = Decimal("0.1")

        # Volume spikes on larger directional moves to exercise volume-filtered breakouts
        move_ratio = abs(close_px - open_px) / open_px
        vol_base = Decimal("12.0") + (move_ratio * Decimal("4500"))
        vol = vol_base.quantize(Decimal("0.001"))

        open_ts = start_ts_ms + idx * step
        candles.append(
            Candle(
                inst_id=inst_id,
                bar=bar,
                open_ts_ms=open_ts,
                close_ts_ms=open_ts + step,
                open=open_px,
                high=high_px,
                low=low_px,
                close=close_px,
                volume=vol,
                confirm=True,
                source=source,
            )
        )
        prev_close = close_px

    return tuple(candles)

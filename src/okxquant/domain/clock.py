"""Deterministic virtual clock contract for backtesting and replay."""

from __future__ import annotations

from typing import Protocol


class Clock(Protocol):
    """Read-only UTC millisecond clock interface injected into engine components."""

    def now_ms(self) -> int:
        """Return current UTC timestamp in milliseconds."""
        ...


class ReplayClock:
    """Monotonic virtual clock driven strictly by replayed market/timer events."""

    def __init__(self, initial_ts_ms: int = 0) -> None:
        if initial_ts_ms < 0:
            raise ValueError("initial_ts_ms must be non-negative")
        self._now_ms = initial_ts_ms

    def now_ms(self) -> int:
        return self._now_ms

    def advance_to(self, ts_ms: int) -> None:
        if ts_ms < self._now_ms:
            raise ValueError(
                f"ReplayClock cannot move backwards: {ts_ms} < current {self._now_ms}"
            )
        self._now_ms = ts_ms

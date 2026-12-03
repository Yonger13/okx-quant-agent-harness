"""Unit tests for Section 11 exact Decimal ledger accounting and invariant checks."""

from __future__ import annotations

from decimal import Decimal

import pytest

from okxquant.domain import FillEvent, Side
from okxquant.ledger import Ledger


def test_section11_hand_calculated_usdt_fee_and_duplicate_fill() -> None:
    """Section 11 exact case: 1,000 USDT start, limit buy 0.001 BTC @ 60,000, fill @ 59,900."""
    ledger = Ledger({"USDT": "1000"})
    ledger.reserve_for_order(ord_id="O1", ccy="USDT", amount="60.06", ts_ms=1_000)

    assert ledger.balance("USDT").available == Decimal("939.94")
    assert ledger.balance("USDT").frozen == Decimal("60.06")

    fill_ws = FillEvent(
        env="backtest",
        inst_id="BTC-USDT",
        ord_id="O1",
        trade_id="T1",
        side=Side.BUY,
        base_ccy="BTC",
        quote_ccy="USDT",
        qty=Decimal("0.001"),
        price=Decimal("59900"),
        fee_ccy="USDT",
        fee=Decimal("0.0599"),
        ts_ms=2_000,
        feed="ws",
    )
    assert ledger.apply_fill(fill_ws, close_order=True) is True
    assert ledger.balance("BTC").available == Decimal("0.001")
    assert ledger.balance("BTC").frozen == Decimal("0")
    assert ledger.balance("USDT").available == Decimal("940.0401")
    assert ledger.balance("USDT").frozen == Decimal("0")
    assert ledger.check_invariants() == []

    hash_before_dup = ledger.state_hash()

    # Duplicate fill arriving from REST channel must have zero side effects
    fill_rest = fill_ws.model_copy(update={"feed": "rest", "ts_ms": 2_500})
    assert ledger.apply_fill(fill_rest, close_order=True) is False
    assert ledger.state_hash() == hash_before_dup
    assert ledger.balance("BTC").available == Decimal("0.001")
    assert ledger.balance("USDT").available == Decimal("940.0401")


def test_base_currency_fee_deducts_btc_not_usdt() -> None:
    """When OKX charges spot buy fee in BTC, received BTC is reduced while USDT pays notional."""
    ledger = Ledger({"USDT": "1000"})
    ledger.reserve_for_order(ord_id="O2", ccy="USDT", amount="60", ts_ms=1_000)

    fill = FillEvent(
        env="demo",
        inst_id="BTC-USDT",
        ord_id="O2",
        trade_id="T2",
        side=Side.BUY,
        base_ccy="BTC",
        quote_ccy="USDT",
        qty=Decimal("0.001"),
        price=Decimal("59900"),
        fee_ccy="BTC",
        fee=Decimal("0.000001"),
        ts_ms=2_000,
        feed="ws",
    )
    assert ledger.apply_fill(fill, close_order=True) is True
    assert ledger.balance("BTC").available == Decimal("0.000999")
    assert ledger.balance("USDT").available == Decimal("940.10")
    assert ledger.balance("USDT").frozen == Decimal("0")
    assert ledger.check_invariants() == []


def test_partial_fill_and_cancel_releases_remaining_freeze() -> None:
    ledger = Ledger({"USDT": "1000"})
    ledger.reserve_for_order(ord_id="O3", ccy="USDT", amount="60.06", ts_ms=1_000)

    partial = FillEvent(
        env="paper",
        inst_id="BTC-USDT",
        ord_id="O3",
        trade_id="T3A",
        side=Side.BUY,
        base_ccy="BTC",
        quote_ccy="USDT",
        qty=Decimal("0.0004"),
        price=Decimal("60000"),
        fee_ccy="USDT",
        fee=Decimal("0.024"),
        ts_ms=2_000,
    )
    ledger.apply_fill(partial, close_order=False)
    assert ledger.balance("USDT").frozen == Decimal("36.036")

    released = ledger.release_order_reserve(ord_id="O3", ts_ms=3_000)
    assert released == Decimal("36.036")
    assert ledger.balance("USDT").frozen == Decimal("0")
    assert ledger.balance("USDT").available == Decimal("975.976")
    assert ledger.equity(quote_ccy="USDT", mark_prices={"BTC": "60000"}) == Decimal("999.976")
    assert ledger.check_invariants() == []


def test_binary_float_rejected_in_ledger_and_domain() -> None:
    with pytest.raises(TypeError, match="Binary float"):
        Ledger({"USDT": 1000.0})  # type: ignore[dict-item]

    with pytest.raises(TypeError, match="Binary float"):
        FillEvent(
            env="backtest",
            inst_id="BTC-USDT",
            ord_id="O1",
            trade_id="T1",
            side=Side.BUY,
            base_ccy="BTC",
            quote_ccy="USDT",
            qty=0.001,  # type: ignore[arg-type]
            price=Decimal("60000"),
            fee_ccy="USDT",
            fee=Decimal("0"),
            ts_ms=1_000,
        )


def test_invariant_checker_detects_corrupted_frozen_state() -> None:
    ledger = Ledger({"USDT": "1000"})
    ledger.reserve_for_order(ord_id="O4", ccy="USDT", amount="50", ts_ms=1_000)
    # Simulate internal ledger corruption for offline diagnose_diff triggering
    ledger._balances["USDT"].frozen = Decimal("40")  # noqa: SLF001

    violations = ledger.check_invariants()
    assert any(v.code == "FROZEN_MISMATCH" for v in violations)

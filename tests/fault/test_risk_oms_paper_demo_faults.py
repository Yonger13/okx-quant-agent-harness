"""Fault-injection tests for Risk, OMS crash recovery, Paper 24h soak, OKX Demo & Reconciler."""

from __future__ import annotations

import gzip
import json
from decimal import Decimal
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from okxquant.benchmarks import run_fault_attribution_ablation, run_paper_24h_soak_benchmark
from okxquant.domain import BarInterval, FillEvent, InstrumentType, Side
from okxquant.execution.okx_demo import (
    OkxDemoAdapter,
    OkxDemoConfig,
    OkxDemoCredentials,
    OkxDemoError,
    TokenBucketRateLimiter,
)
from okxquant.ledger import Ledger
from okxquant.market import default_btc_usdt_spec, generate_synthetic_candles
from okxquant.market.live import LiveCandleIngestor
from okxquant.oms import OrderManager, TransportState, VenueOrderState
from okxquant.reconcile import Reconciler, ReconcileStatus
from okxquant.risk import RiskConfig, RiskEngine, RiskReasonCode


def test_risk_engine_exact_section11_boundaries_and_circuit_breakers() -> None:
    inst = default_btc_usdt_spec()
    ledger = Ledger({"USDT": "1000"})
    cfg = RiskConfig(
        allowed_envs=("paper", "demo"),
        allowed_instruments=("BTC-USDT",),
        max_order_notional=Decimal("100"),
        max_single_instrument_exposure_bps=2000,
        max_open_orders=2,
        max_drawdown_bps=500,
    )
    risk = RiskEngine(cfg, initial_equity=Decimal("1000"))

    # Exact notional == 100.00 is ALLOWED (<= limit)
    ok = risk.check_order(
        env="paper",
        instrument=inst,
        side=Side.BUY,
        price=Decimal("50000"),
        qty=Decimal("0.002"),
        ledger=ledger,
        mark_price=Decimal("50000"),
        open_order_count=0,
    )
    assert ok.allowed is True

    # Notional 100.50 (> 100) is REJECTED
    too_big = risk.check_order(
        env="paper",
        instrument=inst,
        side=Side.BUY,
        price=Decimal("50000"),
        qty=Decimal("0.00201"),
        ledger=ledger,
        mark_price=Decimal("50000"),
        open_order_count=0,
    )
    assert too_big.allowed is False
    assert too_big.reason_code is RiskReasonCode.ORDER_NOTIONAL_EXCEEDED

    # Non-SPOT instrument blocked
    swap_inst = inst.model_copy(update={"inst_type": InstrumentType.SWAP})
    no_swap = risk.check_order(
        env="paper",
        instrument=swap_inst,
        side=Side.BUY,
        price=Decimal("50000"),
        qty=Decimal("0.001"),
        ledger=ledger,
        mark_price=Decimal("50000"),
        open_order_count=0,
    )
    assert no_swap.reason_code is RiskReasonCode.INSTRUMENT_NOT_SPOT

    # Drawdown == 500 bps (5.0% exact boundary) TRIPS halt immediately
    ledger_dd = Ledger({"USDT": "950"})
    dd_hit = risk.check_order(
        env="paper",
        instrument=inst,
        side=Side.BUY,
        price=Decimal("50000"),
        qty=Decimal("0.001"),
        ledger=ledger_dd,
        mark_price=Decimal("50000"),
        open_order_count=0,
    )
    assert dd_hit.allowed is False
    assert dd_hit.reason_code is RiskReasonCode.DRAWDOWN_LIMIT_TRIPPED
    assert risk.is_halted is True

    risk.reset_halt(operator="qa", reason="Verified recovery")
    assert risk.is_halted is False


def test_oms_crash_recovery_no_regression_and_late_fill_after_cancel(tmp_path: Path) -> None:
    db_file = tmp_path / "oms.db"
    ledger = Ledger({"USDT": "1000"})
    oms = OrderManager(db_file, ledger)

    order, created = oms.create_order_intent(
        intent_id="INTENT-1",
        env="demo",
        inst_id="BTC-USDT",
        side=Side.BUY,
        price="60000",
        qty="0.001",
        reserved_ccy="USDT",
        reserved_amount="60.06",
        ts_ms=1000,
    )
    assert created is True
    # Duplicate intent_id has zero side effects
    same_order, created2 = oms.create_order_intent(
        intent_id="INTENT-1",
        env="demo",
        inst_id="BTC-USDT",
        side=Side.BUY,
        price="60000",
        qty="0.001",
        reserved_ccy="USDT",
        reserved_amount="60.06",
        ts_ms=1001,
    )
    assert created2 is False
    assert same_order.cl_ord_id == order.cl_ord_id

    oms.mark_sending(order.cl_ord_id, ts_ms=1100)
    oms.mark_response_unknown(order.cl_ord_id, ts_ms=1200)

    # Blind duplicate send after timeout must be refused
    with pytest.raises(RuntimeError, match="Refusing duplicate send"):
        oms.mark_sending(order.cl_ord_id, ts_ms=1300)

    # Simulate process crash & restart from SQLite file
    oms.close()
    oms2 = OrderManager(db_file, ledger)
    unknowns = oms2.list_unknown_transport_orders()
    assert len(unknowns) == 1
    assert unknowns[0].transport_state is TransportState.RESPONSE_UNKNOWN

    # Venue confirms CANCELED -> reserve released; delayed LIVE WS must NOT regress state!
    oms2.apply_venue_update(
        order.cl_ord_id,
        venue_state=VenueOrderState.CANCELED,
        ord_id="EX-100",
        transport_received=True,
        ts_ms=2000,
    )
    after_stale = oms2.apply_venue_update(
        order.cl_ord_id,
        venue_state=VenueOrderState.LIVE,
        ts_ms=2100,
    )
    assert after_stale.venue_state is VenueOrderState.CANCELED
    assert any("stale_regression_ignored" in a for a in oms2.anomalies)

    # Late valid fill after CANCELED still posts idempotently and flags review
    late_fill = FillEvent(
        env="demo",
        inst_id="BTC-USDT",
        ord_id="EX-100",
        trade_id="T-LATE",
        side=Side.BUY,
        base_ccy="BTC",
        quote_ccy="USDT",
        qty=Decimal("0.001"),
        price=Decimal("59900"),
        fee_ccy="USDT",
        fee=Decimal("0.0599"),
        ts_ms=2200,
        feed="rest",
    )
    after_fill, applied = oms2.apply_fill(order.cl_ord_id, late_fill)
    assert applied is True
    assert after_fill.late_fill_after_cancel is True
    assert ledger.balance("BTC").available == Decimal("0.001")
    assert ledger.check_invariants() == []
    oms2.close()


def test_live_ingestor_gzip_capture_and_24h_paper_soak(tmp_path: Path) -> None:
    raw_log = tmp_path / "ws_raw.jsonl.gz"
    ingestor = LiveCandleIngestor(inst_id="BTC-USDT", bar=BarInterval.M1, raw_log_path=raw_log)
    bars = generate_synthetic_candles(bar=BarInterval.M1, count=5)
    b0 = bars[0]
    emitted = ingestor.on_ws_frame(
        {
            "data": [
                [
                    str(b0.open_ts_ms),
                    str(b0.open),
                    str(b0.high),
                    str(b0.low),
                    str(b0.close),
                    str(b0.volume),
                    "0",
                    "0",
                    "1",
                ]
            ]
        },
        recv_utc_ms=b0.close_ts_ms,
    )
    assert len(emitted) == 1
    with gzip.open(raw_log, "rt", encoding="utf-8") as fh:
        rec = json.loads(fh.readline())
    assert rec["recv_seq"] == 1
    assert rec["source"] == "okx_ws_business"

    # Full 24h (1,440 1m bars) + 3 disconnects Paper soak drill
    soak = run_paper_24h_soak_benchmark()
    assert soak["zero_invariant_violations"] is True
    assert soak["summary"]["bars_processed"] == 1440
    assert soak["summary"]["disconnects_recovered"] == 3


def test_okx_demo_adapter_isolation_rate_limiter_and_reconciler(tmp_path: Path) -> None:
    # Rejects production WS host in Demo config
    with pytest.raises(ValidationError):
        OkxDemoConfig(
            region="global",
            rest_base_url="https://www.okx.com",
            ws_private_url="wss://ws.okx.com:8443/ws/v5/private",
        )

    # Rate limiter reserves priority slots for cancels/recovery queries
    limiter = TokenBucketRateLimiter(capacity=5, refill_per_sec=0.0, reserved_for_priority=2)
    assert [limiter.acquire(priority=False) for _ in range(4)] == [True, True, True, False]
    assert [limiter.acquire(priority=True) for _ in range(3)] == [True, True, False]

    ledger = Ledger({"USDT": "1000"})
    oms = OrderManager(tmp_path / "demo_oms.db", ledger)
    order, _ = oms.create_order_intent(
        intent_id="DEMO-INT-1",
        env="demo",
        inst_id="BTC-USDT",
        side=Side.BUY,
        price="60000",
        qty="0.001",
        reserved_ccy="USDT",
        reserved_amount="60.06",
        ts_ms=1000,
    )
    oms.mark_sending(order.cl_ord_id, ts_ms=1100)
    oms.mark_response_unknown(order.cl_ord_id, ts_ms=1200)

    seen_sim_headers: list[str] = []

    def mock_okx(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v5/public/time":
            return httpx.Response(200, json={"code": "0", "data": [{"ts": "1735689600000"}]})
        seen_sim_headers.append(request.headers.get("x-simulated-trading", ""))
        assert "OK-ACCESS-SIGN" in request.headers

        if request.url.path == "/api/v5/trade/order" and request.method == "POST":
            # HTTP 200 with item-level sCode failure must raise OkxDemoError
            return httpx.Response(
                200,
                json={"code": "0", "data": [{"sCode": "51008", "sMsg": "Order failed"}]},
            )
        if request.url.path == "/api/v5/trade/order" and request.method == "GET":
            return httpx.Response(
                200,
                json={
                    "code": "0",
                    "data": [
                        {"ordId": "EX-99", "clOrdId": order.cl_ord_id, "state": "filled"}
                    ],
                },
            )
        if request.url.path == "/api/v5/trade/orders-pending":
            return httpx.Response(200, json={"code": "0", "data": []})
        if request.url.path == "/api/v5/trade/fills":
            return httpx.Response(
                200,
                json={
                    "code": "0",
                    "data": [
                        {
                            "instId": "BTC-USDT",
                            "ordId": "EX-99",
                            "clOrdId": order.cl_ord_id,
                            "tradeId": "T-DEMO-1",
                            "side": "buy",
                            "fillSz": "0.001",
                            "fillPx": "59900",
                            "feeCcy": "USDT",
                            "fee": "-0.0599",
                            "ts": "1500",
                        }
                    ],
                },
            )
        if request.url.path == "/api/v5/account/balance":
            return httpx.Response(
                200,
                json={
                    "code": "0",
                    "data": [
                        {
                            "details": [
                                {"ccy": "BTC", "cashBal": "0.001"},
                                {"ccy": "USDT", "cashBal": "940.0401"},
                            ]
                        }
                    ],
                },
            )
        return httpx.Response(404)

    cfg = OkxDemoConfig()
    creds = OkxDemoCredentials(api_key="k", secret_key="s", passphrase="p")
    with OkxDemoAdapter(cfg, credentials=creds, transport=httpx.MockTransport(mock_okx)) as adapter:
        # Write before clock sync rejected
        with pytest.raises(OkxDemoError, match="check_clock_sync"):
            adapter.place_limit_order(
                cl_ord_id="c1",
                inst_id="BTC-USDT",
                side=Side.BUY,
                price=Decimal("60000"),
                qty=Decimal("0.001"),
            )
        # Excessive clock skew rejected
        with pytest.raises(OkxDemoError, match="Clock skew"):
            adapter.check_clock_sync(local_ts_ms=1_735_689_620_000)

        assert adapter.check_clock_sync(local_ts_ms=1_735_689_600_500) == 500
        # HTTP 200 with item-level sCode != 0 rejected
        with pytest.raises(OkxDemoError, match="sCode=51008"):
            adapter.place_limit_order(
                cl_ord_id="c1",
                inst_id="BTC-USDT",
                side=Side.BUY,
                price=Decimal("60000"),
                qty=Decimal("0.001"),
            )

        risk = RiskEngine(RiskConfig(allowed_envs=("demo",)), initial_equity=Decimal("1000"))
        reconciler = Reconciler(adapter=adapter, oms=oms, ledger=ledger, risk_engine=risk)
        report = reconciler.reconcile(
            inst_id="BTC-USDT",
            buffered_ws_orders=[
                {"clOrdId": order.cl_ord_id, "ordId": "EX-99", "state": "live", "uTime": "1600"}
            ],
            now_ms=2000,
        )
        assert report.status is ReconcileStatus.CONVERGED
        assert report.new_orders_enabled is True
        assert report.unknown_orders_resolved == 1
        assert report.fills_merged == 1
        assert risk.is_halted is False
        assert all(h == "1" for h in seen_sim_headers)
    oms.close()


def test_section05_fault_attribution_ablation_proves_diagnostic_gain() -> None:
    res = run_fault_attribution_ablation()
    assert res["execution_mode"] == "deterministic_rule_scripted"
    aware = res["groups"]["fault_aware_rule_agent"]
    blind = res["groups"]["no_diagnostics_rule_agent"]
    assert aware["fault_isolation_rate"] == 1.0
    assert aware["normal_false_halt_rate"] == 0.0
    assert aware["incomplete_capture_pause_rate"] == 1.0
    assert aware["semantic_mis_mutation_count"] == 0
    assert blind["fault_isolation_rate"] == 0.0
    assert blind["semantic_mis_mutation_count"] > 0

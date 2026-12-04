"""Comprehensive R01-R13 code-review regression suite + 4-point subprocess crash-recovery tests."""

from __future__ import annotations

import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from okxquant.agent import (
    ModelEndpointConfig,
    ModelRoutingConfig,
    OpenAICompatibleLlmAdapter,
)
from okxquant.benchmarks import (
    run_checkpoint_cache_benchmark,
    run_dual_run_diagnostics_benchmark,
)
from okxquant.cli.main import main as cli_main
from okxquant.diagnostics import (
    DiffOutcome,
    DiffStage,
    ExecutionTrace,
    MinimalityStatus,
    TraceEvent,
    compare_runs,
    diff_traces,
    replay_single_trace,
)
from okxquant.domain import BarInterval, ExecutionPolicy, FillEvent, Side
from okxquant.engine import BacktestConfig, BacktestEngine
from okxquant.evaluation import CheckStatus, SealedHoldoutEvaluator
from okxquant.execution.paper import PaperTradingEngine
from okxquant.harness import (
    AgentAction,
    BudgetSpec,
    DataSplits,
    EvaluationProtocol,
    HarnessRunner,
    MissionSpec,
    MissionStatus,
    ToolStatus,
)
from okxquant.ledger import DuplicateFillConflictError, Ledger
from okxquant.market import (
    ParquetDatasetStore,
    default_btc_usdt_spec,
    generate_synthetic_candles,
)
from okxquant.market.live import LiveCandleIngestor
from okxquant.oms import OrderManager, TransportState, VenueOrderState
from okxquant.reconcile import Reconciler, ReconcileStatus
from okxquant.registry import ReleaseEnv, ReleaseIntegrityError, ReleaseRegistry
from okxquant.replay import reduce_trace
from okxquant.risk import HaltSource, RiskConfig, RiskEngine, RiskReasonCode
from okxquant.spec import StrategySpec
from okxquant.storage import SQLiteHarnessStore
from okxquant.strategy import FixedSmaBaselineStrategy
from okxquant.ui import create_app


class _FakeDemoVenue:
    """Minimal venue adapter for deterministic reconciler tests."""

    def __init__(self) -> None:
        self.pending: list[dict[str, Any]] = []
        self.fills: list[FillEvent] = []
        self.balances: dict[str, Decimal] = {}

    def query_order(
        self, *, inst_id: str, cl_ord_id: str | None = None, ord_id: str | None = None
    ) -> dict[str, Any] | None:
        return None

    def fetch_pending_orders(self, *, inst_id: str | None = None) -> list[dict[str, Any]]:
        return list(self.pending)

    def fetch_recent_fills(self, *, inst_id: str | None = None) -> list[FillEvent]:
        return list(self.fills)

    def fetch_account_balance(self, *, ccys: tuple[str, ...] = ()) -> dict[str, Decimal]:
        if ccys:
            return {c: self.balances.get(c, Decimal("0")) for c in ccys}
        return dict(self.balances)


def _active_trend_spec(target_bps: int = 1500) -> dict[str, Any]:
    return {
        "schema": "strategy/1",
        "hypothesis": "Fast 6-bar mean above 18-bar mean captures sustained directional drift.",
        "instrument": "BTC-USDT",
        "bar": "15m",
        "enter": ["gt", ["mean", "close", 6], ["mean", "close", 18]],
        "exit": ["lt", ["mean", "close", 6], ["mean", "close", 18]],
        "target_bps": target_bps,
        "cooldown_bars": 2,
        "stop_loss_bps": 200,
        "execution_policy": {"limit_offset_bps": 120, "order_ttl_bars": 3},
    }


def _complete_r10_nomination(
    runner: HarnessRunner,
    mission_id: str,
    version_id: str,
) -> None:
    d_res = runner.execute_action(
        mission_id,
        AgentAction(
            action_id=f"DEV-{version_id}",
            tool="run_backtest",
            args={"version_id": version_id, "window": "dev"},
            reason="Dev backtest",
        ),
    )
    assert d_res.status is ToolStatus.OK
    v_res = runner.execute_action(
        mission_id,
        AgentAction(
            action_id=f"VAL-{version_id}",
            tool="run_backtest",
            args={"version_id": version_id, "window": "val"},
            reason="Val backtest",
        ),
    )
    assert v_res.status is ToolStatus.OK
    st_res = runner.execute_action(
        mission_id,
        AgentAction(
            action_id=f"STR-{version_id}",
            tool="stress_test",
            args={
                "experiment_id": v_res.payload["experiment_id"],
                "scenarios": ["zero_cost", "ref_cost", "double_cost"],
            },
            reason="Stress test",
        ),
    )
    assert st_res.status is ToolStatus.OK
    rt_res = runner.execute_action(
        mission_id,
        AgentAction(
            action_id=f"RT-{version_id}",
            tool="red_team_check",
            args={"version_id": version_id},
            reason="Red-team check",
        ),
    )
    assert rt_res.status is ToolStatus.OK
    assert rt_res.payload["passed"] is True


# ---------------------------------------------------------------------------
# R01: Multi-source halt isolation (reconciler must NEVER clear manual/breaker)
# ---------------------------------------------------------------------------
def test_r01_reconcile_never_clears_manual_or_breaker_halt_and_positive_control(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "r01_oms.db"
    inst = default_btc_usdt_spec()
    ledger = Ledger({"USDT": "1000"})
    oms = OrderManager(db_path, ledger)
    cfg = RiskConfig(
        allowed_envs=("demo",),
        allowed_instruments=("BTC-USDT",),
        max_order_notional=Decimal("200"),
        max_single_instrument_exposure_bps=3000,
    )
    risk = RiskEngine(cfg, initial_equity=Decimal("1000"), halt_store=oms, env="demo")
    venue = _FakeDemoVenue()
    venue.balances = {"USDT": Decimal("1000"), "BTC": Decimal("0")}
    reconciler = Reconciler(
        adapter=venue,  # type: ignore[arg-type]
        oms=oms,
        ledger=ledger,
        risk_engine=risk,
    )

    # 1. Negative (R01): manual halt stays active even after clean reconciliation
    risk.halt("Emergency manual pause", source=HaltSource.MANUAL, instance_id="ops-1", ts_ms=1000)
    assert risk.is_halted is True

    rep = reconciler.reconcile(inst_id="BTC-USDT", now_ms=2000)
    assert rep.status is ReconcileStatus.CONVERGED
    assert rep.new_orders_enabled is False
    assert risk.is_halted is True
    assert any(h.source is HaltSource.MANUAL for h in risk.active_halts)

    ingestor = LiveCandleIngestor(inst_id="BTC-USDT", bar=BarInterval.M1, env="demo")
    ingestor.on_ws_frame(
        {"data": [["1000", "60000", "60100", "59900", "60000", "10", "0", "0", "1"]]},
        recv_utc_ms=2000,
    )
    dec = risk.check_order(
        env="demo",
        instrument=inst,
        side=Side.BUY,
        price=Decimal("60000"),
        qty=Decimal("0.001"),
        ledger=ledger,
        mark_price=Decimal("60000"),
        open_order_count=0,
        market_health=ingestor.health(now_ms=2000),
        now_ms=2000,
    )
    assert dec.allowed is False
    assert dec.reason_code is RiskReasonCode.EMERGENCY_HALTED

    # Persist check: reopening OMS + RiskEngine preserves manual halt
    oms.close()
    ledger2 = Ledger({"USDT": "1000"})
    oms2 = OrderManager(db_path, ledger2)
    risk2 = RiskEngine(cfg, initial_equity=Decimal("1000"), halt_store=oms2, env="demo")
    assert risk2.is_halted is True

    # 2. Positive control: explicitly clearing the exact manual halt instance re-enables orders
    cleared = risk2.clear_halt(
        source=HaltSource.MANUAL,
        instance_id="ops-1",
        operator="ops-lead",
        reason="Verified safe to resume",
        ts_ms=3000,
    )
    assert cleared is True
    assert risk2.is_halted is False

    reconciler2 = Reconciler(
        adapter=venue,  # type: ignore[arg-type]
        oms=oms2,
        ledger=ledger2,
        risk_engine=risk2,
    )
    rep2 = reconciler2.reconcile(inst_id="BTC-USDT", now_ms=3500)
    assert rep2.status is ReconcileStatus.CONVERGED
    assert rep2.new_orders_enabled is True
    assert risk2.is_halted is False

    dec2 = risk2.check_order(
        env="demo",
        instrument=inst,
        side=Side.BUY,
        price=Decimal("60000"),
        qty=Decimal("0.001"),
        ledger=ledger2,
        mark_price=Decimal("60000"),
        open_order_count=0,
        market_health=ingestor.health(now_ms=3500),
        now_ms=3500,
    )
    assert dec2.allowed is True
    oms2.close()


# ---------------------------------------------------------------------------
# R02: Atomic OMS + Ledger fill transaction (overfill/conflict rollback)
# ---------------------------------------------------------------------------
def test_r02_overfill_and_conflict_fill_atomic_rollback_sqlite_and_memory(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "r02_oms.db"
    ledger = Ledger({"USDT": "1000"})
    oms = OrderManager(db_path, ledger)

    order, created = oms.create_order_intent(
        intent_id="R02-INT-1",
        env="demo",
        inst_id="BTC-USDT",
        side=Side.BUY,
        price=Decimal("60000"),
        qty=Decimal("0.001"),
        reserved_ccy="USDT",
        reserved_amount=Decimal("60.06"),
        ts_ms=1000,
    )
    assert created is True

    fill1 = FillEvent(
        env="demo",
        inst_id="BTC-USDT",
        ord_id=order.cl_ord_id,
        trade_id="T1",
        side=Side.BUY,
        base_ccy="BTC",
        quote_ccy="USDT",
        qty=Decimal("0.0004"),
        price=Decimal("60000"),
        fee_ccy="USDT",
        fee=Decimal("0.024"),
        ts_ms=2000,
        feed="ws",
    )
    ord_after_f1, applied1 = oms.apply_fill(order.cl_ord_id, fill1)
    assert applied1 is True
    assert ord_after_f1.cum_fill_qty == Decimal("0.0004")

    snap_before = ledger.snapshot_dict()
    hash_before = ledger.state_hash()
    journal_len_before = len(ledger.journal)

    # 1. Negative (R02): overfill (0.0004 + 0.0008 > 0.001) must fail atomically
    overfill = fill1.model_copy(
        update={"trade_id": "T2-OVER", "qty": Decimal("0.0008"), "fee": Decimal("0.048")}
    )
    with pytest.raises(ValueError, match="Overfill detected"):
        oms.apply_fill(order.cl_ord_id, overfill)

    assert ledger.snapshot_dict() == snap_before
    assert ledger.state_hash() == hash_before
    assert len(ledger.journal) == journal_len_before
    reloaded_order = oms.get_by_cl_ord_id(order.cl_ord_id)
    assert reloaded_order is not None
    assert reloaded_order.cum_fill_qty == Decimal("0.0004")

    # 2. Negative: conflicting duplicate trade_id with altered price must raise & rollback
    conflict_fill = fill1.model_copy(update={"price": Decimal("59500"), "feed": "rest"})
    with pytest.raises(DuplicateFillConflictError):
        oms.apply_fill(order.cl_ord_id, conflict_fill)
    assert ledger.state_hash() == hash_before

    # 3. Positive control: valid remaining 0.0006 fill commits cleanly and closes reserve
    fill2 = fill1.model_copy(
        update={"trade_id": "T2-OK", "qty": Decimal("0.0006"), "fee": Decimal("0.036")}
    )
    ord_final, applied2 = oms.apply_fill(order.cl_ord_id, fill2)
    assert applied2 is True
    assert ord_final.cum_fill_qty == Decimal("0.001")
    assert ord_final.venue_state is VenueOrderState.FILLED
    assert ord_final.remaining_frozen == Decimal("0")
    assert ord_final.reserve_closed is True
    assert ledger.check_invariants() == []
    oms.close()


# ---------------------------------------------------------------------------
# R03: Process restart recovers frozen Ledger balances & seen_fills from SQLite
# ---------------------------------------------------------------------------
def test_r03_oms_restart_recovers_frozen_ledger_and_rejects_duplicate_fills(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "r03_restart.db"
    ledger1 = Ledger({"USDT": "1000"})
    oms1 = OrderManager(db_path, ledger1)
    order, _ = oms1.create_order_intent(
        intent_id="R03-INT-1",
        env="demo",
        inst_id="BTC-USDT",
        side=Side.BUY,
        price=Decimal("60000"),
        qty=Decimal("0.001"),
        reserved_ccy="USDT",
        reserved_amount=Decimal("60.06"),
        ts_ms=1000,
    )
    assert ledger1.balance("USDT").frozen == Decimal("60.06")
    fill1 = FillEvent(
        env="demo",
        inst_id="BTC-USDT",
        ord_id=order.cl_ord_id,
        trade_id="T1",
        side=Side.BUY,
        base_ccy="BTC",
        quote_ccy="USDT",
        qty=Decimal("0.0004"),
        price=Decimal("60000"),
        fee_ccy="USDT",
        fee=Decimal("0.024"),
        ts_ms=2000,
        feed="ws",
    )
    oms1.apply_fill(order.cl_ord_id, fill1)
    expected_hash = ledger1.state_hash()
    expected_snap = ledger1.snapshot_dict()
    oms1.close()

    # Restart with a fresh blank Ledger({"USDT": "1000"})
    fresh_ledger = Ledger({"USDT": "1000"})
    oms2 = OrderManager(db_path, fresh_ledger)
    assert fresh_ledger.snapshot_dict() == expected_snap
    assert fresh_ledger.state_hash() == expected_hash
    assert fresh_ledger.balance("USDT").frozen > Decimal("0")

    # Duplicate REST replay of T1 must be ignored after restart
    _, dup_applied = oms2.apply_fill(order.cl_ord_id, fill1.model_copy(update={"feed": "rest"}))
    assert dup_applied is False
    assert fresh_ledger.state_hash() == expected_hash
    assert fresh_ledger.check_invariants() == []
    oms2.close()


# ---------------------------------------------------------------------------
# R04: Terminal FILLED never regresses and holds reserve until full settlement
# ---------------------------------------------------------------------------
def test_r04_terminal_filled_never_regresses_and_keeps_reserve_until_full_settlement(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "r04_terminal.db"
    ledger = Ledger({"USDT": "1000"})
    oms = OrderManager(db_path, ledger)

    order, _ = oms.create_order_intent(
        intent_id="R04-INT-1",
        env="demo",
        inst_id="BTC-USDT",
        side=Side.BUY,
        price=Decimal("60000"),
        qty=Decimal("0.001"),
        reserved_ccy="USDT",
        reserved_amount=Decimal("60.06"),
        ts_ms=1000,
    )
    # Venue reports terminal FILLED before fill records arrive
    filled_early = oms.apply_venue_update(
        order.cl_ord_id,
        venue_state=VenueOrderState.FILLED,
        ord_id="EX-400",
        transport_received=True,
        ts_ms=1500,
    )
    assert filled_early.venue_state is VenueOrderState.FILLED
    assert filled_early.unsettled_qty == Decimal("0.001")
    assert filled_early.remaining_frozen == Decimal("60.06")
    assert ledger.balance("USDT").frozen == Decimal("60.06")

    # Late partial fill arrives: venue_state MUST stay FILLED (zero regression!)
    f1 = FillEvent(
        env="demo",
        inst_id="BTC-USDT",
        ord_id=order.cl_ord_id,
        trade_id="T1",
        side=Side.BUY,
        base_ccy="BTC",
        quote_ccy="USDT",
        qty=Decimal("0.0004"),
        price=Decimal("60000"),
        fee_ccy="USDT",
        fee=Decimal("0.024"),
        ts_ms=2000,
        feed="ws",
    )
    after_f1, app1 = oms.apply_fill(order.cl_ord_id, f1)
    assert app1 is True
    assert after_f1.venue_state is VenueOrderState.FILLED
    assert after_f1.cum_fill_qty == Decimal("0.0004")
    assert after_f1.unsettled_qty == Decimal("0.0006")
    assert after_f1.remaining_frozen > Decimal("0")

    # Final partial fill settles full quantity and closes reserve
    f2 = f1.model_copy(
        update={"trade_id": "T2", "qty": Decimal("0.0006"), "fee": Decimal("0.036")}
    )
    after_f2, app2 = oms.apply_fill(order.cl_ord_id, f2)
    assert app2 is True
    assert after_f2.venue_state is VenueOrderState.FILLED
    assert after_f2.unsettled_qty == Decimal("0")
    assert after_f2.remaining_frozen == Decimal("0")
    assert after_f2.reserve_closed is True
    assert ledger.balance("USDT").frozen == Decimal("0")
    assert ledger.check_invariants() == []
    oms.close()


# ---------------------------------------------------------------------------
# 4-Point Real Subprocess Crash-Recovery Tests (Section 04 / Section 10)
# ---------------------------------------------------------------------------
def _run_crash_subprocess(script: str, db_path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", script, str(db_path)],
        capture_output=True,
        text=True,
        check=False,
    )


def test_4_point_real_subprocess_crash_recovery_with_duplicate_fill_replay(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "crash_4pt.db"

    # Crash Point 1: hard os._exit immediately after freeze commit
    p1 = _run_crash_subprocess(
        """
import os, sys
from decimal import Decimal
from okxquant.domain import Side
from okxquant.ledger import Ledger
from okxquant.oms import OrderManager

oms = OrderManager(sys.argv[1], Ledger({"USDT": "1000"}))
oms.create_order_intent(
    intent_id="CRASH-INT-1", env="demo", inst_id="BTC-USDT", side=Side.BUY,
    price=Decimal("60000"), qty=Decimal("0.001"),
    reserved_ccy="USDT", reserved_amount=Decimal("60.06"), ts_ms=1000,
)
os._exit(137)
""",
        db_path,
    )
    assert p1.returncode == 137

    l1 = Ledger({"USDT": "1000"})
    oms1 = OrderManager(db_path, l1)
    assert l1.balance("USDT").frozen == Decimal("60.06")
    assert l1.balance("USDT").available == Decimal("939.94")
    # Re-submitting same intent_id after restart is idempotent
    ord1, created_again = oms1.create_order_intent(
        intent_id="CRASH-INT-1",
        env="demo",
        inst_id="BTC-USDT",
        side=Side.BUY,
        price=Decimal("60000"),
        qty=Decimal("0.001"),
        reserved_ccy="USDT",
        reserved_amount=Decimal("60.06"),
        ts_ms=1100,
    )
    assert created_again is False
    oms1.close()

    # Crash Point 2: hard crash right after mark_sending / RESPONSE_UNKNOWN
    p2 = _run_crash_subprocess(
        """
import os, sys
from okxquant.ledger import Ledger
from okxquant.oms import OrderManager

oms = OrderManager(sys.argv[1], Ledger({"USDT": "1000"}))
o = oms.get_by_intent("CRASH-INT-1")
oms.mark_sending(o.cl_ord_id, ts_ms=1200)
oms.mark_response_unknown(o.cl_ord_id, ts_ms=1300)
os._exit(137)
""",
        db_path,
    )
    assert p2.returncode == 137

    l2 = Ledger({"USDT": "1000"})
    oms2 = OrderManager(db_path, l2)
    unknowns = oms2.list_unknown_transport_orders()
    assert len(unknowns) == 1
    assert unknowns[0].transport_state is TransportState.RESPONSE_UNKNOWN
    oms2.apply_venue_update(
        ord1.cl_ord_id,
        venue_state=VenueOrderState.LIVE,
        ord_id="EX-CRASH",
        transport_received=True,
        ts_ms=1400,
    )
    oms2.close()

    # Crash Point 3: crash BEFORE fill SQLite COMMIT -> clean rollback, fill replay succeeds
    p3 = _run_crash_subprocess(
        """
import os, sys
from decimal import Decimal
from okxquant.domain import FillEvent, Side
from okxquant.ledger import Ledger
from okxquant.oms import OrderManager

oms = OrderManager(sys.argv[1], Ledger({"USDT": "1000"}))
o = oms.get_by_intent("CRASH-INT-1")
fill = FillEvent(
    env="demo", inst_id="BTC-USDT", ord_id=o.cl_ord_id, trade_id="T-CRASH-1",
    side=Side.BUY, base_ccy="BTC", quote_ccy="USDT", qty=Decimal("0.0005"),
    price=Decimal("60000"), fee_ccy="USDT", fee=Decimal("0.03"), ts_ms=1500, feed="ws",
)
try:
    oms.apply_fill(o.cl_ord_id, fill, _fail_before_commit=True)
except RuntimeError:
    os._exit(137)
""",
        db_path,
    )
    assert p3.returncode == 137

    l3 = Ledger({"USDT": "1000"})
    oms3 = OrderManager(db_path, l3)
    o3 = oms3.get_by_cl_ord_id(ord1.cl_ord_id)
    assert o3 is not None
    assert o3.cum_fill_qty == Decimal("0")
    assert l3.balance("USDT").frozen == Decimal("60.06")
    oms3.close()

    # Crash Point 4: crash AFTER fill SQLite COMMIT BEFORE memory refresh -> restart deduplicates
    p4 = _run_crash_subprocess(
        """
import os, sys
from decimal import Decimal
from okxquant.domain import FillEvent, Side
from okxquant.ledger import Ledger
from okxquant.oms import OrderManager

oms = OrderManager(sys.argv[1], Ledger({"USDT": "1000"}))
o = oms.get_by_intent("CRASH-INT-1")
fill = FillEvent(
    env="demo", inst_id="BTC-USDT", ord_id=o.cl_ord_id, trade_id="T-CRASH-1",
    side=Side.BUY, base_ccy="BTC", quote_ccy="USDT", qty=Decimal("0.0005"),
    price=Decimal("60000"), fee_ccy="USDT", fee=Decimal("0.03"), ts_ms=1500, feed="ws",
)
try:
    oms.apply_fill(o.cl_ord_id, fill, _fail_after_commit_before_memory=True)
except RuntimeError:
    os._exit(137)
""",
        db_path,
    )
    assert p4.returncode == 137

    l4 = Ledger({"USDT": "1000"})
    oms4 = OrderManager(db_path, l4)
    o4 = oms4.get_by_cl_ord_id(ord1.cl_ord_id)
    assert o4 is not None
    assert o4.cum_fill_qty == Decimal("0.0005")
    assert l4.balance("BTC").available == Decimal("0.0005")
    # Replay same fill again after restart -> ignored idempotently!
    dup_fill = FillEvent(
        env="demo",
        inst_id="BTC-USDT",
        ord_id=ord1.cl_ord_id,
        trade_id="T-CRASH-1",
        side=Side.BUY,
        base_ccy="BTC",
        quote_ccy="USDT",
        qty=Decimal("0.0005"),
        price=Decimal("60000"),
        fee_ccy="USDT",
        fee=Decimal("0.03"),
        ts_ms=1550,
        feed="rest",
    )
    _, applied_dup = oms4.apply_fill(ord1.cl_ord_id, dup_fill)
    assert applied_dup is False
    assert l4.balance("BTC").available == Decimal("0.0005")
    assert l4.check_invariants() == []
    oms4.close()


# ---------------------------------------------------------------------------
# R05: Release binds exact evaluated strategy_hash, cert_sha256, & NOT_RUN gate
# ---------------------------------------------------------------------------
def test_r05_release_blocks_modified_spec_tampered_cert_and_allows_exact_version(
    tmp_path: Path,
) -> None:
    ds_store = ParquetDatasetStore(tmp_path / "data")
    step = BarInterval.M15.duration_ms
    start = 1_735_689_600_000
    candles = generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=480)
    manifest_path, _ = ds_store.publish_dataset(
        dataset_id="r05_ds",
        env="synthetic",
        instrument=default_btc_usdt_spec(),
        bar=BarInterval.M15,
        start_ts_ms=start,
        end_ts_ms=start + 480 * step,
        candles=candles,
    )
    store = SQLiteHarnessStore(tmp_path / "r05.db")
    runner = HarnessRunner(
        store, dataset_store=ds_store, dataset_manifests={"r05_ds": manifest_path}
    )
    protocol = EvaluationProtocol(
        min_trades=1, max_target_bps=2000, max_drawdown_bps=2000, min_sealed_net_return_bps=-500
    )
    splits = DataSplits(
        dataset_id="r05_ds",
        dev_start_ms=start,
        dev_end_ms=start + 180 * step,
        val_start_ms=start + 180 * step,
        val_end_ms=start + 330 * step,
        sealed_start_ms=start + 330 * step,
        sealed_end_ms=start + 480 * step,
    )
    runner.create_mission(
        MissionSpec(
            mission_id="M_R05",
            objective="Verify exact evaluated strategy hash binding on release.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=splits,
            protocol=protocol,
            budget=BudgetSpec(max_unique_candidates=4, max_model_calls=12),
        )
    )
    spec_1500 = _active_trend_spec(target_bps=1500)
    runner.execute_action(
        "M_R05",
        AgentAction(action_id="S1", tool="submit_strategy", args={"spec": spec_1500}, reason="v1"),
    )
    _complete_r10_nomination(runner, "M_R05", "M_R05-V01")
    fin = runner.execute_action(
        "M_R05",
        AgentAction(
            action_id="F1",
            tool="finish",
            args={
                "outcome": "nominate",
                "nominated_version_id": "M_R05-V01",
                "rationale": "Verified",
            },
            reason="Nominate",
        ),
    )
    assert fin.status is ToolStatus.OK

    evaluator = SealedHoldoutEvaluator(store, ds_store)
    cert = evaluator.evaluate_nominated(mission_id="M_R05", manifest_path=manifest_path)
    assert cert.eligible_for_paper is True

    registry = ReleaseRegistry(tmp_path / "releases")

    # 1. Negative (R05 core): modified working-copy spec (1500 -> 1000 bps) MUST be rejected
    modified_spec = StrategySpec.model_validate(_active_trend_spec(target_bps=1000))
    with pytest.raises(ReleaseIntegrityError, match="canonical_hash"):
        registry.freeze_for_paper(spec=modified_spec, certificate=cert)

    # 2. Negative: tampered certificate digest MUST be rejected
    bad_cert = cert.model_copy(update={"verdict": "TAMPERED"})
    exact_spec = StrategySpec.model_validate(spec_1500)
    with pytest.raises(ReleaseIntegrityError, match="certificate_sha256"):
        registry.freeze_for_paper(spec=exact_spec, certificate=bad_cert)

    # 3. Positive control: exact evaluated spec freezes & verifies cleanly
    rel_path, rel = registry.freeze_for_paper(spec=exact_spec, certificate=cert)
    loaded_rel, _ = registry.load_and_verify(rel_path, required_env=ReleaseEnv.PAPER)
    assert loaded_rel.canonical_hash == cert.strategy_hash

    # 4. Negative: short sealed slice (< 20 bars) produces NOT_RUN lookahead & blocks eligibility
    short_splits = DataSplits(
        dataset_id="r05_ds",
        dev_start_ms=start,
        dev_end_ms=start + 180 * step,
        val_start_ms=start + 180 * step,
        val_end_ms=start + 330 * step,
        sealed_start_ms=start + 330 * step,
        sealed_end_ms=start + 345 * step,  # only 15 bars!
    )
    runner.create_mission(
        MissionSpec(
            mission_id="M_R05_SHORT",
            objective="Verify short sealed sample marks lookahead NOT_RUN and fails.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=short_splits,
            protocol=protocol,
            budget=BudgetSpec(max_unique_candidates=4, max_model_calls=12),
        )
    )
    runner.execute_action(
        "M_R05_SHORT",
        AgentAction(action_id="S1", tool="submit_strategy", args={"spec": spec_1500}, reason="v1"),
    )
    _complete_r10_nomination(runner, "M_R05_SHORT", "M_R05_SHORT-V01")
    runner.execute_action(
        "M_R05_SHORT",
        AgentAction(
            action_id="F1",
            tool="finish",
            args={
                "outcome": "nominate",
                "nominated_version_id": "M_R05_SHORT-V01",
                "rationale": "Short test",
            },
            reason="Nominate",
        ),
    )
    short_cert = evaluator.evaluate_nominated(mission_id="M_R05_SHORT", manifest_path=manifest_path)
    assert short_cert.eligible_for_paper is False
    la_check = next(c for c in short_cert.checks if c.name == "anti_lookahead")
    assert la_check.status is CheckStatus.NOT_RUN
    store.close()


# ---------------------------------------------------------------------------
# R06: True independent dual-run diff (symmetric + catches STRATEGY divergence)
# ---------------------------------------------------------------------------
def test_r06_true_dual_run_diff_symmetry_and_strategy_divergence() -> None:
    left = ExecutionTrace(
        run_id="LEFT-RUN",
        initial_balances={"USDT": "1000"},
        events=(
            TraceEvent(
                event_id="sig-1",
                engine_seq=1,
                event_type="signal",
                business_intent_key="v1|BTC-USDT|1000",
                recv_ts_ms=1000,
                payload={"inst_id": "BTC-USDT", "target_bps": 0},
            ),
        ),
    )
    right = ExecutionTrace(
        run_id="RIGHT-RUN",
        initial_balances={"USDT": "1000"},
        events=(
            TraceEvent(
                event_id="sig-1",
                engine_seq=1,
                event_type="signal",
                business_intent_key="v1|BTC-USDT|1000",
                recv_ts_ms=1000,
                payload={"inst_id": "BTC-USDT", "target_bps": 1000},
            ),
        ),
    )

    rep_lr = compare_runs(left, right)
    rep_rl = compare_runs(right, left)
    assert rep_lr.outcome is DiffOutcome.INTERNAL_DIFFERENCE
    assert rep_lr.first is not None and rep_lr.first.stage is DiffStage.STRATEGY
    assert rep_rl.outcome is DiffOutcome.INTERNAL_DIFFERENCE
    assert rep_rl.first is not None and rep_rl.first.stage is DiffStage.STRATEGY
    assert rep_lr.first.left_value == rep_rl.first.right_value
    assert rep_lr.first.right_value == rep_rl.first.left_value

    # Missing left_run_id in Harness diagnose_diff must return INSUFFICIENT_EVIDENCE
    store = SQLiteHarnessStore(":memory:")
    runner = HarnessRunner(store)
    runner.register_trace("ONLY-RIGHT", right)
    runner.create_mission(
        MissionSpec(
            mission_id="M_R06",
            objective="Verify missing left trace does not fabricate injected diff.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=DataSplits(
                dataset_id="ds",
                dev_start_ms=0,
                dev_end_ms=100,
                val_start_ms=100,
                val_end_ms=200,
                sealed_start_ms=200,
                sealed_end_ms=300,
            ),
        )
    )
    res = runner.execute_action(
        "M_R06",
        AgentAction(
            action_id="D1",
            tool="diagnose_diff",
            args={
                "left_run_id": "MISSING-LEFT",
                "right_run_id": "ONLY-RIGHT",
                "suspected_issue": "Check signal diff",
            },
            reason="Diagnose dual-run",
        ),
    )
    assert res.payload["outcome"] == DiffOutcome.INSUFFICIENT_EVIDENCE.value
    store.close()


# ---------------------------------------------------------------------------
# R07: Context returns concrete observations & errors; agent repairs invalid DSL
# ---------------------------------------------------------------------------
def test_r07_agent_sees_concrete_observations_errors_and_repairs_invalid_dsl(
    tmp_path: Path,
) -> None:
    ds_store = ParquetDatasetStore(tmp_path / "data")
    step = BarInterval.M15.duration_ms
    start = 1_735_689_600_000
    candles = generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=240)
    manifest_path, _ = ds_store.publish_dataset(
        dataset_id="r07_ds",
        env="synthetic",
        instrument=default_btc_usdt_spec(),
        bar=BarInterval.M15,
        start_ts_ms=start,
        end_ts_ms=start + 240 * step,
        candles=candles,
    )
    store = SQLiteHarnessStore(":memory:")
    runner = HarnessRunner(
        store, dataset_store=ds_store, dataset_manifests={"r07_ds": manifest_path}
    )
    runner.create_mission(
        MissionSpec(
            mission_id="M_R07",
            objective="Verify R07 observation visibility and DSL self-repair.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=DataSplits(
                dataset_id="r07_ds",
                dev_start_ms=start,
                dev_end_ms=start + 120 * step,
                val_start_ms=start + 120 * step,
                val_end_ms=start + 180 * step,
                sealed_start_ms=start + 180 * step,
                sealed_end_ms=start + 240 * step,
            ),
        )
    )

    seen_price = False
    repaired_from_error = False

    class _RepairAdapter:
        def __init__(self) -> None:
            self.step = 0

        def next_action(
            self, context: dict[str, Any], tools: list[dict[str, Any]]
        ) -> AgentAction | None:
            nonlocal seen_price, repaired_from_error
            self.step += 1
            obs = context.get("recent_observations") or []
            if self.step == 1:
                return AgentAction(
                    action_id="R07-1",
                    tool="inspect_data",
                    args={"dataset_id": "r07_ds", "instrument": "BTC-USDT"},
                    reason="Inspect prices",
                )
            if self.step == 2:
                last_summary = obs[-1]["summary"]
                assert "price_summary" in last_summary
                assert last_summary["price_summary"]["last_close"] is not None
                seen_price = True
                # Submit intentionally illegal lookahead DSL
                bad = {
                    **_active_trend_spec(),
                    "enter": ["gt", "close", ["lag", "close", -1]],
                }
                return AgentAction(
                    action_id="R07-2",
                    tool="submit_strategy",
                    args={"spec": bad},
                    reason="Test invalid lag rejection feedback",
                )
            if self.step == 3:
                last_errors = obs[-1].get("errors") or []
                assert any("lag" in str(e).lower() for e in last_errors)
                repaired_from_error = True
                return AgentAction(
                    action_id="R07-3",
                    tool="submit_strategy",
                    args={"spec": _active_trend_spec()},
                    reason="Repair DSL using compiler error path",
                )
            if self.step == 4:
                ev_id = obs[0]["evidence_id"]
                return AgentAction(
                    action_id="R07-4",
                    tool="get_evidence",
                    args={"evidence_id": ev_id},
                    reason="Read full archived evidence",
                )
            return None

    results = runner.run("M_R07", _RepairAdapter())
    assert seen_price is True
    assert repaired_from_error is True
    assert results[0].status is ToolStatus.OK
    assert results[1].status is ToolStatus.REJECTED
    assert results[2].status is ToolStatus.OK
    assert results[3].status is ToolStatus.OK
    assert results[3].payload["tool_name"] == "inspect_data"
    store.close()


# ---------------------------------------------------------------------------
# R08: Atomic pre-request budget reservation (cap=1 calls adapter/HTTP ONCE!)
# ---------------------------------------------------------------------------
def test_r08_atomic_budget_ceiling_1_blocks_second_call_and_retries(tmp_path: Path) -> None:
    db_path = tmp_path / "r08.db"
    store = SQLiteHarnessStore(db_path)
    runner = HarnessRunner(store)
    splits = DataSplits(
        dataset_id="ds_r08",
        dev_start_ms=0,
        dev_end_ms=100,
        val_start_ms=100,
        val_end_ms=200,
        sealed_start_ms=200,
        sealed_end_ms=300,
    )

    # 1. Plain adapter with max_model_calls=1 -> invoked AT MOST ONCE
    runner.create_mission(
        MissionSpec(
            mission_id="M_CAP1",
            objective="Verify strict cap=1 invokes adapter once.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=splits,
            budget=BudgetSpec(max_unique_candidates=4, max_model_calls=1),
        )
    )

    class _CountingAdapter:
        def __init__(self) -> None:
            self.calls = 0

        def next_action(
            self, context: dict[str, Any], tools: list[dict[str, Any]]
        ) -> AgentAction | None:
            self.calls += 1
            return AgentAction(
                action_id=f"C-{self.calls}",
                tool="submit_strategy",
                args={"spec": _active_trend_spec()},
                reason="Propose",
            )

    adapter = _CountingAdapter()
    res = runner.run("M_CAP1", adapter)
    assert adapter.calls == 1
    assert len(res) == 1
    _, st, usage = store.get_mission("M_CAP1")
    assert st is MissionStatus.BUDGET_EXHAUSTED
    assert usage.model_calls == 1

    # 2. LLM adapter with malformed JSON + max_parse_retries=2 under max_model_calls=1:
    # HTTP transport MUST receive EXACTLY 1 request (retry #2 blocked BEFORE HTTP!)
    runner.create_mission(
        MissionSpec(
            mission_id="M_LLM_CAP1",
            objective="Verify LLM parse retries cannot exceed max_model_calls=1.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=splits,
            budget=BudgetSpec(max_unique_candidates=4, max_model_calls=1),
        )
    )
    http_hits = 0

    def _bad_json_handler(request: httpx.Request) -> httpx.Response:
        nonlocal http_hits
        http_hits += 1
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "NOT VALID JSON"}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10},
            },
        )

    routing = ModelRoutingConfig(
        reasoning=ModelEndpointConfig(
            provider="mock",
            base_url="http://127.0.0.1:9999/v1",
            model_name="mock-model",
        )
    )
    llm = OpenAICompatibleLlmAdapter(
        routing,
        transport=httpx.MockTransport(_bad_json_handler),
        api_key_override="test-key",
        max_parse_retries=2,
    )
    runner.run("M_LLM_CAP1", llm)
    assert http_hits == 1
    _, st_llm, usage_llm = store.get_mission("M_LLM_CAP1")
    assert st_llm is MissionStatus.BUDGET_EXHAUSTED
    assert usage_llm.model_calls == 1
    assert usage_llm.prompt_tokens == 50

    # 3. Timeout marks unknown billing call cleanly
    runner.create_mission(
        MissionSpec(
            mission_id="M_LLM_TIMEOUT",
            objective="Verify HTTP timeout records unknown billing call.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=splits,
            budget=BudgetSpec(max_unique_candidates=4, max_model_calls=2),
        )
    )

    def _timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("simulated network timeout")

    llm_timeout = OpenAICompatibleLlmAdapter(
        routing,
        transport=httpx.MockTransport(_timeout_handler),
        api_key_override="test-key",
        max_parse_retries=0,
    )
    with pytest.raises(Exception, match="timeout"):
        runner.run("M_LLM_TIMEOUT", llm_timeout)
    _, _, usage_to = store.get_mission("M_LLM_TIMEOUT")
    assert usage_to.unknown_billing_calls == 1
    store.close()


# ---------------------------------------------------------------------------
# R09: Cross-process MCP server & CLI research run/resume/report hydration
# ---------------------------------------------------------------------------
def test_r09_cross_process_mcp_and_research_resume_execute_backtest(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    ds_store = ParquetDatasetStore(data_dir)
    step = BarInterval.M15.duration_ms
    start = 1_735_689_600_000
    candles = generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=480)
    manifest_path, _ = ds_store.publish_dataset(
        dataset_id="r09_ds",
        env="synthetic",
        instrument=default_btc_usdt_spec(),
        bar=BarInterval.M15,
        start_ts_ms=start,
        end_ts_ms=start + 480 * step,
        candles=candles,
    )
    db_path = tmp_path / "r09.sqlite"
    mission_path = tmp_path / "mission.json"
    mission = MissionSpec(
        mission_id="M_R09",
        objective="Test cross-process MCP and CLI research run/resume/report.",
        allowed_instruments=("BTC-USDT",),
        allowed_bars=(BarInterval.M15,),
        splits=DataSplits(
            dataset_id="r09_ds",
            dev_start_ms=start,
            dev_end_ms=start + 180 * step,
            val_start_ms=start + 180 * step,
            val_end_ms=start + 330 * step,
            sealed_start_ms=start + 330 * step,
            sealed_end_ms=start + 480 * step,
        ),
        protocol=EvaluationProtocol(min_trades=1, max_target_bps=2000),
        budget=BudgetSpec(max_unique_candidates=4, max_model_calls=24, max_tool_calls=40),
    )
    mission_path.write_text(mission.model_dump_json(indent=2), encoding="utf-8")

    # Step 1: CLI research run (partial: max_steps=2 -> inspect_data + submit_strategy)
    rc_run = cli_main(
        [
            "research",
            "run",
            "--mission",
            str(mission_path),
            "--manifest",
            str(manifest_path),
            "--data-dir",
            str(data_dir),
            "--db",
            str(db_path),
            "--agent",
            "iterative",
            "--max-steps",
            "2",
        ]
    )
    assert rc_run == 0

    # Step 2: Spawn a SEPARATE subprocess running `okxq mcp-serve` and execute run_backtest!
    rpc_requests = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {
                        "name": "run_backtest",
                        "arguments": {"version_id": "M_R09-V01", "window": "dev"},
                    },
                }
            ),
        ]
    ) + "\n"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "okxquant.cli.main",
            "mcp-serve",
            "--db",
            str(db_path),
            "--mission-id",
            "M_R09",
        ],
        input=rpc_requests,
        capture_output=True,
        text=True,
        check=True,
    )
    lines = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
    assert len(lines) == 2
    bt_call = json.loads(lines[1]["result"]["content"][0]["text"])
    assert bt_call["status"] == "ok"
    assert "metrics" in bt_call["payload"]

    # Step 3: CLI research resume finishes the mission cleanly in a new HarnessRunner.from_db
    rc_resume = cli_main(
        [
            "research",
            "resume",
            "--mission-id",
            "M_R09",
            "--db",
            str(db_path),
            "--agent",
            "iterative",
            "--max-steps",
            "20",
        ]
    )
    assert rc_resume == 0

    # Step 4: CLI research report generates standalone HTML with DSL diff & evidence
    report_html_path = tmp_path / "report.html"
    rc_rep = cli_main(
        [
            "research",
            "report",
            "--mission-id",
            "M_R09",
            "--db",
            str(db_path),
            "--output",
            str(report_html_path),
        ]
    )
    assert rc_rep == 0
    html_text = report_html_path.read_text(encoding="utf-8")
    assert "M_R09" in html_text
    assert "Parent-Child DSL Diff" in html_text
    assert "Evidence Chain" in html_text


# ---------------------------------------------------------------------------
# R10: Nomination gate rejects missing or quarantined evidence; allows complete
# ---------------------------------------------------------------------------
def test_r10_nomination_gate_rejects_incomplete_and_quarantined_allows_complete(
    tmp_path: Path,
) -> None:
    ds_store = ParquetDatasetStore(tmp_path / "data")
    step = BarInterval.M15.duration_ms
    start = 1_735_689_600_000
    candles = generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=480)
    manifest_path, _ = ds_store.publish_dataset(
        dataset_id="r10_ds",
        env="synthetic",
        instrument=default_btc_usdt_spec(),
        bar=BarInterval.M15,
        start_ts_ms=start,
        end_ts_ms=start + 480 * step,
        candles=candles,
    )
    store = SQLiteHarnessStore(":memory:")
    runner = HarnessRunner(
        store, dataset_store=ds_store, dataset_manifests={"r10_ds": manifest_path}
    )
    runner.create_mission(
        MissionSpec(
            mission_id="M_R10",
            objective="Verify strict R10 nomination evidence gate.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=DataSplits(
                dataset_id="r10_ds",
                dev_start_ms=start,
                dev_end_ms=start + 180 * step,
                val_start_ms=start + 180 * step,
                val_end_ms=start + 330 * step,
                sealed_start_ms=start + 330 * step,
                sealed_end_ms=start + 480 * step,
            ),
            protocol=EvaluationProtocol(min_trades=1, max_target_bps=2000),
            budget=BudgetSpec(max_unique_candidates=4, max_model_calls=20),
        )
    )
    runner.execute_action(
        "M_R10",
        AgentAction(
            action_id="S1",
            tool="submit_strategy",
            args={"spec": _active_trend_spec(1500)},
            reason="v1",
        ),
    )

    # 1. Negative (R10): 0-experiment nomination MUST be rejected
    premature = runner.execute_action(
        "M_R10",
        AgentAction(
            action_id="F-PRE",
            tool="finish",
            args={
                "outcome": "nominate",
                "nominated_version_id": "M_R10-V01",
                "rationale": "Zero-experiment bypass attempt",
            },
            reason="Attempt bypass",
        ),
    )
    assert premature.status is ToolStatus.REJECTED
    assert any(e["code"] == "MISSING_NOMINATION_EVIDENCE" for e in premature.errors)

    # 2. Complete evidence, then quarantine it -> nomination MUST be rejected
    _complete_r10_nomination(runner, "M_R10", "M_R10-V01")
    store.invalidate_version_evidence("M_R10", "M_R10-V01", reason="Duplicate fill discovered")
    quarantined_nom = runner.execute_action(
        "M_R10",
        AgentAction(
            action_id="F-QUAR",
            tool="finish",
            args={
                "outcome": "nominate",
                "nominated_version_id": "M_R10-V01",
                "rationale": "Attempt nominating quarantined version",
            },
            reason="Quarantined attempt",
        ),
    )
    assert quarantined_nom.status is ToolStatus.REJECTED
    assert any(
        e["code"] == "QUARANTINED_EVIDENCE_BLOCKS_NOMINATION" for e in quarantined_nom.errors
    )

    # 3. Positive control: fresh V02 with complete valid evidence succeeds
    runner.execute_action(
        "M_R10",
        AgentAction(
            action_id="S2",
            tool="submit_strategy",
            args={"spec": _active_trend_spec(1600)},
            reason="v2",
        ),
    )
    _complete_r10_nomination(runner, "M_R10", "M_R10-V02")
    ok_nom = runner.execute_action(
        "M_R10",
        AgentAction(
            action_id="F-OK",
            tool="finish",
            args={
                "outcome": "nominate",
                "nominated_version_id": "M_R10-V02",
                "rationale": "Complete valid evidence",
            },
            reason="Valid nomination",
        ),
    )
    assert ok_nom.status is ToolStatus.OK
    _, final_st, _ = store.get_mission("M_R10")
    assert final_st is MissionStatus.NOMINATED
    store.close()


# ---------------------------------------------------------------------------
# R11: Paper & Backtest share LimitFillSimulator (no phantom fills on tiny vol)
# ---------------------------------------------------------------------------
def test_r11_paper_and_backtest_share_volume_cap_and_prevent_phantom_fills() -> None:
    inst = default_btc_usdt_spec()
    start = 1_735_689_600_000
    base_candles = list(
        generate_synthetic_candles(bar=BarInterval.M15, start_ts_ms=start, count=300)
    )
    tiny_vol_candles = [
        c.model_copy(update={"volume": Decimal("0.0001")}) for c in base_candles
    ]
    strat = FixedSmaBaselineStrategy(
        target_bps=1500,
        execution_policy=ExecutionPolicy(limit_offset_bps=150, order_ttl_bars=4),
    )
    bt_res, _ = BacktestEngine().run_with_trace(
        strategy=strat,
        candles=tiny_vol_candles,
        instrument=inst,
        config=BacktestConfig(initial_quote=Decimal("1000"), volume_share_cap=Decimal("0.10")),
    )
    paper_sum, _ = PaperTradingEngine.run_soak_drill(
        strategy=strat,
        candles=tiny_vol_candles,
        instrument=inst,
        disconnect_indices=(),
        initial_quote=Decimal("1000"),
        volume_share_cap=Decimal("0.10"),
    )
    # Neither Backtest nor Paper may fabricate a fill exceeding bar.volume * 0.10 (< min_sz)
    assert bt_res.metrics.total_fills == 0
    assert paper_sum.fills_applied == 0

    # Positive control: on liquid bars, Backtest & Paper align bit-for-bit!
    bt_liq, bt_trace = BacktestEngine().run_with_trace(
        strategy=strat,
        candles=base_candles,
        instrument=inst,
        config=BacktestConfig(initial_quote=Decimal("1000"), volume_share_cap=Decimal("0.10")),
    )
    pp_liq, pp_trace = PaperTradingEngine.run_soak_drill(
        strategy=strat,
        candles=base_candles,
        instrument=inst,
        disconnect_indices=(),
        initial_quote=Decimal("1000"),
        volume_share_cap=Decimal("0.10"),
    )
    assert bt_liq.metrics.total_fills > 0
    assert bt_liq.metrics.final_equity == pp_liq.final_equity
    assert compare_runs(bt_trace, pp_trace).outcome is DiffOutcome.EQUAL


# ---------------------------------------------------------------------------
# R12: Paper trace freezes exact opening balances & standalone replay matches
# ---------------------------------------------------------------------------
def test_r12_paper_trace_opening_balance_and_standalone_replay_exactness() -> None:
    inst = default_btc_usdt_spec()
    candles = generate_synthetic_candles(bar=BarInterval.M15, count=300)
    strat = FixedSmaBaselineStrategy(
        target_bps=1500,
        execution_policy=ExecutionPolicy(limit_offset_bps=150, order_ttl_bars=4),
    )
    summary, trace = PaperTradingEngine.run_soak_drill(
        strategy=strat,
        candles=candles,
        instrument=inst,
        disconnect_indices=(),
        initial_quote=Decimal("1000"),
    )
    assert summary.fills_applied > 0
    # Opening balance MUST stay exact 1000 (never polluted by peak equity!)
    assert trace.initial_balances == {"USDT": "1000"}
    replayed = replay_single_trace(trace)
    assert replayed["invariant_violations"] == []
    assert replayed["ledger_state_hash"] == summary.ledger_state_hash


# ---------------------------------------------------------------------------
# R13: Reducer reports honest minimality status under budget exhaustion
# ---------------------------------------------------------------------------
def test_r13_reducer_honest_minimality_under_tight_budget_and_full_verification() -> None:
    events = [
        TraceEvent(
            event_id=f"tk-{i}",
            engine_seq=i + 1,
            event_type="ticker",
            recv_ts_ms=1000 + i,
            payload={"px": "60000"},
        )
        for i in range(12)
    ] + [
        TraceEvent(
            event_id="s",
            engine_seq=13,
            event_type="submit",
            order_id="O1",
            recv_ts_ms=2000,
            payload={"reserve_ccy": "USDT", "reserve_amount": "65"},
        ),
        TraceEvent(
            event_id="c",
            engine_seq=14,
            event_type="cancel",
            order_id="O1",
            recv_ts_ms=2100,
            requires=("s",),
        ),
    ]
    trace = ExecutionTrace(run_id="R13-TR", variant="drop-freeze-release", events=tuple(events))
    rep = diff_traces(trace)
    assert rep.first is not None

    # Tight budget -> MUST NOT falsely claim irreducible=True!
    tight = reduce_trace(trace, rep.first, max_trials=3)
    assert tight.minimality_status is MinimalityStatus.UNVERIFIED_BUDGET_EXHAUSTED
    assert tight.stop_reason == "budget_exhausted"
    assert tight.irreducible is False

    # Full budget -> verifies 1-minimality honestly
    full = reduce_trace(trace, rep.first, max_trials=500)
    assert full.minimality_status is MinimalityStatus.VERIFIED_1_MINIMAL
    assert full.stop_reason == "verified_1_minimal"
    assert full.irreducible is True
    assert full.retained_event_ids == ("s", "c")


# ---------------------------------------------------------------------------
# Experiment 2, Experiment 3, and Read-Only Trading Accounts UI Verification
# ---------------------------------------------------------------------------
def test_exp2_dual_run_exp3_cache_and_readonly_accounts_ui(tmp_path: Path) -> None:
    exp2 = run_dual_run_diagnostics_benchmark(seeds=2)
    assert exp2["meets_section16_gates"] is True
    assert exp2["baseline_backtest_vs_paper_exact_alignment"] == "2/2"
    assert exp2["transient_end_equal_detected"] == "2/2"
    assert exp2["unseen_compound_hits"] == "2/2"
    assert exp2["pack_export_rate"] == 1.0
    assert exp2["pack_replay_rate"] == 1.0

    exp3 = run_checkpoint_cache_benchmark(rounds=2)
    assert exp3["outputs_bit_for_bit_identical"] is True
    assert "short_traces_17_21_events" in exp3["strata"]
    assert "long_traces_120_160_events" in exp3["strata"]
    for stratum in exp3["strata"].values():
        for pol in stratum["policies"].values():
            assert pol["p50_ms"] >= 0.0
            assert pol["peak_memory_kb"] >= 0.0

    # Read-only UI with both research DB + OMS accounts DB
    research_db = tmp_path / "ui_research.db"
    oms_db = tmp_path / "ui_oms.db"
    store = SQLiteHarnessStore(research_db)
    runner = HarnessRunner(store)
    runner.create_mission(
        MissionSpec(
            mission_id="M_UI",
            objective="Verify DSL parent diff and /accounts view.",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=DataSplits(
                dataset_id="ds_ui",
                dev_start_ms=0,
                dev_end_ms=100,
                val_start_ms=100,
                val_end_ms=200,
                sealed_start_ms=200,
                sealed_end_ms=300,
            ),
        )
    )
    runner.execute_action(
        "M_UI",
        AgentAction(
            action_id="U1",
            tool="submit_strategy",
            args={"spec": _active_trend_spec(1500)},
            reason="root",
        ),
    )
    child = {
        **_active_trend_spec(1200),
        "parent_version_id": "M_UI-V01",
        "change_reason": "Lower target_bps from 1500 to 1200",
    }
    runner.execute_action(
        "M_UI",
        AgentAction(
            action_id="U2", tool="submit_strategy", args={"spec": child}, reason="child"
        ),
    )
    store.close()

    ledger = Ledger({"USDT": "1000"})
    oms = OrderManager(oms_db, ledger)
    risk = RiskEngine(
        RiskConfig(allowed_envs=("paper",), allowed_instruments=("BTC-USDT",)),
        initial_equity=Decimal("1000"),
        halt_store=oms,
        env="paper",
    )
    risk.halt("Audit test halt", source=HaltSource.MANUAL, instance_id="audit-1", ts_ms=1000)
    oms.close()

    client = TestClient(create_app(research_db, oms_db_path=oms_db))
    card = client.get("/api/missions/M_UI/versions/M_UI-V02").json()
    assert card["parent_diff"]["target_bps"] == {"from": 1500, "to": 1200}

    acct = client.get("/api/accounts").json()
    assert acct["available"] is True
    assert acct["active_halt_count"] == 1
    assert client.get("/accounts").status_code == 200
    assert "Audit test halt" in client.get("/accounts").text

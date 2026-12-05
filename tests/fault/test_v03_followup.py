"""Regression & acceptance suite for GitHub Issue #1 (v0.3.0 review: 4 P0, 4 P1, 3 P2)."""

from __future__ import annotations

import sqlite3
from decimal import Decimal as D
from pathlib import Path
from typing import Any

import pytest

from okxquant.agent import IterativeResearchAgent
from okxquant.diagnostics import (
    CheckpointCache,
    DiffOutcome,
    DiffStage,
    ExecutionTrace,
    TraceEvent,
    compare_runs,
    diff_traces,
)
from okxquant.domain import BarInterval, FillEvent, Side
from okxquant.evaluation import SealedHoldoutEvaluator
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
from okxquant.mcp import HarnessMcpServer
from okxquant.oms import LegacyOmsSchemaError, OrderManager, VenueOrderState
from okxquant.reconcile import Reconciler, ReconcileStatus
from okxquant.registry import ReleaseIntegrityError, ReleaseRegistry
from okxquant.risk import HaltSource, RiskConfig, RiskEngine, RiskReasonCode
from okxquant.spec import StrategySpec


class _FakeDemoVenue:
    def __init__(self) -> None:
        self.pending: list[dict[str, Any]] = []
        self.fills: list[FillEvent] = []
        self.balances: dict[str, D] = {}

    def query_order(
        self, *, inst_id: str, cl_ord_id: str | None = None, ord_id: str | None = None
    ) -> dict[str, Any] | None:
        return None

    def fetch_pending_orders(self, *, inst_id: str | None = None) -> list[dict[str, Any]]:
        return list(self.pending)

    def fetch_recent_fills(self, *, inst_id: str | None = None) -> list[FillEvent]:
        return list(self.fills)

    def fetch_account_balance(self, *, ccys: tuple[str, ...] = ()) -> dict[str, D]:
        if ccys:
            return {c: self.balances.get(c, D("0")) for c in ccys}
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


def _complete_r10_nomination(runner: HarnessRunner, mission_id: str, version_id: str) -> None:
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


def _account(tmp_path: Path) -> tuple[Ledger, OrderManager, RiskEngine]:
    ledger = Ledger({"USDT": "1000"})
    oms = OrderManager(tmp_path / "oms.db", ledger)
    risk = RiskEngine(
        RiskConfig(allowed_envs=("demo",), allowed_instruments=("BTC-USDT",)),
        initial_equity=D(1000),
        halt_store=oms,
        env="demo",
    )
    return ledger, oms, risk


def _order(oms: OrderManager, intent_id: str = "A") -> str:
    return oms.create_order_intent(
        intent_id=intent_id,
        env="demo",
        inst_id="BTC-USDT",
        side=Side.BUY,
        price="60000",
        qty="0.001",
        reserved_ccy="USDT",
        reserved_amount="60.06",
        ts_ms=1,
    )[0].cl_ord_id


def _fill(key: str, *, trade_id: str = "T", feed: str = "rest") -> FillEvent:
    return FillEvent(
        env="demo",
        inst_id="BTC-USDT",
        ord_id=key,
        trade_id=trade_id,
        side=Side.BUY,
        base_ccy="BTC",
        quote_ccy="USDT",
        qty=D("0.001"),
        price=D("60000"),
        fee_ccy="USDT",
        fee=D("0.06"),
        ts_ms=2,
        feed=feed,
    )


def _data(
    root: Path, price: int, dsid: str = "bars"
) -> tuple[ParquetDatasetStore, Path, DataSplits]:
    t = 1_735_689_600_000
    bar = BarInterval.M15
    u = bar.duration_ms
    ds = ParquetDatasetStore(root)
    bars = generate_synthetic_candles(bar=bar, start_ts_ms=t, count=480, base_price=D(price))
    path, _ = ds.publish_dataset(
        dataset_id=dsid,
        env="synthetic",
        instrument=default_btc_usdt_spec(),
        bar=bar,
        start_ts_ms=t,
        end_ts_ms=t + 480 * u,
        candles=bars,
    )
    splits = DataSplits(
        dataset_id=dsid,
        dev_start_ms=t,
        dev_end_ms=t + 180 * u,
        val_start_ms=t + 180 * u,
        val_end_ms=t + 330 * u,
        sealed_start_ms=t + 330 * u,
        sealed_end_ms=t + 480 * u,
    )
    return ds, path, splits


def _setup(
    r: HarnessRunner,
    mid: str,
    ds: ParquetDatasetStore,
    path: Path,
    splits: DataSplits,
    now: int | None = None,
) -> str:
    r.create_mission(
        MissionSpec(
            mission_id=mid,
            objective="Compare runs offline",
            allowed_instruments=("BTC-USDT",),
            allowed_bars=(BarInterval.M15,),
            splits=splits,
            protocol=EvaluationProtocol(
                min_trades=1, max_drawdown_bps=2000, min_sealed_net_return_bps=-500
            ),
            budget=BudgetSpec(max_runtime_seconds=3600),
        ),
        now_ms=now,
    )
    return r.bind_mission_dataset(mid, data_dir=ds.root_dir, manifest_path=path)


def _act(i: str, tool: str, **args: Any) -> AgentAction:
    return AgentAction(action_id=i, tool=tool, args=args, reason="offline regression")


# ===========================================================================
# 1-9. Exact 9 Regression Tests from GitHub Issue #1
# ===========================================================================


def test_conflict_visible_before_restart(tmp_path: Path) -> None:
    """Issue #1 P0-2: OMS conflict halt must immediately reflect in active RiskEngine."""
    ledger, oms, risk = _account(tmp_path)
    k = _order(oms)
    oms.apply_fill(k, _fill(k))
    with pytest.raises(DuplicateFillConflictError):
        oms.apply_fill(k, _fill(k).model_copy(update={"fee": D("0.07")}))
    assert oms.load_active_halts()
    assert risk.is_halted

    # Directly verify next valid order is immediately denied before restart
    inst = default_btc_usdt_spec()
    ingestor = LiveCandleIngestor(inst_id="BTC-USDT", bar=BarInterval.M1, env="demo")
    ingestor.on_ws_frame(
        {"data": [["1000", "60000", "60100", "59900", "60000", "10", "0", "0", "1"]]},
        recv_utc_ms=2000,
    )
    dec = risk.check_order(
        env="demo",
        instrument=inst,
        side=Side.BUY,
        price=D("60000"),
        qty=D("0.001"),
        ledger=ledger,
        mark_price=D("60000"),
        open_order_count=0,
        market_health=ingestor.health(now_ms=2000),
        now_ms=2000,
    )
    assert dec.allowed is False
    assert dec.reason_code is RiskReasonCode.EMERGENCY_HALTED

    # Independent manual halt stays intact when OMS conflict is cleared, and persists across restart
    risk.halt("Operator check", source=HaltSource.MANUAL, instance_id="m1", ts_ms=2500)
    oms.close()

    ledger2, oms2, risk2 = _account(tmp_path)
    assert risk2.is_halted is True
    assert risk2.clear_halt(
        source=HaltSource.OMS_CONFLICT,
        instance_id=f"{k}:T",
        operator="ops",
        reason="Investigated conflict",
        ts_ms=3000,
    )
    assert risk2.is_halted is True  # MANUAL halt remains untouched
    oms2.close()


def test_reconcile_cannot_lose_accepted_fill(tmp_path: Path) -> None:
    """Issue #1 P0-1: Venue-only ordId ('EX1') fill must settle via OMS TX and survive restart."""
    ledger, oms, risk = _account(tmp_path)
    k = _order(oms)
    oms.apply_venue_update(k, venue_state=VenueOrderState.FILLED, ord_id="EX1", ts_ms=2)
    v = _FakeDemoVenue()
    v.fills = [_fill("EX1")]
    v.balances = {"BTC": D("0.001"), "USDT": D("939.94")}
    report = Reconciler(
        adapter=v,  # type: ignore[arg-type]
        oms=oms,
        ledger=ledger,
        risk_engine=risk,
    ).reconcile(inst_id="BTC-USDT", now_ms=3)
    before = ledger.snapshot_dict()
    assert report.status is ReconcileStatus.CONVERGED
    assert report.new_orders_enabled is True
    assert ledger.balance("USDT").frozen == D("0")
    oms.close()

    fresh, again, _ = _account(tmp_path)
    assert fresh.snapshot_dict() == before
    reloaded = again.get_by_cl_ord_id(k)
    assert reloaded is not None
    assert reloaded.cum_fill_qty == D("0.001")
    assert reloaded.remaining_frozen == D("0")
    assert reloaded.reserve_closed is True

    # Same trade re-delivered over WS using local cl_ord_id must deduplicate idempotently
    _, dup_applied = again.apply_fill(k, _fill(k, feed="ws"))
    assert dup_applied is False
    assert fresh.snapshot_dict() == before
    again.close()


def test_changed_sell_limit_must_not_compare_equal() -> None:
    """Issue #1 P1-2: Different SELL limit prices (60000 vs 61000) must diverge at OMS stage."""

    def trace(price: str) -> ExecutionTrace:
        ev = TraceEvent(
            event_id="s",
            engine_seq=1,
            event_type="submit",
            business_intent_key="sell-1",
            order_id="O",
            payload={
                "side": "sell",
                "price": price,
                "qty": "0.001",
                "reserve_ccy": "BTC",
                "reserve_amount": "0.001",
            },
        )
        return ExecutionTrace(run_id=price, initial_balances={"BTC": "1"}, events=(ev,))

    rep_lr = compare_runs(trace("60000"), trace("61000"))
    rep_rl = compare_runs(trace("61000"), trace("60000"))
    assert rep_lr.outcome is DiffOutcome.INTERNAL_DIFFERENCE
    assert rep_lr.first is not None and rep_lr.first.stage is DiffStage.OMS
    assert rep_rl.outcome is DiffOutcome.INTERNAL_DIFFERENCE
    assert rep_rl.first is not None and rep_rl.first.stage is DiffStage.OMS
    assert rep_lr.first.left_value == rep_rl.first.right_value


def test_resume_uses_own_manifest(tmp_path: Path) -> None:
    """Issue #1 P0-3: Missions sharing dataset_id='bars' must never overwrite each other."""
    db = tmp_path / "h.db"
    s, r = HarnessRunner.from_db(db)
    a = _setup(r, "A", *_data(tmp_path / "a", 60000))
    b = _setup(r, "B", *_data(tmp_path / "b", 30000))
    assert a != b
    s.close()

    s, r = HarnessRunner.from_db(db)
    for mid, expected in [("A", a), ("B", b)]:
        res = r.execute_action(
            mid, _act("i", "inspect_data", dataset_id="bars", instrument="BTC-USDT")
        )
        assert res.status is ToolStatus.OK
        assert res.payload["manifest_hash"] == expected
    s.close()


def test_sealed_refuses_different_manifest(tmp_path: Path) -> None:
    """Issue #1 P0-3: Wrong manifest rejected BEFORE consuming lock; true manifest still passes."""
    s, r = HarnessRunner.from_db(tmp_path / "h.db")
    ds, p, sp = _data(tmp_path / "data", 60000)
    _setup(r, "A", ds, p, sp)
    r.execute_action("A", _act("s", "submit_strategy", spec=_active_trend_spec()))
    _complete_r10_nomination(r, "A", "A-V01")
    res = r.execute_action(
        "A",
        _act(
            "f",
            "finish",
            outcome="nominate",
            nominated_version_id="A-V01",
            rationale="validated",
        ),
    )
    assert res.status is ToolStatus.OK
    _, other, _ = _data(tmp_path / "data", 30000, "other")

    with pytest.raises(ValueError):
        SealedHoldoutEvaluator(s, ds).evaluate_nominated(mission_id="A", manifest_path=other)

    # Same dataset_id='bars' from a different content directory must also be refused
    ds_alt, p_alt, _ = _data(tmp_path / "alt_bars", 30000, "bars")
    with pytest.raises(ValueError, match="content hash"):
        SealedHoldoutEvaluator(s, ds_alt).evaluate_nominated(mission_id="A", manifest_path=p_alt)

    # Critically, failed pre-checks must NOT have wasted the one-shot sealed holdout lock!
    assert s.is_sealed_holdout_consumed("A") is False
    cert = SealedHoldoutEvaluator(s, ds).evaluate_nominated(mission_id="A", manifest_path=p)
    assert cert.eligible_for_paper is True
    s.close()


def test_expired_mcp_cannot_submit_strategy(tmp_path: Path) -> None:
    """Issue #1 P1-4: Expired mission over MCP blocks new candidates/experiments, allows reads."""
    s, r = HarnessRunner.from_db(tmp_path / "h.db")
    _setup(r, "A", *_data(tmp_path / "a", 60000), now=1)
    server = HarnessMcpServer(r, mission_id="A")
    result = server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "submit_strategy", "arguments": {"spec": _active_trend_spec()}},
        }
    )
    assert result["result"]["isError"] is True
    assert s.list_strategy_versions("A") == []

    # Read-only recall_experiments remains permitted after deadline
    ro = server.handle_jsonrpc(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "recall_experiments", "arguments": {"query": "all"}},
        }
    )
    assert ro["result"]["isError"] is False
    s.close()


def test_resume_steps_make_progress(tmp_path: Path) -> None:
    """Issue #1 P1-3: Resumed agent advances persisted cursor & executes new steps cleanly."""
    db = tmp_path / "h.db"
    s, r = HarnessRunner.from_db(db)
    _setup(r, "A", *_data(tmp_path / "a", 60000))

    def agent() -> IterativeResearchAgent:
        return IterativeResearchAgent(inst_id="BTC-USDT", bar=BarInterval.M15, max_candidates=2)

    r.run("A", agent(), max_steps=2)
    first = len(s.list_tool_calls("A"))
    assert first == 2
    s.close()

    s, r = HarnessRunner.from_db(db)
    res = r.run("A", agent(), max_steps=2)
    assert len(res) == 2
    assert len(s.list_tool_calls("A")) == 4

    # Reusing an existing action_id with DIFFERENT arguments must raise explicit conflict
    conflict = r.execute_action(
        "A",
        AgentAction(
            action_id="ITR-001",
            tool="submit_strategy",
            args={"spec": _active_trend_spec(1000)},
            reason="Colliding action_id with different tool/args",
        ),
    )
    assert conflict.status is ToolStatus.REJECTED
    assert any(e["code"] == "ACTION_ID_CONFLICT" for e in conflict.errors)
    s.close()


def test_invalidated_experiment_cannot_support_new_child(tmp_path: Path) -> None:
    """Issue #1 P0-4: Quarantined evidence blocks child revision; reads & new branch succeed."""
    s, r = HarnessRunner.from_db(tmp_path / "h.db")
    _setup(r, "A", *_data(tmp_path / "a", 60000))
    r.execute_action("A", _act("s", "submit_strategy", spec=_active_trend_spec()))
    ev = r.execute_action("A", _act("d", "run_backtest", version_id="A-V01", window="dev"))
    assert ev.status is ToolStatus.OK
    assert ev.evidence_id is not None
    assert s.invalidate_version_evidence("A", "A-V01", "incorrect fees") > 0

    # 1. Read-only inspection of quarantined evidence IS allowed for debugging
    inspected = r.execute_action("A", _act("ge", "get_evidence", evidence_id=ev.evidence_id))
    assert inspected.status is ToolStatus.OK
    assert inspected.payload["validity"] == "quarantined"

    # 2. Citing quarantined evidence to justify a child strategy MUST be rejected
    child = dict(
        _active_trend_spec(1000),
        parent_version_id="A-V01",
        change_reason="reduce position based on this dev run",
    )
    a = _act("child", "submit_strategy", spec=child).model_copy(
        update={"cited_evidence_ids": (ev.evidence_id,)}
    )
    result = r.execute_action("A", a)
    assert result.status is ToolStatus.REJECTED
    assert any(e["code"] == "QUARANTINED_EVIDENCE_CITED" for e in result.errors)

    # 3. Positive control: independent branch without tainted citation continues cleanly
    indep = r.execute_action(
        "A", _act("indep", "submit_strategy", spec=_active_trend_spec(1200))
    )
    assert indep.status is ToolStatus.OK
    assert indep.payload["version_id"] == "A-V02"
    s.close()


def test_revoked_nomination_cannot_be_certified(tmp_path: Path) -> None:
    """Issue #1 P0-4: Invalidating nominated version revokes nomination & blocks certification."""
    s, r = HarnessRunner.from_db(tmp_path / "h.db")
    ds, p, sp = _data(tmp_path / "data", 60000)
    _setup(r, "A", ds, p, sp)
    r.execute_action("A", _act("s", "submit_strategy", spec=_active_trend_spec()))
    _complete_r10_nomination(r, "A", "A-V01")
    res = r.execute_action(
        "A",
        _act(
            "f",
            "finish",
            outcome="nominate",
            nominated_version_id="A-V01",
            rationale="validated",
        ),
    )
    assert res.status is ToolStatus.OK
    assert s.invalidate_version_evidence("A", "A-V01", "incorrect fees") > 0

    # Mission is automatically un-nominated and sealed eval refuses without burning lock
    _, status, _ = s.get_mission("A")
    assert status is MissionStatus.RUNNING
    with pytest.raises(ValueError):
        SealedHoldoutEvaluator(s, ds).evaluate_nominated(mission_id="A", manifest_path=p)
    assert s.is_sealed_holdout_consumed("A") is False

    # Independent fresh candidate A-V02 can still complete R10, nominate, certify, and verify
    r.execute_action("A", _act("s2", "submit_strategy", spec=_active_trend_spec(1200)))
    _complete_r10_nomination(r, "A", "A-V02")
    res2 = r.execute_action(
        "A",
        _act("f2", "finish", outcome="nominate", nominated_version_id="A-V02", rationale="fixed"),
    )
    assert res2.status is ToolStatus.OK
    cert = SealedHoldoutEvaluator(s, ds).evaluate_nominated(mission_id="A", manifest_path=p)
    assert cert.eligible_for_paper is True

    # Post-certification quarantine must ALSO block ReleaseRegistry.freeze_for_paper(store=s)
    assert s.invalidate_version_evidence("A", "A-V02", "post-cert audit defect") > 0
    reg = ReleaseRegistry(tmp_path / "releases")
    with pytest.raises(ReleaseIntegrityError, match="quarantined|Experiment|Evidence|revoked"):
        reg.freeze_for_paper(
            certificate=cert,
            spec=StrategySpec.model_validate(_active_trend_spec(1200)),
            store=s,
        )
    s.close()


# ===========================================================================
# Additional Acceptance Tests for P0-1, P1-1, P1-2, and P2-3
# ===========================================================================


def test_p0_1_foreign_fill_queued_and_unsettled_order_keeps_gate_closed(tmp_path: Path) -> None:
    """Foreign fills queue without mutating Ledger; unsettled FILLED orders keep gate closed."""
    ledger, oms, risk = _account(tmp_path)
    k = _order(oms)
    oms.apply_venue_update(k, venue_state=VenueOrderState.FILLED, ord_id="EX1", ts_ms=2)

    # Case 1: Venue reports FILLED + matching total balance, but fill details NOT arrived yet!
    v_unsettled = _FakeDemoVenue()
    v_unsettled.fills = []
    v_unsettled.balances = {"BTC": D("0"), "USDT": D("1000")}
    rep1 = Reconciler(
        adapter=v_unsettled,  # type: ignore[arg-type]
        oms=oms,
        ledger=ledger,
        risk_engine=risk,
    ).reconcile(inst_id="BTC-USDT", now_ms=3)
    assert rep1.status is ReconcileStatus.UNSETTLED_ORDER_FILLS
    assert rep1.new_orders_enabled is False
    assert risk.is_halted is True

    # Case 2: Foreign unknown fill arrives -> queued in pending_reconcile_queue, Ledger untouched!
    snap_before = ledger.snapshot_dict()
    v_foreign = _FakeDemoVenue()
    v_foreign.fills = [_fill("UNKNOWN-EX999", trade_id="T-FOREIGN")]
    v_foreign.balances = {"BTC": D("0"), "USDT": D("1000")}
    rep2 = Reconciler(
        adapter=v_foreign,  # type: ignore[arg-type]
        oms=oms,
        ledger=ledger,
        risk_engine=risk,
    ).reconcile(inst_id="BTC-USDT", now_ms=4)
    assert rep2.status is ReconcileStatus.UNATTRIBUTED_FILL
    assert rep2.new_orders_enabled is False
    assert ledger.snapshot_dict() == snap_before
    assert len(oms.list_pending_reconcile_queue()) == 1
    assert risk.is_halted is True
    oms.close()


def test_p1_1_legacy_v1_oms_db_refused_and_migrates_safely_with_backup(tmp_path: Path) -> None:
    """Issue #1 P1-1: Legacy 97c5ca8 v1 OMS DB fails fast, backs up, migrates with freeze intact."""
    db_path = tmp_path / "legacy_v1_oms.db"
    conn = sqlite3.connect(str(db_path))
    conn.executescript(
        """
        CREATE TABLE oms_orders (
            cl_ord_id TEXT PRIMARY KEY,
            intent_id TEXT NOT NULL UNIQUE,
            ord_id TEXT,
            env TEXT NOT NULL,
            inst_id TEXT NOT NULL,
            side TEXT NOT NULL,
            price TEXT NOT NULL,
            qty TEXT NOT NULL,
            cum_fill_qty TEXT NOT NULL,
            transport_state TEXT NOT NULL,
            venue_state TEXT NOT NULL,
            reserved_ccy TEXT NOT NULL,
            reserved_amount TEXT NOT NULL,
            reject_reason TEXT,
            late_fill_after_cancel INTEGER NOT NULL DEFAULT 0,
            updated_ts_ms INTEGER NOT NULL
        );
        INSERT INTO oms_orders VALUES (
            'okxqlegacy001', 'INT-OLD-1', NULL, 'demo', 'BTC-USDT', 'BUY',
            '60000', '0.001', '0', 'SENDING', 'PENDING_ACK', 'USDT', '60.06', NULL, 0, 1000
        );
        """
    )
    conn.commit()
    conn.close()

    # 1. Opening directly MUST fail cleanly with LegacyOmsSchemaError (never silent zeroing!)
    with pytest.raises(LegacyOmsSchemaError, match="Legacy v1 OMS"):
        OrderManager(db_path, Ledger({"USDT": "1000"}))

    # 2. Explicit backup + migration preserves 60.06 freeze and activates reconcile halt
    bak_path = OrderManager.migrate_legacy_db(db_path)
    assert bak_path.exists()

    ledger = Ledger({"USDT": "1000"})
    oms = OrderManager(db_path, ledger)
    risk = RiskEngine(
        RiskConfig(allowed_envs=("demo",), allowed_instruments=("BTC-USDT",)),
        initial_equity=D("1000"),
        halt_store=oms,
        env="demo",
    )
    assert ledger.balance("USDT").frozen == D("60.06")
    assert ledger.balance("USDT").available == D("939.94")
    assert ledger.check_invariants() == []
    assert risk.is_halted is True
    assert len(oms.list_pending_reconcile_queue()) == 1
    migrated = oms.get_by_cl_ord_id("okxqlegacy001")
    assert migrated is not None
    assert migrated.remaining_frozen == D("60.06")
    assert migrated.reserve_closed is False
    oms.close()


def test_p1_2_dual_run_reordering_split_fills_and_ambiguous_alignment() -> None:
    """Issue #1 P1-2: Reordered independent intents & same-intent split fills align cleanly."""
    ev_a = TraceEvent(
        event_id="sub-a",
        engine_seq=1,
        event_type="submit",
        business_intent_key="intent-A",
        order_id="OA",
        recv_ts_ms=1000,
        payload={
            "side": "BUY",
            "price": "60000",
            "qty": "0.001",
            "reserve_ccy": "USDT",
            "reserve_amount": "60.06",
        },
    )
    ev_b = TraceEvent(
        event_id="sub-b",
        engine_seq=2,
        event_type="submit",
        business_intent_key="intent-B",
        order_id="OB",
        recv_ts_ms=1000,
        payload={
            "side": "BUY",
            "price": "60100",
            "qty": "0.001",
            "reserve_ccy": "USDT",
            "reserve_amount": "60.16",
        },
    )
    # 1. Reordered independent intents -> EQUAL
    t1 = ExecutionTrace(run_id="L", initial_balances={"USDT": "1000"}, events=(ev_a, ev_b))
    t2 = ExecutionTrace(
        run_id="R",
        initial_balances={"USDT": "1000"},
        events=(
            ev_b.model_copy(update={"engine_seq": 1}),
            ev_a.model_copy(update={"engine_seq": 2}),
        ),
    )
    assert compare_runs(t1, t2).outcome is DiffOutcome.EQUAL
    assert compare_runs(t2, t1).outcome is DiffOutcome.EQUAL

    # 2. Same-intent split partial fills (1 x 0.001 vs 0.0004 + 0.0006 at same price & fee) -> EQUAL
    fill_full = TraceEvent(
        event_id="f1",
        engine_seq=2,
        event_type="fill",
        business_intent_key="intent-A",
        order_id="OA",
        trade_id="TF1",
        recv_ts_ms=2000,
        payload={
            "inst_id": "BTC-USDT",
            "base_ccy": "BTC",
            "quote_ccy": "USDT",
            "side": "BUY",
            "qty": "0.001",
            "price": "60000",
            "fee_ccy": "USDT",
            "fee": "0.06",
            "close_order": True,
        },
    )
    fill_p1 = fill_full.model_copy(
        update={
            "event_id": "fp1",
            "trade_id": "TP1",
            "payload": {
                **fill_full.payload,
                "qty": "0.0004",
                "fee": "0.024",
                "close_order": False,
            },
        }
    )
    fill_p2 = fill_full.model_copy(
        update={
            "event_id": "fp2",
            "engine_seq": 3,
            "trade_id": "TP2",
            "payload": {
                **fill_full.payload,
                "qty": "0.0006",
                "fee": "0.036",
                "close_order": True,
            },
        }
    )
    tr_single = ExecutionTrace(
        run_id="SINGLE", initial_balances={"USDT": "1000"}, events=(ev_a, fill_full)
    )
    tr_split = ExecutionTrace(
        run_id="SPLIT", initial_balances={"USDT": "1000"}, events=(ev_a, fill_p1, fill_p2)
    )
    assert compare_runs(tr_single, tr_split).outcome is DiffOutcome.EQUAL
    assert compare_runs(tr_split, tr_single).outcome is DiffOutcome.EQUAL

    # 3. Ambiguous 1-to-many submit under same business_intent_key -> INSUFFICIENT_EVIDENCE
    ev_a_dup = ev_a.model_copy(update={"event_id": "sub-a2", "engine_seq": 2, "order_id": "OA2"})
    tr_amb = ExecutionTrace(
        run_id="AMB", initial_balances={"USDT": "1000"}, events=(ev_a, ev_a_dup)
    )
    assert compare_runs(tr_single, tr_amb).outcome is DiffOutcome.INSUFFICIENT_EVIDENCE


def test_p2_3_checkpoint_cache_indexes_stay_bounded_over_1000_traces() -> None:
    """Issue #1 P2-3: max_entries=4 over 1,000 traces bounds store, trie, and event index."""
    cache = CheckpointCache(max_entries=4, stride=1, min_events_to_enable=0)
    for i in range(1000):
        tr = ExecutionTrace(
            run_id=f"T-{i}",
            events=(
                TraceEvent(
                    event_id=f"e-{i}",
                    engine_seq=1,
                    event_type="ticker",
                    recv_ts_ms=1000 + i,
                    payload={"px": str(50000 + i)},
                ),
            ),
        )
        diff_traces(tr, checkpoint_cache=cache)

    stats = cache.stats()
    assert stats["store_entries"] <= 4
    assert stats["trie_edges"] <= cache.max_index_entries
    assert stats["event_index_entries"] <= cache.max_index_entries
    assert stats["root_entries"] <= cache.max_index_entries
    assert stats["index_resets"] > 0

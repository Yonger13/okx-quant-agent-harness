"""Local Paper trading engine sharing LimitFillSimulator (R11) and complete trace export (R12)."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from okxquant.diagnostics.models import ExecutionTrace, TraceEvent
from okxquant.domain.types import (
    ZERO,
    Candle,
    FillEvent,
    InstrumentSpec,
    Side,
    StrictDecimal,
)
from okxquant.engine.fill_model import (
    BPS_SCALE,
    FEE_QUANT,
    FILL_MODEL_VERSION,
    LimitFillSimulator,
    RestingOrderView,
    ceil_step,
    floor_step,
)
from okxquant.engine.models import FeeCurrencyMode
from okxquant.ledger import Ledger
from okxquant.market.live import IngestedBar, LiveCandleIngestor
from okxquant.oms import OrderManager, VenueOrderState
from okxquant.risk import RiskConfig, RiskEngine
from okxquant.strategy.protocol import Strategy, StrategyContext


class PaperRunSummary(BaseModel):
    """Audit summary for a Paper trading session or accelerated offline disconnect drill."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    strategy_version_id: str
    fill_model_version: str = FILL_MODEL_VERSION
    bars_processed: int = Field(ge=0)
    backfill_bars_replayed: int = Field(ge=0)
    disconnects_recovered: int = Field(ge=0)
    orders_created: int = Field(ge=0)
    risk_rejections: int = Field(ge=0)
    fills_applied: int = Field(ge=0)
    final_equity: StrictDecimal
    max_drawdown_bps: int = Field(ge=0)
    invariant_violation_count: int = Field(ge=0)
    ledger_state_hash: str
    trace_event_count: int = Field(ge=0)


class PaperTradingEngine:
    """Single-threaded deterministic Paper trading engine sharing LimitFillSimulator & OMS.

    R11/R12 guarantees:
    - Uses the exact same ``LimitFillSimulator`` (shared bar capacity, partial fills, FIFO, TTL)
      as ``BacktestEngine`` so a bar with 0.0001 BTC volume can NEVER fill 0.001 BTC.
    - Freezes exact opening balances at initialization time (NOT peak equity!).
    - Records signals, risk allow/reject decisions, orders, fills, cancels, and gaps so replaying
      ONLY the exported ``ExecutionTrace`` reproduces the exact final account state.
    """

    def __init__(
        self,
        *,
        run_id: str,
        strategy: Strategy,
        instrument: InstrumentSpec,
        ledger: Ledger,
        oms: OrderManager,
        risk_engine: RiskEngine,
        ingestor: LiveCandleIngestor,
        fee_bps: int = 10,
        slippage_bps: int = 5,
        volume_share_cap: Decimal = Decimal("0.10"),
        fee_ccy_mode: FeeCurrencyMode = FeeCurrencyMode.QUOTE,
    ) -> None:
        self._run_id = run_id
        self._strategy = strategy
        self._instrument = instrument
        self._ledger = ledger
        self._oms = oms
        self._risk = risk_engine
        self._ingestor = ingestor
        self._simulator = LimitFillSimulator(
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            volume_share_cap=volume_share_cap,
            fee_ccy_mode=fee_ccy_mode,
        )

        # R12 fix: freeze EXACT opening balances across all currencies at startup!
        self._opening_balances: dict[str, str] = {
            ccy: info["available"]
            for ccy, info in ledger.snapshot_dict().items()
        }
        self._history: list[Candle] = []
        self._trace_events: list[TraceEvent] = []
        self._engine_seq = 0
        self._intent_seq = 0
        self._trade_seq = 0
        self._orders_created = 0
        self._risk_rejections = 0
        self._fills_applied = 0
        self._backfill_bars = 0
        self._peak_equity = ledger.balance(instrument.quote_ccy).total
        self._max_drawdown_bps = 0
        self._current_target_bps = 0
        self._entry_price: Decimal | None = None
        self._peak_price: Decimal | None = None
        self._bars_in_pos = 0
        self._bars_since_exit = 10_000
        self._order_eligible_bar: dict[str, int] = {}
        self._order_expiry_bar: dict[str, int] = {}
        self._order_biz_key: dict[str, str] = {}

    def _emit_trace(
        self,
        *,
        event_id: str,
        event_type: str,
        ts_ms: int,
        order_id: str | None = None,
        business_intent_key: str | None = None,
        trade_id: str | None = None,
        requires: tuple[str, ...] = (),
        payload: dict[str, object] | None = None,
    ) -> None:
        self._engine_seq += 1
        self._trace_events.append(
            TraceEvent(
                event_id=event_id,
                engine_seq=self._engine_seq,
                event_type=event_type,
                order_id=order_id,
                business_intent_key=business_intent_key,
                trade_id=trade_id,
                feed="paper",
                exchange_ts_ms=ts_ms,
                recv_ts_ms=ts_ms,
                requires=requires,
                payload=dict(payload or {}),
            )
        )

    def record_gap_event(self, *, gap_desc: str, ts_ms: int) -> None:
        self._emit_trace(
            event_id=f"gap-{self._engine_seq + 1}",
            event_type="gap",
            ts_ms=ts_ms,
            payload={"gap": gap_desc},
        )

    def on_ingested_bar(self, ingested: IngestedBar, *, now_ms: int | None = None) -> None:
        """Process one confirmed live or backfilled candle."""
        bar = ingested.candle
        bar_idx = len(self._history)
        self._history.append(bar)
        ts_ms = now_ms if now_ms is not None else bar.close_ts_ms

        # Backfilled bars rebuild indicator history without firing stale orders
        if ingested.is_backfill:
            self._backfill_bars += 1
            return

        # 1. Process resting open OMS orders using the SHARED LimitFillSimulator (R11!)
        open_orders = [
            o
            for o in self._oms.list_open_orders()
            if o.venue_state is not VenueOrderState.PENDING_ACK
        ]
        resting_views = [
            RestingOrderView(
                ord_id=o.cl_ord_id,
                side=o.side,
                limit_price=o.price,
                remaining_qty=o.qty - o.cum_fill_qty,
                eligible_from_bar_idx=self._order_eligible_bar.get(o.cl_ord_id, 0),
                expires_at_bar_idx=self._order_expiry_bar.get(o.cl_ord_id, 10**9),
            )
            for o in open_orders
        ]
        decisions = self._simulator.evaluate_bar(
            bar=bar,
            bar_idx=bar_idx,
            instrument=self._instrument,
            resting_orders=resting_views,
        )
        by_cl = {o.cl_ord_id: o for o in open_orders}

        for dec in decisions:
            order = by_cl[dec.ord_id]
            biz_key = self._order_biz_key.get(order.cl_ord_id)
            if dec.expired:
                self._oms.apply_venue_update(
                    order.cl_ord_id,
                    venue_state=VenueOrderState.CANCELED,
                    ts_ms=ts_ms,
                )
                self._emit_trace(
                    event_id=f"cancel-{order.cl_ord_id}",
                    event_type="cancel",
                    ts_ms=ts_ms,
                    order_id=order.cl_ord_id,
                    business_intent_key=biz_key,
                    requires=(f"sub-{order.cl_ord_id}",),
                )
                continue

            self._trade_seq += 1
            tid = f"PT{self._trade_seq:06d}"
            fill = FillEvent(
                env="paper",
                inst_id=self._instrument.inst_id,
                ord_id=order.cl_ord_id,
                trade_id=tid,
                side=order.side,
                base_ccy=self._instrument.base_ccy,
                quote_ccy=self._instrument.quote_ccy,
                qty=dec.fill_qty,
                price=dec.exec_price,
                fee_ccy=dec.fee_ccy,
                fee=dec.fee,
                ts_ms=ts_ms,
                feed="paper",
            )
            _, applied = self._oms.apply_fill(order.cl_ord_id, fill)
            if applied:
                self._fills_applied += 1
                self._emit_trace(
                    event_id=f"fill-{tid}",
                    event_type="fill",
                    ts_ms=ts_ms,
                    order_id=order.cl_ord_id,
                    business_intent_key=biz_key,
                    trade_id=tid,
                    requires=(f"sub-{order.cl_ord_id}",),
                    payload={
                        "env": "paper",
                        "inst_id": self._instrument.inst_id,
                        "base_ccy": self._instrument.base_ccy,
                        "quote_ccy": self._instrument.quote_ccy,
                        "side": order.side.value,
                        "qty": str(dec.fill_qty),
                        "price": str(dec.exec_price),
                        "fee_ccy": dec.fee_ccy,
                        "fee": str(dec.fee),
                        "close_order": dec.is_complete,
                    },
                )
                if order.side is Side.BUY and self._entry_price is None:
                    self._entry_price = dec.exec_price
                    self._peak_price = bar.high
                    self._bars_in_pos = 0
                elif (
                    order.side is Side.SELL
                    and self._ledger.balance(self._instrument.base_ccy).total
                    < self._instrument.min_sz
                ):
                    self._entry_price = None
                    self._peak_price = None
                    self._bars_in_pos = 0
                    self._bars_since_exit = 0

        # 2. Mark-to-market & position telemetry
        base_bal = self._ledger.balance(self._instrument.base_ccy)
        equity = self._ledger.equity(
            quote_ccy=self._instrument.quote_ccy,
            mark_prices={self._instrument.base_ccy: bar.close},
        )
        if equity > self._peak_equity:
            self._peak_equity = equity
        if self._peak_equity > ZERO:
            dd = int(((self._peak_equity - equity) / self._peak_equity) * BPS_SCALE)
            if dd > self._max_drawdown_bps:
                self._max_drawdown_bps = dd

        holding = base_bal.total >= self._instrument.min_sz
        open_now = self._oms.list_open_orders()
        if holding:
            self._bars_in_pos += 1
            if self._peak_price is None or bar.high > self._peak_price:
                self._peak_price = bar.high
        else:
            self._bars_since_exit += 1
            self._entry_price = None
            self._peak_price = None
            if not any(o.side is Side.BUY for o in open_now):
                self._current_target_bps = 0

        # 3. Evaluate frozen strategy
        ctx = StrategyContext(
            history=tuple(self._history),
            current_target_bps=self._current_target_bps,
            current_position_qty=base_bal.total,
            entry_price=self._entry_price,
            peak_price_since_entry=self._peak_price,
            bars_in_position=self._bars_in_pos,
            bars_since_exit=self._bars_since_exit,
            equity_quote=equity,
        )
        allocation = self._strategy.on_bar(ctx)
        if allocation is None:
            return

        sig_key = f"{self._strategy.version_id}|{self._instrument.inst_id}|{bar.open_ts_ms}"
        self._emit_trace(
            event_id=f"sig-{bar_idx}",
            event_type="signal",
            ts_ms=ts_ms,
            business_intent_key=sig_key,
            payload={
                "inst_id": self._instrument.inst_id,
                "target_bps": allocation.target_bps,
                "reason": allocation.reason,
            },
        )

        # 4. Cancel stale resting orders on new signal, then risk-check and submit
        for stale in list(open_now):
            if stale.inst_id == self._instrument.inst_id:
                self._oms.apply_venue_update(
                    stale.cl_ord_id,
                    venue_state=VenueOrderState.CANCELED,
                    ts_ms=ts_ms,
                )
                stale_biz = self._order_biz_key.get(stale.cl_ord_id, stale.intent_id)
                self._emit_trace(
                    event_id=f"cancel-replace-{stale.cl_ord_id}-{bar_idx}",
                    event_type="cancel",
                    ts_ms=ts_ms,
                    order_id=stale.cl_ord_id,
                    business_intent_key=stale_biz,
                    requires=(f"sub-{stale.cl_ord_id}",),
                )
        open_now = self._oms.list_open_orders()
        base_bal = self._ledger.balance(self._instrument.base_ccy)

        health = self._ingestor.health(now_ms=ts_ms)
        policy = allocation.execution_policy
        tick_offset = Decimal(policy.limit_offset_ticks) * self._instrument.tick_sz
        offset = bar.close * Decimal(policy.limit_offset_bps) / BPS_SCALE + tick_offset
        fee_rate = self._simulator.fee_rate
        fee_mult = (
            Decimal("1") + fee_rate
            if self._simulator.fee_ccy_mode is FeeCurrencyMode.QUOTE
            else Decimal("1")
        )

        if allocation.target_bps == 0:
            sell_qty = floor_step(base_bal.available, self._instrument.lot_sz)
            if sell_qty < self._instrument.min_sz:
                if not holding:
                    self._current_target_bps = 0
                return
            side = Side.SELL
            qty = sell_qty
            limit_px = max(
                self._instrument.tick_sz,
                floor_step(bar.close - offset, self._instrument.tick_sz),
            )
            reserve_ccy = self._instrument.base_ccy
            reserve_amt = qty
        else:
            current_notional = base_bal.available * bar.close
            current_bps = int((current_notional / equity) * BPS_SCALE) if equity > ZERO else 0
            if abs(allocation.target_bps - current_bps) < policy.rebalance_deadband_bps:
                return
            target_notional = equity * Decimal(allocation.target_bps) / BPS_SCALE
            delta = target_notional - current_notional
            if delta < policy.min_order_notional:
                return
            side = Side.BUY
            limit_px = ceil_step(bar.close + offset, self._instrument.tick_sz)
            quote_avail = self._ledger.balance(self._instrument.quote_ccy).available
            max_buy_notional = min(delta, quote_avail / fee_mult)
            qty = floor_step(max_buy_notional / limit_px, self._instrument.lot_sz)
            if qty < self._instrument.min_sz or qty * limit_px < policy.min_order_notional:
                return
            reserve_ccy = self._instrument.quote_ccy
            reserve_amt = (qty * limit_px * fee_mult).quantize(FEE_QUANT)

        pending_buy_qty = sum(
            (o.qty - o.cum_fill_qty for o in open_now if o.side is Side.BUY), ZERO
        )
        decision = self._risk.check_order(
            env="paper",
            instrument=self._instrument,
            side=side,
            price=limit_px,
            qty=qty,
            ledger=self._ledger,
            mark_price=bar.close,
            open_order_count=len(open_now),
            pending_buy_qty=pending_buy_qty,
            market_health=health,
            now_ms=ts_ms,
        )
        next_intent = self._intent_seq + 1
        biz_key = (
            f"{self._strategy.version_id}|{self._instrument.inst_id}"
            f"|{bar.open_ts_ms}|{next_intent}"
        )
        self._emit_trace(
            event_id=f"risk-{bar_idx}-{next_intent}",
            event_type="risk",
            ts_ms=ts_ms,
            business_intent_key=biz_key,
            payload={
                "decision": "allow" if decision.allowed else "reject",
                "reason_code": decision.reason_code.value,
            },
        )
        if not decision.allowed:
            self._risk_rejections += 1
            return

        self._intent_seq = next_intent
        intent_id = f"{self._run_id}:{bar.open_ts_ms}:{self._intent_seq}"
        order, created = self._oms.create_order_intent(
            intent_id=intent_id,
            env="paper",
            inst_id=self._instrument.inst_id,
            side=side,
            price=limit_px,
            qty=qty,
            reserved_ccy=reserve_ccy,
            reserved_amount=reserve_amt,
            ts_ms=ts_ms,
        )
        if not created:
            return
        self._oms.mark_sending(order.cl_ord_id, ts_ms=ts_ms)
        self._oms.apply_venue_update(
            order.cl_ord_id,
            venue_state=VenueOrderState.LIVE,
            ord_id=f"SIM-{self._intent_seq:06d}",
            transport_received=True,
            ts_ms=ts_ms,
        )
        self._order_eligible_bar[order.cl_ord_id] = bar_idx + 1
        self._order_expiry_bar[order.cl_ord_id] = bar_idx + 1 + policy.order_ttl_bars
        self._order_biz_key[order.cl_ord_id] = biz_key
        self._current_target_bps = allocation.target_bps
        self._orders_created += 1
        self._emit_trace(
            event_id=f"sub-{order.cl_ord_id}",
            event_type="submit",
            ts_ms=ts_ms,
            order_id=order.cl_ord_id,
            business_intent_key=biz_key,
            payload={
                "reserve_ccy": reserve_ccy,
                "reserve_amount": str(reserve_amt),
                "side": side.value,
                "qty": str(qty),
                "price": str(limit_px),
            },
        )
        self._emit_trace(
            event_id=f"live-{order.cl_ord_id}",
            event_type="live",
            ts_ms=ts_ms,
            order_id=order.cl_ord_id,
            business_intent_key=biz_key,
            requires=(f"sub-{order.cl_ord_id}",),
        )

    def export_trace(self, *, complete: bool = True) -> ExecutionTrace:
        """Export full trace with EXACT opening balances frozen at startup (fixes R12!)."""
        return ExecutionTrace(
            run_id=self._run_id,
            engine_version=f"paper/{FILL_MODEL_VERSION}",
            complete=complete,
            initial_balances=dict(self._opening_balances),
            variant="reference",
            events=tuple(self._trace_events),
        )

    def summary(self) -> PaperRunSummary:
        last_px = self._history[-1].close if self._history else Decimal("1")
        final_eq = self._ledger.equity(
            quote_ccy=self._instrument.quote_ccy,
            mark_prices={self._instrument.base_ccy: last_px},
        )
        return PaperRunSummary(
            run_id=self._run_id,
            strategy_version_id=self._strategy.version_id,
            fill_model_version=FILL_MODEL_VERSION,
            bars_processed=len(self._history),
            backfill_bars_replayed=self._backfill_bars,
            disconnects_recovered=self._ingestor.disconnect_count,
            orders_created=self._orders_created,
            risk_rejections=self._risk_rejections,
            fills_applied=self._fills_applied,
            final_equity=final_eq,
            max_drawdown_bps=self._max_drawdown_bps,
            invariant_violation_count=len(self._ledger.check_invariants()),
            ledger_state_hash=self._ledger.state_hash(),
            trace_event_count=len(self._trace_events),
        )

    @classmethod
    def run_soak_drill(
        cls,
        *,
        strategy: Strategy,
        candles: Sequence[Candle],
        instrument: InstrumentSpec,
        disconnect_indices: tuple[int, ...] = (360, 720, 1080),
        disconnect_gap_bars: int = 3,
        initial_quote: Decimal = Decimal("1000"),
        risk_config: RiskConfig | None = None,
        volume_share_cap: Decimal = Decimal("0.10"),
        fee_bps: int = 10,
        slippage_bps: int = 5,
        fee_ccy_mode: FeeCurrencyMode = FeeCurrencyMode.QUOTE,
    ) -> tuple[PaperRunSummary, ExecutionTrace]:
        """Run accelerated offline replay of 1,440 1m bars + 3 injected disconnects."""
        ledger = Ledger({instrument.quote_ccy: initial_quote})
        oms = OrderManager(":memory:", ledger)
        r_cfg = risk_config or RiskConfig(
            allowed_envs=("paper",),
            allowed_instruments=(instrument.inst_id,),
            max_order_notional=Decimal("300"),
            max_single_instrument_exposure_bps=3000,
            max_drawdown_bps=1500,
        )
        risk = RiskEngine(r_cfg, initial_equity=initial_quote, halt_store=oms, env="paper")
        ingestor = LiveCandleIngestor(inst_id=instrument.inst_id, bar=candles[0].bar, env="paper")
        engine = cls(
            run_id="paper-soak-accelerated-1440m",
            strategy=strategy,
            instrument=instrument,
            ledger=ledger,
            oms=oms,
            risk_engine=risk,
            ingestor=ingestor,
            fee_bps=fee_bps,
            slippage_bps=slippage_bps,
            volume_share_cap=volume_share_cap,
            fee_ccy_mode=fee_ccy_mode,
        )

        ordered = list(candles)
        disc_set = set(disconnect_indices)
        idx = 0
        conn_num = 1
        while idx < len(ordered):
            if idx in disc_set and idx + disconnect_gap_bars < len(ordered):
                ingestor.on_disconnect()
                engine.record_gap_event(
                    gap_desc=f"disconnect_at_idx_{idx}_gap_{disconnect_gap_bars}",
                    ts_ms=ordered[idx].close_ts_ms,
                )
                assert not ingestor.health(now_ms=ordered[idx].close_ts_ms).healthy
                conn_num += 1
                ingestor.on_reconnect_start(f"ws-{conn_num:03d}")
                gap_slice = ordered[max(0, idx - 1) : idx + disconnect_gap_bars]
                live_after_gap = ordered[idx + disconnect_gap_bars]
                ingestor.on_ws_frame(
                    {
                        "data": [
                            [
                                str(live_after_gap.open_ts_ms),
                                str(live_after_gap.open),
                                str(live_after_gap.high),
                                str(live_after_gap.low),
                                str(live_after_gap.close),
                                str(live_after_gap.volume),
                                "0",
                                "0",
                                "1",
                            ]
                        ]
                    },
                    recv_utc_ms=live_after_gap.close_ts_ms,
                )
                recovered = ingestor.complete_reconnect_with_backfill(gap_slice)
                for rec_bar in recovered:
                    engine.on_ingested_bar(rec_bar)
                idx += disconnect_gap_bars + 1
                continue

            bar = ordered[idx]
            emitted = ingestor.on_ws_frame(
                {
                    "data": [
                        [
                            str(bar.open_ts_ms),
                            str(bar.open),
                            str(bar.high),
                            str(bar.low),
                            str(bar.close),
                            str(bar.volume),
                            "0",
                            "0",
                            "1",
                        ]
                    ]
                },
                recv_utc_ms=bar.close_ts_ms,
            )
            for item in emitted:
                engine.on_ingested_bar(item)
            idx += 1

        summary = engine.summary()
        trace = engine.export_trace(complete=True)
        oms.close()
        return summary, trace

"""Local Paper trading engine supporting real-time streams, disconnect drills, and trace capture."""

from __future__ import annotations

from collections.abc import Sequence
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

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
from okxquant.ledger import Ledger
from okxquant.market.live import IngestedBar, LiveCandleIngestor
from okxquant.oms import OrderManager, VenueOrderState
from okxquant.risk import RiskConfig, RiskEngine
from okxquant.strategy.protocol import Strategy, StrategyContext

BPS_SCALE = Decimal("10000")
FEE_QUANT = Decimal("0.00000001")


def _floor_step(value: Decimal, step: Decimal) -> Decimal:
    return ZERO if value <= ZERO else (value / step).to_integral_value(rounding=ROUND_FLOOR) * step


def _ceil_step(value: Decimal, step: Decimal) -> Decimal:
    if value <= ZERO:
        return ZERO
    return (value / step).to_integral_value(rounding=ROUND_CEILING) * step


class PaperRunSummary(BaseModel):
    """Audit summary for a Paper trading session or 24-hour soak/disconnect drill."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    run_id: str
    strategy_version_id: str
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
    """Single-threaded deterministic Paper trading engine sharing Risk, OMS, and Ledger."""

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
    ) -> None:
        self._run_id = run_id
        self._strategy = strategy
        self._instrument = instrument
        self._ledger = ledger
        self._oms = oms
        self._risk = risk_engine
        self._ingestor = ingestor
        self._fee_rate = Decimal(fee_bps) / BPS_SCALE
        self._slip_rate = Decimal(slippage_bps) / BPS_SCALE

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
        self._order_expiry_bar: dict[str, int] = {}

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

    def on_ingested_bar(self, ingested: IngestedBar, *, now_ms: int | None = None) -> None:
        """Process one confirmed live or backfilled candle."""
        bar = ingested.candle
        bar_idx = len(self._history)
        self._history.append(bar)
        ts_ms = now_ms if now_ms is not None else bar.close_ts_ms

        # Backfilled bars strictly rebuild indicator state and NEVER fire stale historical orders
        if ingested.is_backfill:
            self._backfill_bars += 1
            return

        # 1. Process previously resting open OMS orders against this new bar
        for order in self._oms.list_open_orders():
            if order.venue_state is VenueOrderState.PENDING_ACK:
                continue
            exp_idx = self._order_expiry_bar.get(order.cl_ord_id)
            if exp_idx is not None and bar_idx >= exp_idx:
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
                    requires=(f"sub-{order.cl_ord_id}",),
                )
                continue

            if bar.volume <= ZERO:
                continue
            if order.side is Side.BUY:
                exec_px = _ceil_step(
                    bar.close * (Decimal("1") + self._slip_rate), self._instrument.tick_sz
                )
                price_ok = exec_px <= order.price
            else:
                exec_px = max(
                    self._instrument.tick_sz,
                    _floor_step(
                        bar.close * (Decimal("1") - self._slip_rate), self._instrument.tick_sz
                    ),
                )
                price_ok = exec_px >= order.price

            if not price_ok:
                continue

            rem_qty = order.qty - order.cum_fill_qty
            if rem_qty <= ZERO:
                continue
            notional = rem_qty * exec_px
            fee = (notional * self._fee_rate).quantize(FEE_QUANT)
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
                qty=rem_qty,
                price=exec_px,
                fee_ccy=self._instrument.quote_ccy,
                fee=fee,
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
                    trade_id=tid,
                    requires=(f"sub-{order.cl_ord_id}",),
                    payload={
                        "inst_id": self._instrument.inst_id,
                        "base_ccy": self._instrument.base_ccy,
                        "quote_ccy": self._instrument.quote_ccy,
                        "side": order.side.value,
                        "qty": str(rem_qty),
                        "price": str(exec_px),
                        "fee_ccy": self._instrument.quote_ccy,
                        "fee": str(fee),
                        "close_order": True,
                    },
                )
                if order.side is Side.BUY and self._entry_price is None:
                    self._entry_price = exec_px
                    self._peak_price = bar.high
                    self._bars_in_pos = 0
                elif order.side is Side.SELL:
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
        open_orders = self._oms.list_open_orders()
        if holding:
            self._bars_in_pos += 1
            if self._peak_price is None or bar.high > self._peak_price:
                self._peak_price = bar.high
        else:
            self._bars_since_exit += 1
            self._entry_price = None
            self._peak_price = None
            if not any(o.side is Side.BUY for o in open_orders):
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

        # 4. Risk-check and submit order via crash-safe OMS
        health = self._ingestor.health(now_ms=ts_ms)
        policy = allocation.execution_policy
        offset = bar.close * Decimal(policy.limit_offset_bps) / BPS_SCALE

        if allocation.target_bps == 0:
            sell_qty = _floor_step(base_bal.available, self._instrument.lot_sz)
            if sell_qty < self._instrument.min_sz:
                return
            side = Side.SELL
            qty = sell_qty
            limit_px = max(
                self._instrument.tick_sz,
                _floor_step(bar.close - offset, self._instrument.tick_sz),
            )
            reserve_ccy = self._instrument.base_ccy
            reserve_amt = qty
        else:
            target_notional = equity * Decimal(allocation.target_bps) / BPS_SCALE
            delta = target_notional - base_bal.total * bar.close
            if delta < policy.min_order_notional:
                return
            side = Side.BUY
            limit_px = _ceil_step(bar.close + offset, self._instrument.tick_sz)
            qty = _floor_step(delta / limit_px, self._instrument.lot_sz)
            if qty < self._instrument.min_sz:
                return
            reserve_ccy = self._instrument.quote_ccy
            reserve_amt = (qty * limit_px * (Decimal("1") + self._fee_rate)).quantize(FEE_QUANT)

        pending_buy_qty = sum(
            (o.qty - o.cum_fill_qty for o in open_orders if o.side is Side.BUY), ZERO
        )
        decision = self._risk.check_order(
            env="paper",
            instrument=self._instrument,
            side=side,
            price=limit_px,
            qty=qty,
            ledger=self._ledger,
            mark_price=bar.close,
            open_order_count=len(open_orders),
            pending_buy_qty=pending_buy_qty,
            market_health=health,
            now_ms=ts_ms,
        )
        if not decision.allowed:
            self._risk_rejections += 1
            return

        self._intent_seq += 1
        intent_id = f"{self._run_id}:{bar.open_ts_ms}:{self._intent_seq}"
        biz_key = (
            f"{self._strategy.version_id}|{self._instrument.inst_id}"
            f"|{bar.open_ts_ms}|{self._intent_seq}"
        )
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
        self._order_expiry_bar[order.cl_ord_id] = bar_idx + 1 + policy.order_ttl_bars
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
        return ExecutionTrace(
            run_id=self._run_id,
            complete=complete,
            initial_balances={
                self._instrument.quote_ccy: str(self._peak_equity),
            },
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
    ) -> tuple[PaperRunSummary, ExecutionTrace]:
        """Run Section 14 deterministic Paper soak drill (24h / 1,440 1m bars + 3 disconnects)."""
        ledger = Ledger({instrument.quote_ccy: initial_quote})
        oms = OrderManager(":memory:", ledger)
        r_cfg = risk_config or RiskConfig(
            allowed_envs=("paper",),
            allowed_instruments=(instrument.inst_id,),
            max_order_notional=Decimal("300"),
            max_single_instrument_exposure_bps=3000,
            max_drawdown_bps=1500,
        )
        risk = RiskEngine(r_cfg, initial_equity=initial_quote)
        ingestor = LiveCandleIngestor(inst_id=instrument.inst_id, bar=candles[0].bar, env="paper")
        engine = cls(
            run_id="paper-soak-24h",
            strategy=strategy,
            instrument=instrument,
            ledger=ledger,
            oms=oms,
            risk_engine=risk,
            ingestor=ingestor,
        )

        ordered = list(candles)
        disc_set = set(disconnect_indices)
        idx = 0
        conn_num = 1
        while idx < len(ordered):
            if idx in disc_set and idx + disconnect_gap_bars < len(ordered):
                ingestor.on_disconnect()
                # Verify health reports unhealthy while disconnected
                assert not ingestor.health(now_ms=ordered[idx].close_ts_ms).healthy
                conn_num += 1
                ingestor.on_reconnect_start(f"ws-{conn_num:03d}")
                # Live WS buffers the bar right after gap while REST overlap backfill runs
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

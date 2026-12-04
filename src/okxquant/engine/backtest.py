"""Deterministic event-driven backtest engine using shared LimitFillSimulator & trace capture."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from okxquant.diagnostics.models import ExecutionTrace, TraceEvent
from okxquant.domain.clock import ReplayClock
from okxquant.domain.types import (
    ZERO,
    Candle,
    FillEvent,
    InstrumentSpec,
    Side,
    TargetAllocation,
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
from okxquant.engine.models import (
    BacktestConfig,
    BacktestMetrics,
    BacktestResult,
    EquityPoint,
    FeeCurrencyMode,
    OrderStatus,
    SimulatedOrder,
)
from okxquant.ledger import Ledger
from okxquant.strategy.protocol import Strategy, StrategyContext


def _dec_str(value: Decimal) -> str:
    norm = value.normalize()
    return "0" if norm == ZERO else format(norm, "f")


@dataclass
class _ActiveOrder:
    ord_id: str
    intent_seq: int
    strategy_version_id: str
    inst_id: str
    side: Side
    limit_price: Decimal
    qty: Decimal
    filled_qty: Decimal
    status: OrderStatus
    created_bar_ts_ms: int
    eligible_from_bar_idx: int
    expires_at_bar_idx: int
    reason: str
    business_intent_key: str

    @property
    def remaining_qty(self) -> Decimal:
        return self.qty - self.filled_qty

    def to_view(self) -> RestingOrderView:
        return RestingOrderView(
            ord_id=self.ord_id,
            side=self.side,
            limit_price=self.limit_price,
            remaining_qty=self.remaining_qty,
            eligible_from_bar_idx=self.eligible_from_bar_idx,
            expires_at_bar_idx=self.expires_at_bar_idx,
        )

    def to_snapshot(self) -> SimulatedOrder:
        return SimulatedOrder(
            ord_id=self.ord_id,
            intent_seq=self.intent_seq,
            strategy_version_id=self.strategy_version_id,
            inst_id=self.inst_id,
            side=self.side,
            limit_price=self.limit_price,
            qty=self.qty,
            filled_qty=self.filled_qty,
            status=self.status,
            created_bar_ts_ms=self.created_bar_ts_ms,
            eligible_from_bar_idx=self.eligible_from_bar_idx,
            expires_at_bar_idx=self.expires_at_bar_idx,
            reason=self.reason,
        )


class BacktestEngine:
    """Minute/multi-timeframe event-driven backtester sharing LimitFillSimulator with Paper."""

    def run(
        self,
        *,
        strategy: Strategy,
        candles: Sequence[Candle],
        instrument: InstrumentSpec,
        config: BacktestConfig | None = None,
        dataset_id: str = "inline",
        window_label: str = "dev",
        run_id: str | None = None,
    ) -> BacktestResult:
        result, _ = self.run_with_trace(
            strategy=strategy,
            candles=candles,
            instrument=instrument,
            config=config,
            dataset_id=dataset_id,
            window_label=window_label,
            run_id=run_id,
        )
        return result

    def run_with_trace(
        self,
        *,
        strategy: Strategy,
        candles: Sequence[Candle],
        instrument: InstrumentSpec,
        config: BacktestConfig | None = None,
        dataset_id: str = "inline",
        window_label: str = "dev",
        run_id: str | None = None,
    ) -> tuple[BacktestResult, ExecutionTrace]:
        """Run backtest and simultaneously emit an immutable full ExecutionTrace (R11/R12)."""
        cfg = config or BacktestConfig()
        ordered_candles = tuple(candles)
        if not ordered_candles:
            raise ValueError("Cannot run backtest on empty candle sequence")

        for i, bar in enumerate(ordered_candles):
            if not bar.confirm:
                raise ValueError(f"Unconfirmed candle encountered at index {i}")
            if bar.inst_id != instrument.inst_id:
                raise ValueError(
                    f"Candle inst_id {bar.inst_id!r} != instrument {instrument.inst_id!r}"
                )
            if i > 0 and bar.open_ts_ms <= ordered_candles[i - 1].open_ts_ms:
                raise ValueError("Candles must be strictly increasing by open_ts_ms")

        actual_run_id = run_id or f"bt-{uuid.uuid4().hex[:12]}"
        clock = ReplayClock(ordered_candles[0].open_ts_ms)
        opening_balances = {instrument.quote_ccy: _dec_str(cfg.initial_quote)}
        ledger = Ledger({instrument.quote_ccy: cfg.initial_quote})
        simulator = LimitFillSimulator(
            fee_bps=cfg.fee_bps,
            slippage_bps=cfg.slippage_bps,
            volume_share_cap=cfg.volume_share_cap,
            fee_ccy_mode=cfg.fee_ccy_mode,
        )

        active_orders: list[_ActiveOrder] = []
        all_orders: list[_ActiveOrder] = []
        fills: list[FillEvent] = []
        equity_curve: list[EquityPoint] = []
        trace_events: list[TraceEvent] = []
        engine_seq = 0

        def emit_trace(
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
            nonlocal engine_seq
            engine_seq += 1
            trace_events.append(
                TraceEvent(
                    event_id=event_id,
                    engine_seq=engine_seq,
                    event_type=event_type,
                    order_id=order_id,
                    business_intent_key=business_intent_key,
                    trade_id=trade_id,
                    feed="backtest",
                    exchange_ts_ms=ts_ms,
                    recv_ts_ms=ts_ms,
                    requires=requires,
                    payload=dict(payload or {}),
                )
            )

        intent_seq = 0
        trade_seq = 0
        turnover_quote = ZERO
        total_fees_quote_equiv = ZERO

        peak_equity = cfg.initial_quote
        max_drawdown_bps = 0

        current_target_bps = 0
        entry_price: Decimal | None = None
        peak_price_since_entry: Decimal | None = None
        bars_in_position = 0
        bars_since_exit = 10_000

        for idx, bar in enumerate(ordered_candles):
            clock.advance_to(bar.close_ts_ms)

            # 1 & 2. Evaluate resting orders via shared LimitFillSimulator (R11)
            decisions = simulator.evaluate_bar(
                bar=bar,
                bar_idx=idx,
                instrument=instrument,
                resting_orders=[o.to_view() for o in active_orders],
            )
            by_id = {o.ord_id: o for o in active_orders}
            closed_ids: set[str] = set()

            for dec in decisions:
                order = by_id[dec.ord_id]
                if dec.expired:
                    order.status = OrderStatus.CANCELED
                    ledger.release_order_reserve(ord_id=order.ord_id, ts_ms=clock.now_ms())
                    closed_ids.add(order.ord_id)
                    emit_trace(
                        event_id=f"cancel-{order.ord_id}",
                        event_type="cancel",
                        ts_ms=clock.now_ms(),
                        order_id=order.ord_id,
                        business_intent_key=order.business_intent_key,
                        requires=(f"sub-{order.ord_id}",),
                    )
                    continue

                trade_seq += 1
                tid = f"T{trade_seq:06d}"
                order.filled_qty += dec.fill_qty
                order.status = (
                    OrderStatus.FILLED if dec.is_complete else OrderStatus.PARTIALLY_FILLED
                )
                fill = FillEvent(
                    env="backtest",
                    inst_id=instrument.inst_id,
                    ord_id=order.ord_id,
                    trade_id=tid,
                    side=order.side,
                    base_ccy=instrument.base_ccy,
                    quote_ccy=instrument.quote_ccy,
                    qty=dec.fill_qty,
                    price=dec.exec_price,
                    fee_ccy=dec.fee_ccy,
                    fee=dec.fee,
                    ts_ms=clock.now_ms(),
                    feed="backtest",
                )
                ledger.apply_fill(fill, close_order=dec.is_complete)
                fills.append(fill)
                turnover_quote += dec.fill_qty * dec.exec_price
                total_fees_quote_equiv += dec.fee_quote_equiv

                emit_trace(
                    event_id=f"fill-{tid}",
                    event_type="fill",
                    ts_ms=clock.now_ms(),
                    order_id=order.ord_id,
                    business_intent_key=order.business_intent_key,
                    trade_id=tid,
                    requires=(f"sub-{order.ord_id}",),
                    payload={
                        "inst_id": instrument.inst_id,
                        "base_ccy": instrument.base_ccy,
                        "quote_ccy": instrument.quote_ccy,
                        "side": order.side.value,
                        "qty": str(dec.fill_qty),
                        "price": str(dec.exec_price),
                        "fee_ccy": dec.fee_ccy,
                        "fee": str(dec.fee),
                        "close_order": dec.is_complete,
                    },
                )

                if order.side is Side.BUY:
                    if entry_price is None:
                        entry_price = dec.exec_price
                        peak_price_since_entry = bar.high
                        bars_in_position = 0
                else:
                    if ledger.balance(instrument.base_ccy).total < instrument.min_sz:
                        entry_price = None
                        peak_price_since_entry = None
                        bars_in_position = 0
                        bars_since_exit = 0

                if dec.is_complete:
                    closed_ids.add(order.ord_id)

            active_orders = [o for o in active_orders if o.ord_id not in closed_ids]

            # 3. Mark-to-market equity point & position telemetry
            quote_bal = ledger.balance(instrument.quote_ccy)
            base_bal = ledger.balance(instrument.base_ccy)
            equity = ledger.equity(
                quote_ccy=instrument.quote_ccy,
                mark_prices={instrument.base_ccy: bar.close},
            )
            if equity > peak_equity:
                peak_equity = equity
            dd_bps = (
                int(((peak_equity - equity) / peak_equity) * BPS_SCALE)
                if peak_equity > ZERO
                else 0
            )
            if dd_bps > max_drawdown_bps:
                max_drawdown_bps = dd_bps

            equity_curve.append(
                EquityPoint(
                    ts_ms=bar.close_ts_ms,
                    close_price=bar.close,
                    quote_available=quote_bal.available,
                    quote_frozen=quote_bal.frozen,
                    base_total=base_bal.total,
                    equity_quote=equity,
                    drawdown_bps=dd_bps,
                )
            )

            holding_base = base_bal.total >= instrument.min_sz
            has_open_buy = any(o.side is Side.BUY for o in active_orders)
            if holding_base:
                bars_in_position += 1
                if peak_price_since_entry is None or bar.high > peak_price_since_entry:
                    peak_price_since_entry = bar.high
            else:
                bars_since_exit += 1
                entry_price = None
                peak_price_since_entry = None
                if not has_open_buy:
                    current_target_bps = 0

            # 4. Evaluate strategy strictly on history[: idx + 1] (zero lookahead)
            ctx = StrategyContext(
                history=ordered_candles[: idx + 1],
                current_target_bps=current_target_bps,
                current_position_qty=base_bal.total,
                entry_price=entry_price,
                peak_price_since_entry=peak_price_since_entry,
                bars_in_position=bars_in_position,
                bars_since_exit=bars_since_exit,
                equity_quote=equity,
            )
            allocation = strategy.on_bar(ctx)

            # 5. Translate TargetAllocation into next-bar resting limit order
            if allocation is not None:
                sig_key = f"{strategy.version_id}|{instrument.inst_id}|{bar.open_ts_ms}"
                emit_trace(
                    event_id=f"sig-{idx}",
                    event_type="signal",
                    ts_ms=clock.now_ms(),
                    business_intent_key=sig_key,
                    payload={
                        "inst_id": instrument.inst_id,
                        "target_bps": allocation.target_bps,
                        "reason": allocation.reason,
                    },
                )
                canceled_before: list[_ActiveOrder] = []
                new_order, reserve_info = self._submit_target_order(
                    allocation=allocation,
                    bar=bar,
                    bar_idx=idx,
                    instrument=instrument,
                    cfg=cfg,
                    ledger=ledger,
                    active_orders=active_orders,
                    canceled_out=canceled_before,
                    equity=equity,
                    intent_seq=intent_seq + 1,
                    ts_ms=clock.now_ms(),
                )
                for stale_ord in canceled_before:
                    emit_trace(
                        event_id=f"cancel-replace-{stale_ord.ord_id}-{idx}",
                        event_type="cancel",
                        ts_ms=clock.now_ms(),
                        order_id=stale_ord.ord_id,
                        business_intent_key=stale_ord.business_intent_key,
                        requires=(f"sub-{stale_ord.ord_id}",),
                    )
                if new_order is not None and reserve_info is not None:
                    current_target_bps = allocation.target_bps
                    intent_seq += 1
                    active_orders.append(new_order)
                    all_orders.append(new_order)
                    res_ccy, res_amt = reserve_info
                    emit_trace(
                        event_id=f"risk-{idx}-{intent_seq}",
                        event_type="risk",
                        ts_ms=clock.now_ms(),
                        business_intent_key=new_order.business_intent_key,
                        payload={
                            "decision": "allow",
                            "reason_code": "OK",
                        },
                    )
                    emit_trace(
                        event_id=f"sub-{new_order.ord_id}",
                        event_type="submit",
                        ts_ms=clock.now_ms(),
                        order_id=new_order.ord_id,
                        business_intent_key=new_order.business_intent_key,
                        payload={
                            "reserve_ccy": res_ccy,
                            "reserve_amount": str(res_amt),
                            "side": new_order.side.value,
                            "qty": str(new_order.qty),
                            "price": str(new_order.limit_price),
                        },
                    )
                    emit_trace(
                        event_id=f"live-{new_order.ord_id}",
                        event_type="live",
                        ts_ms=clock.now_ms(),
                        order_id=new_order.ord_id,
                        business_intent_key=new_order.business_intent_key,
                        requires=(f"sub-{new_order.ord_id}",),
                    )
                elif allocation.target_bps == 0 and not holding_base:
                    current_target_bps = 0

        violations = ledger.check_invariants()
        final_equity = equity_curve[-1].equity_quote
        net_return_bps = int(((final_equity - cfg.initial_quote) / cfg.initial_quote) * BPS_SCALE)

        first_close = ordered_candles[0].close
        last_close = ordered_candles[-1].close
        bh_return_bps = int(((last_close - first_close) / first_close) * BPS_SCALE)

        metrics = BacktestMetrics(
            bars_evaluated=len(ordered_candles),
            initial_equity=cfg.initial_quote,
            final_equity=final_equity,
            net_return_bps=net_return_bps,
            buy_and_hold_return_bps=bh_return_bps,
            excess_return_bps=net_return_bps - bh_return_bps,
            max_drawdown_bps=max_drawdown_bps,
            total_orders=len(all_orders),
            total_fills=len(fills),
            turnover_quote=turnover_quote,
            total_fees_quote_equiv=total_fees_quote_equiv,
            invariant_violation_count=len(violations),
        )

        order_snapshots = tuple(o.to_snapshot() for o in all_orders)
        fill_tuple = tuple(fills)
        equity_tuple = tuple(equity_curve)
        ledger_hash = ledger.state_hash()
        normalized_hash = self._compute_normalized_hash(
            orders=order_snapshots,
            fills=fill_tuple,
            equity_curve=equity_tuple,
            ledger_state_hash=ledger_hash,
        )

        bt_result = BacktestResult(
            run_id=actual_run_id,
            strategy_version_id=strategy.version_id,
            dataset_id=dataset_id,
            window_label=window_label,
            config=cfg,
            metrics=metrics,
            orders=order_snapshots,
            fills=fill_tuple,
            equity_curve=equity_tuple,
            ledger_state_hash=ledger_hash,
            normalized_output_hash=normalized_hash,
            fill_model_version=FILL_MODEL_VERSION,
        )
        trace = ExecutionTrace(
            run_id=actual_run_id,
            engine_version=f"backtest/{FILL_MODEL_VERSION}",
            complete=True,
            initial_balances=opening_balances,
            variant="reference",
            events=tuple(trace_events),
        )
        return bt_result, trace

    def _submit_target_order(
        self,
        *,
        allocation: TargetAllocation,
        bar: Candle,
        bar_idx: int,
        instrument: InstrumentSpec,
        cfg: BacktestConfig,
        ledger: Ledger,
        active_orders: list[_ActiveOrder],
        canceled_out: list[_ActiveOrder],
        equity: Decimal,
        intent_seq: int,
        ts_ms: int,
    ) -> tuple[_ActiveOrder | None, tuple[str, Decimal] | None]:
        for existing in list(active_orders):
            if existing.inst_id == instrument.inst_id:
                existing.status = OrderStatus.CANCELED
                ledger.release_order_reserve(ord_id=existing.ord_id, ts_ms=ts_ms)
                active_orders.remove(existing)
                canceled_out.append(existing)

        policy = allocation.execution_policy
        base_avail = ledger.balance(instrument.base_ccy).available
        quote_avail = ledger.balance(instrument.quote_ccy).available
        current_notional = base_avail * bar.close
        current_bps = int((current_notional / equity) * BPS_SCALE) if equity > ZERO else 0

        if (
            allocation.target_bps > 0
            and abs(allocation.target_bps - current_bps) < policy.rebalance_deadband_bps
        ):
            return None, None

        fee_rate = Decimal(cfg.fee_bps) / BPS_SCALE
        offset_rate = Decimal(policy.limit_offset_bps) / BPS_SCALE
        tick_offset = Decimal(policy.limit_offset_ticks) * instrument.tick_sz
        buy_offset = bar.close * offset_rate + tick_offset
        sell_offset = bar.close * offset_rate + tick_offset
        biz_key = (
            f"{allocation.strategy_version_id}|{instrument.inst_id}"
            f"|{bar.open_ts_ms}|{intent_seq}"
        )

        if allocation.target_bps == 0:
            sell_qty = floor_step(base_avail, instrument.lot_sz)
            if sell_qty < instrument.min_sz:
                return None, None
            limit_px = max(
                instrument.tick_sz, floor_step(bar.close - sell_offset, instrument.tick_sz)
            )
            reserve_amt = sell_qty
            if cfg.fee_ccy_mode is FeeCurrencyMode.BASE:
                reserve_amt = sell_qty + (sell_qty * fee_rate).quantize(FEE_QUANT)
                if reserve_amt > base_avail:
                    sell_qty = floor_step(
                        base_avail / (Decimal("1") + fee_rate), instrument.lot_sz
                    )
                    if sell_qty < instrument.min_sz:
                        return None, None
                    reserve_amt = sell_qty + (sell_qty * fee_rate).quantize(FEE_QUANT)

            ord_id = f"O{intent_seq:06d}"
            ledger.reserve_for_order(
                ord_id=ord_id,
                ccy=instrument.base_ccy,
                amount=reserve_amt,
                ts_ms=ts_ms,
            )
            return (
                _ActiveOrder(
                    ord_id=ord_id,
                    intent_seq=intent_seq,
                    strategy_version_id=allocation.strategy_version_id,
                    inst_id=instrument.inst_id,
                    side=Side.SELL,
                    limit_price=limit_px,
                    qty=sell_qty,
                    filled_qty=ZERO,
                    status=OrderStatus.LIVE,
                    created_bar_ts_ms=bar.open_ts_ms,
                    eligible_from_bar_idx=bar_idx + cfg.order_delay_bars,
                    expires_at_bar_idx=bar_idx + cfg.order_delay_bars + policy.order_ttl_bars,
                    reason=allocation.reason,
                    business_intent_key=biz_key,
                ),
                (instrument.base_ccy, reserve_amt),
            )

        target_notional = equity * Decimal(allocation.target_bps) / BPS_SCALE
        delta_notional = target_notional - current_notional
        if abs(delta_notional) < policy.min_order_notional:
            return None, None

        if delta_notional > ZERO:
            limit_px = ceil_step(bar.close + buy_offset, instrument.tick_sz)
            fee_mult = (
                Decimal("1") + fee_rate
                if cfg.fee_ccy_mode is FeeCurrencyMode.QUOTE
                else Decimal("1")
            )
            max_buy_notional = min(delta_notional, quote_avail / fee_mult)
            buy_qty = floor_step(max_buy_notional / limit_px, instrument.lot_sz)
            if buy_qty < instrument.min_sz or buy_qty * limit_px < policy.min_order_notional:
                return None, None

            reserve_quote = buy_qty * limit_px
            if cfg.fee_ccy_mode is FeeCurrencyMode.QUOTE:
                reserve_quote += (reserve_quote * fee_rate).quantize(FEE_QUANT)
            if reserve_quote > quote_avail:
                return None, None

            ord_id = f"O{intent_seq:06d}"
            ledger.reserve_for_order(
                ord_id=ord_id,
                ccy=instrument.quote_ccy,
                amount=reserve_quote,
                ts_ms=ts_ms,
            )
            return (
                _ActiveOrder(
                    ord_id=ord_id,
                    intent_seq=intent_seq,
                    strategy_version_id=allocation.strategy_version_id,
                    inst_id=instrument.inst_id,
                    side=Side.BUY,
                    limit_price=limit_px,
                    qty=buy_qty,
                    filled_qty=ZERO,
                    status=OrderStatus.LIVE,
                    created_bar_ts_ms=bar.open_ts_ms,
                    eligible_from_bar_idx=bar_idx + cfg.order_delay_bars,
                    expires_at_bar_idx=bar_idx + cfg.order_delay_bars + policy.order_ttl_bars,
                    reason=allocation.reason,
                    business_intent_key=biz_key,
                ),
                (instrument.quote_ccy, reserve_quote),
            )

        limit_px = max(
            instrument.tick_sz, floor_step(bar.close - sell_offset, instrument.tick_sz)
        )
        sell_qty = min(base_avail, floor_step(abs(delta_notional) / bar.close, instrument.lot_sz))
        if sell_qty < instrument.min_sz or sell_qty * limit_px < policy.min_order_notional:
            return None, None
        ord_id = f"O{intent_seq:06d}"
        ledger.reserve_for_order(
            ord_id=ord_id,
            ccy=instrument.base_ccy,
            amount=sell_qty,
            ts_ms=ts_ms,
        )
        return (
            _ActiveOrder(
                ord_id=ord_id,
                intent_seq=intent_seq,
                strategy_version_id=allocation.strategy_version_id,
                inst_id=instrument.inst_id,
                side=Side.SELL,
                limit_price=limit_px,
                qty=sell_qty,
                filled_qty=ZERO,
                status=OrderStatus.LIVE,
                created_bar_ts_ms=bar.open_ts_ms,
                eligible_from_bar_idx=bar_idx + cfg.order_delay_bars,
                expires_at_bar_idx=bar_idx + cfg.order_delay_bars + policy.order_ttl_bars,
                reason=allocation.reason,
                business_intent_key=biz_key,
            ),
            (instrument.base_ccy, sell_qty),
        )

    @staticmethod
    def _compute_normalized_hash(
        *,
        orders: tuple[SimulatedOrder, ...],
        fills: tuple[FillEvent, ...],
        equity_curve: tuple[EquityPoint, ...],
        ledger_state_hash: str,
    ) -> str:
        payload = {
            "orders": [o.model_dump(mode="json") for o in orders],
            "fills": [f.model_dump(mode="json") for f in fills],
            "equity_curve": [
                {
                    "ts_ms": pt.ts_ms,
                    "equity_quote": _dec_str(pt.equity_quote),
                    "quote_available": _dec_str(pt.quote_available),
                    "quote_frozen": _dec_str(pt.quote_frozen),
                    "base_total": _dec_str(pt.base_total),
                    "drawdown_bps": pt.drawdown_bps,
                }
                for pt in equity_curve
            ],
            "ledger_state_hash": ledger_state_hash,
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

"""Deterministic event-driven backtest engine with strict anti-lookahead guarantees."""

from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal

from okxquant.domain.clock import ReplayClock
from okxquant.domain.types import (
    ZERO,
    Candle,
    FillEvent,
    InstrumentSpec,
    Side,
    TargetAllocation,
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

BPS_SCALE = Decimal("10000")
FEE_QUANT = Decimal("0.00000001")


def _floor_step(value: Decimal, step: Decimal) -> Decimal:
    if value <= ZERO:
        return ZERO
    return (value / step).to_integral_value(rounding=ROUND_FLOOR) * step


def _ceil_step(value: Decimal, step: Decimal) -> Decimal:
    if value <= ZERO:
        return ZERO
    return (value / step).to_integral_value(rounding=ROUND_CEILING) * step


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

    @property
    def remaining_qty(self) -> Decimal:
        return self.qty - self.filled_qty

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
    """Minute/multi-timeframe event-driven backtester following Section 10 ordering.

    Order of operations on every confirmed bar ``idx``:
    1. Advance ``ReplayClock`` to ``bar.close_ts_ms``.
    2. Expire overdue resting orders and simulate fills ONLY for previously created orders.
    3. Record mark-to-market equity point from the exact ``Ledger``.
    4. Expose ``history = candles[:idx + 1]`` to ``strategy.on_bar(ctx)`` (zero lookahead).
    5. Convert any emitted ``TargetAllocation`` into resting limit order(s) eligible from
       ``idx + config.order_delay_bars`` (>= ``idx + 1``).
    """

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
        ledger = Ledger({instrument.quote_ccy: cfg.initial_quote})

        active_orders: list[_ActiveOrder] = []
        all_orders: list[_ActiveOrder] = []
        fills: list[FillEvent] = []
        equity_curve: list[EquityPoint] = []

        intent_seq = 0
        trade_seq = 0
        turnover_quote = ZERO
        total_fees_quote_equiv = ZERO

        peak_equity = cfg.initial_quote
        max_drawdown_bps = 0

        # Position telemetry passed read-only to StrategyContext
        current_target_bps = 0
        entry_price: Decimal | None = None
        peak_price_since_entry: Decimal | None = None
        bars_in_position = 0
        bars_since_exit = 10_000

        fee_rate = Decimal(cfg.fee_bps) / BPS_SCALE
        slip_rate = Decimal(cfg.slippage_bps) / BPS_SCALE

        for idx, bar in enumerate(ordered_candles):
            clock.advance_to(bar.close_ts_ms)

            # 1 & 2. Process previously active resting orders (TTL expire -> FIFO capacity fill)
            cap_buy = bar.volume * cfg.volume_share_cap
            cap_sell = bar.volume * cfg.volume_share_cap
            still_active: list[_ActiveOrder] = []

            for order in active_orders:
                if idx >= order.expires_at_bar_idx:
                    order.status = OrderStatus.CANCELED
                    ledger.release_order_reserve(ord_id=order.ord_id, ts_ms=clock.now_ms())
                    continue

                if idx < order.eligible_from_bar_idx or bar.volume <= ZERO:
                    still_active.append(order)
                    continue

                if order.side is Side.BUY:
                    exec_px = _ceil_step(bar.close * (Decimal("1") + slip_rate), instrument.tick_sz)
                    price_ok = exec_px <= order.limit_price
                    side_cap = cap_buy
                else:
                    exec_px = _floor_step(
                        bar.close * (Decimal("1") - slip_rate), instrument.tick_sz
                    )
                    if exec_px < instrument.tick_sz:
                        exec_px = instrument.tick_sz
                    price_ok = exec_px >= order.limit_price
                    side_cap = cap_sell

                if not price_ok or side_cap <= ZERO:
                    still_active.append(order)
                    continue

                raw_fill = min(order.remaining_qty, side_cap)
                fill_qty = _floor_step(raw_fill, instrument.lot_sz)
                is_final_remainder = fill_qty == order.remaining_qty and fill_qty > ZERO
                if fill_qty <= ZERO or (fill_qty < instrument.min_sz and not is_final_remainder):
                    still_active.append(order)
                    continue

                notional = fill_qty * exec_px
                if cfg.fee_ccy_mode is FeeCurrencyMode.QUOTE:
                    fee_ccy = instrument.quote_ccy
                    fee = (notional * fee_rate).quantize(FEE_QUANT)
                    fee_quote_equiv = fee
                else:
                    fee_ccy = instrument.base_ccy
                    fee = (fill_qty * fee_rate).quantize(FEE_QUANT)
                    fee_quote_equiv = fee * exec_px

                trade_seq += 1
                order.filled_qty += fill_qty
                is_complete = order.remaining_qty < instrument.lot_sz
                order.status = OrderStatus.FILLED if is_complete else OrderStatus.PARTIALLY_FILLED

                fill = FillEvent(
                    env="backtest",
                    inst_id=instrument.inst_id,
                    ord_id=order.ord_id,
                    trade_id=f"T{trade_seq:06d}",
                    side=order.side,
                    base_ccy=instrument.base_ccy,
                    quote_ccy=instrument.quote_ccy,
                    qty=fill_qty,
                    price=exec_px,
                    fee_ccy=fee_ccy,
                    fee=fee,
                    ts_ms=clock.now_ms(),
                    feed="backtest",
                )
                ledger.apply_fill(fill, close_order=is_complete)
                fills.append(fill)
                turnover_quote += notional
                total_fees_quote_equiv += fee_quote_equiv

                if order.side is Side.BUY:
                    cap_buy -= fill_qty
                    if entry_price is None:
                        entry_price = exec_px
                        peak_price_since_entry = bar.high
                        bars_in_position = 0
                else:
                    cap_sell -= fill_qty
                    if ledger.balance(instrument.base_ccy).total < instrument.min_sz:
                        entry_price = None
                        peak_price_since_entry = None
                        bars_in_position = 0
                        bars_since_exit = 0

                if not is_complete:
                    still_active.append(order)

            active_orders = still_active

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
                new_order = self._submit_target_order(
                    allocation=allocation,
                    bar=bar,
                    bar_idx=idx,
                    instrument=instrument,
                    cfg=cfg,
                    ledger=ledger,
                    active_orders=active_orders,
                    equity=equity,
                    intent_seq=intent_seq + 1,
                    ts_ms=clock.now_ms(),
                )
                if new_order is not None:
                    current_target_bps = allocation.target_bps
                    intent_seq += 1
                    active_orders.append(new_order)
                    all_orders.append(new_order)
                elif allocation.target_bps == 0 and not holding_base:
                    current_target_bps = 0

        # Release any remaining open order reserves only in snapshot metrics? No: keep ledger exact
        # as-of end of backtest (open orders remain resting with frozen funds properly accounted).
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

        return BacktestResult(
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
        )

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
        equity: Decimal,
        intent_seq: int,
        ts_ms: int,
    ) -> _ActiveOrder | None:
        # Cancel stale resting orders for this instrument before computing new delta
        for existing in list(active_orders):
            if existing.inst_id == instrument.inst_id:
                existing.status = OrderStatus.CANCELED
                ledger.release_order_reserve(ord_id=existing.ord_id, ts_ms=ts_ms)
                active_orders.remove(existing)

        policy = allocation.execution_policy
        base_avail = ledger.balance(instrument.base_ccy).available
        quote_avail = ledger.balance(instrument.quote_ccy).available
        current_notional = base_avail * bar.close
        current_bps = int((current_notional / equity) * BPS_SCALE) if equity > ZERO else 0

        # Apply rebalance deadband for non-exit targets to suppress dust orders
        if (
            allocation.target_bps > 0
            and abs(allocation.target_bps - current_bps) < policy.rebalance_deadband_bps
        ):
            return None

        fee_rate = Decimal(cfg.fee_bps) / BPS_SCALE
        offset_rate = Decimal(policy.limit_offset_bps) / BPS_SCALE
        tick_offset = Decimal(policy.limit_offset_ticks) * instrument.tick_sz
        buy_offset = bar.close * offset_rate + tick_offset
        sell_offset = bar.close * offset_rate + tick_offset

        if allocation.target_bps == 0:
            sell_qty = _floor_step(base_avail, instrument.lot_sz)
            if sell_qty < instrument.min_sz:
                return None
            limit_px = max(
                instrument.tick_sz, _floor_step(bar.close - sell_offset, instrument.tick_sz)
            )
            reserve_amt = sell_qty
            if cfg.fee_ccy_mode is FeeCurrencyMode.BASE:
                reserve_amt = sell_qty + (sell_qty * fee_rate).quantize(FEE_QUANT)
                if reserve_amt > base_avail:
                    sell_qty = _floor_step(
                        base_avail / (Decimal("1") + fee_rate), instrument.lot_sz
                    )
                    if sell_qty < instrument.min_sz:
                        return None
                    reserve_amt = sell_qty + (sell_qty * fee_rate).quantize(FEE_QUANT)

            ord_id = f"O{intent_seq:06d}"
            ledger.reserve_for_order(
                ord_id=ord_id,
                ccy=instrument.base_ccy,
                amount=reserve_amt,
                ts_ms=ts_ms,
            )
            return _ActiveOrder(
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
            )

        target_notional = equity * Decimal(allocation.target_bps) / BPS_SCALE
        delta_notional = target_notional - current_notional
        if abs(delta_notional) < policy.min_order_notional:
            return None

        if delta_notional > ZERO:
            limit_px = _ceil_step(bar.close + buy_offset, instrument.tick_sz)
            fee_mult = (
                Decimal("1") + fee_rate
                if cfg.fee_ccy_mode is FeeCurrencyMode.QUOTE
                else Decimal("1")
            )
            max_buy_notional = min(delta_notional, quote_avail / fee_mult)
            buy_qty = _floor_step(max_buy_notional / limit_px, instrument.lot_sz)
            if buy_qty < instrument.min_sz or buy_qty * limit_px < policy.min_order_notional:
                return None

            reserve_quote = buy_qty * limit_px
            if cfg.fee_ccy_mode is FeeCurrencyMode.QUOTE:
                reserve_quote += (reserve_quote * fee_rate).quantize(FEE_QUANT)
            if reserve_quote > quote_avail:
                return None

            ord_id = f"O{intent_seq:06d}"
            ledger.reserve_for_order(
                ord_id=ord_id,
                ccy=instrument.quote_ccy,
                amount=reserve_quote,
                ts_ms=ts_ms,
            )
            return _ActiveOrder(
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
            )

        # Partial position reduction (SELL)
        limit_px = max(
            instrument.tick_sz, _floor_step(bar.close - sell_offset, instrument.tick_sz)
        )
        sell_qty = min(base_avail, _floor_step(abs(delta_notional) / bar.close, instrument.lot_sz))
        if sell_qty < instrument.min_sz or sell_qty * limit_px < policy.min_order_notional:
            return None
        ord_id = f"O{intent_seq:06d}"
        ledger.reserve_for_order(
            ord_id=ord_id,
            ccy=instrument.base_ccy,
            amount=sell_qty,
            ts_ms=ts_ms,
        )
        return _ActiveOrder(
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

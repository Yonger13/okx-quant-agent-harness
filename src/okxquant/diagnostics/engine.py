"""Multi-stage replay-diff engine using exact Decimal Ledger and prefix CheckpointCache."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from okxquant.diagnostics.models import (
    AlignmentReport,
    DiffOutcome,
    DiffReport,
    DiffStage,
    ExecutionTrace,
    FirstDivergence,
    TraceEvent,
)
from okxquant.domain.types import ZERO, FillEvent, Side, parse_decimal
from okxquant.ledger import Ledger

TERMINAL_OMS_STATES = frozenset({"canceled", "filled", "rejected"})


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _dec_str(val: Decimal) -> str:
    norm = val.normalize()
    return "0" if norm == ZERO else format(norm, "f")


@dataclass
class _ReplayState:
    ledger: Ledger
    strategy_targets: dict[str, int] = field(default_factory=dict)
    risk_decisions: dict[str, str] = field(default_factory=dict)
    oms_states: dict[str, str] = field(default_factory=dict)
    accepted_qty: dict[str, Decimal] = field(default_factory=dict)
    seen_fill_keys: set[str] = field(default_factory=set)

    def stage_snapshot(self) -> dict[str, Any]:
        return {
            "strategy": dict(sorted(self.strategy_targets.items())),
            "risk": dict(sorted(self.risk_decisions.items())),
            "oms": dict(sorted(self.oms_states.items())),
            "merge": {k: _dec_str(v) for k, v in sorted(self.accepted_qty.items())},
            "ledger": self.ledger.snapshot_dict(),
        }


class CheckpointCache:
    """Prefix checkpoint cache keyed by (prefix_hash, ref_variant, cand_variant, initial_hash).

    Accelerates repeated prefix replays during Delta Debugging while guaranteeing bit-identical
    results relative to full replay from event 0.
    """

    def __init__(self, *, max_entries: int = 2048) -> None:
        self._max_entries = max_entries
        self._store: dict[str, tuple[_ReplayState, _ReplayState, FirstDivergence | None]] = {}
        self.hits = 0
        self.misses = 0

    def clear(self) -> None:
        self._store.clear()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        return len(self._store)

    def get(
        self, key: str
    ) -> tuple[_ReplayState, _ReplayState, FirstDivergence | None] | None:
        hit = self._store.get(key)
        if hit is None:
            self.misses += 1
            return None
        self.hits += 1
        left, right, first = hit
        return copy.deepcopy(left), copy.deepcopy(right), first

    def put(
        self,
        key: str,
        left: _ReplayState,
        right: _ReplayState,
        first: FirstDivergence | None,
    ) -> None:
        if len(self._store) >= self._max_entries:
            # Simple FIFO eviction to bound peak memory
            oldest = next(iter(self._store))
            del self._store[oldest]
        self._store[key] = (copy.deepcopy(left), copy.deepcopy(right), first)


def _apply_event(state: _ReplayState, event: TraceEvent, variant: str) -> None:
    etype = event.event_type
    oid = event.order_id or ""
    p = event.payload

    if etype == "signal":
        inst = str(p.get("inst_id", "BTC-USDT"))
        state.strategy_targets[inst] = int(p.get("target_bps", 0))
        return

    if etype == "risk":
        key = event.business_intent_key or oid or event.event_id
        decision = str(p.get("decision", "allow"))
        if variant == "skip-risk-cap" and decision == "reject":
            decision = "allow"
        state.risk_decisions[key] = decision
        return

    if etype == "submit":
        state.oms_states[oid] = "pending"
        reserve_amt = p.get("reserve_amount")
        reserve_ccy = str(p.get("reserve_ccy", "USDT"))
        if reserve_amt is not None:
            state.ledger.reserve_for_order(
                ord_id=oid,
                ccy=reserve_ccy,
                amount=parse_decimal(reserve_amt),
                ts_ms=event.recv_ts_ms,
            )
        return

    if etype == "live":
        cur = state.oms_states.get(oid, "absent")
        if cur not in TERMINAL_OMS_STATES or variant == "allow-regression":
            state.oms_states[oid] = "live"
        return

    if etype == "cancel":
        state.oms_states[oid] = "canceled"
        if variant != "drop-freeze-release":
            state.ledger.release_order_reserve(ord_id=oid, ts_ms=event.recv_ts_ms)
        return

    if etype == "reject":
        state.oms_states[oid] = "rejected"
        state.ledger.release_order_reserve(ord_id=oid, ts_ms=event.recv_ts_ms)
        return

    if etype == "fill":
        trade_id = event.trade_id or str(p.get("trade_id", "T1"))
        inst_id = str(p.get("inst_id", "BTC-USDT"))
        base_ccy = str(p.get("base_ccy", "BTC"))
        quote_ccy = str(p.get("quote_ccy", "USDT"))
        side = Side(str(p.get("side", "BUY")))
        qty = parse_decimal(p["qty"])
        price = parse_decimal(p["price"])
        fee_ccy = str(p.get("fee_ccy", quote_ccy))
        fee = parse_decimal(p.get("fee", "0"))
        close_order = bool(p.get("close_order", False))

        # Fault-injection variants for rigorous holdout benchmarking
        if variant == "key-by-feed":
            dedup = f"{inst_id}/{oid}/{trade_id}/{event.feed}"
            effective_trade_id = f"{trade_id}@{event.feed}"
        else:
            dedup = f"{inst_id}/{oid}/{trade_id}"
            effective_trade_id = trade_id

        if dedup in state.seen_fill_keys:
            return
        state.seen_fill_keys.add(dedup)

        state.accepted_qty[oid] = state.accepted_qty.get(oid, ZERO) + qty

        effective_fee_ccy = fee_ccy
        effective_fee = fee
        if variant == "quote-only" and fee_ccy == base_ccy:
            # Classic multi-ccy accounting bug: deduct numeric base-fee value from quote currency
            effective_fee_ccy = quote_ccy
        elif variant == "double-fee":
            effective_fee = fee * Decimal("2")

        fill = FillEvent(
            env="replay",
            inst_id=inst_id,
            ord_id=oid,
            trade_id=effective_trade_id,
            side=side,
            base_ccy=base_ccy,
            quote_ccy=quote_ccy,
            qty=qty,
            price=price,
            fee_ccy=effective_fee_ccy,
            fee=effective_fee,
            ts_ms=event.recv_ts_ms,
            feed=event.feed,
        )
        state.ledger.apply_fill(fill, close_order=close_order)
        if close_order and state.oms_states.get(oid) not in TERMINAL_OMS_STATES:
            state.oms_states[oid] = "filled"
        return


def _pair_event_inputs(event: TraceEvent) -> tuple[TraceEvent, TraceEvent]:
    if not event.other_override:
        return event, event
    merged_payload = {**event.payload, **event.other_override}
    right_ev = event.model_copy(update={"payload": merged_payload, "other_override": None})
    left_ev = event.model_copy(update={"other_override": None})
    return left_ev, right_ev


def _prefix_key(
    *,
    prev_hash: str,
    event: TraceEvent,
    ref_variant: str,
    cand_variant: str,
    init_hash: str,
) -> str:
    ev_json = _canonical_json(event.model_dump(mode="json"))
    raw = f"{prev_hash}|{ref_variant}|{cand_variant}|{init_hash}|{ev_json}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def diff_traces(
    trace: ExecutionTrace,
    *,
    reference_variant: str = "reference",
    candidate_variant: str | None = None,
    checkpoint_cache: CheckpointCache | None = None,
) -> DiffReport:
    """Compare reference vs candidate execution stage-by-stage on identical event order."""
    if not trace.complete:
        notes = trace.missing_ranges or ("Trace explicitly marked incomplete",)
        return DiffReport(
            outcome=DiffOutcome.INSUFFICIENT_EVIDENCE,
            first=None,
            end_diff=None,
            comparable_events=0,
            missing_evidence_notes=tuple(notes),
        )

    cand_var = candidate_variant or trace.variant

    # Validate event ID uniqueness and prerequisite satisfaction up front
    seen_ids: set[str] = set()
    for ev in trace.events:
        if ev.event_id in seen_ids or any(req not in seen_ids for req in ev.requires):
            return DiffReport(
                outcome=DiffOutcome.INVALID,
                first=None,
                end_diff=None,
                comparable_events=0,
            )
        seen_ids.add(ev.event_id)

    init_balances: dict[str, Decimal | str | int] = {
        k: v for k, v in trace.initial_balances.items()
    }
    init_hash = hashlib.sha256(_canonical_json(trace.initial_balances).encode("utf-8")).hexdigest()

    # Compute rolling prefix keys so CheckpointCache can resume from longest cached prefix
    prefix_keys: list[str] = []
    rolling = "ROOT"
    for ev in trace.events:
        rolling = _prefix_key(
            prev_hash=rolling,
            event=ev,
            ref_variant=reference_variant,
            cand_variant=cand_var,
            init_hash=init_hash,
        )
        prefix_keys.append(rolling)

    start_idx = 0
    cache_hits = 0
    left_state = _ReplayState(ledger=Ledger(init_balances))
    right_state = _ReplayState(ledger=Ledger(init_balances))
    first: FirstDivergence | None = None

    if checkpoint_cache is not None and trace.events:
        for probe in range(len(trace.events) - 1, -1, -1):
            cached = checkpoint_cache.get(prefix_keys[probe])
            if cached is not None:
                left_state, right_state, first = cached
                start_idx = probe + 1
                cache_hits = 1
                break

    executed = 0
    for idx in range(start_idx, len(trace.events)):
        ev = trace.events[idx]
        left_ev, right_ev = _pair_event_inputs(ev)
        _apply_event(left_state, left_ev, reference_variant)
        _apply_event(right_state, right_ev, cand_var)
        executed += 1

        if first is None:
            left_stages: dict[DiffStage, Any] = {
                DiffStage.INPUT: left_ev.payload,
                **{DiffStage(k): v for k, v in left_state.stage_snapshot().items()},
            }
            right_stages: dict[DiffStage, Any] = {
                DiffStage.INPUT: right_ev.payload,
                **{DiffStage(k): v for k, v in right_state.stage_snapshot().items()},
            }
            for stage in (
                DiffStage.INPUT,
                DiffStage.STRATEGY,
                DiffStage.RISK,
                DiffStage.OMS,
                DiffStage.MERGE,
                DiffStage.LEDGER,
            ):
                if left_stages[stage] != right_stages[stage]:
                    first = FirstDivergence(
                        event_id=ev.event_id,
                        engine_seq=ev.engine_seq,
                        stage=stage,
                        business_intent_key=ev.business_intent_key,
                        left_value=left_stages[stage],
                        right_value=right_stages[stage],
                        upstream_event_ids=ev.requires,
                    )
                    break

        if checkpoint_cache is not None:
            checkpoint_cache.put(prefix_keys[idx], left_state, right_state, first)

    left_end = left_state.stage_snapshot()
    right_end = right_state.stage_snapshot()
    end_diff = left_end != right_end

    if first is None:
        outcome = DiffOutcome.EQUAL
    elif first.stage is DiffStage.INPUT:
        outcome = DiffOutcome.DIFFERENT_INPUT
    else:
        outcome = DiffOutcome.INTERNAL_DIFFERENCE

    return DiffReport(
        outcome=outcome,
        first=first,
        end_diff=end_diff,
        left_end_state=left_end,
        right_end_state=right_end,
        comparable_events=len(trace.events),
        replay_events_executed=executed,
        cache_hits=cache_hits,
    )


def align_traces(left: ExecutionTrace, right: ExecutionTrace) -> AlignmentReport:
    """Align independent captures (e.g., Paper vs Demo) strictly by business_intent_key."""
    notes: list[str] = []
    if not left.complete or not right.complete:
        notes.append("At least one capture is marked incomplete; cross-mode diff is inconclusive.")
        return AlignmentReport(comparable=False, aligned_pairs=0, notes=tuple(notes))

    def index_by_key(trace: ExecutionTrace) -> dict[str, list[TraceEvent]]:
        idx: dict[str, list[TraceEvent]] = {}
        for ev in trace.events:
            if ev.business_intent_key is not None:
                key = f"{ev.event_type}:{ev.business_intent_key}:{ev.trade_id or ''}"
                idx.setdefault(key, []).append(ev)
        return idx

    l_map = index_by_key(left)
    r_map = index_by_key(right)
    all_keys = sorted(set(l_map) | set(r_map))

    unmatched_l: list[str] = []
    unmatched_r: list[str] = []
    ambiguous: list[str] = []
    aligned = 0

    for k in all_keys:
        le = l_map.get(k, [])
        re = r_map.get(k, [])
        if not re:
            unmatched_l.append(k)
        elif not le:
            unmatched_r.append(k)
        elif len(le) != len(re):
            ambiguous.append(k)
        else:
            aligned += len(le)

    comparable = aligned > 0 and not ambiguous and not unmatched_l and not unmatched_r
    if unmatched_l or unmatched_r:
        notes.append("Intent mismatch detected across captures; report comparable subset only.")
    if ambiguous:
        notes.append("One-to-many split detected for business intent key; manual merge required.")

    return AlignmentReport(
        comparable=comparable,
        aligned_pairs=aligned,
        unmatched_left_keys=tuple(unmatched_l),
        unmatched_right_keys=tuple(unmatched_r),
        ambiguous_keys=tuple(ambiguous),
        notes=tuple(notes),
    )

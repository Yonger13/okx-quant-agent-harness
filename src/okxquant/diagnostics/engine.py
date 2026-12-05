"""Multi-stage injected & independent dual-run diff engine with lightweight CheckpointCache."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from okxquant.diagnostics.models import (
    AlignmentReport,
    DiagnosticMode,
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
    order_params: dict[str, dict[str, str]] = field(default_factory=dict)
    accepted_qty: dict[str, Decimal] = field(default_factory=dict)
    seen_fill_keys: set[str] = field(default_factory=set)
    order_to_intent: dict[str, str] = field(default_factory=dict)

    def clone(self) -> _ReplayState:
        """Fast structural clone eliminating slow generic copy.deepcopy overhead."""
        return _ReplayState(
            ledger=self.ledger.clone(copy_journal=False),
            strategy_targets=dict(self.strategy_targets),
            risk_decisions=dict(self.risk_decisions),
            oms_states=dict(self.oms_states),
            order_params={k: dict(v) for k, v in self.order_params.items()},
            accepted_qty=dict(self.accepted_qty),
            seen_fill_keys=set(self.seen_fill_keys),
            order_to_intent=dict(self.order_to_intent),
        )

    def stage_snapshot(self, *, key_by_intent: bool = False) -> dict[str, Any]:
        if key_by_intent:
            oms_view: dict[str, Any] = {}
            for oid, st in sorted(self.oms_states.items()):
                k = self.order_to_intent.get(oid, oid)
                params = self.order_params.get(oid)
                oms_view[k] = {"state": st, **params} if params else {"state": st}
            merge_agg: dict[str, Decimal] = {}
            for oid, qty in self.accepted_qty.items():
                k = self.order_to_intent.get(oid, oid)
                merge_agg[k] = merge_agg.get(k, ZERO) + qty
            merge_view = {k: _dec_str(v) for k, v in sorted(merge_agg.items())}
        else:
            oms_view = {}
            for oid, st in sorted(self.oms_states.items()):
                params = self.order_params.get(oid)
                oms_view[oid] = {"state": st, **params} if params else st
            merge_view = {k: _dec_str(v) for k, v in sorted(self.accepted_qty.items())}
        return {
            "strategy": dict(sorted(self.strategy_targets.items())),
            "risk": dict(sorted(self.risk_decisions.items())),
            "oms": oms_view,
            "merge": merge_view,
            "ledger": self.ledger.snapshot_dict(),
        }


def _freeze_val(val: Any) -> Any:
    if isinstance(val, dict):
        return tuple((k, _freeze_val(v)) for k, v in sorted(val.items()))
    if isinstance(val, (list, tuple)):
        return tuple(_freeze_val(v) for v in val)
    return val


def _event_value_key(ev: TraceEvent) -> tuple[Any, ...]:
    """Fast exact immutable value key (avoids Pydantic model_dump + JSON + SHA-256 per step)."""
    return (
        ev.event_id,
        ev.engine_seq,
        ev.event_type,
        ev.order_id,
        ev.business_intent_key,
        ev.trade_id,
        ev.feed,
        ev.exchange_ts_ms,
        ev.recv_ts_ms,
        ev.requires,
        _freeze_val(ev.payload),
        None if ev.other_override is None else _freeze_val(ev.other_override),
    )


class CheckpointCache:
    """Fast prefix-trie checkpoint cache with structural cloning, stride, and adaptive cutoff.

    Replaces ``copy.deepcopy`` and per-event SHA-256 serialization with:
    - Exact value-keyed integer Prefix Trie (O(1) per prefix step, collision-free)
    - Lightweight structural ``_ReplayState.clone()`` (``Ledger.clone(copy_journal=False)``)
    - Configurable ``stride`` (sparse checkpointing) and ``min_events_to_enable`` cutoff
    """

    def __init__(
        self,
        *,
        max_entries: int = 2048,
        max_index_entries: int | None = None,
        stride: int = 1,
        min_events_to_enable: int = 0,
    ) -> None:
        if stride < 1:
            raise ValueError("stride must be >= 1")
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._max_entries = max_entries
        self._max_index_entries = (
            max_index_entries if max_index_entries is not None else max(max_entries * 4, 16)
        )
        self._stride = stride
        self._min_events_to_enable = min_events_to_enable
        self._store: dict[int, tuple[_ReplayState, _ReplayState, FirstDivergence | None]] = {}
        self._event_ids: dict[tuple[Any, ...], int] = {}
        self._root_ids: dict[tuple[Any, ...], int] = {}
        self._trie: dict[tuple[int, int], int] = {}
        self._next_node = 1
        self.hits = 0
        self.misses = 0
        self.index_resets = 0

    @property
    def stride(self) -> int:
        return self._stride

    @property
    def min_events_to_enable(self) -> int:
        return self._min_events_to_enable

    @property
    def max_index_entries(self) -> int:
        return self._max_index_entries

    def should_use(self, event_count: int) -> bool:
        return event_count >= self._min_events_to_enable and event_count <= self._max_index_entries

    def _reset_index_keep_counters(self) -> None:
        self._store.clear()
        self._event_ids.clear()
        self._root_ids.clear()
        self._trie.clear()
        self._next_node = 1
        self.index_resets += 1

    def prepare_for_trace(self, event_count: int) -> bool:
        """Ensure bounded trie/event/root index capacity BEFORE indexing a trace (fixes P2-3)."""
        if event_count > self._max_index_entries:
            return False
        if (
            len(self._trie) + event_count > self._max_index_entries
            or len(self._event_ids) + event_count > self._max_index_entries
            or len(self._root_ids) + 1 > self._max_index_entries
        ):
            self._reset_index_keep_counters()
        return True

    def stats(self) -> dict[str, int]:
        return {
            "store_entries": len(self._store),
            "trie_edges": len(self._trie),
            "event_index_entries": len(self._event_ids),
            "root_entries": len(self._root_ids),
            "hits": self.hits,
            "misses": self.misses,
            "index_resets": self.index_resets,
        }

    def clear(self) -> None:
        self._store.clear()
        self._event_ids.clear()
        self._root_ids.clear()
        self._trie.clear()
        self._next_node = 1
        self.hits = 0
        self.misses = 0
        self.index_resets = 0

    def __len__(self) -> int:
        return len(self._store)

    def root_node(
        self,
        initial_balances: dict[str, str],
        ref_variant: str,
        cand_variant: str,
    ) -> int:
        rkey = (tuple(sorted(initial_balances.items())), ref_variant, cand_variant)
        nid = self._root_ids.get(rkey)
        if nid is None:
            if len(self._root_ids) >= self._max_index_entries:
                self._reset_index_keep_counters()
            nid = self._next_node
            self._next_node += 1
            self._root_ids[rkey] = nid
        return nid

    def step_prefix(self, parent_node: int, ev: TraceEvent) -> int:
        ekey = _event_value_key(ev)
        eid = self._event_ids.get(ekey)
        if eid is None:
            eid = len(self._event_ids) + 1
            self._event_ids[ekey] = eid
        edge = (parent_node, eid)
        child = self._trie.get(edge)
        if child is None:
            child = self._next_node
            self._next_node += 1
            self._trie[edge] = child
        return child

    def get(
        self, key: int
    ) -> tuple[_ReplayState, _ReplayState, FirstDivergence | None] | None:
        hit = self._store.get(key)
        if hit is None:
            self.misses += 1
            return None
        self.hits += 1
        left, right, first = hit
        return left.clone(), right.clone(), first

    def put(
        self,
        key: int,
        left: _ReplayState,
        right: _ReplayState,
        first: FirstDivergence | None,
    ) -> None:
        if len(self._store) >= self._max_entries:
            oldest = next(iter(self._store))
            del self._store[oldest]
        self._store[key] = (left.clone(), right.clone(), first)


def _apply_event(state: _ReplayState, event: TraceEvent, variant: str) -> None:
    etype = event.event_type
    oid = event.order_id or ""
    p = event.payload

    if oid and event.business_intent_key and oid not in state.order_to_intent:
        state.order_to_intent[oid] = event.business_intent_key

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
        # P1-2: Project normalized order parameters (side, qty, price, order_type, ttl) into OMS
        params: dict[str, str] = {}
        if "side" in p and p["side"] is not None:
            params["side"] = str(p["side"]).upper()
        if "qty" in p and p["qty"] is not None:
            params["qty"] = _dec_str(parse_decimal(p["qty"]))
        if "price" in p and p["price"] is not None:
            params["price"] = _dec_str(parse_decimal(p["price"]))
        if "order_type" in p and p["order_type"] is not None:
            params["order_type"] = str(p["order_type"]).upper()
        if "ttl_bars" in p and p["ttl_bars"] is not None:
            params["ttl_bars"] = str(p["ttl_bars"])
        if "time_in_force" in p and p["time_in_force"] is not None:
            params["time_in_force"] = str(p["time_in_force"]).upper()
        if params:
            state.order_params[oid] = params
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
        side = Side(str(p.get("side", "BUY")).upper())
        qty = parse_decimal(p["qty"])
        price = parse_decimal(p["price"])
        fee_ccy = str(p.get("fee_ccy", quote_ccy))
        fee = parse_decimal(p.get("fee", "0"))
        close_order = bool(p.get("close_order", False))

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
            effective_fee_ccy = quote_ccy
        elif variant == "double-fee":
            effective_fee = fee * Decimal("2")

        fill = FillEvent(
            env=str(p.get("env", "replay")),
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


def replay_single_trace(
    trace: ExecutionTrace,
    *,
    variant: str | None = None,
) -> dict[str, Any]:
    """Reconstruct complete terminal account & OMS state strictly from an exported trace (R12)."""
    init_balances: dict[str, Decimal | str | int] = {
        k: v for k, v in trace.initial_balances.items()
    }
    state = _ReplayState(ledger=Ledger(init_balances))
    active_var = variant or trace.variant
    for ev in trace.events:
        _apply_event(state, ev, active_var)
    return {
        "run_id": trace.run_id,
        "events_replayed": len(trace.events),
        "state": state.stage_snapshot(),
        "ledger_state_hash": state.ledger.state_hash(),
        "invariant_violations": [v.code for v in state.ledger.check_invariants()],
    }


def _pair_event_inputs(event: TraceEvent) -> tuple[TraceEvent, TraceEvent]:
    if not event.other_override:
        return event, event
    merged_payload = {**event.payload, **event.other_override}
    right_ev = event.model_copy(update={"payload": merged_payload, "other_override": None})
    left_ev = event.model_copy(update={"other_override": None})
    return left_ev, right_ev


def _event_fingerprint(event: TraceEvent) -> str:
    ev_json = _canonical_json(event.model_dump(mode="json"))
    return hashlib.sha256(ev_json.encode("utf-8")).hexdigest()[:24]


def _prefix_key(
    *,
    prev_hash: str,
    event_fp: str,
    ref_variant: str,
    cand_variant: str,
    init_hash: str,
) -> str:
    raw = f"{prev_hash}|{ref_variant}|{cand_variant}|{init_hash}|{event_fp}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def diff_traces(
    trace: ExecutionTrace,
    *,
    reference_variant: str = "reference",
    candidate_variant: str | None = None,
    checkpoint_cache: CheckpointCache | None = None,
    bypass_min_events: bool = False,
) -> DiffReport:
    """Single-trace injected variant comparison (explicitly labeled ``mode='injected'``)."""
    if not trace.complete:
        notes = trace.missing_ranges or ("Trace explicitly marked incomplete",)
        return DiffReport(
            mode=DiagnosticMode.INJECTED,
            outcome=DiffOutcome.INSUFFICIENT_EVIDENCE,
            first=None,
            end_diff=None,
            comparable_events=0,
            missing_evidence_notes=tuple(notes),
        )

    cand_var = candidate_variant or trace.variant

    seen_ids: set[str] = set()
    for ev in trace.events:
        if ev.event_id in seen_ids or any(req not in seen_ids for req in ev.requires):
            return DiffReport(
                mode=DiagnosticMode.INJECTED,
                outcome=DiffOutcome.INVALID,
                first=None,
                end_diff=None,
                comparable_events=0,
            )
        seen_ids.add(ev.event_id)

    init_balances: dict[str, Decimal | str | int] = {
        k: v for k, v in trace.initial_balances.items()
    }
    use_cache = checkpoint_cache is not None and (
        bypass_min_events or checkpoint_cache.should_use(len(trace.events))
    )
    prefix_keys: list[int] = []
    if use_cache and checkpoint_cache is not None:
        if checkpoint_cache.prepare_for_trace(len(trace.events)):
            node = checkpoint_cache.root_node(trace.initial_balances, reference_variant, cand_var)
            for ev in trace.events:
                node = checkpoint_cache.step_prefix(node, ev)
                prefix_keys.append(node)
        else:
            use_cache = False

    start_idx = 0
    cache_hits = 0
    left_state = _ReplayState(ledger=Ledger(init_balances))
    right_state = _ReplayState(ledger=Ledger(init_balances))
    first: FirstDivergence | None = None

    if use_cache and checkpoint_cache is not None and trace.events:
        for probe in range(len(trace.events) - 1, -1, -1):
            if (probe + 1) % checkpoint_cache.stride != 0 and probe != len(trace.events) - 1:
                continue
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

        if (
            use_cache
            and checkpoint_cache is not None
            and ((idx + 1) % checkpoint_cache.stride == 0 or idx == len(trace.events) - 1)
        ):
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
        mode=DiagnosticMode.INJECTED,
        outcome=outcome,
        first=first,
        end_diff=end_diff,
        left_end_state=left_end,
        right_end_state=right_end,
        comparable_events=len(trace.events),
        replay_events_executed=executed,
        cache_hits=cache_hits,
    )


def _external_input_fields(ev: TraceEvent) -> dict[str, Any]:
    """Extract external venue/market input fields (ignoring internal strategy/risk outputs)."""
    if ev.event_type == "fill":
        return {
            "side": str(ev.payload.get("side", "")).upper(),
            "qty": _dec_str(parse_decimal(ev.payload["qty"])) if "qty" in ev.payload else None,
            "price": (
                _dec_str(parse_decimal(ev.payload["price"])) if "price" in ev.payload else None
            ),
            "fee_ccy": ev.payload.get("fee_ccy"),
            "fee": _dec_str(parse_decimal(ev.payload.get("fee", "0"))),
        }
    if ev.event_type == "bar":
        return dict(ev.payload)
    return {}


def _aggregate_external_fills(fills: list[TraceEvent]) -> dict[str, Any]:
    """Aggregate external fill economics across split partial fills of a single intent."""
    total_qty = ZERO
    total_notional = ZERO
    fees: dict[str, Decimal] = {}
    sides: set[str] = set()
    for ev in fills:
        p = ev.payload
        q = parse_decimal(p["qty"])
        px = parse_decimal(p["price"])
        fc = str(p.get("fee_ccy", p.get("quote_ccy", "USDT")))
        f = parse_decimal(p.get("fee", "0"))
        sides.add(str(p.get("side", "BUY")).upper())
        total_qty += q
        total_notional += q * px
        fees[fc] = fees.get(fc, ZERO) + f
    return {
        "sides": sorted(sides),
        "total_qty": _dec_str(total_qty),
        "total_notional": _dec_str(total_notional),
        "fees": {k: _dec_str(v) for k, v in sorted(fees.items())},
    }


def _group_events_by_intent(events: list[TraceEvent]) -> dict[str, list[TraceEvent]]:
    """Group core events by semantic business_intent_key (propagating via order_id)."""
    oid_to_intent: dict[str, str] = {}
    for ev in events:
        if ev.order_id and ev.business_intent_key and ev.order_id not in oid_to_intent:
            oid_to_intent[ev.order_id] = ev.business_intent_key

    groups: dict[str, list[TraceEvent]] = {}
    for ev in events:
        if ev.business_intent_key:
            key = ev.business_intent_key
        elif ev.order_id and ev.order_id in oid_to_intent:
            key = oid_to_intent[ev.order_id]
        elif ev.order_id:
            key = f"order:{ev.order_id}"
        else:
            key = f"event:{ev.event_id}"
        groups.setdefault(key, []).append(ev)
    return groups


def compare_runs(
    left: ExecutionTrace,
    right: ExecutionTrace,
    *,
    left_variant: str | None = None,
    right_variant: str | None = None,
) -> DiffReport:
    """Compare TWO independent execution traces aligned by semantic intent & stage (R06 / P1-2).

    - Symmetric under ``(left, right)`` swap and invariant to reordering independent intents.
    - Compares actual order parameters (side, qty, price, order_type, ttl) in the OMS stage.
    - Supports same-intent split fills (comparing aggregated external economics + final ledger).
    - Returns ``INSUFFICIENT_EVIDENCE`` on incomplete captures, asymmetric gaps, or ambiguous
      1-to-many submit mappings for the same business intent key.
    """
    notes: list[str] = []
    if not left.complete or not right.complete:
        if not left.complete:
            notes.append(f"Left trace {left.run_id!r} incomplete: {left.missing_ranges}")
        if not right.complete:
            notes.append(f"Right trace {right.run_id!r} incomplete: {right.missing_ranges}")
        return DiffReport(
            mode=DiagnosticMode.DUAL_RUN,
            outcome=DiffOutcome.INSUFFICIENT_EVIDENCE,
            missing_evidence_notes=tuple(notes),
        )

    left_gaps = [e.event_id for e in left.events if e.event_type == "gap"]
    right_gaps = [e.event_id for e in right.events if e.event_type == "gap"]
    if left_gaps != right_gaps:
        return DiffReport(
            mode=DiagnosticMode.DUAL_RUN,
            outcome=DiffOutcome.INSUFFICIENT_EVIDENCE,
            missing_evidence_notes=(
                f"Asymmetric market gaps: left={left_gaps}, right={right_gaps}",
            ),
        )

    if left.initial_balances != right.initial_balances:
        return DiffReport(
            mode=DiagnosticMode.DUAL_RUN,
            outcome=DiffOutcome.DIFFERENT_INPUT,
            first=FirstDivergence(
                event_id="opening_snapshot",
                engine_seq=0,
                stage=DiffStage.INPUT,
                left_value=left.initial_balances,
                right_value=right.initial_balances,
            ),
            end_diff=True,
            missing_evidence_notes=("Opening balances differ between left and right runs",),
        )

    l_core = [e for e in left.events if e.event_type not in {"ticker", "gap"}]
    r_core = [e for e in right.events if e.event_type not in {"ticker", "gap"}]

    l_groups = _group_events_by_intent(l_core)
    r_groups = _group_events_by_intent(r_core)
    all_keys = sorted(set(l_groups) | set(r_groups))

    # Reject ambiguous 1-to-many submit mappings under the same business_intent_key
    for ik in all_keys:
        l_subs = [e for e in l_groups.get(ik, []) if e.event_type == "submit"]
        r_subs = [e for e in r_groups.get(ik, []) if e.event_type == "submit"]
        if len(l_subs) > 1 or len(r_subs) > 1:
            return DiffReport(
                mode=DiagnosticMode.DUAL_RUN,
                outcome=DiffOutcome.INSUFFICIENT_EVIDENCE,
                missing_evidence_notes=(
                    f"Ambiguous 1-to-many submit alignment for intent {ik!r}: "
                    f"left_submits={len(l_subs)}, right_submits={len(r_subs)}",
                ),
            )

    def _intent_sort_key(ik: str) -> tuple[int, str]:
        l_ts = min((e.recv_ts_ms for e in l_groups.get(ik, [])), default=10**18)
        r_ts = min((e.recv_ts_ms for e in r_groups.get(ik, [])), default=10**18)
        return (min(l_ts, r_ts), ik)

    ordered_intents = sorted(all_keys, key=_intent_sort_key)

    l_init: dict[str, Decimal | str | int] = dict(left.initial_balances)
    r_init: dict[str, Decimal | str | int] = dict(right.initial_balances)
    l_state = _ReplayState(ledger=Ledger(l_init))
    r_state = _ReplayState(ledger=Ledger(r_init))
    l_var = left_variant or left.variant
    r_var = right_variant or right.variant

    first: FirstDivergence | None = None
    comparable = 0

    def _check_stages(ref_ev: TraceEvent, ik: str) -> None:
        nonlocal first
        if first is not None:
            return
        l_snap = l_state.stage_snapshot(key_by_intent=True)
        r_snap = r_state.stage_snapshot(key_by_intent=True)
        for stage in (
            DiffStage.STRATEGY,
            DiffStage.RISK,
            DiffStage.OMS,
            DiffStage.MERGE,
            DiffStage.LEDGER,
        ):
            if l_snap[stage.value] != r_snap[stage.value]:
                first = FirstDivergence(
                    event_id=ref_ev.event_id,
                    engine_seq=ref_ev.engine_seq,
                    stage=stage,
                    business_intent_key=ref_ev.business_intent_key or ik,
                    left_value=l_snap[stage.value],
                    right_value=r_snap[stage.value],
                    upstream_event_ids=ref_ev.requires,
                )
                return

    for ik in ordered_intents:
        l_evs = l_groups.get(ik, [])
        r_evs = r_groups.get(ik, [])
        l_types = [e.event_type for e in l_evs]
        r_types = [e.event_type for e in r_evs]
        l_nonfill = [e for e in l_evs if e.event_type != "fill"]
        r_nonfill = [e for e in r_evs if e.event_type != "fill"]
        l_fills = [e for e in l_evs if e.event_type == "fill"]
        r_fills = [e for e in r_evs if e.event_type == "fill"]

        # Branch 1: Exact 1-to-1 event sequence alignment (preserves transient detection)
        if l_types == r_types:
            comparable += len(l_evs)
            for le, re in zip(l_evs, r_evs, strict=True):
                _apply_event(l_state, le, l_var)
                _apply_event(r_state, re, r_var)
                if first is not None:
                    continue
                l_in = _external_input_fields(le)
                r_in = _external_input_fields(re)
                if l_in != r_in:
                    first = FirstDivergence(
                        event_id=le.event_id,
                        engine_seq=le.engine_seq,
                        stage=DiffStage.INPUT,
                        business_intent_key=le.business_intent_key or ik,
                        left_value=l_in,
                        right_value=r_in,
                        upstream_event_ids=le.requires,
                    )
                    continue
                _check_stages(le, ik)
            continue

        # Branch 2: Same-intent split partial fills (different fill counts, same non-fill lifecycle)
        if (
            [e.event_type for e in l_nonfill] == [e.event_type for e in r_nonfill]
            and len(l_fills) >= 1
            and len(r_fills) >= 1
        ):
            l_first_fill_pos = next(i for i, e in enumerate(l_evs) if e.event_type == "fill")
            r_first_fill_pos = next(i for i, e in enumerate(r_evs) if e.event_type == "fill")
            l_pre = [e for e in l_evs[:l_first_fill_pos] if e.event_type != "fill"]
            r_pre = [e for e in r_evs[:r_first_fill_pos] if e.event_type != "fill"]
            l_post = [e for e in l_evs[l_first_fill_pos:] if e.event_type != "fill"]
            r_post = [e for e in r_evs[r_first_fill_pos:] if e.event_type != "fill"]
            if len(l_pre) == len(r_pre) and len(l_post) == len(r_post):
                comparable += len(l_pre) + 1 + len(l_post)
                for le, re in zip(l_pre, r_pre, strict=True):
                    _apply_event(l_state, le, l_var)
                    _apply_event(r_state, re, r_var)
                    _check_stages(le, ik)

                for lf in l_fills:
                    _apply_event(l_state, lf, l_var)
                for rf in r_fills:
                    _apply_event(r_state, rf, r_var)

                if first is None:
                    l_agg = _aggregate_external_fills(l_fills)
                    r_agg = _aggregate_external_fills(r_fills)
                    if l_agg != r_agg:
                        first = FirstDivergence(
                            event_id=l_fills[0].event_id,
                            engine_seq=l_fills[0].engine_seq,
                            stage=DiffStage.INPUT,
                            business_intent_key=ik,
                            left_value=l_agg,
                            right_value=r_agg,
                            upstream_event_ids=l_fills[0].requires,
                        )
                    else:
                        _check_stages(l_fills[-1], ik)

                for le, re in zip(l_post, r_post, strict=True):
                    _apply_event(l_state, le, l_var)
                    _apply_event(r_state, re, r_var)
                    _check_stages(le, ik)
                continue

        # Branch 3: Structural mismatch within this intent (one side emitted missing/extra events)
        comparable += min(len(l_evs), len(r_evs))
        max_len = max(len(l_evs), len(r_evs))
        for idx in range(max_len):
            le_opt: TraceEvent | None = l_evs[idx] if idx < len(l_evs) else None
            re_opt: TraceEvent | None = r_evs[idx] if idx < len(r_evs) else None
            if le_opt is not None:
                _apply_event(l_state, le_opt, l_var)
            if re_opt is not None:
                _apply_event(r_state, re_opt, r_var)
            if first is not None:
                continue
            if le_opt is None or re_opt is None or le_opt.event_type != re_opt.event_type:
                present = le_opt or re_opt
                assert present is not None
                stage = (
                    DiffStage.STRATEGY
                    if present.event_type == "signal"
                    else DiffStage.RISK
                    if present.event_type == "risk"
                    else DiffStage.MERGE
                    if present.event_type == "fill"
                    else DiffStage.OMS
                )
                first = FirstDivergence(
                    event_id=present.event_id,
                    engine_seq=present.engine_seq,
                    stage=stage,
                    business_intent_key=present.business_intent_key or ik,
                    left_value=le_opt.model_dump(mode="json") if le_opt is not None else None,
                    right_value=re_opt.model_dump(mode="json") if re_opt is not None else None,
                )
                continue
            l_in = _external_input_fields(le_opt)
            r_in = _external_input_fields(re_opt)
            if l_in != r_in:
                first = FirstDivergence(
                    event_id=le_opt.event_id,
                    engine_seq=le_opt.engine_seq,
                    stage=DiffStage.INPUT,
                    business_intent_key=le_opt.business_intent_key or ik,
                    left_value=l_in,
                    right_value=r_in,
                    upstream_event_ids=le_opt.requires,
                )
                continue
            _check_stages(le_opt, ik)

    l_end = l_state.stage_snapshot(key_by_intent=True)
    r_end = r_state.stage_snapshot(key_by_intent=True)
    end_diff = l_end != r_end

    if first is None:
        outcome = DiffOutcome.EQUAL
    elif first.stage is DiffStage.INPUT:
        outcome = DiffOutcome.DIFFERENT_INPUT
    else:
        outcome = DiffOutcome.INTERNAL_DIFFERENCE

    return DiffReport(
        mode=DiagnosticMode.DUAL_RUN,
        outcome=outcome,
        first=first,
        end_diff=end_diff,
        left_end_state=l_end,
        right_end_state=r_end,
        comparable_events=comparable,
        missing_evidence_notes=tuple(notes),
        replay_events_executed=len(l_core) + len(r_core),
        cache_hits=0,
    )


def align_traces(left: ExecutionTrace, right: ExecutionTrace) -> AlignmentReport:
    """Align independent captures strictly by business_intent_key."""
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

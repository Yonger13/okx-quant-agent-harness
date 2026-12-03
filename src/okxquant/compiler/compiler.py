"""Compiler from constrained strategy/1 AST to a read-only native Strategy implementation."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum

from okxquant.domain.types import ZERO, BarInterval, Candle, TargetAllocation, parse_decimal
from okxquant.spec.dsl import ComplexityLimits, ComplexityMetrics, ExprNode, StrategySpec
from okxquant.strategy.protocol import StrategyContext

SERIES_FIELDS = frozenset({"open", "high", "low", "close", "volume"})
ROLLING_OPS = frozenset({"mean", "max", "min", "std"})
BINARY_ARITH_OPS = frozenset({"add", "sub", "mul", "div"})
COMMUTATIVE_ARITH_OPS = frozenset({"add", "mul"})
COMPARE_OPS = frozenset({"gt", "gte", "lt", "lte"})
LOGIC_NARY_OPS = frozenset({"and", "or"})


class ExprType(StrEnum):
    SERIES = "series"
    SCALAR = "scalar"
    BOOL = "bool"


@dataclass(frozen=True)
class FieldError:
    """Machine-readable, per-field compilation failure returned to the Agent."""

    path: str
    code: str
    message: str


class CompilationError(ValueError):
    """Raised when a StrategySpec violates type, safety, lookahead, or complexity rules."""

    def __init__(self, errors: list[FieldError]) -> None:
        self.errors = tuple(errors)
        summary = "; ".join(f"{e.path} [{e.code}]: {e.message}" for e in self.errors)
        super().__init__(summary)


@dataclass(frozen=True)
class CompiledStrategyPlan:
    """Frozen compilation artifact archived alongside the original StrategySpec."""

    spec: StrategySpec
    canonical_enter: ExprNode
    canonical_exit: ExprNode
    canonical_hash: str
    complexity: ComplexityMetrics
    warmup_bars: int


@dataclass
class _CheckStats:
    nodes: int = 0
    numeric_params: int = 0
    max_depth: int = 0


def _try_parse_scalar(atom: object) -> Decimal | None:
    if isinstance(atom, bool):
        return None
    if isinstance(atom, int):
        return Decimal(atom)
    if isinstance(atom, str):
        if atom in SERIES_FIELDS:
            return None
        try:
            return parse_decimal(atom)
        except (ValueError, TypeError):
            return None
    return None


def _canonical_json(node: object) -> str:
    return json.dumps(node, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _check_expr(
    node: object,
    *,
    path: str,
    depth: int,
    stats: _CheckStats,
    limits: ComplexityLimits,
    errors: list[FieldError],
) -> tuple[ExprType | None, int, ExprNode]:
    """Validate expression tree, returning (inferred_type, required_bars, canonical_node)."""
    stats.nodes += 1
    stats.max_depth = max(stats.max_depth, depth)

    if isinstance(node, bool):
        errors.append(FieldError(path, "INVALID_ATOM", "Boolean literals are not supported"))
        return None, 1, "invalid"

    if isinstance(node, float):
        errors.append(
            FieldError(
                path,
                "FLOAT_FORBIDDEN",
                f"Binary float {node!r} is forbidden; use int or decimal string",
            )
        )
        return None, 1, "invalid"

    if isinstance(node, str):
        if node in SERIES_FIELDS:
            return ExprType.SERIES, 1, node
        parsed = _try_parse_scalar(node)
        if parsed is not None:
            stats.numeric_params += 1
            norm = format(parsed.normalize(), "f") if parsed != ZERO else "0"
            return ExprType.SCALAR, 1, norm
        errors.append(
            FieldError(
                path,
                "UNKNOWN_IDENTIFIER",
                f"Unknown identifier {node!r}; allowed fields: {sorted(SERIES_FIELDS)}",
            )
        )
        return None, 1, node

    if isinstance(node, int):
        stats.numeric_params += 1
        return ExprType.SCALAR, 1, node

    if not isinstance(node, list) or not node:
        errors.append(
            FieldError(path, "INVALID_EXPR", "Expression must be a field, scalar, or operator list")
        )
        return None, 1, "invalid"

    op = node[0]
    if not isinstance(op, str):
        errors.append(FieldError(f"{path}[0]", "INVALID_OPERATOR", "Operator must be a string"))
        return None, 1, "invalid"

    args = node[1:]

    if op in ROLLING_OPS:
        if len(args) != 2:
            errors.append(
                FieldError(path, "ARITY_ERROR", f"{op!r} expects 2 args: (series, window)")
            )
            return None, 1, "invalid"
        src_type, src_req, src_canon = _check_expr(
            args[0],
            path=f"{path}[1]",
            depth=depth + 1,
            stats=stats,
            limits=limits,
            errors=errors,
        )
        win = args[1]
        if isinstance(win, bool) or not isinstance(win, int):
            errors.append(
                FieldError(f"{path}[2]", "INVALID_WINDOW", "Rolling window must be an integer")
            )
            return None, 1, "invalid"
        stats.nodes += 1
        stats.max_depth = max(stats.max_depth, depth + 1)
        stats.numeric_params += 1
        if win < 2 or win > limits.max_lookback_window:
            errors.append(
                FieldError(
                    f"{path}[2]",
                    "WINDOW_OUT_OF_BOUNDS",
                    f"Window {win} must be in [2, {limits.max_lookback_window}]",
                )
            )
            return None, 1, "invalid"
        if src_type is not ExprType.SERIES:
            errors.append(
                FieldError(f"{path}[1]", "TYPE_ERROR", f"{op!r} requires a SERIES first argument")
            )
            return None, 1, "invalid"
        return ExprType.SERIES, src_req + win - 1, [op, src_canon, win]

    if op == "atr":
        if len(args) != 1:
            errors.append(FieldError(path, "ARITY_ERROR", "'atr' expects 1 arg: (window,)"))
            return None, 1, "invalid"
        win = args[0]
        if isinstance(win, bool) or not isinstance(win, int):
            errors.append(
                FieldError(f"{path}[1]", "INVALID_WINDOW", "ATR window must be an integer")
            )
            return None, 1, "invalid"
        stats.nodes += 1
        stats.max_depth = max(stats.max_depth, depth + 1)
        stats.numeric_params += 1
        if win < 2 or win > limits.max_lookback_window:
            errors.append(
                FieldError(
                    f"{path}[1]",
                    "WINDOW_OUT_OF_BOUNDS",
                    f"ATR window {win} must be in [2, {limits.max_lookback_window}]",
                )
            )
            return None, 1, "invalid"
        return ExprType.SERIES, win + 1, ["atr", win]

    if op == "lag":
        if len(args) != 2:
            errors.append(FieldError(path, "ARITY_ERROR", "'lag' expects 2 args: (series, k)"))
            return None, 1, "invalid"
        src_type, src_req, src_canon = _check_expr(
            args[0],
            path=f"{path}[1]",
            depth=depth + 1,
            stats=stats,
            limits=limits,
            errors=errors,
        )
        k = args[1]
        if isinstance(k, bool) or not isinstance(k, int):
            errors.append(FieldError(f"{path}[2]", "INVALID_LAG", "Lag k must be an integer"))
            return None, 1, "invalid"
        stats.nodes += 1
        stats.max_depth = max(stats.max_depth, depth + 1)
        stats.numeric_params += 1
        if k <= 0:
            errors.append(
                FieldError(
                    f"{path}[2]",
                    "NEGATIVE_OR_ZERO_LAG",
                    f"Lag k={k} is forbidden (prevents lookahead or no-op lag); require k >= 1",
                )
            )
            return None, 1, "invalid"
        if k > limits.max_lookback_window:
            errors.append(
                FieldError(
                    f"{path}[2]",
                    "LAG_OUT_OF_BOUNDS",
                    f"Lag k={k} exceeds max_lookback_window={limits.max_lookback_window}",
                )
            )
            return None, 1, "invalid"
        if src_type is not ExprType.SERIES:
            errors.append(
                FieldError(f"{path}[1]", "TYPE_ERROR", "'lag' requires a SERIES first argument")
            )
            return None, 1, "invalid"
        return ExprType.SERIES, src_req + k, ["lag", src_canon, k]

    if op == "abs":
        if len(args) != 1:
            errors.append(FieldError(path, "ARITY_ERROR", "'abs' expects 1 arg"))
            return None, 1, "invalid"
        t, req, canon = _check_expr(
            args[0],
            path=f"{path}[1]",
            depth=depth + 1,
            stats=stats,
            limits=limits,
            errors=errors,
        )
        if t not in {ExprType.SERIES, ExprType.SCALAR}:
            errors.append(
                FieldError(f"{path}[1]", "TYPE_ERROR", "'abs' requires SERIES or SCALAR")
            )
            return None, 1, "invalid"
        return t, req, ["abs", canon]

    if op in BINARY_ARITH_OPS:
        if len(args) != 2:
            errors.append(FieldError(path, "ARITY_ERROR", f"{op!r} expects 2 args"))
            return None, 1, "invalid"
        lt, lreq, lcanon = _check_expr(
            args[0],
            path=f"{path}[1]",
            depth=depth + 1,
            stats=stats,
            limits=limits,
            errors=errors,
        )
        rt, rreq, rcanon = _check_expr(
            args[1],
            path=f"{path}[2]",
            depth=depth + 1,
            stats=stats,
            limits=limits,
            errors=errors,
        )
        if lt not in {ExprType.SERIES, ExprType.SCALAR} or rt not in {
            ExprType.SERIES,
            ExprType.SCALAR,
        }:
            errors.append(
                FieldError(path, "TYPE_ERROR", f"{op!r} requires SERIES or SCALAR operands")
            )
            return None, 1, "invalid"
        out_type = ExprType.SERIES if ExprType.SERIES in {lt, rt} else ExprType.SCALAR
        pair = [lcanon, rcanon]
        if op in COMMUTATIVE_ARITH_OPS:
            pair.sort(key=_canonical_json)
        return out_type, max(lreq, rreq), [op, pair[0], pair[1]]

    if op in COMPARE_OPS:
        if len(args) != 2:
            errors.append(FieldError(path, "ARITY_ERROR", f"{op!r} expects 2 args"))
            return None, 1, "invalid"
        lt, lreq, lcanon = _check_expr(
            args[0],
            path=f"{path}[1]",
            depth=depth + 1,
            stats=stats,
            limits=limits,
            errors=errors,
        )
        rt, rreq, rcanon = _check_expr(
            args[1],
            path=f"{path}[2]",
            depth=depth + 1,
            stats=stats,
            limits=limits,
            errors=errors,
        )
        if lt not in {ExprType.SERIES, ExprType.SCALAR} or rt not in {
            ExprType.SERIES,
            ExprType.SCALAR,
        }:
            errors.append(
                FieldError(path, "TYPE_ERROR", f"{op!r} requires SERIES or SCALAR operands")
            )
            return None, 1, "invalid"
        # Canonicalize lt/lte to gt/gte by swapping operands so a < b == b > a
        if op == "lt":
            return ExprType.BOOL, max(lreq, rreq), ["gt", rcanon, lcanon]
        if op == "lte":
            return ExprType.BOOL, max(lreq, rreq), ["gte", rcanon, lcanon]
        return ExprType.BOOL, max(lreq, rreq), [op, lcanon, rcanon]

    if op in LOGIC_NARY_OPS:
        if len(args) < 2:
            errors.append(FieldError(path, "ARITY_ERROR", f"{op!r} expects at least 2 args"))
            return None, 1, "invalid"
        max_req = 1
        canon_children: list[ExprNode] = []
        for idx, child in enumerate(args, start=1):
            ct, creq, ccanon = _check_expr(
                child,
                path=f"{path}[{idx}]",
                depth=depth + 1,
                stats=stats,
                limits=limits,
                errors=errors,
            )
            if ct is not ExprType.BOOL:
                errors.append(
                    FieldError(f"{path}[{idx}]", "TYPE_ERROR", f"{op!r} requires BOOL operands")
                )
            max_req = max(max_req, creq)
            canon_children.append(ccanon)
        canon_children.sort(key=_canonical_json)
        return ExprType.BOOL, max_req, [op, *canon_children]

    if op == "not":
        if len(args) != 1:
            errors.append(FieldError(path, "ARITY_ERROR", "'not' expects 1 arg"))
            return None, 1, "invalid"
        ct, creq, ccanon = _check_expr(
            args[0],
            path=f"{path}[1]",
            depth=depth + 1,
            stats=stats,
            limits=limits,
            errors=errors,
        )
        if ct is not ExprType.BOOL:
            errors.append(FieldError(f"{path}[1]", "TYPE_ERROR", "'not' requires BOOL operand"))
            return None, 1, "invalid"
        return ExprType.BOOL, creq, ["not", ccanon]

    errors.append(
        FieldError(
            path,
            "UNKNOWN_OPERATOR",
            f"Operator {op!r} is not in the strategy/1 whitelist",
        )
    )
    return None, 1, "invalid"


def _eval_numeric(node: ExprNode, history: tuple[Candle, ...], idx: int) -> Decimal | None:
    if isinstance(node, int):
        return Decimal(node)
    if isinstance(node, str):
        if node in SERIES_FIELDS:
            bar = history[idx]
            return getattr(bar, node)  # type: ignore[no-any-return]
        return parse_decimal(node)

    op = node[0]
    assert isinstance(op, str)

    if op == "lag":
        k = node[2]
        assert isinstance(k, int)
        if idx - k < 0:
            return None
        return _eval_numeric(node[1], history, idx - k)

    if op in ROLLING_OPS:
        win = node[2]
        assert isinstance(win, int)
        if idx - win + 1 < 0:
            return None
        values: list[Decimal] = []
        for pos in range(idx - win + 1, idx + 1):
            val = _eval_numeric(node[1], history, pos)
            if val is None:
                return None
            values.append(val)
        if op == "mean":
            return sum(values, ZERO) / Decimal(win)
        if op == "max":
            return max(values)
        if op == "min":
            return min(values)
        # Population std in exact Decimal
        mean_val = sum(values, ZERO) / Decimal(win)
        variance = sum(((v - mean_val) ** 2 for v in values), ZERO) / Decimal(win)
        return variance.sqrt()

    if op == "atr":
        win = node[1]
        assert isinstance(win, int)
        if idx - win < 0:
            return None
        trs: list[Decimal] = []
        for pos in range(idx - win + 1, idx + 1):
            cur = history[pos]
            prev_close = history[pos - 1].close
            tr = max(
                cur.high - cur.low,
                abs(cur.high - prev_close),
                abs(cur.low - prev_close),
            )
            trs.append(tr)
        return sum(trs, ZERO) / Decimal(win)

    if op == "abs":
        val = _eval_numeric(node[1], history, idx)
        return None if val is None else abs(val)

    if op in BINARY_ARITH_OPS:
        lv = _eval_numeric(node[1], history, idx)
        rv = _eval_numeric(node[2], history, idx)
        if lv is None or rv is None:
            return None
        if op == "add":
            return lv + rv
        if op == "sub":
            return lv - rv
        if op == "mul":
            return lv * rv
        if rv == ZERO:
            return None
        return lv / rv

    raise RuntimeError(f"Unexpected numeric operator at runtime: {op!r}")


def _eval_bool(node: ExprNode, history: tuple[Candle, ...], idx: int) -> bool | None:
    assert isinstance(node, list) and isinstance(node[0], str)
    op = node[0]

    if op in COMPARE_OPS:
        lv = _eval_numeric(node[1], history, idx)
        rv = _eval_numeric(node[2], history, idx)
        if lv is None or rv is None:
            return None
        if op == "gt":
            return lv > rv
        if op == "gte":
            return lv >= rv
        if op == "lt":
            return lv < rv
        return lv <= rv

    if op == "and":
        for child in node[1:]:
            res = _eval_bool(child, history, idx)
            if res is None:
                return None
            if not res:
                return False
        return True

    if op == "or":
        saw_none = False
        for child in node[1:]:
            res = _eval_bool(child, history, idx)
            if res is True:
                return True
            if res is None:
                saw_none = True
        return None if saw_none else False

    if op == "not":
        res = _eval_bool(node[1], history, idx)
        return None if res is None else (not res)

    raise RuntimeError(f"Unexpected boolean operator at runtime: {op!r}")


class CompiledDslStrategy:
    """Read-only compiled strategy/1 plan implementing the native Strategy protocol."""

    def __init__(self, plan: CompiledStrategyPlan, version_id: str | None = None) -> None:
        self._plan = plan
        self._version_id = version_id or f"dsl/{plan.canonical_hash[:12]}"

    @property
    def plan(self) -> CompiledStrategyPlan:
        return self._plan

    @property
    def version_id(self) -> str:
        return self._version_id

    @property
    def warmup_bars(self) -> int:
        return self._plan.warmup_bars

    def on_bar(self, ctx: StrategyContext) -> TargetAllocation | None:
        bar = ctx.current_bar
        spec = self._plan.spec
        if not bar.confirm:
            return None
        if bar.inst_id != spec.instrument or bar.bar != spec.bar:
            return None
        if len(ctx.history) < self.warmup_bars:
            return None

        idx = len(ctx.history) - 1

        # 1. Stop-loss / trailing-stop & explicit exit always take precedence over enter
        if ctx.current_target_bps > 0:
            if spec.stop_loss_bps is not None and ctx.entry_price is not None:
                stop_price = ctx.entry_price * (
                    Decimal("1") - Decimal(spec.stop_loss_bps) / Decimal("10000")
                )
                if bar.close <= stop_price:
                    return TargetAllocation(
                        inst_id=bar.inst_id,
                        target_bps=0,
                        bar_open_ts_ms=bar.open_ts_ms,
                        strategy_version_id=self._version_id,
                        reason="stop_loss_triggered",
                        execution_policy=spec.execution_policy,
                    )

            if spec.trailing_stop_bps is not None and ctx.peak_price_since_entry is not None:
                trail_price = ctx.peak_price_since_entry * (
                    Decimal("1") - Decimal(spec.trailing_stop_bps) / Decimal("10000")
                )
                if bar.close <= trail_price:
                    return TargetAllocation(
                        inst_id=bar.inst_id,
                        target_bps=0,
                        bar_open_ts_ms=bar.open_ts_ms,
                        strategy_version_id=self._version_id,
                        reason="trailing_stop_triggered",
                        execution_policy=spec.execution_policy,
                    )

            exit_signal = _eval_bool(self._plan.canonical_exit, ctx.history, idx)
            if exit_signal is True:
                return TargetAllocation(
                    inst_id=bar.inst_id,
                    target_bps=0,
                    bar_open_ts_ms=bar.open_ts_ms,
                    strategy_version_id=self._version_id,
                    reason="dsl_exit_signal",
                    execution_policy=spec.execution_policy,
                )
            return None

        # 2. Entry gated by cooldown_bars and exit-precedence
        if ctx.bars_since_exit < spec.cooldown_bars:
            return None

        exit_signal = _eval_bool(self._plan.canonical_exit, ctx.history, idx)
        if exit_signal is True:
            return None

        enter_signal = _eval_bool(self._plan.canonical_enter, ctx.history, idx)
        if enter_signal is True:
            return TargetAllocation(
                inst_id=bar.inst_id,
                target_bps=spec.target_bps,
                bar_open_ts_ms=bar.open_ts_ms,
                strategy_version_id=self._version_id,
                reason="dsl_enter_signal",
                execution_policy=spec.execution_policy,
            )
        return None


def compile_strategy_spec(
    spec: StrategySpec,
    *,
    limits: ComplexityLimits | None = None,
    allowed_instruments: set[str] | None = None,
    allowed_bars: set[BarInterval] | None = None,
    max_target_bps: int = 10_000,
    version_id: str | None = None,
) -> CompiledDslStrategy:
    """Validate, complexity-gate, canonicalize, and compile a StrategySpec."""
    active_limits = limits or ComplexityLimits()
    errors: list[FieldError] = []

    if allowed_instruments is not None and spec.instrument not in allowed_instruments:
        errors.append(
            FieldError(
                "instrument",
                "INSTRUMENT_NOT_ALLOWED",
                f"Instrument {spec.instrument!r} not in allowed set {sorted(allowed_instruments)}",
            )
        )
    if allowed_bars is not None and spec.bar not in allowed_bars:
        errors.append(
            FieldError(
                "bar",
                "BAR_NOT_ALLOWED",
                f"Bar interval {spec.bar.value!r} not in allowed set "
                f"{sorted(b.value for b in allowed_bars)}",
            )
        )
    if spec.target_bps > max_target_bps:
        errors.append(
            FieldError(
                "target_bps",
                "TARGET_EXCEEDS_RISK_CAP",
                f"target_bps={spec.target_bps} exceeds mission cap {max_target_bps}",
            )
        )

    stats = _CheckStats()
    enter_type, enter_req, canon_enter = _check_expr(
        spec.enter,
        path="enter",
        depth=1,
        stats=stats,
        limits=active_limits,
        errors=errors,
    )
    if enter_type is not None and enter_type is not ExprType.BOOL:
        errors.append(FieldError("enter", "ROOT_TYPE_ERROR", "'enter' must evaluate to BOOL"))

    exit_type, exit_req, canon_exit = _check_expr(
        spec.exit,
        path="exit",
        depth=1,
        stats=stats,
        limits=active_limits,
        errors=errors,
    )
    if exit_type is not None and exit_type is not ExprType.BOOL:
        errors.append(FieldError("exit", "ROOT_TYPE_ERROR", "'exit' must evaluate to BOOL"))

    # AlphaAgent parsimony gates
    if stats.max_depth > active_limits.max_ast_depth:
        errors.append(
            FieldError(
                "ast",
                "COMPLEXITY_DEPTH_EXCEEDED",
                f"AST depth {stats.max_depth} exceeds limit {active_limits.max_ast_depth}",
            )
        )
    if stats.nodes > active_limits.max_ast_nodes:
        errors.append(
            FieldError(
                "ast",
                "COMPLEXITY_NODES_EXCEEDED",
                f"AST node count {stats.nodes} exceeds limit {active_limits.max_ast_nodes}",
            )
        )
    if stats.numeric_params > active_limits.max_numeric_params:
        errors.append(
            FieldError(
                "ast",
                "COMPLEXITY_PARAMS_EXCEEDED",
                f"Numeric parameter count {stats.numeric_params} exceeds limit "
                f"{active_limits.max_numeric_params}",
            )
        )

    if errors:
        raise CompilationError(errors)

    warmup = max(enter_req, exit_req)
    fingerprint_payload = {
        "schema": spec.schema_version,
        "instrument": spec.instrument,
        "bar": spec.bar.value,
        "enter": canon_enter,
        "exit": canon_exit,
        "target_bps": spec.target_bps,
        "cooldown_bars": spec.cooldown_bars,
        "stop_loss_bps": spec.stop_loss_bps,
        "trailing_stop_bps": spec.trailing_stop_bps,
        "execution_policy": spec.execution_policy.model_dump(mode="json"),
    }
    canonical_hash = hashlib.sha256(
        _canonical_json(fingerprint_payload).encode("utf-8")
    ).hexdigest()

    metrics = ComplexityMetrics(
        depth=stats.max_depth,
        node_count=stats.nodes,
        numeric_param_count=stats.numeric_params,
        warmup_bars=warmup,
    )
    plan = CompiledStrategyPlan(
        spec=spec,
        canonical_enter=canon_enter,
        canonical_exit=canon_exit,
        canonical_hash=canonical_hash,
        complexity=metrics,
        warmup_bars=warmup,
    )
    return CompiledDslStrategy(plan=plan, version_id=version_id)

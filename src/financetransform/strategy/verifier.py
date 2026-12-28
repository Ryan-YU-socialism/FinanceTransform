"""AI4MATH 证明义务：策略因果性归纳证明与硬不变量 Z3 可满足性验证。

本模块把「策略不偷看未来」与「风控约束自洽」两类性质表述为可机器检查的证明义务：

1. :func:`verify_causality` —— **因果性定理**

   对策略中每个表达式 ``F_θ`` 证明::

       ∀θ∈Θ. ∀t. ∀X, X'.  X[0..t] = X'[0..t]  ⟹  F_θ(X)(t) = F_θ(X')(t)

   证明方法为对 AST 的结构归纳：为每个节点构造「时间足迹」``lead(node)``
   （节点在 t 时刻最远引用到的未来偏移）。归纳规则：

   - 公理 (TerminalAxiom)：OHLCV 与 ``CausalSignalProcessor`` 特征第 t 行仅依赖 ``[0..t]``，``lead = 0``；
   - 常量 / 参数 / 风险符号 (ConstInvariant)：与时间无关，``lead = 0``；
   - 逐点闭包 (PointwiseClosure)：``lead = max(lead(children))``；
   - 有限窗口 (WindowCausal)：``lead = lead(x)``，义务 ``n ≥ 1``；
   - 递归滤波 (RecursiveCausal, EMA)：``lead = lead(x)``，义务 ``n ≥ 1``；
   - 时间平移 (DelayShift)：``lead = lead(x) - k``，义务 ``k ≥ k_min``（``ts_delay`` 为 0）；
   - 未来平移 (FutureShift, ``ts_lead``)：``lead = lead(x) + k``。

   每个节点的引理 ``lead(node) ≤ 0`` 都在参数取值域 Θ（``in [lo, hi]`` 区间，未声明区间
   则固定为默认值）上交给 Z3 判定 ``Θ ∧ lead > 0`` 不可满足；若可满足则给出反例参数。

2. :func:`verify_invariants_z3` —— **硬约束可行域非空**

   把领域公理（如 ``max_position ≤ max_leverage``、``¬allow_short ⟹ min_position ≥ 0``）、
   参数默认值 / 区间与全部 ``hard`` 不变量作为带标签断言交给 Z3：

   - 不可满足时返回最小化 unsat core（冲突子句标签）；
   - 可满足时再做鲁棒性检查：是否存在参数 θ∈Θ 使得硬约束不可满足
     （``∃θ. ∀r. ¬(Axioms(r) ∧ Hard(θ, r))``），若存在则给出反例模型。

3. :func:`derive_hard_limits` —— 在可行域内按「最宽松但不超过显式约束」原则求出
   Shield 运行时使用的具体数值上下限（Z3 Optimize）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from typing import Any, Mapping

import z3

from financetransform.strategy.ast_ir import (
    OPERATORS,
    RISK_SYMBOLS,
    TERMINALS,
    Expr,
    NodeKind,
    OpClass,
    ParamDecl,
    SpecTypeReport,
    StrategyError,
    StrategySpec,
    static_int,
    typecheck_spec,
)

CAUSALITY_THEOREM = "∀θ∈Θ. ∀t. ∀X,X'. X[0..t] = X'[0..t] ⟹ F_θ(X)(t) = F_θ(X')(t)"
EMA_EFFECTIVE_SPANS = 3  # EMA 有效记忆长度 ≈ 3 × span（用于预热估计）


class CausalityError(StrategyError):
    """因果性证明失败。"""

    def __init__(self, proof: "CausalityProof") -> None:
        self.proof = proof
        super().__init__("因果性证明失败:\n  - " + "\n  - ".join(proof.violations))


class InvariantConflictError(StrategyError):
    """硬不变量之间存在逻辑矛盾或参数可导致不可行。"""

    def __init__(self, report: "InvariantReport") -> None:
        self.report = report
        super().__init__("硬不变量验证失败:\n  - " + "\n  - ".join(report.messages))


# ---------------------------------------------------------------------------
# Z3 公共工具
# ---------------------------------------------------------------------------


def _z3_to_py(v: z3.ExprRef) -> float | int | bool:
    """把 Z3 模型中的值转换为 Python 数值。"""
    if z3.is_true(v):
        return True
    if z3.is_false(v):
        return False
    if z3.is_int_value(v):
        return int(v.as_long())  # type: ignore[attr-defined]
    if z3.is_rational_value(v):
        return v.numerator_as_long() / v.denominator_as_long()  # type: ignore[attr-defined]
    if z3.is_algebraic_value(v):
        frac = v.approx(15).as_fraction()  # type: ignore[attr-defined]
        return float(frac)
    return float(str(v).rstrip("?"))


def _param_vars(params: Mapping[str, ParamDecl]) -> dict[str, z3.ExprRef]:
    out: dict[str, z3.ExprRef] = {}
    for name, decl in params.items():
        if decl.ptype == "int":
            out[name] = z3.Int(f"θ.{name}")
        elif decl.ptype == "bool":
            out[name] = z3.Bool(f"θ.{name}")
        else:
            out[name] = z3.Real(f"θ.{name}")
    return out


def _z3_literal(decl: ParamDecl, v: float | int | bool | None) -> z3.ExprRef:
    if decl.ptype == "bool":
        return z3.BoolVal(bool(v))
    if decl.ptype == "int":
        return z3.IntVal(int(v))  # type: ignore[arg-type]
    return z3.RealVal(repr(float(v)))  # type: ignore[arg-type]


def _param_domain(
    params: Mapping[str, ParamDecl], pvars: Mapping[str, z3.ExprRef], use_ranges: bool
) -> list[tuple[str, z3.BoolRef]]:
    """参数取值域 Θ：有区间且 ``use_ranges`` 时为区间，否则固定为默认值。"""
    out: list[tuple[str, z3.BoolRef]] = []
    for name, decl in params.items():
        var = pvars[name]
        if use_ranges and decl.has_range:
            lo = _z3_literal(decl, decl.lower)
            hi = _z3_literal(decl, decl.upper)
            out.append((f"param:{name}:range", z3.And(lo <= var, var <= hi)))
        else:
            out.append((f"param:{name}:default", var == _z3_literal(decl, decl.default)))
    return out


def _model_dict(model: z3.ModelRef, variables: Mapping[str, z3.ExprRef]) -> dict[str, Any]:
    return {name: _z3_to_py(model.eval(var, model_completion=True)) for name, var in variables.items()}


# ---------------------------------------------------------------------------
# 因果性证明
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ProofStep:
    """证明中的一步：某节点满足引理 ``lead(node) ≤ 0`` 或窗口/滞后义务。"""

    path: str
    node: str
    rule: str
    obligation: str
    discharged: bool
    lead: int | None = None
    lookback: int | None = None
    counterexample: dict[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class CausalityProof:
    """因果性证明证书。

    - ``ok``：所有义务均被 Z3 判定成立；
    - ``steps``：逐节点证明步骤（前序）；
    - ``violations``：失败义务的可读描述（含反例参数）；
    - ``max_lookback``：默认参数下最大回看步数（``None`` 表示存在 EMA 等无限记忆算子）；
    - ``warmup``：建议预热长度（EMA 按 3×span 估计）。
    """

    ok: bool
    theorem: str
    steps: tuple[ProofStep, ...]
    violations: tuple[str, ...]
    max_lookback: int | None
    warmup: int

    def raise_if_failed(self) -> "CausalityProof":
        if not self.ok:
            raise CausalityError(self)
        return self

    def summary(self) -> str:
        status = "Q.E.D." if self.ok else "FAILED"
        return f"[{status}] {self.theorem} | 义务 {len(self.steps)} 条, 违规 {len(self.violations)} 条, warmup={self.warmup}"


@dataclass(slots=True)
class _Footprint:
    lead: z3.ArithRef  # 符号化前视偏移
    lead_default: int | None  # 默认参数下的前视偏移
    lookback: int  # 默认参数下的有限回看
    infinite: bool  # 是否包含无限记忆（EMA）
    warmup: int  # 有效预热长度


class _CausalProver:
    """结构归纳因果证明器。"""

    def __init__(self, params: Mapping[str, ParamDecl], use_ranges: bool, timeout_ms: int) -> None:
        self.params = dict(params)
        self.pvars = _param_vars(self.params)
        self.hyps = [c for _, c in _param_domain(self.params, self.pvars, use_ranges)]
        self.defaults = {p.name: p.default for p in self.params.values()}
        self.timeout_ms = timeout_ms
        self.steps: list[ProofStep] = []
        self.violations: list[str] = []
        self.alpha_fp: _Footprint | None = None

    # ---- Z3 判定 ----
    def _discharge(self, claim: z3.BoolRef) -> tuple[bool, dict[str, Any] | None, str]:
        simplified = z3.simplify(claim)
        if z3.is_true(simplified):
            return True, None, "trivial"
        solver = z3.Solver()
        solver.set("timeout", self.timeout_ms)
        solver.add(*self.hyps)
        solver.add(z3.Not(claim))
        res = solver.check()
        if res == z3.unsat:
            return True, None, "z3:unsat"
        if res == z3.sat:
            return False, _model_dict(solver.model(), self.pvars), "z3:sat"
        return False, None, "z3:unknown"

    def _record(
        self, path: str, node: str, rule: str, claim: z3.BoolRef, desc: str, fp: _Footprint | None
    ) -> bool:
        ok, cex, how = self._discharge(claim)
        self.steps.append(
            ProofStep(
                path=path,
                node=node,
                rule=rule,
                obligation=desc,
                discharged=ok,
                lead=fp.lead_default if fp else None,
                lookback=(None if fp and fp.infinite else (fp.lookback if fp else None)),
                counterexample=cex,
            )
        )
        if not ok:
            extra = f"，反例参数 {cex}" if cex else ("（Z3 超时/未知）" if how == "z3:unknown" else "")
            self.violations.append(f"{path}: {rule} 义务 `{desc}` 不成立{extra}")
        return ok

    # ---- 静态整数项 ----
    def _static_term(self, expr: Expr, path: str) -> z3.ArithRef | None:
        k = expr.kind
        if k is NodeKind.CONST:
            v = float(expr.value)  # type: ignore[arg-type]
            if not math.isfinite(v) or v != math.floor(v):
                self.violations.append(f"{path}: 窗口/滞后参数必须为整数，得到 {v}")
                return None
            return z3.IntVal(int(v))
        if k is NodeKind.PARAM:
            decl = self.params.get(expr.name)
            if decl is None or decl.ptype != "int":
                self.violations.append(f"{path}: 窗口/滞后参数 {expr.name} 必须是 int 参数")
                return None
            return self.pvars[expr.name]  # type: ignore[return-value]
        if k is NodeKind.OP and expr.name in ("add", "sub", "mul", "neg", "max", "min", "abs"):
            terms = [self._static_term(c, f"{path}/{expr.name}") for c in expr.children]
            if any(t is None for t in terms):
                return None
            a = terms
            if expr.name == "add":
                return a[0] + a[1]  # type: ignore[operator]
            if expr.name == "sub":
                return a[0] - a[1]  # type: ignore[operator]
            if expr.name == "mul":
                return a[0] * a[1]  # type: ignore[operator]
            if expr.name == "neg":
                return -a[0]  # type: ignore[operator]
            if expr.name == "abs":
                return z3.If(a[0] >= 0, a[0], -a[0])  # type: ignore[operator]
            if expr.name == "max":
                return z3.If(a[0] >= a[1], a[0], a[1])  # type: ignore[operator]
            return z3.If(a[0] <= a[1], a[0], a[1])  # type: ignore[operator]
        self.violations.append(
            f"{path}: 窗口/滞后参数必须是编译期静态整数表达式（依赖行情数据的窗口无法证明因果）"
        )
        return None

    def _static_default(self, expr: Expr) -> int | None:
        try:
            return static_int(expr, self.defaults)
        except StrategyError:
            return None

    # ---- 结构归纳 ----
    def prove(self, expr: Expr, path: str) -> _Footprint:
        zero = z3.IntVal(0)
        k = expr.kind
        if k in (NodeKind.CONST, NodeKind.BOOL, NodeKind.PARAM, NodeKind.RISK):
            fp = _Footprint(zero, 0, 0, False, 0)
            self._record(path, expr.name, "ConstInvariant", z3.BoolVal(True), "时间不变量: lead = 0", fp)
            return fp
        if k is NodeKind.TERMINAL:
            if expr.name == "alpha" and self.alpha_fp is not None:
                fp = self.alpha_fp
                self._record(path, "alpha", "AlphaLemma", fp.lead <= 0, "引用已证明的 alpha 引理: lead(alpha) ≤ 0", fp)
                return fp
            if expr.name not in TERMINALS:
                self.violations.append(f"{path}: 未知终端 {expr.name}，无因果公理")
                return _Footprint(zero, 0, 0, False, 0)
            fp = _Footprint(zero, 0, 0, False, 0)
            self._record(
                path, expr.name, "TerminalAxiom", z3.BoolVal(True),
                "公理: 第 t 行仅依赖 X[0..t]（CausalSignalProcessor 契约）", fp,
            )
            return fp
        if k is not NodeKind.OP:
            self.violations.append(f"{path}: 未解析节点 {expr.name}")
            return _Footprint(zero, 0, 0, False, 0)

        spec = OPERATORS.get(expr.name)
        if spec is None:
            self.violations.append(f"{path}: 算子 {expr.name} 没有已注册的因果规则（NoCausalRule）")
            return _Footprint(zero, None, 0, False, 0)
        here = f"{path}/{expr.name}"
        cls = spec.op_class

        if cls not in (OpClass.WINDOW, OpClass.RECURSIVE, OpClass.DELAY, OpClass.FUTURE):
            kids = [self.prove(c, f"{here}[{i}]") for i, c in enumerate(expr.children)]
            lead = zero
            for kfp in kids:
                lead = z3.If(lead >= kfp.lead, lead, kfp.lead)
            ld = [kfp.lead_default for kfp in kids]
            fp = _Footprint(
                z3.simplify(lead),
                None if any(v is None for v in ld) else max([0, *ld]),  # type: ignore[type-var]
                max([0, *(kfp.lookback for kfp in kids)]),
                any(kfp.infinite for kfp in kids),
                max([0, *(kfp.warmup for kfp in kids)]),
            )
            self._record(here, expr.name, "PointwiseClosure", fp.lead <= 0, "lead = max(lead(children)) ≤ 0", fp)
            return fp

        # ---- 时间算子 ----
        x_fp = self.prove(expr.children[0], f"{here}[0]")
        arg_idx = spec.static_args[0]
        term = self._static_term(expr.children[arg_idx], f"{here}[{arg_idx}]")
        n_def = self._static_default(expr.children[arg_idx])
        if term is None:
            return _Footprint(x_fp.lead, None, x_fp.lookback, x_fp.infinite, x_fp.warmup)

        min_k = spec.min_static
        n_eff = n_def if n_def is not None else 0
        if cls is OpClass.WINDOW:
            self._record(here, expr.name, "WindowBound", term >= min_k, f"窗口长度 n ≥ {min_k}", None)
            fp = _Footprint(
                x_fp.lead,
                x_fp.lead_default,
                x_fp.lookback + max(n_eff - 1, 0),
                x_fp.infinite,
                x_fp.warmup + max(n_eff - 1, 0),
            )
            rule, desc = "WindowCausal", "窗口 [t-n+1, t]: lead = lead(x) ≤ 0"
        elif cls is OpClass.RECURSIVE:
            self._record(here, expr.name, "SpanBound", term >= min_k, f"EMA span n ≥ {min_k}", None)
            fp = _Footprint(
                x_fp.lead, x_fp.lead_default, x_fp.lookback, True, x_fp.warmup + EMA_EFFECTIVE_SPANS * n_eff
            )
            rule, desc = "RecursiveCausal", "y_t = a·x_t + (1-a)·y_{t-1}: lead = lead(x) ≤ 0"
        elif cls is OpClass.DELAY:
            self._record(here, expr.name, "DelayBound", term >= min_k, f"滞后步数 k ≥ {min_k}", None)
            if expr.name == "ts_delay":
                lead = x_fp.lead - term
                ld = None if x_fp.lead_default is None or n_def is None else x_fp.lead_default - n_def
            else:  # ts_delta / ts_return 同时引用 x[t] 与 x[t-k]
                lead = z3.If(x_fp.lead >= x_fp.lead - term, x_fp.lead, x_fp.lead - term)
                ld = None if x_fp.lead_default is None or n_def is None else max(x_fp.lead_default, x_fp.lead_default - n_def)
            fp = _Footprint(
                z3.simplify(lead), ld, x_fp.lookback + max(n_eff, 0), x_fp.infinite, x_fp.warmup + max(n_eff, 0)
            )
            rule, desc = "DelayShift", "lead = lead(x) - k ≤ 0"
        else:  # FUTURE
            lead = x_fp.lead + term
            ld = None if x_fp.lead_default is None or n_def is None else x_fp.lead_default + n_def
            fp = _Footprint(z3.simplify(lead), ld, x_fp.lookback, x_fp.infinite, x_fp.warmup)
            rule, desc = "FutureShift", "lead = lead(x) + k ≤ 0"
        self._record(here, expr.name, rule, fp.lead <= 0, desc, fp)
        return fp


def verify_causality(
    target: StrategySpec | Expr,
    params: Mapping[str, ParamDecl] | None = None,
    *,
    use_ranges: bool = True,
    timeout_ms: int = 5000,
) -> CausalityProof:
    """对策略（或单个表达式）执行结构归纳因果证明，返回证明证书（不抛异常）。

    ``use_ranges=True`` 时证明对参数区间内的**所有**取值成立（∀θ∈Θ）。
    """
    if isinstance(target, StrategySpec):
        prover = _CausalProver(target.param_map(), use_ranges, timeout_ms)
        clauses: list[tuple[str, Expr]] = []
        for i, pre in enumerate(target.preconditions):
            clauses.append((f"pre[{i}]:{pre.label}", pre.expr))
        for i, inv in enumerate(target.invariants):
            if inv.expr is not None:
                clauses.append((f"{inv.tier.value}[{i}]:{inv.label}", inv.expr))
        sizing = target.sizing_map()
        sizing["target"] = target.target_expr()
        prover.alpha_fp = prover.prove(target.alpha, "alpha_expr")
        for key in sorted(sizing):
            clauses.append((f"sizing.{key}", sizing[key]))
        fps = [prover.alpha_fp] + [prover.prove(e, p) for p, e in clauses]
    else:
        prover = _CausalProver(params or {}, use_ranges, timeout_ms)
        fps = [prover.prove(target, "expr")]

    infinite = any(fp.infinite for fp in fps)
    max_lb = max(fp.lookback for fp in fps)
    warmup = max(fp.warmup for fp in fps)
    return CausalityProof(
        ok=not prover.violations,
        theorem=CAUSALITY_THEOREM,
        steps=tuple(prover.steps),
        violations=tuple(prover.violations),
        max_lookback=None if infinite else max_lb,
        warmup=warmup,
    )


# ---------------------------------------------------------------------------
# 硬不变量：Z3 可行域验证
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HardLimits:
    """Shield 运行时强制执行的硬约束数值（由 :func:`derive_hard_limits` 推导或手工指定）。"""

    max_leverage: float = 1.0
    max_position: float = 1.0
    min_position: float = 0.0
    max_turnover: float = 1.0
    max_drawdown: float = 0.25
    allow_short: bool = False
    shock_threshold: float = 0.85
    shock_scale: float = 0.5
    drawdown_scale: float = 0.0

    def __post_init__(self) -> None:
        tol = 1e-12
        problems: list[str] = []
        if not self.max_leverage > 0:
            problems.append("max_leverage > 0")
        if not (-tol <= self.max_position <= self.max_leverage + tol):
            problems.append("0 ≤ max_position ≤ max_leverage")
        if not (-self.max_leverage - tol <= self.min_position <= tol):
            problems.append("-max_leverage ≤ min_position ≤ 0")
        if not self.allow_short and self.min_position < -tol:
            problems.append("¬allow_short ⟹ min_position ≥ 0")
        if not (0 < self.max_drawdown <= 1 + tol):
            problems.append("0 < max_drawdown ≤ 1")
        if not self.max_turnover > 0:
            problems.append("max_turnover > 0")
        if not (0 < self.shock_threshold <= 1 + tol):
            problems.append("0 < shock_threshold ≤ 1")
        if not (-tol <= self.shock_scale <= 1 + tol) or not (-tol <= self.drawdown_scale <= 1 + tol):
            problems.append("shock_scale, drawdown_scale ∈ [0, 1]")
        if problems:
            raise ValueError(f"HardLimits 违反领域公理: {problems}")

    @classmethod
    def field_names(cls) -> tuple[str, ...]:
        return tuple(f.name for f in fields(cls))

    def as_dict(self) -> dict[str, float | bool]:
        return {name: getattr(self, name) for name in self.field_names()}

    def as_vector(self) -> tuple[float, ...]:
        return tuple(float(getattr(self, name)) for name in self.field_names())


def _risk_vars() -> dict[str, z3.ExprRef]:
    return {
        name: (z3.Bool(name) if spec.dim.value == "BOOL" else z3.Real(name))
        for name, spec in RISK_SYMBOLS.items()
    }


def _axioms(rv: Mapping[str, z3.ExprRef]) -> list[tuple[str, z3.BoolRef]]:
    """风险领域公理（与 :class:`HardLimits` 的校验逐条对应）。"""
    lev, pos, mpos = rv["max_leverage"], rv["max_position"], rv["min_position"]
    return [
        ("axiom:leverage_positive", lev > 0),
        ("axiom:position_nonnegative", pos >= 0),
        ("axiom:position_le_leverage", pos <= lev),
        ("axiom:min_position_ge_neg_leverage", mpos >= -lev),
        ("axiom:flat_admissible", mpos <= 0),
        ("axiom:no_short_implies_long_only", z3.Implies(z3.Not(rv["allow_short"]), mpos >= 0)),
        ("axiom:drawdown_range", z3.And(rv["max_drawdown"] > 0, rv["max_drawdown"] <= 1)),
        ("axiom:turnover_positive", rv["max_turnover"] > 0),
        ("axiom:shock_threshold_range", z3.And(rv["shock_threshold"] > 0, rv["shock_threshold"] <= 1)),
        ("axiom:shock_scale_range", z3.And(rv["shock_scale"] >= 0, rv["shock_scale"] <= 1)),
        ("axiom:drawdown_scale_range", z3.And(rv["drawdown_scale"] >= 0, rv["drawdown_scale"] <= 1)),
    ]


def _to_z3(expr: Expr, rv: Mapping[str, z3.ExprRef], pv: Mapping[str, z3.ExprRef], path: str) -> z3.ExprRef:
    """把静态表达式（风险符号 / 参数 / 常量）翻译为 Z3 项。"""
    k = expr.kind
    if k is NodeKind.CONST:
        return z3.RealVal(repr(float(expr.value)))  # type: ignore[arg-type]
    if k is NodeKind.BOOL:
        return z3.BoolVal(bool(expr.value))
    if k is NodeKind.RISK:
        return rv[expr.name]
    if k is NodeKind.PARAM:
        var = pv[expr.name]
        return z3.ToReal(var) if z3.is_int(var) else var
    if k is not NodeKind.OP:
        raise StrategyError(f"{path}: 硬不变量中不允许出现 {expr.kind.value} {expr.name}")
    a = [_to_z3(c, rv, pv, f"{path}/{expr.name}") for c in expr.children]
    n = expr.name
    if n == "add":
        return a[0] + a[1]
    if n == "sub":
        return a[0] - a[1]
    if n == "mul":
        return a[0] * a[1]
    if n == "div":
        return a[0] / a[1]
    if n == "neg":
        return -a[0]
    if n == "abs":
        return z3.If(a[0] >= 0, a[0], -a[0])
    if n == "max":
        return z3.If(a[0] >= a[1], a[0], a[1])
    if n == "min":
        return z3.If(a[0] <= a[1], a[0], a[1])
    if n == "clip":
        lo_clamped = z3.If(a[0] >= a[1], a[0], a[1])
        return z3.If(lo_clamped <= a[2], lo_clamped, a[2])
    if n == "sign":
        return z3.If(a[0] > 0, z3.RealVal(1), z3.If(a[0] < 0, z3.RealVal(-1), z3.RealVal(0)))
    if n == "lt":
        return a[0] < a[1]
    if n == "le":
        return a[0] <= a[1]
    if n == "gt":
        return a[0] > a[1]
    if n == "ge":
        return a[0] >= a[1]
    if n == "eq":
        return a[0] == a[1]
    if n == "ne":
        return a[0] != a[1]
    if n == "and":
        return z3.And(a[0], a[1])
    if n == "or":
        return z3.Or(a[0], a[1])
    if n == "not":
        return z3.Not(a[0])
    if n == "implies":
        return z3.Implies(a[0], a[1])
    if n == "if_else":
        return z3.If(a[0], a[1], a[2])
    raise StrategyError(f"{path}: 算子 {n} 无法在硬不变量中被 Z3 判定（非线性超越函数 / 时间算子）")


@dataclass(frozen=True, slots=True)
class InvariantReport:
    """硬不变量验证报告。

    - ``status``：默认参数下的可满足性（``sat`` / ``unsat`` / ``unknown``）；
    - ``witness``：可行解见证（风险符号与参数取值）；
    - ``conflict_core``：不可满足时的冲突子句标签（最小化 unsat core）；
    - ``robust``：参数区间内是否处处可行（``None`` 表示未检查或 Z3 未知）；
    - ``counterexample``：使硬约束不可满足的参数反例模型。
    """

    ok: bool
    status: str
    witness: dict[str, Any] = field(default_factory=dict)
    conflict_core: tuple[str, ...] = ()
    robust: bool | None = None
    counterexample: dict[str, Any] | None = None
    messages: tuple[str, ...] = ()

    def raise_if_failed(self) -> "InvariantReport":
        if not self.ok:
            raise InvariantConflictError(self)
        return self


def _hard_constraints(
    spec: StrategySpec, rv: Mapping[str, z3.ExprRef], pv: Mapping[str, z3.ExprRef]
) -> list[tuple[str, z3.BoolRef]]:
    out = []
    for inv in spec.hard_invariants:
        if inv.expr is None:
            continue
        term = _to_z3(inv.expr, rv, pv, f"hard:{inv.label}")
        if not z3.is_bool(term):
            raise StrategyError(f"hard:{inv.label} 不是布尔约束")
        out.append((f"hard:{inv.label}", term))
    return out


def verify_invariants_z3(
    spec: StrategySpec,
    *,
    timeout_ms: int = 10_000,
    check_robustness: bool = True,
) -> InvariantReport:
    """用 Z3 验证参数与硬约束之间无矛盾、可行域非空；冲突时给出 unsat core 或反例模型。"""
    params = spec.param_map()
    rv = _risk_vars()
    pv = _param_vars(params)
    axioms = _axioms(rv)
    hard = _hard_constraints(spec, rv, pv)

    tracked: list[tuple[str, z3.BoolRef]] = list(axioms)
    for name, decl in params.items():
        tracked.append((f"param:{name}:default", pv[name] == _z3_literal(decl, decl.default)))
        if decl.has_range:
            lo, hi = _z3_literal(decl, decl.lower), _z3_literal(decl, decl.upper)
            tracked.append((f"param:{name}:range", z3.And(lo <= pv[name], pv[name] <= hi)))
    tracked += hard

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.set("core.minimize", True)
    for label, constraint in tracked:
        solver.assert_and_track(constraint, label)
    res = solver.check()

    if res == z3.unsat:
        core = tuple(sorted(str(c) for c in solver.unsat_core()))
        return InvariantReport(
            ok=False,
            status="unsat",
            conflict_core=core,
            messages=(f"硬约束不可满足（可行域为空），冲突子句: {', '.join(core)}",),
        )
    if res != z3.sat:
        return InvariantReport(ok=False, status="unknown", messages=("Z3 判定超时或未知，无法证明可行域非空",))

    model = solver.model()
    witness = _model_dict(model, rv) | {f"θ.{k}": v for k, v in _model_dict(model, pv).items()}

    robust: bool | None = None
    cex: dict[str, Any] | None = None
    messages: list[str] = []
    ranged = {name for name, d in params.items() if d.has_range}
    referenced = set()
    for inv in spec.hard_invariants:
        if inv.expr is not None:
            referenced |= inv.expr.symbols(NodeKind.PARAM)
    if check_robustness and (ranged & referenced):
        rsolver = z3.Solver()
        rsolver.set("timeout", timeout_ms)
        for _, c in _param_domain(params, pv, use_ranges=True):
            rsolver.add(c)
        body = z3.And(*[c for _, c in axioms], *[c for _, c in hard])
        rsolver.add(z3.ForAll(list(rv.values()), z3.Not(body)))
        rres = rsolver.check()
        if rres == z3.sat:
            robust = False
            cex = _model_dict(rsolver.model(), pv)
            messages.append(f"存在参数取值使硬约束不可满足，反例模型: {cex}")
        elif rres == z3.unsat:
            robust = True
        else:
            messages.append("鲁棒性检查 Z3 返回 unknown（可能为非线性约束）")
    ok = robust is not False
    if ok:
        messages.insert(0, "硬约束可行域非空")
    return InvariantReport(
        ok=ok, status="sat", witness=witness, robust=robust, counterexample=cex, messages=tuple(messages)
    )


_LIMIT_ORDER: tuple[str, ...] = (
    "allow_short",
    "max_leverage",
    "max_position",
    "min_position",
    "max_turnover",
    "max_drawdown",
    "shock_threshold",
    "shock_scale",
    "drawdown_scale",
)


def derive_hard_limits(spec: StrategySpec, *, timeout_ms: int = 10_000) -> HardLimits:
    """在 Z3 可行域内按优先级逐个确定风险符号取值，得到 Shield 使用的 :class:`HardLimits`。

    规则（逐符号、依次固定）：

    1. 未被硬约束引用的符号优先取保守默认值（若与已固定值相容）；
    2. 被引用的符号取「最宽松」极值（``max_*`` 取上确界，``min_position`` 取下确界）；
    3. 若宽松方向无界则回退到默认值，默认值不可行时取最保守可行极值；
    4. ``allow_short`` 未被引用时默认 ``False``（保守），被引用时优先 ``True``。
    """
    report = verify_invariants_z3(spec, timeout_ms=timeout_ms, check_robustness=False)
    report.raise_if_failed()

    params = spec.param_map()
    rv = _risk_vars()
    pv = _param_vars(params)
    base = [c for _, c in _axioms(rv)]
    base += [pv[n] == _z3_literal(d, d.default) for n, d in params.items()]
    base += [c for _, c in _hard_constraints(spec, rv, pv)]
    referenced: set[str] = set()
    for inv in spec.hard_invariants:
        if inv.expr is not None:
            referenced |= inv.expr.symbols(NodeKind.RISK)

    fixed: list[z3.BoolRef] = []
    chosen: dict[str, z3.ExprRef] = {}

    def feasible(extra: z3.BoolRef) -> bool:
        s = z3.Solver()
        s.set("timeout", timeout_ms)
        s.add(*base, *fixed, extra)
        return s.check() == z3.sat

    def optimize(var: z3.ExprRef, maximize: bool) -> tuple[z3.ExprRef | None, bool]:
        opt = z3.Optimize()
        opt.set("timeout", timeout_ms)
        opt.add(*base, *fixed)
        handle = opt.maximize(var) if maximize else opt.minimize(var)
        if opt.check() != z3.sat:
            return None, False
        bound = opt.upper(handle) if maximize else opt.lower(handle)
        unbounded = "oo" in str(bound)
        return opt.model().eval(var, model_completion=True), unbounded

    for name in _LIMIT_ORDER:
        var = rv[name]
        sym = RISK_SYMBOLS[name]
        if name == "allow_short":
            order = [True, False] if name in referenced else [bool(sym.default), not bool(sym.default)]
            for cand in order:
                if feasible(var == z3.BoolVal(cand)):
                    chosen[name] = z3.BoolVal(cand)
                    break
            fixed.append(var == chosen[name])
            continue

        if name == "min_position":
            allow = z3.is_true(chosen["allow_short"])
            default_val: z3.ExprRef = -chosen["max_position"] if allow else z3.RealVal(0)
        else:
            default_val = z3.RealVal(repr(float(sym.default)))  # type: ignore[arg-type]
        maximize = sym.permissive == "max"

        value: z3.ExprRef | None = None
        if name not in referenced and feasible(var == default_val):
            value = default_val
        else:
            value, unbounded = optimize(var, maximize)
            if value is None:  # pragma: no cover - 上面已验证可行
                raise InvariantConflictError(report)
            if unbounded:
                if feasible(var == default_val):
                    value = default_val
                else:
                    value, _ = optimize(var, not maximize)
        value = z3.simplify(value)  # type: ignore[arg-type]
        chosen[name] = value
        fixed.append(var == value)

    kwargs: dict[str, Any] = {}
    for name in _LIMIT_ORDER:
        v = _z3_to_py(z3.simplify(chosen[name]))
        kwargs[name] = bool(v) if name == "allow_short" else float(v)
    return HardLimits(**kwargs)


# ---------------------------------------------------------------------------
# 一站式验证
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class VerificationReport:
    """类型检查 + 因果证明 + 硬约束验证 + Shield 限额的汇总证书。"""

    types: SpecTypeReport
    causality: CausalityProof
    invariants: InvariantReport
    limits: HardLimits | None

    @property
    def ok(self) -> bool:
        return self.causality.ok and self.invariants.ok and self.limits is not None


def verify_spec(spec: StrategySpec, *, timeout_ms: int = 10_000, strict: bool = True) -> VerificationReport:
    """依次执行量纲检查、因果证明、Z3 硬约束验证与限额推导。``strict`` 时任何失败都抛异常。"""
    types = typecheck_spec(spec)
    causality = verify_causality(spec, timeout_ms=timeout_ms)
    invariants = verify_invariants_z3(spec, timeout_ms=timeout_ms)
    if strict:
        causality.raise_if_failed()
        invariants.raise_if_failed()
    limits = derive_hard_limits(spec, timeout_ms=timeout_ms) if invariants.ok else None
    return VerificationReport(types, causality, invariants, limits)


__all__ = [
    "CAUSALITY_THEOREM",
    "CausalityError",
    "CausalityProof",
    "HardLimits",
    "InvariantConflictError",
    "InvariantReport",
    "ProofStep",
    "VerificationReport",
    "derive_hard_limits",
    "verify_causality",
    "verify_invariants_z3",
    "verify_spec",
]


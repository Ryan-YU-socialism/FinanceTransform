"""AI4MATH 策略中间表示（IR）：AST 节点、带量纲类型系统与树结构编码。

本模块是整个策略形式化系统的「类型论内核」，对应 Lean 4 / Mathlib 中的
``Expr`` + ``inferType`` 层，职责包括：

1. 定义策略 AST（:class:`Expr`）与完整策略规约（:class:`StrategySpec`）；
2. 维护内置终端变量（多尺度 / 频域特征）、风险符号与因果算子注册表；
3. 实现静态量纲推断（:func:`typecheck_expr` / :func:`typecheck_spec`），
   拒绝诸如 ``close + short_ret``（PRICE + RETURN）的量纲错误；
4. 实现波兰前缀（Polish Prefix）序列化与反序列化（:func:`to_prefix` / :func:`from_prefix`）；
5. 将整份策略编码为深度学习友好的结构化序列（:func:`encode_strategy`），
   输出 ``token_ids / node_depths / sibling_indices / role_tags`` 等对齐数组。

本模块只依赖 Python 标准库，可在没有 numpy / torch 的环境中独立使用。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Iterator, Mapping, Sequence

# ---------------------------------------------------------------------------
# 异常体系
# ---------------------------------------------------------------------------


class StrategyError(Exception):
    """策略形式化系统的异常基类。"""


class DimensionError(StrategyError, TypeError):
    """量纲 / 类型检查失败。``path`` 指出出错节点在 AST 中的位置。"""

    def __init__(self, message: str, path: str = "") -> None:
        self.path = path
        super().__init__(f"{message}（位置: {path}）" if path else message)


# ---------------------------------------------------------------------------
# 量纲类型
# ---------------------------------------------------------------------------


class Dim(str, Enum):
    """策略表达式的量纲类型。

    - ``PRICE``  : 价格（close/open/high/low 及其滑窗统计）
    - ``RETURN`` : 收益率（对数收益、累计收益、收益波动率）——无量纲但语义独立
    - ``VOLUME`` : 成交量
    - ``RATIO``  : 无量纲比率（z-score、斜率、能量占比、回撤比例等）
    - ``FREQ``   : 频率（谱质心、瞬时频率）
    - ``BOOL``   : 布尔
    - ``SCALAR`` : 纯数字字面量 / 参数（量纲多态，可与任意数值量纲对齐）
    """

    PRICE = "PRICE"
    RETURN = "RETURN"
    VOLUME = "VOLUME"
    RATIO = "RATIO"
    FREQ = "FREQ"
    BOOL = "BOOL"
    SCALAR = "SCALAR"


#: 无量纲族：彼此之间可加减（结果为 RATIO）
DIMENSIONLESS: frozenset[Dim] = frozenset({Dim.RETURN, Dim.RATIO, Dim.SCALAR})
#: 全部数值量纲
NUMERIC_DIMS: frozenset[Dim] = frozenset(d for d in Dim if d is not Dim.BOOL)


# ---------------------------------------------------------------------------
# AST 节点
# ---------------------------------------------------------------------------


class NodeKind(str, Enum):
    """AST 节点种类。``SYMBOL`` 仅在解析阶段出现，名称解析后被替换。"""

    CONST = "const"
    BOOL = "bool"
    TERMINAL = "terminal"
    PARAM = "param"
    RISK = "risk"
    OP = "op"
    SYMBOL = "symbol"


@dataclass(frozen=True, slots=True)
class Expr:
    """不可变策略表达式树节点（结构相等、可哈希，便于缓存与去重）。"""

    kind: NodeKind
    name: str
    children: tuple["Expr", ...] = ()
    value: float | bool | None = None

    # ---- 构造辅助 ----
    @staticmethod
    def const(value: float) -> "Expr":
        return Expr(NodeKind.CONST, "const", (), float(value))

    @staticmethod
    def boolean(value: bool) -> "Expr":
        return Expr(NodeKind.BOOL, "true" if value else "false", (), bool(value))

    @staticmethod
    def terminal(name: str) -> "Expr":
        return Expr(NodeKind.TERMINAL, name)

    @staticmethod
    def param(name: str) -> "Expr":
        return Expr(NodeKind.PARAM, name)

    @staticmethod
    def risk(name: str) -> "Expr":
        return Expr(NodeKind.RISK, name)

    @staticmethod
    def symbol(name: str) -> "Expr":
        return Expr(NodeKind.SYMBOL, name)

    @staticmethod
    def op(name: str, *children: "Expr") -> "Expr":
        return Expr(NodeKind.OP, name, tuple(children))

    # ---- 遍历 ----
    def walk(self) -> Iterator["Expr"]:
        """前序（波兰前缀顺序）遍历全部节点。"""
        yield self
        for child in self.children:
            yield from child.walk()

    def size(self) -> int:
        return sum(1 for _ in self.walk())

    def depth(self) -> int:
        if not self.children:
            return 1
        return 1 + max(c.depth() for c in self.children)

    def symbols(self, kind: NodeKind) -> frozenset[str]:
        return frozenset(n.name for n in self.walk() if n.kind is kind)

    def __str__(self) -> str:  # pragma: no cover - 便于调试
        return format_expr(self)


# ---------------------------------------------------------------------------
# 终端变量 / 风险符号 / 算子注册表
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TerminalSpec:
    """内置终端变量：数据来源、量纲以及与 ``CausalSignalProcessor`` 特征列的映射。"""

    name: str
    dim: Dim
    source: str  # "ohlcv" | "feature" | "derived"
    column: str
    description: str


def _t(name: str, dim: Dim, source: str, column: str, desc: str) -> tuple[str, TerminalSpec]:
    return name, TerminalSpec(name, dim, source, column, desc)


TERMINALS: dict[str, TerminalSpec] = dict(
    [
        # --- 原始 OHLCV ---
        _t("close", Dim.PRICE, "ohlcv", "close", "收盘价"),
        _t("open", Dim.PRICE, "ohlcv", "open", "开盘价"),
        _t("high", Dim.PRICE, "ohlcv", "high", "最高价"),
        _t("low", Dim.PRICE, "ohlcv", "low", "最低价"),
        _t("volume", Dim.VOLUME, "ohlcv", "volume", "成交量"),
        # --- 短盘 ---
        _t("short_ret", Dim.RETURN, "feature", "short_log_ret", "短盘对数收益"),
        _t("short_z", Dim.RATIO, "feature", "short_zscore", "短盘收益 z-score"),
        _t("short_vol", Dim.RETURN, "feature", "short_vol", "短盘收益波动率"),
        _t("volume_z", Dim.RATIO, "feature", "short_volume_z", "成交量 z-score"),
        # --- 中盘 ---
        _t("med_ret", Dim.RETURN, "feature", "med_cum_ret", "中盘累计收益"),
        _t("med_slope", Dim.RATIO, "feature", "med_trend_slope", "中盘归一化趋势斜率"),
        _t("med_er", Dim.RATIO, "feature", "med_efficiency_ratio", "中盘 Kaufman 效率比"),
        _t("med_vol", Dim.RETURN, "feature", "med_vol", "中盘收益波动率"),
        # --- 长盘 ---
        _t("long_ret", Dim.RETURN, "feature", "long_cum_ret", "长盘累计收益"),
        _t("long_slope", Dim.RATIO, "feature", "long_trend_slope", "长盘归一化趋势斜率"),
        _t("drawdown", Dim.RATIO, "feature", "long_drawdown", "价格相对历史峰值回撤（<=0）"),
        _t("vol_regime", Dim.RATIO, "feature", "long_vol_regime", "波动率体制（中/长波动比 - 1）"),
        # --- 傅里叶频域 ---
        _t("fft_low", Dim.RATIO, "feature", "fft_low_energy_ratio", "低频能量占比"),
        _t("fft_mid", Dim.RATIO, "feature", "fft_mid_energy_ratio", "中频能量占比"),
        _t("fft_high", Dim.RATIO, "feature", "fft_high_energy_ratio", "高频能量占比"),
        _t("fft_entropy", Dim.RATIO, "feature", "fft_spectral_entropy", "归一化频谱熵"),
        _t("fft_centroid", Dim.FREQ, "feature", "fft_spectral_centroid", "谱质心（归一化频率）"),
        # --- 小波 ---
        _t("wav_approx", Dim.RATIO, "feature", "wav_approx_energy_ratio", "小波近似分量能量占比"),
        _t("wav_mid", Dim.RATIO, "feature", "wav_detail_mid_ratio", "小波中频细节能量占比"),
        _t("wav_high", Dim.RATIO, "feature", "wav_detail_high_ratio", "小波高频细节能量占比"),
        # --- Hilbert / 冲击波 ---
        _t("hilbert_env", Dim.RATIO, "feature", "hilbert_envelope_z", "Hilbert 包络 z-score"),
        _t("inst_freq", Dim.FREQ, "feature", "hilbert_inst_freq", "Hilbert 瞬时频率"),
        _t("spectral_flux", Dim.RATIO, "feature", "spectral_flux_shock", "频谱通量"),
        _t("shockwave", Dim.RATIO, "feature", "shockwave_intensity", "有符号冲击波强度 [-1,1]"),
        # --- 派生：仅允许在 sizing 中引用 ---
        _t("alpha", Dim.RATIO, "derived", "alpha", "alpha_expr 的计算结果（仅 sizing 可用）"),
    ]
)


@dataclass(frozen=True, slots=True)
class RiskSymbolSpec:
    """硬不变量中可引用的风险符号（静态可判定，交由 Z3 验证与 Shield 执行）。"""

    name: str
    dim: Dim
    default: float | bool | None
    permissive: str  # "max": 越大越宽松；"min": 越小越宽松；"true": 为真更宽松
    description: str


RISK_SYMBOLS: dict[str, RiskSymbolSpec] = {
    s.name: s
    for s in (
        RiskSymbolSpec("allow_short", Dim.BOOL, False, "true", "是否允许做空"),
        RiskSymbolSpec("max_leverage", Dim.SCALAR, 1.0, "max", "总杠杆上限（|w| 之和）"),
        RiskSymbolSpec("max_position", Dim.SCALAR, 1.0, "max", "单标的目标权重上限"),
        RiskSymbolSpec("min_position", Dim.SCALAR, None, "min", "单标的目标权重下限（缺省由多空权限推导）"),
        RiskSymbolSpec("max_turnover", Dim.SCALAR, 1.0, "max", "单步换手上限 |w_t - w_{t-1}|"),
        RiskSymbolSpec("max_drawdown", Dim.SCALAR, 0.25, "max", "回撤熔断阈值（正数比例）"),
        RiskSymbolSpec("shock_threshold", Dim.SCALAR, 0.85, "max", "冲击波熔断阈值 |shockwave|"),
        RiskSymbolSpec("shock_scale", Dim.SCALAR, 0.5, "max", "冲击波熔断后仓位缩放系数"),
        RiskSymbolSpec("drawdown_scale", Dim.SCALAR, 0.0, "max", "回撤熔断后仓位缩放系数"),
    )
}


class OpClass(str, Enum):
    """算子类别，决定因果证明规则与类型规则。"""

    ARITH = "arith"
    ELEMENTWISE = "elementwise"
    COMPARE = "compare"
    LOGIC = "logic"
    CONTROL = "control"
    WINDOW = "window"  # 有限因果窗口 [t-n+1, t]
    RECURSIVE = "recursive"  # 因果递归（EMA，无限记忆但只看过去）
    DELAY = "delay"  # 时间平移到过去 t-k
    FUTURE = "future"  # 引用未来（仅用于负面测试，任何证明必失败）


@dataclass(frozen=True, slots=True)
class OperatorSpec:
    """算子签名。``static_args`` 列出必须为编译期静态整数的参数下标（窗口长度/滞后步数）。"""

    name: str
    arity: int
    op_class: OpClass
    static_args: tuple[int, ...] = ()
    min_static: int = 1
    infix: str | None = None
    description: str = ""


OPERATORS: dict[str, OperatorSpec] = {
    s.name: s
    for s in (
        # 算术
        OperatorSpec("add", 2, OpClass.ARITH, infix="+", description="加法"),
        OperatorSpec("sub", 2, OpClass.ARITH, infix="-", description="减法"),
        OperatorSpec("mul", 2, OpClass.ARITH, infix="*", description="乘法"),
        OperatorSpec("div", 2, OpClass.ARITH, infix="/", description="安全除法（分母≈0 时取 0）"),
        OperatorSpec("neg", 1, OpClass.ARITH, description="取负"),
        # 逐点函数
        OperatorSpec("abs", 1, OpClass.ELEMENTWISE, description="绝对值"),
        OperatorSpec("tanh", 1, OpClass.ELEMENTWISE, description="双曲正切（要求无量纲）"),
        OperatorSpec("sign", 1, OpClass.ELEMENTWISE, description="符号函数（要求无量纲）"),
        OperatorSpec("clip", 3, OpClass.ELEMENTWISE, description="截断 clip(x, lo, hi)"),
        OperatorSpec("max", 2, OpClass.ELEMENTWISE, description="逐点最大"),
        OperatorSpec("min", 2, OpClass.ELEMENTWISE, description="逐点最小"),
        # 比较
        OperatorSpec("lt", 2, OpClass.COMPARE, infix="<"),
        OperatorSpec("le", 2, OpClass.COMPARE, infix="<="),
        OperatorSpec("gt", 2, OpClass.COMPARE, infix=">"),
        OperatorSpec("ge", 2, OpClass.COMPARE, infix=">="),
        OperatorSpec("eq", 2, OpClass.COMPARE, infix="=="),
        OperatorSpec("ne", 2, OpClass.COMPARE, infix="!="),
        # 逻辑
        OperatorSpec("and", 2, OpClass.LOGIC, infix="and"),
        OperatorSpec("or", 2, OpClass.LOGIC, infix="or"),
        OperatorSpec("not", 1, OpClass.LOGIC),
        OperatorSpec("implies", 2, OpClass.LOGIC, infix="=>"),
        # 控制流
        OperatorSpec("if_else", 3, OpClass.CONTROL, description="if_else(cond, a, b)"),
        # 因果窗口算子
        OperatorSpec("ts_mean", 2, OpClass.WINDOW, (1,), 1, description="滑窗均值"),
        OperatorSpec("ts_std", 2, OpClass.WINDOW, (1,), 1, description="滑窗标准差"),
        OperatorSpec("ts_zscore", 2, OpClass.WINDOW, (1,), 1, description="滑窗 z-score"),
        OperatorSpec("ts_min", 2, OpClass.WINDOW, (1,), 1, description="滑窗最小"),
        OperatorSpec("ts_max", 2, OpClass.WINDOW, (1,), 1, description="滑窗最大"),
        OperatorSpec("ts_sum", 2, OpClass.WINDOW, (1,), 1, description="滑窗求和"),
        OperatorSpec("ema", 2, OpClass.RECURSIVE, (1,), 1, description="指数移动平均（span=n）"),
        OperatorSpec("ts_delay", 2, OpClass.DELAY, (1,), 0, description="滞后 k 步 x[t-k]"),
        OperatorSpec("ts_delta", 2, OpClass.DELAY, (1,), 1, description="差分 x[t]-x[t-k]"),
        OperatorSpec("ts_return", 2, OpClass.DELAY, (1,), 1, description="区间收益 x[t]/x[t-k]-1"),
        # 未来算子：语法上允许，用于演示因果证明的拒绝能力
        OperatorSpec("ts_lead", 2, OpClass.FUTURE, (1,), 0, description="x[t+k]（违反因果，必被拒绝）"),
    )
}

TEMPORAL_CLASSES = frozenset({OpClass.WINDOW, OpClass.RECURSIVE, OpClass.DELAY, OpClass.FUTURE})
SIZING_KEYS: tuple[str, ...] = ("target", "scale", "deadband", "smoothing")
#: 静态整数表达式允许使用的算子（窗口长度 / 滞后步数）
STATIC_INT_OPS = frozenset({"add", "sub", "mul", "neg", "max", "min", "abs"})

_RESERVED = set(TERMINALS) | set(RISK_SYMBOLS) | set(OPERATORS)
assert not (set(TERMINALS) & set(OPERATORS)), "终端名与算子名冲突"
assert not (set(TERMINALS) & set(RISK_SYMBOLS)), "终端名与风险符号冲突"


def is_reserved_name(name: str) -> bool:
    """参数名不得与内置终端 / 风险符号 / 算子重名。"""
    return name in _RESERVED


# ---------------------------------------------------------------------------
# 策略规约
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ParamDecl:
    """策略参数声明：``name: ptype = default in [lower, upper];``"""

    name: str
    ptype: str  # "int" | "float" | "bool"
    default: float | int | bool
    lower: float | None = None
    upper: float | None = None

    @property
    def dim(self) -> Dim:
        return Dim.BOOL if self.ptype == "bool" else Dim.SCALAR

    @property
    def has_range(self) -> bool:
        return self.lower is not None and self.upper is not None


class InvariantTier(str, Enum):
    """不变量档位：Hard（Z3 证明 + Shield 强制）、Soft（运行时监控 / 惩罚）、Hint（仅作为先验提示）。"""

    HARD = "hard"
    SOFT = "soft"
    HINT = "hint"


@dataclass(frozen=True, slots=True)
class Precondition:
    label: str
    expr: Expr


@dataclass(frozen=True, slots=True)
class Invariant:
    tier: InvariantTier
    label: str
    expr: Expr | None = None
    text: str | None = None


@dataclass(frozen=True, slots=True)
class SizingRule:
    key: str
    expr: Expr


@dataclass(frozen=True, slots=True)
class StrategySpec:
    """一份完整的形式化策略规约（解析器输出、验证器 / 编译器 / 编码器的统一输入）。"""

    name: str
    alpha: Expr
    parameters: tuple[ParamDecl, ...] = ()
    preconditions: tuple[Precondition, ...] = ()
    invariants: tuple[Invariant, ...] = ()
    sizing: tuple[SizingRule, ...] = ()
    source: str | None = field(default=None, compare=False, repr=False)

    def param_map(self) -> dict[str, ParamDecl]:
        return {p.name: p for p in self.parameters}

    def param_defaults(self) -> dict[str, float | int | bool]:
        return {p.name: p.default for p in self.parameters}

    def invariants_of(self, tier: InvariantTier) -> tuple[Invariant, ...]:
        return tuple(inv for inv in self.invariants if inv.tier is tier)

    @property
    def hard_invariants(self) -> tuple[Invariant, ...]:
        return self.invariants_of(InvariantTier.HARD)

    @property
    def soft_invariants(self) -> tuple[Invariant, ...]:
        return self.invariants_of(InvariantTier.SOFT)

    @property
    def hints(self) -> tuple[Invariant, ...]:
        return self.invariants_of(InvariantTier.HINT)

    def sizing_map(self) -> dict[str, Expr]:
        return {r.key: r.expr for r in self.sizing}

    def target_expr(self) -> Expr:
        """仓位目标表达式；缺省为 ``clip(alpha, -1, 1)``。"""
        default = Expr.op("clip", Expr.terminal("alpha"), Expr.const(-1.0), Expr.const(1.0))
        return self.sizing_map().get("target", default)

    def referenced_terminals(self) -> frozenset[str]:
        exprs: list[Expr] = [self.alpha, self.target_expr()]
        exprs += [p.expr for p in self.preconditions]
        exprs += [i.expr for i in self.invariants if i.expr is not None and i.tier is not InvariantTier.HARD]
        names: set[str] = set()
        for e in exprs:
            names |= e.symbols(NodeKind.TERMINAL)
        names.discard("alpha")
        return frozenset(names)


# ---------------------------------------------------------------------------
# 静态求值（窗口长度、参数、常量折叠）
# ---------------------------------------------------------------------------


def is_static(expr: Expr) -> bool:
    """表达式是否只由常量、参数与纯算术/逻辑构成（与时间无关）。"""
    for node in expr.walk():
        if node.kind in (NodeKind.TERMINAL, NodeKind.RISK, NodeKind.SYMBOL):
            return False
        if node.kind is NodeKind.OP and OPERATORS[node.name].op_class in TEMPORAL_CLASSES:
            return False
    return True


def static_eval(expr: Expr, params: Mapping[str, float | int | bool]) -> float | bool:
    """在给定参数取值下对静态表达式求值；遇到时间相关节点抛出 :class:`StrategyError`。"""
    k = expr.kind
    if k is NodeKind.CONST:
        return float(expr.value)  # type: ignore[arg-type]
    if k is NodeKind.BOOL:
        return bool(expr.value)
    if k is NodeKind.PARAM:
        if expr.name not in params:
            raise StrategyError(f"参数 {expr.name} 未赋值")
        return params[expr.name]
    if k is not NodeKind.OP:
        raise StrategyError(f"节点 {expr.name} 不是静态表达式")
    a = [static_eval(c, params) for c in expr.children]
    n = expr.name
    table = {
        "add": lambda: a[0] + a[1],
        "sub": lambda: a[0] - a[1],
        "mul": lambda: a[0] * a[1],
        "div": lambda: 0.0 if abs(a[1]) < 1e-12 else a[0] / a[1],
        "neg": lambda: -a[0],
        "abs": lambda: abs(a[0]),
        "tanh": lambda: math.tanh(a[0]),
        "sign": lambda: float((a[0] > 0) - (a[0] < 0)),
        "clip": lambda: min(max(a[0], a[1]), a[2]),
        "max": lambda: max(a[0], a[1]),
        "min": lambda: min(a[0], a[1]),
        "lt": lambda: a[0] < a[1],
        "le": lambda: a[0] <= a[1],
        "gt": lambda: a[0] > a[1],
        "ge": lambda: a[0] >= a[1],
        "eq": lambda: a[0] == a[1],
        "ne": lambda: a[0] != a[1],
        "and": lambda: bool(a[0]) and bool(a[1]),
        "or": lambda: bool(a[0]) or bool(a[1]),
        "not": lambda: not bool(a[0]),
        "implies": lambda: (not bool(a[0])) or bool(a[1]),
        "if_else": lambda: a[1] if a[0] else a[2],
    }
    if n not in table:
        raise StrategyError(f"算子 {n} 无法静态求值")
    return table[n]()


def static_int(expr: Expr, params: Mapping[str, float | int | bool]) -> int:
    """求值窗口 / 滞后参数并检查其为整数。"""
    v = static_eval(expr, params)
    if isinstance(v, bool) or float(v) != math.floor(float(v)):
        raise StrategyError(f"窗口/滞后参数必须为整数，得到 {v!r}")
    return int(v)


# ---------------------------------------------------------------------------
# 量纲类型推断
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TypedExpr:
    """带量纲标注的 AST（与 :class:`Expr` 同构）。"""

    expr: Expr
    dim: Dim
    children: tuple["TypedExpr", ...] = ()

    def walk(self) -> Iterator["TypedExpr"]:
        yield self
        for c in self.children:
            yield from c.walk()


@dataclass(frozen=True, slots=True)
class TypeContext:
    """类型检查上下文：控制哪些符号在当前子句中可见。"""

    params: Mapping[str, ParamDecl] = field(default_factory=dict)
    allow_terminals: bool = True
    allow_risk: bool = False
    allow_alpha: bool = False
    clause: str = "expr"


def _unify_additive(a: Dim, b: Dim, opname: str, path: str) -> Dim:
    """加减 / 比较 / clip / max / min 的量纲统一规则。"""
    if Dim.BOOL in (a, b):
        raise DimensionError(f"布尔值不能参与数值运算 {opname}", path)
    if a == b:
        return a
    if a is Dim.SCALAR:
        return b
    if b is Dim.SCALAR:
        return a
    if a in DIMENSIONLESS and b in DIMENSIONLESS:
        return Dim.RATIO
    raise DimensionError(f"量纲不一致：不能对 {a.value} 与 {b.value} 执行 {opname}", path)


def _mul_dim(a: Dim, b: Dim, path: str) -> Dim:
    if Dim.BOOL in (a, b):
        raise DimensionError("布尔值不能参与乘法", path)
    if a is Dim.SCALAR:
        return b
    if b is Dim.SCALAR:
        return a
    if a is Dim.RATIO:
        return b
    if b is Dim.RATIO:
        return a
    if a in DIMENSIONLESS and b in DIMENSIONLESS:
        return Dim.RATIO
    if a in DIMENSIONLESS:
        return b
    if b in DIMENSIONLESS:
        return a
    raise DimensionError(f"量纲乘积 {a.value} × {b.value} 不在类型系统中", path)


def _div_dim(a: Dim, b: Dim, path: str) -> Dim:
    if Dim.BOOL in (a, b):
        raise DimensionError("布尔值不能参与除法", path)
    if b is Dim.SCALAR:
        return a
    if a == b:
        return Dim.RATIO
    if b is Dim.RATIO:
        return a
    if a in DIMENSIONLESS and b in DIMENSIONLESS:
        return Dim.RATIO
    if b in DIMENSIONLESS:
        return a
    raise DimensionError(f"量纲商 {a.value} / {b.value} 不在类型系统中", path)


def _require(cond: bool, msg: str, path: str) -> None:
    if not cond:
        raise DimensionError(msg, path)


def is_static_int_expr(expr: Expr, params: Mapping[str, ParamDecl]) -> bool:
    """窗口参数合法形式：整数常量、int 参数及其纯算术组合。"""
    k = expr.kind
    if k is NodeKind.CONST:
        return float(expr.value) == math.floor(float(expr.value))  # type: ignore[arg-type]
    if k is NodeKind.PARAM:
        decl = params.get(expr.name)
        return decl is not None and decl.ptype == "int"
    if k is NodeKind.OP and expr.name in STATIC_INT_OPS:
        return all(is_static_int_expr(c, params) for c in expr.children)
    return False


def typecheck_expr(expr: Expr, ctx: TypeContext, path: str = "") -> TypedExpr:
    """静态量纲推断：返回带量纲标注的树，量纲不一致时抛出 :class:`DimensionError`。"""
    path = path or ctx.clause
    k = expr.kind
    if k is NodeKind.CONST:
        return TypedExpr(expr, Dim.SCALAR)
    if k is NodeKind.BOOL:
        return TypedExpr(expr, Dim.BOOL)
    if k is NodeKind.PARAM:
        decl = ctx.params.get(expr.name)
        _require(decl is not None, f"未声明的参数 {expr.name}", path)
        return TypedExpr(expr, decl.dim)  # type: ignore[union-attr]
    if k is NodeKind.RISK:
        _require(expr.name in RISK_SYMBOLS, f"未知风险符号 {expr.name}", path)
        _require(ctx.allow_risk, f"风险符号 {expr.name} 只能出现在 invariants 中", path)
        return TypedExpr(expr, RISK_SYMBOLS[expr.name].dim)
    if k is NodeKind.TERMINAL:
        spec = TERMINALS.get(expr.name)
        _require(spec is not None, f"未知终端变量 {expr.name}", path)
        if expr.name == "alpha":
            _require(ctx.allow_alpha, "终端 alpha 只能在 sizing 中引用", path)
        else:
            _require(
                ctx.allow_terminals,
                f"{ctx.clause} 中不允许引用行情终端 {expr.name}（硬不变量必须静态可判定）",
                path,
            )
        return TypedExpr(expr, spec.dim)  # type: ignore[union-attr]
    if k is NodeKind.SYMBOL:
        raise DimensionError(f"未解析的标识符 {expr.name}", path)

    spec = OPERATORS.get(expr.name)
    _require(spec is not None, f"未知算子 {expr.name}", path)
    assert spec is not None
    _require(len(expr.children) == spec.arity, f"算子 {expr.name} 需要 {spec.arity} 个参数", path)
    kids = tuple(
        typecheck_expr(c, ctx, f"{path}/{expr.name}[{i}]") for i, c in enumerate(expr.children)
    )
    d = [c.dim for c in kids]
    n = expr.name
    p = f"{path}/{n}"

    if n in ("add", "sub"):
        out = _unify_additive(d[0], d[1], n, p)
    elif n == "mul":
        out = _mul_dim(d[0], d[1], p)
    elif n == "div":
        out = _div_dim(d[0], d[1], p)
    elif n in ("neg", "abs"):
        _require(d[0] in NUMERIC_DIMS, f"{n} 需要数值参数", p)
        out = d[0]
    elif n in ("tanh", "sign"):
        _require(d[0] in DIMENSIONLESS, f"{n} 的参数必须无量纲，得到 {d[0].value}", p)
        out = Dim.RATIO
    elif n == "clip":
        out = _unify_additive(_unify_additive(d[0], d[1], n, p), d[2], n, p)
    elif n in ("max", "min"):
        out = _unify_additive(d[0], d[1], n, p)
    elif n in ("lt", "le", "gt", "ge"):
        _unify_additive(d[0], d[1], n, p)
        out = Dim.BOOL
    elif n in ("eq", "ne"):
        if d[0] is Dim.BOOL or d[1] is Dim.BOOL:
            _require(d[0] is d[1], "布尔值只能与布尔值比较相等", p)
        else:
            _unify_additive(d[0], d[1], n, p)
        out = Dim.BOOL
    elif n in ("and", "or", "implies", "not"):
        _require(all(x is Dim.BOOL for x in d), f"逻辑算子 {n} 需要布尔参数", p)
        out = Dim.BOOL
    elif n == "if_else":
        _require(d[0] is Dim.BOOL, "if_else 的条件必须为布尔", p)
        if d[1] is Dim.BOOL or d[2] is Dim.BOOL:
            _require(d[1] is d[2], "if_else 两个分支类型必须一致", p)
            out = Dim.BOOL
        else:
            out = _unify_additive(d[1], d[2], n, p)
    elif spec.op_class in TEMPORAL_CLASSES:
        _require(d[0] in NUMERIC_DIMS, f"{n} 的序列参数必须为数值", p)
        for idx in spec.static_args:
            _require(
                is_static_int_expr(expr.children[idx], ctx.params),
                f"{n} 的第 {idx + 1} 个参数必须是编译期静态整数（整数常量或 int 参数）",
                p,
            )
        if n == "ts_zscore":
            out = Dim.RATIO
        elif n == "ts_return":
            _require(d[0] in (Dim.PRICE, Dim.VOLUME), "ts_return 只能作用于 PRICE / VOLUME", p)
            out = Dim.RETURN
        else:
            out = d[0]
    else:  # pragma: no cover - 注册表与类型规则需同步维护
        raise DimensionError(f"算子 {n} 缺少类型规则", p)
    return TypedExpr(expr, out, kids)


@dataclass(frozen=True, slots=True)
class SpecTypeReport:
    """整份策略的类型检查结果。"""

    alpha: TypedExpr
    preconditions: tuple[TypedExpr, ...]
    invariants: tuple[TypedExpr | None, ...]
    sizing: Mapping[str, TypedExpr]


def typecheck_spec(spec: StrategySpec) -> SpecTypeReport:
    """对整份策略执行量纲检查，失败抛出 :class:`DimensionError`。

    规则：
    - ``alpha_expr`` 必须无量纲（RETURN / RATIO / SCALAR）；
    - ``preconditions`` 必须为 BOOL；
    - ``hard`` 不变量只能引用风险符号 / 参数 / 常量且为 BOOL（静态可判定，交由 Z3）；
    - ``soft`` / ``hint`` 可引用行情终端与风险符号，须为 BOOL；
    - ``sizing.target`` 无量纲；``scale / deadband / smoothing`` 必须是静态标量。
    """
    params = spec.param_map()
    alpha_ctx = TypeContext(params, clause="alpha_expr")
    alpha = typecheck_expr(spec.alpha, alpha_ctx)
    if alpha.dim not in DIMENSIONLESS:
        raise DimensionError(f"alpha_expr 必须无量纲（RETURN/RATIO/SCALAR），得到 {alpha.dim.value}", "alpha_expr")

    pres = []
    for i, pre in enumerate(spec.preconditions):
        clause = f"preconditions[{i}]:{pre.label}"
        t = typecheck_expr(pre.expr, TypeContext(params, clause=clause))
        _require(t.dim is Dim.BOOL, "前置条件必须为布尔表达式", clause)
        pres.append(t)

    invs: list[TypedExpr | None] = []
    for i, inv in enumerate(spec.invariants):
        clause = f"invariants[{i}]:{inv.tier.value}:{inv.label}"
        if inv.expr is None:
            invs.append(None)
            continue
        ctx = TypeContext(
            params,
            allow_terminals=inv.tier is not InvariantTier.HARD,
            allow_risk=True,
            clause=clause,
        )
        t = typecheck_expr(inv.expr, ctx)
        _require(t.dim is Dim.BOOL, "不变量必须为布尔表达式", clause)
        invs.append(t)

    sizing: dict[str, TypedExpr] = {}
    for rule in spec.sizing:
        clause = f"sizing.{rule.key}"
        _require(rule.key in SIZING_KEYS, f"未知 sizing 键 {rule.key}，可选 {SIZING_KEYS}", clause)
        if rule.key == "target":
            t = typecheck_expr(rule.expr, TypeContext(params, allow_alpha=True, clause=clause))
            _require(t.dim in DIMENSIONLESS, "sizing.target 必须无量纲", clause)
        else:
            t = typecheck_expr(rule.expr, TypeContext(params, allow_terminals=False, clause=clause))
            _require(t.dim is Dim.SCALAR and is_static(rule.expr), f"sizing.{rule.key} 必须是静态标量", clause)
        sizing[rule.key] = t
    return SpecTypeReport(alpha, tuple(pres), tuple(invs), sizing)


def infer_dim(expr: Expr, params: Mapping[str, ParamDecl] | None = None, **ctx_kwargs: object) -> Dim:
    """便捷函数：推断单个表达式的量纲。"""
    ctx = TypeContext(params or {}, **ctx_kwargs)  # type: ignore[arg-type]
    return typecheck_expr(expr, ctx).dim


# ---------------------------------------------------------------------------
# 中缀格式化（可被 grammar 重新解析，实现 parse ∘ format = id）
# ---------------------------------------------------------------------------


def _fmt_num(v: float) -> str:
    s = repr(float(v))
    if s in ("inf", "-inf", "nan"):
        raise StrategyError(f"无法格式化非有限常量 {v}")
    return f"({s})" if v < 0 else s


def format_expr(expr: Expr) -> str:
    """将 AST 格式化为 DSL 中缀文本（二元算子全括号化，保证可逆）。"""
    k = expr.kind
    if k is NodeKind.CONST:
        return _fmt_num(float(expr.value))  # type: ignore[arg-type]
    if k is NodeKind.BOOL:
        return "true" if expr.value else "false"
    if k is not NodeKind.OP:
        return expr.name
    spec = OPERATORS[expr.name]
    args = [format_expr(c) for c in expr.children]
    if spec.infix is not None and spec.arity == 2:
        return f"({args[0]} {spec.infix} {args[1]})"
    if expr.name == "neg":
        return f"(-{args[0]})"
    if expr.name == "not":
        return f"(not {args[0]})"
    return f"{expr.name}({', '.join(args)})"


def _fmt_literal(v: float | int | bool, ptype: str) -> str:
    if ptype == "bool":
        return "true" if v else "false"
    if ptype == "int":
        return str(int(v))
    return repr(float(v))


def format_strategy(spec: StrategySpec) -> str:
    """将 :class:`StrategySpec` 还原为 DSL 文本。"""
    lines = [f"strategy {spec.name} {{"]
    if spec.parameters:
        lines.append("  parameters {")
        for p in spec.parameters:
            rng = ""
            if p.has_range:
                rng = f" in [{_fmt_literal(p.lower, p.ptype)}, {_fmt_literal(p.upper, p.ptype)}]"  # type: ignore[arg-type]
            lines.append(f"    {p.name} : {p.ptype} := {_fmt_literal(p.default, p.ptype)}{rng};")
        lines.append("  }")
    if spec.preconditions:
        lines.append("  preconditions {")
        for pre in spec.preconditions:
            lines.append(f"    require {pre.label} : {format_expr(pre.expr)};")
        lines.append("  }")
    lines.append(f"  alpha_expr := {format_expr(spec.alpha)};")
    if spec.invariants:
        lines.append("  invariants {")
        for inv in spec.invariants:
            body = format_expr(inv.expr) if inv.expr is not None else '"' + (inv.text or "").replace('"', '\\"') + '"'
            lines.append(f"    {inv.tier.value} {inv.label} : {body};")
        lines.append("  }")
    if spec.sizing:
        lines.append("  sizing {")
        for r in spec.sizing:
            lines.append(f"    {r.key} := {format_expr(r.expr)};")
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# 波兰前缀序列化
# ---------------------------------------------------------------------------


def node_token(expr: Expr) -> str:
    """单个节点的前缀记号：算子/终端/风险符号用原名，参数 ``$name``，常量 ``#value``。"""
    k = expr.kind
    if k is NodeKind.CONST:
        return f"#{float(expr.value)!r}"  # type: ignore[arg-type]
    if k is NodeKind.BOOL:
        return "true" if expr.value else "false"
    if k is NodeKind.PARAM:
        return f"${expr.name}"
    if k is NodeKind.SYMBOL:
        raise StrategyError(f"未解析的标识符 {expr.name} 无法序列化")
    return expr.name


def to_prefix(expr: Expr) -> list[str]:
    """波兰前缀（Polish Prefix）序列化：算子在前、操作数在后，元数由注册表确定，无需括号。"""
    return [node_token(n) for n in expr.walk()]


def from_prefix(tokens: Sequence[str]) -> Expr:
    """从波兰前缀记号序列还原 AST（:func:`to_prefix` 的逆）。"""
    pos = 0

    def parse() -> Expr:
        nonlocal pos
        if pos >= len(tokens):
            raise StrategyError("前缀序列意外结束")
        tok = tokens[pos]
        pos += 1
        if tok.startswith("#"):
            return Expr.const(float(tok[1:]))
        if tok.startswith("$"):
            return Expr.param(tok[1:])
        if tok in ("true", "false"):
            return Expr.boolean(tok == "true")
        if tok in OPERATORS:
            return Expr.op(tok, *(parse() for _ in range(OPERATORS[tok].arity)))
        if tok in TERMINALS:
            return Expr.terminal(tok)
        if tok in RISK_SYMBOLS:
            return Expr.risk(tok)
        raise StrategyError(f"未知前缀记号 {tok!r}")

    out = parse()
    if pos != len(tokens):
        raise StrategyError(f"前缀序列存在多余记号: {list(tokens[pos:])}")
    return out


# ---------------------------------------------------------------------------
# 结构化编码（供神经网络使用）
# ---------------------------------------------------------------------------


class Role(IntEnum):
    """记号所在子句的语义角色。"""

    PAD = 0
    SPECIAL = 1
    PARAM_DECL = 2
    PRECONDITION = 3
    ALPHA = 4
    HARD = 5
    SOFT = 6
    HINT = 7
    SIZING = 8


class NodeType(IntEnum):
    """记号的句法类别。"""

    PAD = 0
    SPECIAL = 1
    SECTION = 2
    OP = 3
    TERMINAL = 4
    PARAM = 5
    CONST = 6
    BOOL = 7
    RISK = 8
    KEY = 9


#: 量纲编号：0 表示无量纲标注（特殊记号 / padding）
DIM_IDS: dict[Dim | None, int] = {None: 0, **{d: i + 1 for i, d in enumerate(Dim)}}

PAD_TOKEN, CLS_TOKEN, SEP_TOKEN, EOS_TOKEN, UNK_TOKEN = "<pad>", "<cls>", "<sep>", "<eos>", "<unk>"
NUM_TOKEN, TRUE_TOKEN, FALSE_TOKEN, HINT_TOKEN = "<num>", "<true>", "<false>", "<hint>"
SPECIAL_TOKENS: tuple[str, ...] = (
    PAD_TOKEN, CLS_TOKEN, SEP_TOKEN, EOS_TOKEN, UNK_TOKEN, NUM_TOKEN, TRUE_TOKEN, FALSE_TOKEN, HINT_TOKEN,
)
SECTION_TOKENS: dict[Role, str] = {
    Role.PARAM_DECL: "[PARAMS]",
    Role.PRECONDITION: "[PRE]",
    Role.ALPHA: "[ALPHA]",
    Role.HARD: "[HARD]",
    Role.SOFT: "[SOFT]",
    Role.HINT: "[HINT]",
    Role.SIZING: "[SIZING]",
}
MAX_PARAM_SLOTS = 16
PARAM_SLOT_TOKENS: tuple[str, ...] = tuple(f"<p{i}>" for i in range(MAX_PARAM_SLOTS))


@dataclass(frozen=True, slots=True)
class StrategyVocab:
    """确定性词表：特殊记号 + 子句标记 + 算子 + 终端 + 风险符号 + sizing 键 + 参数槽位。"""

    tokens: tuple[str, ...]

    @staticmethod
    def build() -> "StrategyVocab":
        toks: list[str] = list(SPECIAL_TOKENS)
        toks += list(SECTION_TOKENS.values())
        toks += sorted(OPERATORS)
        toks += sorted(TERMINALS)
        toks += sorted(RISK_SYMBOLS)
        toks += [f"sizing:{k}" for k in SIZING_KEYS]
        toks += list(PARAM_SLOT_TOKENS)
        assert len(set(toks)) == len(toks), "词表存在重复记号"
        return StrategyVocab(tuple(toks))

    @property
    def size(self) -> int:
        return len(self.tokens)

    def index(self) -> dict[str, int]:
        return _VOCAB_INDEX_CACHE.setdefault(self.tokens, {t: i for i, t in enumerate(self.tokens)})

    def id(self, token: str) -> int:
        idx = self.index()
        return idx.get(token, idx[UNK_TOKEN])

    @property
    def pad_id(self) -> int:
        return self.id(PAD_TOKEN)


_VOCAB_INDEX_CACHE: dict[tuple[str, ...], dict[str, int]] = {}
DEFAULT_VOCAB = StrategyVocab.build()


@dataclass(slots=True)
class StrategyEncoding:
    """对齐的结构化序列编码（所有列表长度一致）。

    - ``tokens``          : 人类可读记号（常量保留 ``#value``、参数保留 ``$name``）
    - ``token_ids``       : 词表编号（常量映射到 ``<num>``，参数映射到 ``<pk>`` 槽位）
    - ``node_depths``     : 节点深度（子句标记为 0，子句根为 1）
    - ``sibling_indices`` : 节点在父节点中的子序号（子句根 = 子句序号）
    - ``role_tags``       : 子句语义角色（:class:`Role`）
    - ``node_types``      : 句法类别（:class:`NodeType`）
    - ``dim_ids``         : 量纲编号（:data:`DIM_IDS`）
    - ``values``          : 数值通道（常量值 / 参数默认值 / 布尔 0-1）
    - ``parent_indices``  : 父节点在序列中的绝对位置（无父节点为 -1）
    """

    tokens: list[str] = field(default_factory=list)
    token_ids: list[int] = field(default_factory=list)
    node_depths: list[int] = field(default_factory=list)
    sibling_indices: list[int] = field(default_factory=list)
    role_tags: list[int] = field(default_factory=list)
    node_types: list[int] = field(default_factory=list)
    dim_ids: list[int] = field(default_factory=list)
    values: list[float] = field(default_factory=list)
    parent_indices: list[int] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.token_ids)

    def append(
        self,
        token: str,
        token_id: int,
        depth: int,
        sibling: int,
        role: Role,
        node_type: NodeType,
        dim: Dim | None,
        value: float,
        parent: int,
    ) -> int:
        self.tokens.append(token)
        self.token_ids.append(token_id)
        self.node_depths.append(depth)
        self.sibling_indices.append(sibling)
        self.role_tags.append(int(role))
        self.node_types.append(int(node_type))
        self.dim_ids.append(DIM_IDS[dim])
        self.values.append(float(value))
        self.parent_indices.append(parent)
        return len(self.token_ids) - 1

    def truncate(self, max_len: int) -> "StrategyEncoding":
        if len(self) <= max_len:
            return self
        out = StrategyEncoding()
        for name in self.__slots__:  # type: ignore[attr-defined]
            setattr(out, name, list(getattr(self, name))[:max_len])
        out.parent_indices = [p if p < max_len else -1 for p in out.parent_indices]
        return out

    def as_dict(self) -> dict[str, list]:
        return {name: list(getattr(self, name)) for name in self.__slots__}  # type: ignore[attr-defined]


def _node_type_of(expr: Expr) -> NodeType:
    return {
        NodeKind.CONST: NodeType.CONST,
        NodeKind.BOOL: NodeType.BOOL,
        NodeKind.TERMINAL: NodeType.TERMINAL,
        NodeKind.PARAM: NodeType.PARAM,
        NodeKind.RISK: NodeType.RISK,
        NodeKind.OP: NodeType.OP,
    }[expr.kind]


def _encode_typed(
    enc: StrategyEncoding,
    typed: TypedExpr,
    role: Role,
    depth: int,
    sibling: int,
    parent: int,
    vocab: StrategyVocab,
    param_slots: Mapping[str, int],
    param_defaults: Mapping[str, float | int | bool],
) -> None:
    """按前序遍历把带类型子树追加进编码序列。"""
    e = typed.expr
    tok = node_token(e)
    value = 0.0
    if e.kind is NodeKind.CONST:
        tid = vocab.id(NUM_TOKEN)
        value = float(e.value)  # type: ignore[arg-type]
    elif e.kind is NodeKind.BOOL:
        tid = vocab.id(TRUE_TOKEN if e.value else FALSE_TOKEN)
        value = 1.0 if e.value else 0.0
    elif e.kind is NodeKind.PARAM:
        slot = param_slots.get(e.name, MAX_PARAM_SLOTS - 1)
        tid = vocab.id(PARAM_SLOT_TOKENS[min(slot, MAX_PARAM_SLOTS - 1)])
        value = float(param_defaults.get(e.name, 0.0))
    else:
        tid = vocab.id(e.name)
    pos = enc.append(tok, tid, depth, sibling, role, _node_type_of(e), typed.dim, value, parent)
    for i, child in enumerate(typed.children):
        _encode_typed(enc, child, role, depth + 1, i, pos, vocab, param_slots, param_defaults)


def encode_expr(
    expr: Expr,
    params: Mapping[str, ParamDecl] | None = None,
    role: Role = Role.ALPHA,
    vocab: StrategyVocab = DEFAULT_VOCAB,
    **ctx_kwargs: object,
) -> StrategyEncoding:
    """对单个表达式做结构化前缀编码（深度从 0 开始）。"""
    params = params or {}
    typed = typecheck_expr(expr, TypeContext(params, **ctx_kwargs))  # type: ignore[arg-type]
    slots = {name: i for i, name in enumerate(params)}
    defaults = {name: d.default for name, d in params.items()}
    enc = StrategyEncoding()
    _encode_typed(enc, typed, role, 0, 0, -1, vocab, slots, defaults)
    return enc


def encode_strategy(
    spec: StrategySpec,
    vocab: StrategyVocab = DEFAULT_VOCAB,
    max_len: int | None = None,
    type_report: SpecTypeReport | None = None,
) -> StrategyEncoding:
    """将整份策略编码为 ``[CLS] [PARAMS].. [PRE].. [ALPHA].. [HARD].. [SOFT].. [HINT].. [SIZING].. [EOS]``。"""
    report = type_report or typecheck_spec(spec)
    slots = {p.name: i for i, p in enumerate(spec.parameters)}
    defaults = spec.param_defaults()
    enc = StrategyEncoding()
    enc.append(CLS_TOKEN, vocab.id(CLS_TOKEN), 0, 0, Role.SPECIAL, NodeType.SPECIAL, None, 0.0, -1)

    def section(role: Role) -> int:
        tok = SECTION_TOKENS[role]
        return enc.append(tok, vocab.id(tok), 0, 0, role, NodeType.SECTION, None, 0.0, -1)

    # 参数声明：<pk>(default) -> <num>(lower), <num>(upper)
    if spec.parameters:
        sec = section(Role.PARAM_DECL)
        for i, p in enumerate(spec.parameters):
            slot_tok = PARAM_SLOT_TOKENS[min(i, MAX_PARAM_SLOTS - 1)]
            ppos = enc.append(
                f"${p.name}", vocab.id(slot_tok), 1, i, Role.PARAM_DECL, NodeType.PARAM, p.dim, float(p.default), sec
            )
            if p.has_range:
                for j, bound in enumerate((p.lower, p.upper)):
                    enc.append(
                        f"#{float(bound)!r}", vocab.id(NUM_TOKEN), 2, j, Role.PARAM_DECL,
                        NodeType.CONST, Dim.SCALAR, float(bound), ppos,  # type: ignore[arg-type]
                    )

    def clauses(role: Role, typed_list: Sequence[TypedExpr]) -> None:
        if not typed_list:
            return
        sec = section(role)
        for i, t in enumerate(typed_list):
            _encode_typed(enc, t, role, 1, i, sec, vocab, slots, defaults)

    clauses(Role.PRECONDITION, report.preconditions)
    clauses(Role.ALPHA, [report.alpha])

    for tier, role in ((InvariantTier.HARD, Role.HARD), (InvariantTier.SOFT, Role.SOFT), (InvariantTier.HINT, Role.HINT)):
        items = [t for inv, t in zip(spec.invariants, report.invariants, strict=True) if inv.tier is tier]
        if not items:
            continue
        sec = section(role)
        for i, t in enumerate(items):
            if t is None:
                enc.append(HINT_TOKEN, vocab.id(HINT_TOKEN), 1, i, role, NodeType.SPECIAL, None, 0.0, sec)
            else:
                _encode_typed(enc, t, role, 1, i, sec, vocab, slots, defaults)

    if report.sizing:
        sec = section(Role.SIZING)
        for i, key in enumerate(k for k in SIZING_KEYS if k in report.sizing):
            kpos = enc.append(
                f"sizing:{key}", vocab.id(f"sizing:{key}"), 1, i, Role.SIZING, NodeType.KEY, None, 0.0, sec
            )
            _encode_typed(enc, report.sizing[key], Role.SIZING, 2, 0, kpos, vocab, slots, defaults)

    enc.append(EOS_TOKEN, vocab.id(EOS_TOKEN), 0, 0, Role.SPECIAL, NodeType.SPECIAL, None, 0.0, -1)
    return enc.truncate(max_len) if max_len is not None else enc

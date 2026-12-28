"""Lean 4 / Mathlib 规约风格的策略 DSL 解析器（基于 ``lark`` LALR）。

DSL 示例::

    -- Lean 风格行注释；也支持 // 与 # 注释，以及 /- 块注释 -/
    strategy TrendShock {
      parameters {
        lookback : int   := 20  in [5, 60];
        entry_z  : float := 1.0 in [0.2, 3.0];
      }
      preconditions {
        require h_liquid : volume > 0;
        require h_calm   : abs(shockwave) < 0.95;
      }
      alpha_expr := tanh(ts_zscore(close, lookback) / entry_z)
                    * if_else(long_slope > 0, 1.0, 0.5);
      invariants {
        hard h_lev   : max_leverage <= 2.0;
        hard h_pos   : max_position <= 1.0;
        hard h_short : allow_short == true;
        hard          max_turnover <= 0.5;
        soft h_noise : fft_entropy < 0.95;
        hint "trend following under low spectral entropy";
      }
      sizing {
        target := clip(alpha, -1, 1);
        scale  := 1.0;
      }
    }

设计要点：

- 中缀运算 ``+ - * /``、比较、``and/or/not/=>`` 被规范化为注册表中的算子
  （``add/sub/mul/div/lt/.../implies``），与函数调用形式 ``add(a, b)`` 完全等价；
- 解析完成后进行名称解析：参数 → ``PARAM``、风险符号 → ``RISK``、内置特征 → ``TERMINAL``，
  未定义标识符、算子元数错误、参数与内置名冲突均报 :class:`StrategySyntaxError`；
- 解析结果自动执行量纲检查（:func:`~financetransform.strategy.ast_ir.typecheck_spec`）。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from lark import Lark, Token, Transformer
from lark.exceptions import UnexpectedInput, VisitError

from financetransform.strategy.ast_ir import (
    OPERATORS,
    RISK_SYMBOLS,
    TERMINALS,
    Expr,
    Invariant,
    InvariantTier,
    NodeKind,
    ParamDecl,
    Precondition,
    SizingRule,
    StrategyError,
    StrategySpec,
    is_reserved_name,
    typecheck_spec,
)


class StrategySyntaxError(StrategyError, ValueError):
    """DSL 语法 / 名称解析错误（附带行列号与上下文）。"""

    def __init__(self, message: str, line: int | None = None, column: int | None = None, context: str = "") -> None:
        self.line = line
        self.column = column
        self.context = context
        loc = f"第 {line} 行第 {column} 列: " if line is not None else ""
        super().__init__(f"{loc}{message}" + (f"\n{context}" if context else ""))


STRATEGY_GRAMMAR = r"""
start: strategy

strategy: "strategy" NAME "{" section* "}"

?section: params_block
        | pre_block
        | alpha_block
        | inv_block
        | sizing_block

// ---------------- parameters ----------------
params_block: "parameters" "{" param_decl* "}"
param_decl: NAME ":" ptype _assign literal [param_range] ";"
param_range: "in" "[" literal "," literal "]"
ptype: "int"   -> t_int
     | "float" -> t_float
     | "bool"  -> t_bool
literal: NUMBER      -> lit_num
       | "-" NUMBER  -> lit_neg
       | "true"      -> lit_true
       | "false"     -> lit_false

// ---------------- preconditions ----------------
pre_block: "preconditions" "{" precondition* "}"
precondition: "require" [NAME ":"] expr ";"

// ---------------- alpha ----------------
alpha_block: "alpha_expr" _assign expr ";"

// ---------------- invariants (Hard / Soft / Hint) ----------------
inv_block: "invariants" "{" invariant* "}"
invariant: tier [NAME ":"] inv_body ";"
tier: ("hard" | "Hard")  -> tier_hard
    | ("soft" | "Soft")  -> tier_soft
    | ("hint" | "Hint")  -> tier_hint
?inv_body: expr
         | ESCAPED_STRING -> inv_text

// ---------------- sizing ----------------
sizing_block: "sizing" "{" sizing_item* "}"
sizing_item: NAME _assign expr ";"

_assign: ":=" | "="

// ---------------- expressions ----------------
?expr: implies_expr
?implies_expr: or_expr
             | or_expr "=>" implies_expr      -> implies
?or_expr: and_expr
        | or_expr ("or" | "||") and_expr      -> or_
?and_expr: not_expr
         | and_expr ("and" | "&&") not_expr   -> and_
?not_expr: cmp_expr
         | ("not" | "!") not_expr             -> not_
?cmp_expr: sum_expr
         | sum_expr "<" sum_expr              -> lt
         | sum_expr "<=" sum_expr             -> le
         | sum_expr ">" sum_expr              -> gt
         | sum_expr ">=" sum_expr             -> ge
         | sum_expr "==" sum_expr             -> eq
         | sum_expr "!=" sum_expr             -> ne
?sum_expr: product
         | sum_expr "+" product               -> add
         | sum_expr "-" product               -> sub
?product: unary
        | product "*" unary                   -> mul
        | product "/" unary                   -> div
?unary: atom
      | "-" unary                             -> neg
      | "+" unary
?atom: NUMBER                                 -> number
     | "true"                                 -> true_lit
     | "false"                                -> false_lit
     | NAME "(" [arglist] ")"                 -> call
     | NAME                                   -> name
     | "(" expr ")"
arglist: expr ("," expr)*

%import common.CNAME -> NAME
%import common.NUMBER
%import common.ESCAPED_STRING
%import common.WS

LINE_COMMENT: /(--|\/\/|#)[^\n]*/
BLOCK_COMMENT: /\/-(.|\n)*?-\//
%ignore WS
%ignore LINE_COMMENT
%ignore BLOCK_COMMENT
"""


_BINARY = ("add", "sub", "mul", "div", "lt", "le", "gt", "ge", "eq", "ne", "implies")


class _ToIR(Transformer):
    """把 lark 解析树转换为未解析名称的 IR 片段。"""

    # ---- 字面量 / 原子 ----
    def number(self, items: list[Token]) -> Expr:
        return Expr.const(float(items[0]))

    def true_lit(self, _items: list[Any]) -> Expr:
        return Expr.boolean(True)

    def false_lit(self, _items: list[Any]) -> Expr:
        return Expr.boolean(False)

    def name(self, items: list[Token]) -> Expr:
        return Expr.symbol(str(items[0]))

    def call(self, items: list[Any]) -> Expr:
        fname = str(items[0])
        args = items[1] if len(items) > 1 and items[1] is not None else []
        spec = OPERATORS.get(fname)
        if spec is None:
            raise StrategySyntaxError(f"未知函数 / 算子 {fname}", items[0].line, items[0].column)
        if len(args) != spec.arity:
            raise StrategySyntaxError(
                f"算子 {fname} 需要 {spec.arity} 个参数，实际 {len(args)} 个", items[0].line, items[0].column
            )
        return Expr.op(fname, *args)

    def arglist(self, items: list[Expr]) -> list[Expr]:
        return list(items)

    def neg(self, items: list[Expr]) -> Expr:
        (x,) = items
        # 常量折叠：-<数字> 直接成为负常量
        if x.kind is NodeKind.CONST:
            return Expr.const(-float(x.value))  # type: ignore[arg-type]
        return Expr.op("neg", x)

    def not_(self, items: list[Expr]) -> Expr:
        return Expr.op("not", items[0])

    def and_(self, items: list[Expr]) -> Expr:
        return Expr.op("and", items[0], items[1])

    def or_(self, items: list[Expr]) -> Expr:
        return Expr.op("or", items[0], items[1])

    # ---- 参数 ----
    def t_int(self, _items: list[Any]) -> str:
        return "int"

    def t_float(self, _items: list[Any]) -> str:
        return "float"

    def t_bool(self, _items: list[Any]) -> str:
        return "bool"

    def lit_num(self, items: list[Token]) -> float:
        return float(items[0])

    def lit_neg(self, items: list[Token]) -> float:
        return -float(items[0])

    def lit_true(self, _items: list[Any]) -> bool:
        return True

    def lit_false(self, _items: list[Any]) -> bool:
        return False

    def param_range(self, items: list[Any]) -> tuple[Any, Any]:
        return items[0], items[1]

    def param_decl(self, items: list[Any]) -> ParamDecl:
        name_tok, ptype, default, rng = items
        name = str(name_tok)
        line, col = name_tok.line, name_tok.column
        if is_reserved_name(name):
            raise StrategySyntaxError(f"参数名 {name} 与内置终端/风险符号/算子冲突", line, col)

        def coerce(v: Any, what: str) -> float | int | bool:
            if ptype == "bool":
                if not isinstance(v, bool):
                    raise StrategySyntaxError(f"bool 参数 {name} 的{what}必须为 true/false", line, col)
                return v
            if isinstance(v, bool):
                raise StrategySyntaxError(f"数值参数 {name} 的{what}不能为布尔", line, col)
            if not math.isfinite(v):
                raise StrategySyntaxError(f"参数 {name} 的{what}必须有限", line, col)
            if ptype == "int":
                if float(v) != math.floor(float(v)):
                    raise StrategySyntaxError(f"int 参数 {name} 的{what}必须为整数，得到 {v}", line, col)
                return int(v)
            return float(v)

        dflt = coerce(default, "默认值")
        lower = upper = None
        if rng is not None:
            if ptype == "bool":
                raise StrategySyntaxError(f"bool 参数 {name} 不支持取值区间", line, col)
            lower = float(coerce(rng[0], "下界"))
            upper = float(coerce(rng[1], "上界"))
        return ParamDecl(name, ptype, dflt, lower, upper)

    def params_block(self, items: list[ParamDecl]) -> tuple[str, list[ParamDecl]]:
        return "parameters", list(items)

    # ---- 前置条件 ----
    def precondition(self, items: list[Any]) -> tuple[str | None, Expr]:
        label, expr = items
        return (str(label) if label is not None else None), expr

    def pre_block(self, items: list[Any]) -> tuple[str, list[Any]]:
        return "preconditions", list(items)

    # ---- alpha ----
    def alpha_block(self, items: list[Expr]) -> tuple[str, Expr]:
        return "alpha", items[-1]

    # ---- 不变量 ----
    def tier_hard(self, _items: list[Any]) -> InvariantTier:
        return InvariantTier.HARD

    def tier_soft(self, _items: list[Any]) -> InvariantTier:
        return InvariantTier.SOFT

    def tier_hint(self, _items: list[Any]) -> InvariantTier:
        return InvariantTier.HINT

    def inv_text(self, items: list[Token]) -> str:
        raw = str(items[0])
        try:
            return str(json.loads(raw))
        except ValueError:
            return raw[1:-1]

    def invariant(self, items: list[Any]) -> tuple[InvariantTier, str | None, Expr | str]:
        tier, label, body = items
        return tier, (str(label) if label is not None else None), body

    def inv_block(self, items: list[Any]) -> tuple[str, list[Any]]:
        return "invariants", list(items)

    # ---- sizing ----
    def sizing_item(self, items: list[Any]) -> tuple[str, Expr, Token]:
        return str(items[0]), items[-1], items[0]

    def sizing_block(self, items: list[Any]) -> tuple[str, list[Any]]:
        return "sizing", list(items)

    # ---- 顶层 ----
    def strategy(self, items: list[Any]) -> dict[str, Any]:
        return {"name": str(items[0]), "sections": items[1:]}

    def start(self, items: list[Any]) -> dict[str, Any]:
        return items[0]


def _make_binary(op_name: str):  # noqa: ANN202 - 工厂函数
    def handler(self: _ToIR, items: list[Expr]) -> Expr:  # noqa: ARG001
        return Expr.op(op_name, items[0], items[1])

    return handler


for _op in _BINARY:
    setattr(_ToIR, _op, _make_binary(_op))

_PARSER = Lark(
    STRATEGY_GRAMMAR,
    parser="lalr",
    start=["start", "expr"],
    maybe_placeholders=True,
    propagate_positions=True,
)


# ---------------------------------------------------------------------------
# 名称解析
# ---------------------------------------------------------------------------


def resolve_names(expr: Expr, param_names: frozenset[str] | set[str]) -> Expr:
    """把 ``SYMBOL`` 节点解析为 PARAM / RISK / TERMINAL；参数优先（但参数名不得与内置名冲突）。"""
    if expr.kind is NodeKind.SYMBOL:
        n = expr.name
        if n in param_names:
            return Expr.param(n)
        if n in RISK_SYMBOLS:
            return Expr.risk(n)
        if n in TERMINALS:
            return Expr.terminal(n)
        raise StrategySyntaxError(f"未定义的标识符 {n}")
    if not expr.children:
        return expr
    return Expr(expr.kind, expr.name, tuple(resolve_names(c, param_names) for c in expr.children), expr.value)


def _wrap_lark_error(text: str, err: Exception) -> StrategySyntaxError:
    if isinstance(err, UnexpectedInput):
        ctx = err.get_context(text) if text else ""
        return StrategySyntaxError(f"语法错误: {err.__class__.__name__}", err.line, err.column, ctx)
    return StrategySyntaxError(str(err))


def _transform(tree: Any) -> Any:
    try:
        return _ToIR().transform(tree)
    except VisitError as e:  # Transformer 内部抛出的异常被 lark 包装
        if isinstance(e.orig_exc, StrategyError):
            raise e.orig_exc from None
        raise


def _assemble(raw: dict[str, Any], source: str | None) -> StrategySpec:
    """把各个 section 组装为 :class:`StrategySpec` 并做语义校验。"""
    params: list[ParamDecl] = []
    pres_raw: list[tuple[str | None, Expr]] = []
    invs_raw: list[tuple[InvariantTier, str | None, Expr | str]] = []
    sizing_raw: list[tuple[str, Expr, Token]] = []
    alpha: Expr | None = None
    seen: set[str] = set()
    for kind, payload in raw["sections"]:
        if kind in seen and kind in ("parameters", "alpha"):
            raise StrategySyntaxError(f"section {kind} 重复定义")
        seen.add(kind)
        if kind == "parameters":
            params.extend(payload)
        elif kind == "preconditions":
            pres_raw.extend(payload)
        elif kind == "alpha":
            alpha = payload
        elif kind == "invariants":
            invs_raw.extend(payload)
        elif kind == "sizing":
            sizing_raw.extend(payload)
    if alpha is None:
        raise StrategySyntaxError(f"策略 {raw['name']} 缺少 alpha_expr")

    names = [p.name for p in params]
    if len(set(names)) != len(names):
        raise StrategySyntaxError(f"参数重复声明: {names}")
    pset = frozenset(names)

    pres = tuple(
        Precondition(label or f"pre_{i}", resolve_names(e, pset)) for i, (label, e) in enumerate(pres_raw)
    )
    invs: list[Invariant] = []
    counters = {t: 0 for t in InvariantTier}
    for tier, label, body in invs_raw:
        idx = counters[tier]
        counters[tier] += 1
        lbl = label or f"{tier.value}_{idx}"
        if isinstance(body, str):
            if tier is not InvariantTier.HINT:
                raise StrategySyntaxError(f"只有 hint 档位允许使用字符串说明（{lbl}）")
            invs.append(Invariant(tier, lbl, None, body))
        else:
            invs.append(Invariant(tier, lbl, resolve_names(body, pset)))

    sizing: list[SizingRule] = []
    seen_keys: set[str] = set()
    for key, e, tok in sizing_raw:
        if key in seen_keys:
            raise StrategySyntaxError(f"sizing 键 {key} 重复", tok.line, tok.column)
        seen_keys.add(key)
        sizing.append(SizingRule(key, resolve_names(e, pset)))

    labels = [p.label for p in pres] + [i.label for i in invs]
    dup = {x for x in labels if labels.count(x) > 1}
    if dup:
        raise StrategySyntaxError(f"子句标签重复: {sorted(dup)}")

    return StrategySpec(
        name=raw["name"],
        alpha=resolve_names(alpha, pset),
        parameters=tuple(params),
        preconditions=pres,
        invariants=tuple(invs),
        sizing=tuple(sizing),
        source=source,
    )


# ---------------------------------------------------------------------------
# 公共入口
# ---------------------------------------------------------------------------


def parse_strategy(text: str, *, typecheck: bool = True) -> StrategySpec:
    """解析 DSL 文本为 :class:`StrategySpec`；默认同时执行量纲检查。"""
    try:
        tree = _PARSER.parse(text, start="start")
    except UnexpectedInput as e:
        raise _wrap_lark_error(text, e) from None
    spec = _assemble(_transform(tree), text)
    if typecheck:
        typecheck_spec(spec)
    return spec


def parse_expr(text: str, params: set[str] | frozenset[str] | None = None) -> Expr:
    """解析单个表达式（不做量纲检查），``params`` 为可见的参数名集合。"""
    try:
        tree = _PARSER.parse(text, start="expr")
    except UnexpectedInput as e:
        raise _wrap_lark_error(text, e) from None
    return resolve_names(_transform(tree), frozenset(params or ()))


def load_strategy(path: str | Path, *, typecheck: bool = True) -> StrategySpec:
    """从文件读取并解析策略（UTF-8）。"""
    return parse_strategy(Path(path).read_text(encoding="utf-8"), typecheck=typecheck)


__all__ = [
    "STRATEGY_GRAMMAR",
    "StrategySyntaxError",
    "load_strategy",
    "parse_expr",
    "parse_strategy",
    "resolve_names",
]

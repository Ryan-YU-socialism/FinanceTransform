"""AI4MATH 范式的金融交易策略形式化系统。

模块分层（自底向上）::

    ast_ir    —— AST / 量纲类型系统 / 波兰前缀与结构化编码（纯 Python）
    grammar   —— Lean 4 风格 DSL 的 lark 解析器
    verifier  —— 因果性归纳证明 + Z3 硬约束可行域验证 + 限额推导
    compiler  —— 严格因果的向量化执行器，输出 (T, 4) 参考信号
    shield    —— 运行时硬不变量投影护盾
    encoder   —— PyTorch 策略编码器（惰性导入，避免无 torch 环境下导入失败）

典型用法::

    from financetransform.strategy import parse_strategy, compile_strategy, StrategyShield

    spec = parse_strategy(text)               # 解析 + 量纲检查
    compiled = compile_strategy(spec)         # 因果证明 + Z3 验证 + 编译
    signal = compiled(close, volume)          # (T, 4) 参考信号 F_s(t)
    shield = StrategyShield(compiled.limits)  # 运行时投影
"""

from __future__ import annotations

from typing import Any

from financetransform.strategy.ast_ir import (
    DEFAULT_VOCAB,
    DIMENSIONLESS,
    OPERATORS,
    RISK_SYMBOLS,
    TERMINALS,
    Dim,
    DimensionError,
    Expr,
    Invariant,
    InvariantTier,
    NodeKind,
    NodeType,
    ParamDecl,
    Precondition,
    Role,
    SizingRule,
    StrategyEncoding,
    StrategyError,
    StrategySpec,
    StrategyVocab,
    TypedExpr,
    encode_expr,
    encode_strategy,
    format_expr,
    format_strategy,
    from_prefix,
    infer_dim,
    to_prefix,
    typecheck_expr,
    typecheck_spec,
)
from financetransform.strategy.compiler import (
    SIGNAL_CHANNELS,
    CompiledStrategy,
    StrategySignals,
    compile_strategy,
)
from financetransform.strategy.grammar import (
    StrategySyntaxError,
    load_strategy,
    parse_expr,
    parse_strategy,
)
from financetransform.strategy.shield import ShieldContext, ShieldResult, StrategyShield
from financetransform.strategy.verifier import (
    CausalityError,
    CausalityProof,
    HardLimits,
    InvariantConflictError,
    InvariantReport,
    VerificationReport,
    derive_hard_limits,
    verify_causality,
    verify_invariants_z3,
    verify_spec,
)

_LAZY_ENCODER = {
    "CONSTRAINT_FEATURE_DIM",
    "StrategyEncoder",
    "StrategyEncoderConfig",
    "StrategyEncoderOutput",
    "collate_encodings",
    "constraint_feature_vector",
}


def __getattr__(name: str) -> Any:
    """惰性导入依赖 torch 的编码器符号。"""
    if name in _LAZY_ENCODER:
        from financetransform.strategy import encoder

        return getattr(encoder, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "DEFAULT_VOCAB",
    "DIMENSIONLESS",
    "OPERATORS",
    "RISK_SYMBOLS",
    "SIGNAL_CHANNELS",
    "TERMINALS",
    "CausalityError",
    "CausalityProof",
    "CompiledStrategy",
    "Dim",
    "DimensionError",
    "Expr",
    "HardLimits",
    "Invariant",
    "InvariantConflictError",
    "InvariantReport",
    "InvariantTier",
    "NodeKind",
    "NodeType",
    "ParamDecl",
    "Precondition",
    "Role",
    "ShieldContext",
    "ShieldResult",
    "SizingRule",
    "StrategyEncoding",
    "StrategyError",
    "StrategyShield",
    "StrategySignals",
    "StrategySpec",
    "StrategySyntaxError",
    "StrategyVocab",
    "TypedExpr",
    "VerificationReport",
    "compile_strategy",
    "derive_hard_limits",
    "encode_expr",
    "encode_strategy",
    "format_expr",
    "format_strategy",
    "from_prefix",
    "infer_dim",
    "load_strategy",
    "parse_expr",
    "parse_strategy",
    "to_prefix",
    "typecheck_expr",
    "typecheck_spec",
    "verify_causality",
    "verify_invariants_z3",
    "verify_spec",
]
# 注意：编码器符号不列入 __all__，避免 `from ... import *` 在无 torch 环境下触发导入失败；
# 请显式 `from financetransform.strategy import StrategyEncoder` 或导入 encoder 子模块。

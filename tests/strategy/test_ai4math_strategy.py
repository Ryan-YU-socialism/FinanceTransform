"""AI4MATH 策略形式化系统单元测试。

覆盖：DSL 解析 / 量纲报错 / 波兰前缀与结构编码 / 因果性证明 / Z3 冲突检测 /
编译器未来扰动不变性 / StrategyEncoder 张量维度与 Looped Transformer 对接 / StrategyShield 投影性质。
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from financetransform.domain import OrderIntent, PortfolioSnapshot, RiskState
from financetransform.signals.causal_spectral import CausalSignalConfig
from financetransform.strategy import (
    DEFAULT_VOCAB,
    SIGNAL_CHANNELS,
    CausalityError,
    Dim,
    DimensionError,
    Expr,
    HardLimits,
    InvariantConflictError,
    InvariantTier,
    NodeKind,
    ParamDecl,
    Role,
    ShieldContext,
    StrategyShield,
    StrategySyntaxError,
    compile_strategy,
    derive_hard_limits,
    encode_strategy,
    format_strategy,
    from_prefix,
    infer_dim,
    parse_expr,
    parse_strategy,
    to_prefix,
    typecheck_spec,
    verify_causality,
    verify_invariants_z3,
    verify_spec,
)

try:  # hypothesis 为可选开发依赖；缺失时退化为确定性随机扫描
    from hypothesis import given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover
    HAS_HYPOTHESIS = False


TREND_SHOCK = """
-- Lean 风格注释：趋势跟随 + 冲击波熔断
strategy TrendShock {
  parameters {
    lookback : int   := 20  in [5, 60];
    entry_z  : float := 1.0 in [0.2, 3.0];
    lag      : int   := 1   in [0, 5];
  }
  preconditions {
    require h_liquid : volume > 0;
    require h_calm   : abs(shockwave) < 0.95 and fft_entropy <= 1.0;
  }
  alpha_expr := tanh(ts_zscore(close, lookback) / entry_z)
                * if_else(long_slope > 0, 1.0, 0.5)
                + 0.2 * sign(ts_delay(med_slope, lag));
  invariants {
    hard h_lev   : max_leverage <= 2.0;
    hard h_pos   : max_position <= 1.0;
    hard h_short : allow_short == true;
    hard h_turn  : max_turnover <= 0.5;
    hard h_dd    : max_drawdown <= 0.2;
    Soft h_noise : fft_entropy < 0.95;
    hint h_doc   : "trend following under low spectral entropy";
  }
  sizing {
    target := clip(alpha, -1, 1);
    scale  := 1.0;
  }
}
"""


def _strategy(alpha: str, invariants: str = "", params: str = "", pre: str = "", sizing: str = "") -> str:
    return f"""
    strategy T {{
      parameters {{ {params} }}
      preconditions {{ {pre} }}
      alpha_expr := {alpha};
      invariants {{ {invariants} }}
      sizing {{ {sizing} }}
    }}
    """


def _market(n: int = 160, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.012, size=n)))
    volume = rng.uniform(1_000.0, 5_000.0, size=n)
    return close, volume


SMALL_SIGNAL_CFG = CausalSignalConfig(short_window=6, medium_window=16, long_window=32, fft_window=16)


# ===========================================================================
# 1. DSL 解析
# ===========================================================================


def test_parse_full_strategy_structure() -> None:
    spec = parse_strategy(TREND_SHOCK)
    assert spec.name == "TrendShock"
    assert [p.name for p in spec.parameters] == ["lookback", "entry_z", "lag"]
    lookback = spec.param_map()["lookback"]
    assert lookback == ParamDecl("lookback", "int", 20, 5.0, 60.0)
    assert [p.label for p in spec.preconditions] == ["h_liquid", "h_calm"]
    tiers = [inv.tier for inv in spec.invariants]
    assert tiers.count(InvariantTier.HARD) == 5
    assert tiers.count(InvariantTier.SOFT) == 1
    assert spec.hints[0].text == "trend following under low spectral entropy"
    assert set(spec.sizing_map()) == {"target", "scale"}
    # 名称解析：参数 / 终端 / 风险符号
    assert {"close", "long_slope", "med_slope"} <= spec.alpha.symbols(NodeKind.TERMINAL)
    assert spec.alpha.symbols(NodeKind.PARAM) == {"lookback", "entry_z", "lag"}
    assert spec.hard_invariants[0].expr == Expr.op("le", Expr.risk("max_leverage"), Expr.const(2.0))
    assert spec.referenced_terminals() >= {"close", "volume", "shockwave", "fft_entropy"}


def test_infix_and_function_forms_are_equivalent() -> None:
    a = parse_expr("add(mul(close, 2), 1) > ts_mean(close, 5)")
    b = parse_expr("close * 2 + 1 > ts_mean(close, 5)")
    assert a == b
    assert parse_expr("-3") == Expr.const(-3.0)  # 常量折叠
    assert parse_expr("a => b or c", params={"a", "b", "c"}).name == "implies"


def test_format_roundtrip_is_identity() -> None:
    spec = parse_strategy(TREND_SHOCK)
    again = parse_strategy(format_strategy(spec))
    assert again == spec


@pytest.mark.parametrize(
    ("text", "fragment"),
    [
        (_strategy("tanh(close"), "语法错误"),
        (_strategy("foo(close)"), "未知函数"),
        (_strategy("ts_mean(close)"), "需要 2 个参数"),
        (_strategy("mystery_feature * 2"), "未定义的标识符"),
        (_strategy("1.0", params="close : float := 1.0;"), "冲突"),
        (_strategy("1.0", params="n : int := 2.5;"), "整数"),
        ("strategy X { parameters { } }", "缺少 alpha_expr"),
        (_strategy("1.0", invariants='hard "free text";'), "hint"),
    ],
)
def test_parse_errors(text: str, fragment: str) -> None:
    with pytest.raises(StrategySyntaxError) as info:
        parse_strategy(text)
    assert fragment in str(info.value)


def test_syntax_error_reports_location() -> None:
    with pytest.raises(StrategySyntaxError) as info:
        parse_strategy("strategy X {\n  alpha_expr := close +* 2;\n}")
    assert info.value.line == 2


# ===========================================================================
# 2. 量纲类型系统
# ===========================================================================


@pytest.mark.parametrize(
    ("expr", "dim"),
    [
        ("close / ts_mean(close, 20)", Dim.RATIO),
        ("close - ts_delay(close, 1)", Dim.PRICE),
        ("ts_return(close, 5)", Dim.RETURN),
        ("short_ret + med_slope", Dim.RATIO),
        ("ts_std(close, 10) * 2", Dim.PRICE),
        ("fft_centroid - inst_freq", Dim.FREQ),
        ("ts_zscore(volume, 10)", Dim.RATIO),
        ("close > ts_max(close, 10) and volume > 0", Dim.BOOL),
    ],
)
def test_dimension_inference(expr: str, dim: Dim) -> None:
    assert infer_dim(parse_expr(expr)) is dim


@pytest.mark.parametrize(
    "expr",
    [
        "close + short_ret",  # PRICE + RETURN
        "close + volume",  # PRICE + VOLUME
        "tanh(close)",  # 超越函数作用于有量纲量
        "close * volume",  # 未定义的量纲乘积
        "short_ret / close",  # RETURN / PRICE
        "fft_centroid + fft_entropy",  # FREQ + RATIO
        "(close > 1) + 1",  # 布尔参与算术
        "if_else(close, 1, 0)",  # 条件非布尔
        "ts_return(short_ret, 3)",  # ts_return 只接受 PRICE/VOLUME
    ],
)
def test_dimension_errors(expr: str) -> None:
    with pytest.raises(DimensionError):
        infer_dim(parse_expr(expr))


def test_spec_level_dimension_rules() -> None:
    with pytest.raises(DimensionError, match="无量纲"):
        parse_strategy(_strategy("ts_mean(close, 5)"))  # alpha 为 PRICE
    with pytest.raises(DimensionError, match="静态可判定"):
        parse_strategy(_strategy("short_z", invariants="hard shockwave < 0.5;"))
    with pytest.raises(DimensionError, match="静态整数"):
        parse_strategy(_strategy("ts_zscore(close, w)", params="w : float := 5.0;"))
    with pytest.raises(DimensionError, match="sizing"):
        parse_strategy(_strategy("short_z", sizing="leverage := 2;"))
    with pytest.raises(DimensionError, match="布尔"):
        parse_strategy(_strategy("short_z", pre="require close;"))
    with pytest.raises(DimensionError, match="alpha"):
        parse_strategy(_strategy("alpha * 2"))


# ===========================================================================
# 3. 波兰前缀与结构编码
# ===========================================================================


def test_polish_prefix_roundtrip() -> None:
    spec = parse_strategy(TREND_SHOCK)
    toks = to_prefix(spec.alpha)
    assert toks[0] == "add" and toks[1] == "mul"
    assert from_prefix(toks) == spec.alpha
    target = spec.target_expr()
    assert from_prefix(to_prefix(target)) == target


def test_structural_encoding_is_consistent_tree() -> None:
    spec = parse_strategy(TREND_SHOCK)
    enc = encode_strategy(spec)
    n = len(enc)
    for name in ("token_ids", "node_depths", "sibling_indices", "role_tags", "node_types", "dim_ids", "values"):
        assert len(getattr(enc, name)) == n
    assert enc.tokens[0] == "<cls>" and enc.tokens[-1] == "<eos>"
    assert all(0 <= t < DEFAULT_VOCAB.size for t in enc.token_ids)
    assert DEFAULT_VOCAB.id("<unk>") not in enc.token_ids
    # 树结构：子节点深度 = 父节点深度 + 1，父节点位于其之前
    for i, p in enumerate(enc.parent_indices):
        if p >= 0:
            assert p < i
            assert enc.node_depths[i] == enc.node_depths[p] + 1
    # 同一父节点的兄弟序号连续
    children: dict[int, list[int]] = {}
    for i, p in enumerate(enc.parent_indices):
        if p >= 0:
            children.setdefault(p, []).append(enc.sibling_indices[i])
    for sibs in children.values():
        assert sibs == list(range(len(sibs)))
    # 角色覆盖各子句；alpha 段等长于前缀序列
    roles = set(enc.role_tags)
    assert {Role.ALPHA, Role.PRECONDITION, Role.HARD, Role.SOFT, Role.HINT, Role.SIZING, Role.PARAM_DECL} <= roles
    alpha_tokens = [t for t, r, ty in zip(enc.tokens, enc.role_tags, enc.node_types, strict=True) if r == Role.ALPHA and ty != 2]
    assert alpha_tokens == to_prefix(spec.alpha)
    # 数值通道：常量与参数默认值被保留
    idx = enc.tokens.index("$lookback", enc.tokens.index("[ALPHA]"))
    assert enc.values[idx] == 20.0


# ===========================================================================
# 4. 因果性证明
# ===========================================================================


def test_causality_proof_succeeds_for_all_parameter_values() -> None:
    spec = parse_strategy(TREND_SHOCK)
    proof = verify_causality(spec)
    assert proof.ok, proof.violations
    rules = {s.rule for s in proof.steps}
    assert {"TerminalAxiom", "WindowCausal", "DelayShift", "PointwiseClosure", "AlphaLemma"} <= rules
    assert all(s.discharged for s in proof.steps)
    assert proof.max_lookback is not None and proof.max_lookback >= 19
    assert "Q.E.D." in proof.summary()


def test_causality_rejects_negative_delay_literal() -> None:
    spec = parse_strategy(_strategy("tanh(ts_delay(short_ret, -1))"))
    proof = verify_causality(spec)
    assert not proof.ok
    assert any("DelayBound" in v or "DelayShift" in v for v in proof.violations)
    with pytest.raises(CausalityError):
        compile_strategy(spec)


def test_causality_counterexample_from_parameter_range() -> None:
    # 默认 lag=1 合法，但区间 [-2, 3] 中存在 lag<0 → Z3 给出反例参数
    spec = parse_strategy(_strategy("ts_delay(short_ret, lag)", params="lag : int := 1 in [-2, 3];"))
    proof = verify_causality(spec)
    assert not proof.ok
    cex = [s.counterexample for s in proof.steps if not s.discharged and s.counterexample]
    assert cex and all(c["lag"] < 0 for c in cex)
    # 只按默认值证明则成立
    assert verify_causality(spec, use_ranges=False).ok


def test_causality_rejects_future_operator_and_dynamic_window() -> None:
    lead = verify_causality(parse_strategy(_strategy("ts_lead(short_ret, 2)")))
    assert not lead.ok and any("FutureShift" in v for v in lead.violations)
    # ts_lead(x, 0) 恒等于 x，可以被证明
    assert verify_causality(parse_expr("ts_lead(short_ret, 0)")).ok
    # 依赖行情数据的窗口长度无法证明（直接构造 AST，绕过类型检查）
    dyn = Expr.op("ts_mean", Expr.terminal("close"), Expr.terminal("volume"))
    proof = verify_causality(dyn)
    assert not proof.ok and any("静态整数" in v for v in proof.violations)
    frac = verify_causality(Expr.op("ts_mean", Expr.terminal("close"), Expr.const(2.5)))
    assert not frac.ok
    unknown = verify_causality(Expr.op("ts_magic", Expr.terminal("close")))
    assert not unknown.ok and any("NoCausalRule" in v for v in unknown.violations)


# ===========================================================================
# 5. Z3 硬约束验证
# ===========================================================================


def test_z3_consistent_invariants_and_limits() -> None:
    spec = parse_strategy(TREND_SHOCK)
    report = verify_invariants_z3(spec)
    assert report.ok and report.status == "sat"
    assert report.witness["max_position"] <= report.witness["max_leverage"]
    limits = derive_hard_limits(spec)
    assert limits == HardLimits(
        max_leverage=2.0,
        max_position=1.0,
        min_position=-1.0,
        max_turnover=0.5,
        max_drawdown=0.2,
        allow_short=True,
        shock_threshold=0.85,
        shock_scale=0.5,
        drawdown_scale=0.0,
    )
    full = verify_spec(spec)
    assert full.ok and full.limits == limits


def test_z3_detects_leverage_position_conflict() -> None:
    spec = parse_strategy(
        _strategy("short_z", invariants="hard h_lev : max_leverage <= 1.0; hard h_pos : max_position >= 1.5;")
    )
    report = verify_invariants_z3(spec)
    assert not report.ok and report.status == "unsat"
    assert {"hard:h_lev", "hard:h_pos", "axiom:position_le_leverage"} <= set(report.conflict_core)
    with pytest.raises(InvariantConflictError):
        report.raise_if_failed()
    with pytest.raises(InvariantConflictError):
        compile_strategy(spec)


def test_z3_detects_short_permission_conflict() -> None:
    spec = parse_strategy(
        _strategy("short_z", invariants="hard no_short : not allow_short; hard h_min : min_position <= -0.5;")
    )
    report = verify_invariants_z3(spec)
    assert not report.ok
    assert {"hard:no_short", "hard:h_min", "axiom:no_short_implies_long_only"} <= set(report.conflict_core)


def test_z3_detects_parameter_default_out_of_range() -> None:
    spec = parse_strategy(
        _strategy("short_z", params="budget : float := 5.0 in [0.1, 2.0];", invariants="hard max_position <= budget;")
    )
    report = verify_invariants_z3(spec)
    assert not report.ok
    assert {"param:budget:default", "param:budget:range"} <= set(report.conflict_core)


def test_z3_robustness_counterexample_over_parameter_range() -> None:
    # 默认 budget=0.5 可行，但 budget ∈ (1, 3] 时与 max_leverage <= 1 冲突 → 反例模型
    spec = parse_strategy(
        _strategy(
            "short_z",
            params="budget : float := 0.5 in [0.1, 3.0];",
            invariants="hard max_position >= budget; hard max_leverage <= 1.0;",
        )
    )
    report = verify_invariants_z3(spec)
    assert report.status == "sat" and report.robust is False and not report.ok
    assert report.counterexample is not None and report.counterexample["budget"] > 1.0
    # 收紧区间后鲁棒可行
    safe = parse_strategy(
        _strategy(
            "short_z",
            params="budget : float := 0.5 in [0.1, 0.9];",
            invariants="hard max_position >= budget; hard max_leverage <= 1.0;",
        )
    )
    assert verify_invariants_z3(safe).robust is True


def test_derive_limits_defaults_and_conservative_fallback() -> None:
    default = derive_hard_limits(parse_strategy(_strategy("short_z")))
    assert default == HardLimits()  # 无硬约束 → 保守默认（不允许做空）
    lifted = derive_hard_limits(
        parse_strategy(_strategy("short_z", invariants="hard max_leverage >= 3; hard max_position == 0.5 * max_leverage;"))
    )
    assert lifted.max_leverage == pytest.approx(3.0) and lifted.max_position == pytest.approx(1.5)


# ===========================================================================
# 6. 编译器：严格因果
# ===========================================================================

CAUSAL_ZOO = _strategy(
    alpha="tanh(ts_zscore(close, 12)) * 0.5 + 0.3 * sign(ema(short_ret, 8)) "
    "+ 0.2 * clip(ts_return(close, 3) / ts_std(short_ret, 10), -1, 1) "
    "+ if_else(ts_delta(close, 2) > 0 and shockwave < 0.9, 0.1, -0.1) "
    "+ 0.1 * (ts_max(close, 7) - ts_min(close, 7)) / ts_mean(close, 7) + ts_sum(short_ret, 5)",
    pre="require volume > ts_mean(volume, 20) * 0.1; require drawdown > -0.9;",
    invariants="hard allow_short == true; soft s1 : fft_entropy < 0.9; soft s2 : abs(shockwave) < shock_threshold;",
    sizing="target := tanh(2 * alpha); smoothing := 3; deadband := 0.01;",
)


def test_compiler_output_shape_and_channel_ranges() -> None:
    close, volume = _market()
    compiled = compile_strategy(CAUSAL_ZOO, signal_config=SMALL_SIGNAL_CFG)
    out = compiled.run(close, volume)
    assert out.signal.shape == (close.shape[0], 4) and out.signal.dtype == np.float32
    assert compiled.channel_names == SIGNAL_CHANNELS
    sig = out.signal
    assert np.all(np.isfinite(sig))
    assert np.all(np.abs(sig[:, 0]) <= 1.0)
    assert set(np.unique(sig[:, 1])) <= {0.0, 1.0}
    assert np.all((sig[:, 2] >= 0.0) & (sig[:, 2] <= 1.0))
    assert np.all(np.abs(sig[:, 3]) <= 1.0)
    assert np.all(sig[sig[:, 1] == 0.0, 0] == 0.0)  # 前置条件不满足 → 无仓位
    assert out.soft_satisfaction.shape == (close.shape[0], 2)
    assert compiled.limits.allow_short
    assert compiled.warmup >= SMALL_SIGNAL_CFG.long_window


def test_compiler_future_perturbation_invariance() -> None:
    close, volume = _market(n=150, seed=11)
    compiled = compile_strategy(CAUSAL_ZOO, signal_config=SMALL_SIGNAL_CFG)
    base = compiled(close, volume)
    for cutoff in (1, 30, 77, 149):
        c2, v2 = close.copy(), volume.copy()
        c2[cutoff:] *= 3.7
        v2[cutoff:] *= 40.0
        pert = compiled(c2, v2)
        np.testing.assert_array_equal(base[:cutoff], pert[:cutoff])
        # 截断执行与完整执行前缀逐位一致（在线 / 离线等价）
        np.testing.assert_array_equal(compiled(close[:cutoff], volume[:cutoff]), base[:cutoff])
    assert not np.array_equal(base[77:], compiled(close * np.r_[np.ones(77), np.full(73, 3.7)], volume)[77:])


def test_compiler_accepts_precomputed_features_and_param_overrides() -> None:
    close, volume = _market(n=90)
    spec = parse_strategy(TREND_SHOCK)
    compiled = compile_strategy(spec, signal_config=SMALL_SIGNAL_CFG, params={"lookback": 10})
    feats = compiled.compute_features(close, volume)
    a = compiled(close, volume)
    b = compiled(close, volume, features=feats)
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(compiled.latest(close, volume), a[-1])
    with pytest.raises(Exception, match="超出声明区间"):
        compile_strategy(spec, params={"lookback": 500})
    with pytest.raises(ValueError):
        compiled(close, volume, features=feats[:, :5])


# ===========================================================================
# 7. 策略神经编码器
# ===========================================================================


def test_strategy_encoder_shapes_and_looped_transformer_integration() -> None:
    torch = pytest.importorskip("torch")
    from financetransform.models.looped_transformer import LoopedTransformerConfig, StrategyLoopedTransformer
    from financetransform.strategy.encoder import (
        CONSTRAINT_FEATURE_DIM,
        StrategyEncoder,
        StrategyEncoderConfig,
        collate_encodings,
    )

    torch.manual_seed(0)
    specs = [parse_strategy(TREND_SHOCK), parse_strategy(_strategy("short_z"))]
    d_s = 64
    encoder = StrategyEncoder(StrategyEncoderConfig(d_model=d_s, num_heads=4, num_layers=2, max_len=128))
    out = encoder.encode_specs(specs)
    lengths = [len(encode_strategy(s)) for s in specs]
    m = max(lengths)
    assert out.strategy_mem.shape == (2, m, d_s)
    assert out.strategy_global.shape == (2, d_s)
    assert out.strategy_key_padding_mask.shape == (2, m)
    assert out.strategy_key_padding_mask.dtype == torch.bool
    assert out.strategy_key_padding_mask[1, lengths[1]:].all()
    assert not out.strategy_key_padding_mask[1, : lengths[1]].any()
    assert torch.all(out.strategy_mem[1, lengths[1]:] == 0)

    batch = collate_encodings([encode_strategy(s) for s in specs])
    assert batch["token_ids"].shape == (2, m) and batch["values"].dtype == torch.float32

    cfg = LoopedTransformerConfig(
        market_dim=24, strategy_signal_dim=4, portfolio_dim=8, strategy_token_dim=d_s,
        hidden_dim=64, num_heads=4, num_layers_per_loop=1, num_loops=2, grad_last_k_loops=1, max_seq_len=32,
    )
    model = StrategyLoopedTransformer(cfg)
    for layer in model.layers:
        torch.nn.init.constant_(layer.cross_strategy.attn_gate, 0.5)
    seq = 16
    res = model(
        torch.randn(2, seq, 24), torch.randn(2, seq, 24), torch.randn(2, seq, 4), torch.randn(2, 8),
        out.strategy_mem, out.strategy_global, out.strategy_key_padding_mask,
    )
    assert res["pred_return"].shape == (2,)
    (res["pred_return"].sum() + res["action_mean"].sum()).backward()
    grads = [p.grad for p in encoder.token_emb.parameters()]
    assert grads[0] is not None and grads[0].abs().sum() > 0
    assert CONSTRAINT_FEATURE_DIM == 16


def test_strategy_encoder_constraint_features_change_global_embedding() -> None:
    torch = pytest.importorskip("torch")
    from financetransform.strategy.encoder import StrategyEncoder, StrategyEncoderConfig, constraint_feature_vector

    torch.manual_seed(1)
    enc = StrategyEncoder(StrategyEncoderConfig(d_model=32, num_heads=2, num_layers=1, max_len=128, dropout=0.0)).eval()
    torch.nn.init.normal_(enc.film.weight, std=0.5)
    spec = parse_strategy(TREND_SHOCK)
    seq = encode_strategy(spec)
    cf_a = constraint_feature_vector(spec)
    cf_b = cf_a.copy()
    cf_b[0] = 0.1  # 不同杠杆上限
    with torch.no_grad():
        ga = enc.encode_batch([seq], cf_a[None]).strategy_global
        gb = enc.encode_batch([seq], cf_b[None]).strategy_global
    assert not torch.allclose(ga, gb)


# ===========================================================================
# 8. 运行时护盾
# ===========================================================================

SHIELD_LIMITS = HardLimits(
    max_leverage=1.5,
    max_position=1.0,
    min_position=-0.6,
    max_turnover=0.3,
    max_drawdown=0.2,
    allow_short=True,
    shock_threshold=0.8,
    shock_scale=0.4,
    drawdown_scale=0.0,
)


def _check_shield_properties(shield: StrategyShield, raw: float, prev: float, dd: float, shock: float, og: float) -> None:
    ctx = ShieldContext(current_weight=prev, drawdown=dd, shockwave=shock, other_gross=og)
    res = shield.project(raw, ctx)
    w = res.weight
    lo, hi, _, _ = shield.safe_box(ctx)
    lim = shield.limits
    # (1) 安全性：仓位 / 多空 / 杠杆 / 熔断
    assert lo - 1e-12 <= w <= hi + 1e-12
    assert lim.min_position - 1e-12 <= w <= lim.max_position + 1e-12
    assert abs(w) + max(og, 0.0) <= lim.max_leverage + 1e-9 or abs(w) <= 1e-12
    if not lim.allow_short:
        assert w >= -1e-12
    # (2) 换手：上一仓位位于安全区内时严格满足
    if lo <= prev <= hi:
        assert abs(w - prev) <= lim.max_turnover + 1e-12
        assert not res.turnover_relaxed
    # (3) 幂等 + (4) 最小干预
    assert shield.project(w, ctx).weight == pytest.approx(w, abs=1e-15)
    a_lo, a_hi, _ = shield.feasible_interval(ctx)
    if a_lo <= raw <= a_hi:
        assert w == raw and not res.clamped
    # (5) 单调
    assert shield.project(raw + 0.05, ctx).weight >= w - 1e-15
    assert shield.check(w, ctx)
    # numpy 批量版本与标量版本一致
    batch = shield.project_batch(np.array([raw]), prev, dd, shock, og)
    assert batch[0] == pytest.approx(w, abs=1e-12)


if HAS_HYPOTHESIS:

    @settings(max_examples=300, deadline=None)
    @given(
        raw=st.floats(-5, 5, allow_nan=False),
        prev=st.floats(-2, 2, allow_nan=False),
        dd=st.floats(-0.5, 0.5, allow_nan=False),
        shock=st.floats(-1, 1, allow_nan=False),
        og=st.floats(0, 2, allow_nan=False),
        allow_short=st.booleans(),
    )
    def test_shield_projection_properties_hypothesis(
        raw: float, prev: float, dd: float, shock: float, og: float, allow_short: bool
    ) -> None:
        lim = SHIELD_LIMITS if allow_short else HardLimits(**{**SHIELD_LIMITS.as_dict(), "allow_short": False, "min_position": 0.0})
        _check_shield_properties(StrategyShield(lim), raw, prev, dd, shock, og)


def test_shield_projection_properties_random_sweep() -> None:
    rng = np.random.default_rng(2024)
    shield = StrategyShield(SHIELD_LIMITS)
    long_only = StrategyShield(HardLimits(**{**SHIELD_LIMITS.as_dict(), "allow_short": False, "min_position": 0.0}))
    for _ in range(2000):
        args = (rng.uniform(-5, 5), rng.uniform(-2, 2), rng.uniform(-0.5, 0.5), rng.uniform(-1, 1), rng.uniform(0, 2))
        _check_shield_properties(shield, *args)
        _check_shield_properties(long_only, *args)


def test_shield_breakers_and_turnover_relaxation() -> None:
    shield = StrategyShield(SHIELD_LIMITS)
    # 冲击波熔断：上限缩放到 0.4
    r = shield.project(1.0, ShieldContext(current_weight=0.3, shockwave=-0.95))
    assert r.weight == pytest.approx(0.4) and "shock_breaker" in r.reasons
    # 回撤熔断（drawdown_scale=0）→ 强制平仓；上一仓位 0.9 超出安全区 → 安全优先放宽换手
    r = shield.project(0.9, ShieldContext(current_weight=0.9, drawdown=-0.25))
    assert r.weight == 0.0 and r.turnover_relaxed and "drawdown_breaker" in r.reasons
    assert shield.to_risk_decision(r).risk_state is RiskState.HALTED
    # 非有限动作 → 保持上一仓位
    r = shield.project(float("nan"), ShieldContext(current_weight=0.2))
    assert r.weight == pytest.approx(0.2) and "nonfinite_action" in r.reasons
    # 组合杠杆：其他标的已占用 1.3 → 本标的 |w| ≤ 0.2
    r = shield.project(0.9, ShieldContext(current_weight=0.1, other_gross=1.3))
    assert r.weight == pytest.approx(0.2)


def test_shield_from_spec_and_domain_integration() -> None:
    spec = parse_strategy(
        _strategy("short_z", invariants="hard max_position <= 0.5; hard max_turnover <= 0.25; hard allow_short == false;")
    )
    shield = StrategyShield.from_spec(spec)
    assert shield.limits.max_position == 0.5 and not shield.limits.allow_short
    intent = OrderIntent("d1", "BTCUSDT", target_weight=-0.8, timestamp_ns=1, predicted_return=-0.01,
                         predicted_uncertainty=0.02, strategy_id="T")
    new_intent, decision = shield.apply_intent(intent, ShieldContext(current_weight=0.1))
    assert new_intent.target_weight == 0.0  # 禁止做空 → 下界 0
    assert decision.shield_clamped and decision.adjusted_target_weight == 0.0
    assert new_intent.metadata["shield_raw_target_weight"] == -0.8
    snap = PortfolioSnapshot(
        timestamp_ns=1, cash=0.0, equity=100.0, positions={"BTCUSDT": 1.0, "ETHUSDT": -2.0},
        avg_entry_prices={}, mark_prices={"BTCUSDT": 30.0, "ETHUSDT": 10.0}, unrealized_pnl=0.0,
        realized_pnl=0.0, total_fees=0.0, total_funding=0.0, peak_equity=110.0, drawdown=-0.09,
        gross_exposure=0.5, net_exposure=0.1, leverage=0.5,
    )
    ctx = ShieldContext.from_snapshot(snap, "BTCUSDT", shockwave=0.1)
    assert ctx.current_weight == pytest.approx(0.3) and ctx.other_gross == pytest.approx(0.2)
    assert ctx.drawdown == pytest.approx(0.09)


def test_shield_torch_matches_numpy() -> None:
    torch = pytest.importorskip("torch")
    shield = StrategyShield(SHIELD_LIMITS)
    rng = np.random.default_rng(5)
    raw = rng.uniform(-3, 3, 256)
    prev = rng.uniform(-1, 1, 256)
    dd = rng.uniform(-0.3, 0.3, 256)
    shock = rng.uniform(-1, 1, 256)
    ref = shield.project_batch(raw, prev, dd, shock)
    act = torch.tensor(raw, dtype=torch.float64, requires_grad=True)
    out = shield.project_torch(act, torch.tensor(prev), torch.tensor(dd), torch.tensor(shock))
    np.testing.assert_allclose(out.detach().numpy(), ref, atol=1e-12)
    out.sum().backward()
    assert act.grad is not None and set(np.unique(act.grad.numpy())) <= {0.0, 1.0}


def test_hard_limits_reject_axiom_violations() -> None:
    with pytest.raises(ValueError):
        HardLimits(max_leverage=1.0, max_position=2.0)
    with pytest.raises(ValueError):
        HardLimits(allow_short=False, min_position=-0.5)
    assert math.isclose(HardLimits().max_turnover, 1.0)
    assert typecheck_spec(parse_strategy(TREND_SHOCK)).alpha.dim in (Dim.RATIO, Dim.SCALAR, Dim.RETURN)

"""因果算子编译器：把已验证的策略 AST 编译为严格因果的向量化执行器。

编译流程::

    StrategySpec ──typecheck──▶ 量纲正确
                 ──verify_causality──▶ 因果证明证书（∀θ∈Θ）
                 ──verify_invariants_z3 / derive_hard_limits──▶ 硬约束可行 + Shield 限额
                 ──compile──▶ CompiledStrategy

:class:`CompiledStrategy` 给定截至 t 的历史 OHLCV（以及可选的
``CausalSignalProcessor`` 特征矩阵）输出形状为 ``(T, 4)`` 的参考策略信号 ``F_s(t)``：

====  ======================  ==========================================================
列    名称                    含义
====  ======================  ==========================================================
0     ``alpha_signal``        sizing 后的参考目标仓位 ∈ [-1, 1]，前置条件不满足时为 0
1     ``precondition_ok``     全部前置条件成立 → 1，否则 0
2     ``trend_confidence``    趋势置信度 ∈ [0, 1]（效率比 × 中/长盘斜率强度 × 方向一致性）
3     ``momentum_reversion``  动量(+)/均值回归(-) 指示 ∈ [-1, 1]（滚动一阶收益自相关）
====  ======================  ==========================================================

严格因果的实现保证：

- 所有滑窗算子均通过「前端 NaN 填充 + ``sliding_window_view``」逐行独立归约，
  第 t 行仅读取 ``x[t-n+1 .. t]``；
- ``ts_delay`` 以首个观测值（时间 0 ≤ t）填充前 k 行，不引用任何未来样本；
- ``ema`` 使用 ``scipy.signal.lfilter`` 的严格前向递推；
- 因此对任意 ``k``，``run(X[:k]) == run(X)[:k]``，且修改 ``t ≥ k`` 的数据不影响前 ``k`` 行
  （单元测试以逐位相等验证）。
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.signal import lfilter

from financetransform.signals.causal_spectral import (
    FEATURE_NAMES,
    CausalSignalConfig,
    CausalSignalProcessor,
)
from financetransform.strategy.ast_ir import (
    OPERATORS,
    TERMINALS,
    Expr,
    InvariantTier,
    NodeKind,
    StrategyError,
    StrategySpec,
    static_eval,
    static_int,
    typecheck_spec,
)
from financetransform.strategy.verifier import (
    CausalityError,
    CausalityProof,
    HardLimits,
    InvariantReport,
    derive_hard_limits,
    verify_causality,
    verify_invariants_z3,
)

SIGNAL_CHANNELS: tuple[str, ...] = (
    "alpha_signal",
    "precondition_ok",
    "trend_confidence",
    "momentum_reversion",
)
_EPS = 1e-12
_CLIP = 1e12
_CHUNK_ELEMS = 4_000_000  # 滑窗分块：限制 (rows × window) 的峰值内存


# ---------------------------------------------------------------------------
# 严格因果的向量化原语
# ---------------------------------------------------------------------------


def _clean(x: np.ndarray) -> np.ndarray:
    return np.nan_to_num(x.astype(np.float64, copy=False), nan=0.0, posinf=_CLIP, neginf=-_CLIP)


def _window_view(x: np.ndarray, n: int) -> np.ndarray:
    """返回 (T, n) 视图，第 t 行为 ``x[t-n+1 .. t]``（不足部分以 NaN 填充，绝不引用未来）。"""
    pad = np.full(n - 1, np.nan, dtype=np.float64)
    return sliding_window_view(np.concatenate([pad, x.astype(np.float64)]), n)


def _rolling_reduce(x: np.ndarray, n: int, reducer: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """逐行独立的因果滑窗归约（分块以控制内存）。"""
    view = _window_view(x, n)
    out = np.empty(x.shape[0], dtype=np.float64)
    step = max(1, _CHUNK_ELEMS // n)
    for s in range(0, x.shape[0], step):
        out[s : s + step] = reducer(view[s : s + step])
    return out


def causal_rolling_mean(x: np.ndarray, n: int) -> np.ndarray:
    return _rolling_reduce(x, n, lambda w: np.nanmean(w, axis=1))


def causal_rolling_std(x: np.ndarray, n: int) -> np.ndarray:
    return _rolling_reduce(x, n, lambda w: np.nanstd(w, axis=1))


def causal_rolling_zscore(x: np.ndarray, n: int) -> np.ndarray:
    def z(w: np.ndarray) -> np.ndarray:
        mu = np.nanmean(w, axis=1)
        sd = np.nanstd(w, axis=1)
        last = w[:, -1]
        return np.where(sd > 1e-10, (last - mu) / np.where(sd > 1e-10, sd, 1.0), 0.0)

    return _rolling_reduce(x, n, z)


def causal_delay(x: np.ndarray, k: int) -> np.ndarray:
    """``y[t] = x[t-k]``；``t < k`` 时以首个观测 ``x[0]`` 填充（仍只依赖过去）。"""
    if k <= 0:
        return x.copy()
    out = np.empty_like(x, dtype=np.float64)
    m = min(k, x.shape[0])
    out[:m] = x[0]
    out[m:] = x[: x.shape[0] - m]
    return out


def causal_ema(x: np.ndarray, span: int) -> np.ndarray:
    """严格前向递推 EMA：``y_0 = x_0``，``y_t = a·x_t + (1-a)·y_{t-1}``，``a = 2/(span+1)``。"""
    if x.shape[0] == 0:
        return x.astype(np.float64)
    a = 2.0 / (span + 1.0)
    y, _ = lfilter([a], [1.0, -(1.0 - a)], x.astype(np.float64), zi=[(1.0 - a) * float(x[0])])
    return y


def _safe_div(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ok = np.abs(b) > _EPS
    return np.where(ok, a / np.where(ok, b, 1.0), 0.0)


def causal_rolling_autocorr(r: np.ndarray, n: int) -> np.ndarray:
    """滚动一阶自相关 corr(r_t, r_{t-1})，窗口 ``[t-n+1, t]``。"""
    lag = causal_delay(r, 1)
    va, vb = _window_view(r, n), _window_view(lag, n)
    out = np.zeros(r.shape[0], dtype=np.float64)
    step = max(1, _CHUNK_ELEMS // n)
    for s in range(0, r.shape[0], step):
        a, b = va[s : s + step], vb[s : s + step]
        da = a - np.nanmean(a, axis=1, keepdims=True)
        db = b - np.nanmean(b, axis=1, keepdims=True)
        cov = np.nanmean(da * db, axis=1)
        den = np.sqrt(np.nanmean(da * da, axis=1) * np.nanmean(db * db, axis=1))
        out[s : s + step] = np.where(den > 1e-14, cov / np.where(den > 1e-14, den, 1.0), 0.0)
    return np.clip(out, -1.0, 1.0)


def _causal_ffill(x: np.ndarray, name: str) -> np.ndarray:
    """前向填充缺失值（只用过去）；首个样本缺失则无法因果补齐，直接报错。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1:
        raise ValueError(f"{name} 必须为一维数组")
    bad = ~np.isfinite(x)
    if not bad.any():
        return x
    if x.shape[0] and bad[0]:
        raise ValueError(f"{name}[0] 非有限值，无法在不引用未来的前提下补齐")
    idx = np.where(bad, 0, np.arange(x.shape[0]))
    np.maximum.accumulate(idx, out=idx)
    return x[idx]


# ---------------------------------------------------------------------------
# 表达式求值器
# ---------------------------------------------------------------------------


class _Evaluator:
    """对已验证 AST 做向量化求值；结构相同的子树只计算一次。"""

    def __init__(self, env: Mapping[str, np.ndarray], params: Mapping[str, Any], length: int) -> None:
        self.env = env
        self.params = params
        self.length = length
        self.memo: dict[Expr, np.ndarray] = {}

    def __call__(self, expr: Expr) -> np.ndarray:
        hit = self.memo.get(expr)
        if hit is not None:
            return hit
        out = self._eval(expr)
        self.memo[expr] = out
        return out

    def _full(self, v: float | bool) -> np.ndarray:
        if isinstance(v, bool):
            return np.full(self.length, v, dtype=bool)
        return np.full(self.length, float(v), dtype=np.float64)

    def _eval(self, e: Expr) -> np.ndarray:
        k = e.kind
        if k is NodeKind.CONST:
            return self._full(float(e.value))  # type: ignore[arg-type]
        if k is NodeKind.BOOL:
            return self._full(bool(e.value))
        if k is NodeKind.PARAM:
            v = self.params[e.name]
            return self._full(bool(v) if isinstance(v, bool) else float(v))
        if k in (NodeKind.TERMINAL, NodeKind.RISK):
            if e.name not in self.env:
                raise StrategyError(f"执行环境缺少 {e.name}")
            return self.env[e.name]
        if k is not NodeKind.OP:
            raise StrategyError(f"无法求值节点 {e}")

        n = e.name
        spec = OPERATORS[n]
        if spec.static_args:  # 时间算子：窗口 / 滞后参数按静态整数求值
            if spec.op_class.value == "future":
                raise StrategyError(f"{n} 引用未来样本，禁止执行")  # pragma: no cover - 编译期已拦截
            x = self(e.children[0])
            w = static_int(e.children[1], self.params)
            if n == "ts_mean":
                return _clean(causal_rolling_mean(x, w))
            if n == "ts_std":
                return _clean(causal_rolling_std(x, w))
            if n == "ts_zscore":
                return _clean(causal_rolling_zscore(x, w))
            if n == "ts_min":
                return _clean(_rolling_reduce(x, w, lambda v: np.nanmin(v, axis=1)))
            if n == "ts_max":
                return _clean(_rolling_reduce(x, w, lambda v: np.nanmax(v, axis=1)))
            if n == "ts_sum":
                return _clean(_rolling_reduce(x, w, lambda v: np.nansum(v, axis=1)))
            if n == "ema":
                return _clean(causal_ema(x, w))
            if n == "ts_delay":
                return causal_delay(x, w)
            if n == "ts_delta":
                return _clean(x - causal_delay(x, w))
            if n == "ts_return":
                return _clean(_safe_div(x, causal_delay(x, w)) - 1.0)
            raise StrategyError(f"编译器未实现时间算子 {n}")  # pragma: no cover

        a = [self(c) for c in e.children]
        with np.errstate(all="ignore"):
            if n == "add":
                return _clean(a[0] + a[1])
            if n == "sub":
                return _clean(a[0] - a[1])
            if n == "mul":
                return _clean(a[0] * a[1])
            if n == "div":
                return _clean(_safe_div(a[0], a[1]))
            if n == "neg":
                return -a[0]
            if n == "abs":
                return np.abs(a[0])
            if n == "tanh":
                return np.tanh(a[0])
            if n == "sign":
                return np.sign(a[0])
            if n == "clip":
                return np.minimum(np.maximum(a[0], a[1]), a[2])
            if n == "max":
                return np.maximum(a[0], a[1])
            if n == "min":
                return np.minimum(a[0], a[1])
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
                return np.logical_and(a[0], a[1])
            if n == "or":
                return np.logical_or(a[0], a[1])
            if n == "not":
                return np.logical_not(a[0])
            if n == "implies":
                return np.logical_or(np.logical_not(a[0]), a[1])
            if n == "if_else":
                return np.where(a[0], a[1], a[2])
        raise StrategyError(f"编译器未实现算子 {n}")  # pragma: no cover


# ---------------------------------------------------------------------------
# 编译产物
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StrategySignals:
    """一次执行的完整输出。"""

    signal: np.ndarray  # (T, 4) float32，参考策略信号 F_s(t)
    alpha_raw: np.ndarray  # (T,) alpha_expr 原始值
    target: np.ndarray  # (T,) sizing 后、前置条件门控前的目标
    precondition: np.ndarray  # (T,) bool
    soft_satisfaction: np.ndarray  # (T, n_soft) bool，软不变量逐时刻满足情况
    soft_labels: tuple[str, ...]
    features: np.ndarray  # (T, F) 因果多尺度特征


class CompiledStrategy:
    """严格因果的向量化策略执行器（由 :func:`compile_strategy` 构造）。"""

    signal_dim: int = len(SIGNAL_CHANNELS)
    channel_names: tuple[str, ...] = SIGNAL_CHANNELS

    def __init__(
        self,
        spec: StrategySpec,
        causality: CausalityProof,
        limits: HardLimits,
        invariants: InvariantReport | None,
        signal_config: CausalSignalConfig,
    ) -> None:
        if not causality.ok:
            raise CausalityError(causality)
        self.spec = spec
        self.causality = causality
        self.limits = limits
        self.invariants = invariants
        self.signal_config = signal_config
        self.params: dict[str, Any] = spec.param_defaults()
        self.processor = CausalSignalProcessor(signal_config)
        self.required_terminals = spec.referenced_terminals()
        self._feature_index = {name: i for i, name in enumerate(FEATURE_NAMES)}
        for t in self.required_terminals:
            ts = TERMINALS[t]
            if ts.source == "feature" and ts.column not in self._feature_index:
                raise StrategyError(f"终端 {t} 映射的特征列 {ts.column} 不在 CausalSignalProcessor 输出中")
        sizing = spec.sizing_map()
        self._scale = float(static_eval(sizing["scale"], self.params)) if "scale" in sizing else 1.0
        self._deadband = float(static_eval(sizing["deadband"], self.params)) if "deadband" in sizing else 0.0
        smoothing = float(static_eval(sizing["smoothing"], self.params)) if "smoothing" in sizing else 0.0
        self._smoothing = int(round(smoothing)) if smoothing >= 2 else 0
        self._target_expr = spec.target_expr()
        #: 建议预热长度 = 策略算子预热 + 长盘特征窗口
        self.warmup = int(causality.warmup + signal_config.long_window + self._smoothing * 3)

    @property
    def name(self) -> str:
        return self.spec.name

    # ---- 环境构造 ----
    def compute_features(self, close: np.ndarray, volume: np.ndarray | None = None) -> np.ndarray:
        return self.processor.transform(close, volume)

    def build_environment(
        self,
        close: np.ndarray,
        volume: np.ndarray | None = None,
        *,
        open_: np.ndarray | None = None,
        high: np.ndarray | None = None,
        low: np.ndarray | None = None,
        features: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """校验输入并构造 ``终端名 → (T,) 数组`` 的执行环境。"""
        close_arr = _causal_ffill(close, "close")
        length = close_arr.shape[0]
        vol_arr = np.ones(length) if volume is None else _causal_ffill(volume, "volume")
        if vol_arr.shape[0] != length:
            raise ValueError("volume 长度必须与 close 一致")
        if features is None:
            feats = self.compute_features(close_arr, vol_arr)
        else:
            feats = np.asarray(features, dtype=np.float64)
            if feats.shape != (length, len(FEATURE_NAMES)):
                raise ValueError(f"features 形状应为 {(length, len(FEATURE_NAMES))}，得到 {feats.shape}")
        env: dict[str, np.ndarray] = {"close": close_arr, "volume": vol_arr}
        for name, arr in (("open", open_), ("high", high), ("low", low)):
            if arr is not None:
                a = _causal_ffill(arr, name)
                if a.shape[0] != length:
                    raise ValueError(f"{name} 长度必须与 close 一致")
                env[name] = a
            elif name in self.required_terminals:
                raise ValueError(f"策略引用了 {name}，但未提供该序列")
        for tname, ts in TERMINALS.items():
            if ts.source == "feature":
                env[tname] = feats[:, self._feature_index[ts.column]].astype(np.float64)
        for rname, rval in self.limits.as_dict().items():
            env[rname] = np.full(length, rval, dtype=bool if isinstance(rval, bool) else np.float64)
        return env, feats

    def evaluate(self, expr: Expr, env: Mapping[str, np.ndarray]) -> np.ndarray:
        """在给定环境上求值任意（已通过类型检查的）表达式。"""
        length = next(iter(env.values())).shape[0]
        return _Evaluator(env, self.params, length)(expr)

    # ---- 主执行 ----
    def run(
        self,
        close: np.ndarray,
        volume: np.ndarray | None = None,
        *,
        open_: np.ndarray | None = None,
        high: np.ndarray | None = None,
        low: np.ndarray | None = None,
        features: np.ndarray | None = None,
        mask_warmup: bool = False,
    ) -> StrategySignals:
        """执行策略，返回 :class:`StrategySignals`（第 t 行只依赖 ``[0..t]`` 的输入）。"""
        env, feats = self.build_environment(close, volume, open_=open_, high=high, low=low, features=features)
        length = env["close"].shape[0]
        ev = _Evaluator(env, self.params, length)

        alpha = _clean(np.asarray(ev(self.spec.alpha), dtype=np.float64))
        env["alpha"] = alpha
        target = _clean(np.asarray(ev(self._target_expr), dtype=np.float64))
        target = np.clip(target * self._scale, -1.0, 1.0)
        if self._smoothing:
            target = np.clip(causal_ema(target, self._smoothing), -1.0, 1.0)
        if self._deadband > 0:
            target = np.where(np.abs(target) < self._deadband, 0.0, target)

        pre = np.ones(length, dtype=bool)
        for p in self.spec.preconditions:
            pre &= np.asarray(ev(p.expr), dtype=bool)
        if mask_warmup:
            pre &= np.arange(length) >= self.warmup

        soft = [inv for inv in self.spec.invariants if inv.tier is InvariantTier.SOFT and inv.expr is not None]
        soft_mat = np.zeros((length, len(soft)), dtype=bool)
        for j, inv in enumerate(soft):
            soft_mat[:, j] = np.asarray(ev(inv.expr), dtype=bool)  # type: ignore[arg-type]

        alpha_signal = np.where(pre, target, 0.0)
        trend_conf = self._trend_confidence(env)
        mom_rev = causal_rolling_autocorr(self._log_returns(env["close"]), self.signal_config.medium_window)

        signal = np.stack([alpha_signal, pre.astype(np.float64), trend_conf, mom_rev], axis=1)
        signal = np.nan_to_num(signal, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        return StrategySignals(
            signal=signal,
            alpha_raw=alpha,
            target=target,
            precondition=pre,
            soft_satisfaction=soft_mat,
            soft_labels=tuple(inv.label for inv in soft),
            features=feats,
        )

    def __call__(self, close: np.ndarray, volume: np.ndarray | None = None, **kwargs: Any) -> np.ndarray:
        """返回 ``(T, 4)`` 参考信号矩阵（float32）。"""
        return self.run(close, volume, **kwargs).signal

    def latest(self, close: np.ndarray, volume: np.ndarray | None = None, **kwargs: Any) -> np.ndarray:
        """在线使用：给定截至当前时刻的历史，返回最新一行信号 ``(4,)``。"""
        return self.run(close, volume, **kwargs).signal[-1]

    # ---- 辅助通道 ----
    @staticmethod
    def _log_returns(close: np.ndarray) -> np.ndarray:
        lp = np.log(np.maximum(close, 1e-12))
        r = np.zeros_like(lp)
        r[1:] = np.diff(lp)
        return r

    @staticmethod
    def _trend_confidence(env: Mapping[str, np.ndarray]) -> np.ndarray:
        er = np.clip(env["med_er"], 0.0, 1.0)
        ms, ls = np.tanh(env["med_slope"]), np.tanh(env["long_slope"])
        strength = 0.5 * (np.abs(ms) + np.abs(ls))
        agreement = np.where(np.sign(ms) * np.sign(ls) > 0, 1.0, 0.5)
        return np.clip(er * strength * agreement, 0.0, 1.0)

    def __repr__(self) -> str:
        return f"CompiledStrategy(name={self.name!r}, warmup={self.warmup}, terminals={sorted(self.required_terminals)})"


# ---------------------------------------------------------------------------
# 编译入口
# ---------------------------------------------------------------------------


def _apply_overrides(spec: StrategySpec, overrides: Mapping[str, Any] | None) -> StrategySpec:
    """用新的参数取值替换默认值（必须落在声明区间内）。"""
    if not overrides:
        return spec
    decls = spec.param_map()
    unknown = set(overrides) - set(decls)
    if unknown:
        raise StrategyError(f"未知参数: {sorted(unknown)}")
    new_params = []
    for p in spec.parameters:
        if p.name not in overrides:
            new_params.append(p)
            continue
        v = overrides[p.name]
        if p.ptype == "bool":
            v = bool(v)
        else:
            v = float(v)
            if p.ptype == "int":
                if v != math.floor(v):
                    raise StrategyError(f"int 参数 {p.name} 必须取整数")
                v = int(v)
            if p.has_range and not (p.lower <= v <= p.upper):  # type: ignore[operator]
                raise StrategyError(f"参数 {p.name}={v} 超出声明区间 [{p.lower}, {p.upper}]")
        new_params.append(dataclasses.replace(p, default=v))
    return dataclasses.replace(spec, parameters=tuple(new_params))


def compile_strategy(
    spec: StrategySpec | str,
    *,
    signal_config: CausalSignalConfig | None = None,
    params: Mapping[str, Any] | None = None,
    check_invariants: bool = True,
    limits: HardLimits | None = None,
    timeout_ms: int = 10_000,
) -> CompiledStrategy:
    """编译策略。因果证明失败一律拒绝编译；``check_invariants`` 时还要求 Z3 硬约束可行。"""
    if isinstance(spec, str):
        from financetransform.strategy.grammar import parse_strategy

        spec = parse_strategy(spec)
    spec = _apply_overrides(spec, params)
    typecheck_spec(spec)
    proof = verify_causality(spec, timeout_ms=timeout_ms)
    proof.raise_if_failed()
    inv_report: InvariantReport | None = None
    if check_invariants:
        inv_report = verify_invariants_z3(spec, timeout_ms=timeout_ms)
        inv_report.raise_if_failed()
        derived = derive_hard_limits(spec, timeout_ms=timeout_ms)
    else:
        derived = HardLimits()
    return CompiledStrategy(
        spec=spec,
        causality=proof,
        limits=limits or derived,
        invariants=inv_report,
        signal_config=signal_config or CausalSignalConfig(),
    )


__all__ = [
    "SIGNAL_CHANNELS",
    "CompiledStrategy",
    "StrategySignals",
    "causal_delay",
    "causal_ema",
    "causal_rolling_autocorr",
    "causal_rolling_mean",
    "causal_rolling_std",
    "causal_rolling_zscore",
    "compile_strategy",
]

"""运行时硬不变量护盾（Shield）：在网络动作提交交易内核前做数学投影。

任何来自神经网络 / RL Actor 的原始目标权重 ``a`` 都必须经过 :class:`StrategyShield`
投影后才能变成订单意图。投影把 ``a`` 映射到如下可行区间的欧氏最近点::

    B      = [lo_pos, hi_pos]                      # 仓位上下限 + 多空权限
           ∩ [-(L - G_other), +(L - G_other)]      # 杠杆（L=max_leverage, G_other=其他标的总敞口）
    B_cb   = s · B                                 # 熔断缩放：s = Π{shock_scale if |shock|≥θ_s,
                                                   #                 drawdown_scale if dd≥max_drawdown}
    T      = [w_prev - τ, w_prev + τ]              # 换手率（τ = max_turnover）
    A      = B_cb ∩ T                              # 最终可行集
    Π(a)   = clip(a, A)                            # 区间上的欧氏投影 = 截断

性质（单元测试用 hypothesis 验证）：

1. **安全性**：``Π(a) ∈ B_cb`` 恒成立（仓位、多空、杠杆、熔断 100% 满足）；
2. **换手约束**：若 ``w_prev ∈ B_cb``，则 ``A ≠ ∅`` 且 ``|Π(a) - w_prev| ≤ τ``；
3. **最小干预**：``a ∈ A`` 时 ``Π(a) = a``；
4. **幂等**：``Π(Π(a)) = Π(a)``（同一上下文）；
5. **单调**：``a₁ ≤ a₂ ⟹ Π(a₁) ≤ Π(a₂)``。

当熔断导致 ``B_cb ∩ T = ∅``（上一时刻仓位已在新安全区外）时，按「安全优先」原则
取 ``B_cb`` 中离 ``w_prev`` 最近的点，并在结果中标记 ``turnover_relaxed``。
由于 0 始终属于 ``B``（领域公理 ``min_position ≤ 0 ≤ max_position``），缩放与求交总是良定义的。
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from financetransform.domain import OrderIntent, PortfolioSnapshot, RiskDecision, RiskState
from financetransform.strategy.ast_ir import StrategySpec
from financetransform.strategy.verifier import HardLimits, derive_hard_limits

if TYPE_CHECKING:  # pragma: no cover
    import torch

_TOL = 1e-12


@dataclass(frozen=True, slots=True)
class ShieldContext:
    """投影所需的运行时状态。

    - ``current_weight``：上一时刻已提交的目标权重 ``w_prev``；
    - ``drawdown``：账户当前回撤（取绝对值，兼容正 / 负号约定）；
    - ``shockwave``：当前冲击波强度（``CausalSignalProcessor`` 的 ``shockwave_intensity``）；
    - ``other_gross``：其他标的的总敞口（权重绝对值之和），用于组合级杠杆约束。
    """

    current_weight: float = 0.0
    drawdown: float = 0.0
    shockwave: float = 0.0
    other_gross: float = 0.0

    @staticmethod
    def from_snapshot(snapshot: PortfolioSnapshot, instrument: str, shockwave: float = 0.0) -> "ShieldContext":
        """从账户快照构造上下文：权重 = 持仓 × 标记价 / 权益。"""
        equity = snapshot.equity if abs(snapshot.equity) > _TOL else _TOL

        def weight(inst: str) -> float:
            qty = snapshot.positions.get(inst, 0.0)
            px = snapshot.mark_prices.get(inst, snapshot.avg_entry_prices.get(inst, 0.0))
            return qty * px / equity

        other = sum(abs(weight(i)) for i in snapshot.positions if i != instrument)
        return ShieldContext(
            current_weight=weight(instrument),
            drawdown=abs(snapshot.drawdown),
            shockwave=shockwave,
            other_gross=other,
        )


@dataclass(frozen=True, slots=True)
class ShieldResult:
    """单次投影结果。"""

    weight: float
    raw_weight: float
    lower: float
    upper: float
    clamped: bool
    reasons: tuple[str, ...] = ()
    breaker_scale: float = 1.0
    turnover_relaxed: bool = False


class StrategyShield:
    """硬不变量投影护盾。"""

    def __init__(self, limits: HardLimits | None = None) -> None:
        self.limits = limits or HardLimits()

    @classmethod
    def from_spec(cls, spec: StrategySpec, *, timeout_ms: int = 10_000) -> "StrategyShield":
        """由策略硬约束经 Z3 推导限额后构造护盾。"""
        return cls(derive_hard_limits(spec, timeout_ms=timeout_ms))

    # ------------------------------------------------------------------
    # 可行域
    # ------------------------------------------------------------------
    def position_box(self, other_gross: float = 0.0) -> tuple[float, float]:
        """仓位 + 多空 + 杠杆约束下的静态区间 ``B``（总包含 0）。"""
        lim = self.limits
        lo = lim.min_position if lim.allow_short else max(lim.min_position, 0.0)
        hi = lim.max_position
        room = max(lim.max_leverage - max(other_gross, 0.0), 0.0)
        lo, hi = max(lo, -room), min(hi, room)
        return min(lo, 0.0), max(hi, 0.0)

    def breaker_scale(self, drawdown: float = 0.0, shockwave: float = 0.0) -> tuple[float, tuple[str, ...]]:
        """熔断缩放系数 ``s`` 与触发原因。"""
        lim = self.limits
        scale = 1.0
        reasons: list[str] = []
        if math.isfinite(shockwave) and abs(shockwave) >= lim.shock_threshold:
            scale *= lim.shock_scale
            reasons.append("shock_breaker")
        elif not math.isfinite(shockwave):
            scale *= lim.shock_scale
            reasons.append("shock_breaker_nonfinite")
        dd = abs(drawdown) if math.isfinite(drawdown) else float("inf")
        if dd >= lim.max_drawdown:
            scale *= lim.drawdown_scale
            reasons.append("drawdown_breaker")
        return scale, tuple(reasons)

    def safe_box(self, ctx: ShieldContext) -> tuple[float, float, float, tuple[str, ...]]:
        """熔断后的安全区间 ``B_cb = s · B``。"""
        lo, hi = self.position_box(ctx.other_gross)
        s, reasons = self.breaker_scale(ctx.drawdown, ctx.shockwave)
        return lo * s, hi * s, s, reasons

    def feasible_interval(self, ctx: ShieldContext) -> tuple[float, float, bool]:
        """最终可行区间 ``A``；第三个返回值表示是否因安全优先放宽了换手约束。"""
        lo, hi, _, _ = self.safe_box(ctx)
        prev = ctx.current_weight if math.isfinite(ctx.current_weight) else 0.0
        tau = self.limits.max_turnover
        t_lo, t_hi = prev - tau, prev + tau
        a_lo, a_hi = max(lo, t_lo), min(hi, t_hi)
        if a_lo <= a_hi + _TOL:
            return a_lo, max(a_lo, a_hi), False
        # B_cb ∩ T = ∅：安全优先，取 B_cb 中最接近 w_prev 的点
        nearest = min(max(prev, lo), hi)
        return nearest, nearest, True

    # ------------------------------------------------------------------
    # 投影
    # ------------------------------------------------------------------
    def project(self, raw_weight: float, ctx: ShieldContext | None = None) -> ShieldResult:
        """把原始动作投影到可行集（标量版本）。非有限动作视为「保持上一仓位」。"""
        ctx = ctx or ShieldContext()
        lo, hi, relaxed = self.feasible_interval(ctx)
        _, _, scale, reasons = self.safe_box(ctx)
        reasons_l = list(reasons)
        raw = float(raw_weight)
        cand = raw
        if not math.isfinite(raw):
            cand = ctx.current_weight if math.isfinite(ctx.current_weight) else 0.0
            reasons_l.append("nonfinite_action")
        out = min(max(cand, lo), hi)
        clamped = (not math.isfinite(raw)) or abs(out - raw) > _TOL
        if clamped:
            if cand > hi + _TOL:
                reasons_l.append("upper_bound")
            elif cand < lo - _TOL:
                reasons_l.append("lower_bound")
        if relaxed:
            reasons_l.append("turnover_relaxed")
        return ShieldResult(
            weight=out,
            raw_weight=raw,
            lower=lo,
            upper=hi,
            clamped=clamped,
            reasons=tuple(dict.fromkeys(reasons_l)),
            breaker_scale=scale,
            turnover_relaxed=relaxed,
        )

    def project_batch(
        self,
        raw_weights: np.ndarray,
        current_weight: np.ndarray | float = 0.0,
        drawdown: np.ndarray | float = 0.0,
        shockwave: np.ndarray | float = 0.0,
        other_gross: np.ndarray | float = 0.0,
    ) -> np.ndarray:
        """向量化投影（numpy），与 :meth:`project` 逐元素等价。"""
        lo, hi = self._batch_bounds(raw_weights, current_weight, drawdown, shockwave, other_gross)
        raw = np.asarray(raw_weights, dtype=np.float64)
        prev = np.broadcast_to(np.asarray(current_weight, dtype=np.float64), raw.shape)
        prev = np.where(np.isfinite(prev), prev, 0.0)
        cand = np.where(np.isfinite(raw), raw, prev)
        return np.minimum(np.maximum(cand, lo), hi)

    def project_torch(
        self,
        actions: "torch.Tensor",
        current_weight: "torch.Tensor | float" = 0.0,
        drawdown: "torch.Tensor | float" = 0.0,
        shockwave: "torch.Tensor | float" = 0.0,
        other_gross: "torch.Tensor | float" = 0.0,
    ) -> "torch.Tensor":
        """可微版本（PyTorch）：可行域内梯度为 1，越界方向梯度为 0（与 clamp 相同）。"""
        import torch

        def as_t(v: Any) -> torch.Tensor:
            return torch.as_tensor(v, dtype=actions.dtype, device=actions.device).expand_as(actions)

        prev = torch.nan_to_num(as_t(current_weight), nan=0.0, posinf=0.0, neginf=0.0)
        dd = as_t(drawdown).abs()
        shock = as_t(shockwave)
        og = as_t(other_gross).clamp_min(0.0)
        lim = self.limits

        base_lo = lim.min_position if lim.allow_short else max(lim.min_position, 0.0)
        room = (lim.max_leverage - og).clamp_min(0.0)
        lo = torch.maximum(torch.full_like(actions, base_lo), -room).clamp_max(0.0)
        hi = torch.minimum(torch.full_like(actions, lim.max_position), room).clamp_min(0.0)

        shock_hit = (shock.abs() >= lim.shock_threshold) | ~torch.isfinite(shock)
        dd_hit = (dd >= lim.max_drawdown) | ~torch.isfinite(dd)
        scale = torch.where(shock_hit, torch.full_like(actions, lim.shock_scale), torch.ones_like(actions))
        scale = scale * torch.where(dd_hit, torch.full_like(actions, lim.drawdown_scale), torch.ones_like(actions))
        lo, hi = lo * scale, hi * scale

        t_lo, t_hi = prev - lim.max_turnover, prev + lim.max_turnover
        a_lo, a_hi = torch.maximum(lo, t_lo), torch.minimum(hi, t_hi)
        empty = a_lo > a_hi + _TOL
        nearest = torch.minimum(torch.maximum(prev, lo), hi)
        a_lo = torch.where(empty, nearest, a_lo)
        a_hi = torch.where(empty, nearest, torch.maximum(a_lo, a_hi))
        cand = torch.where(torch.isfinite(actions), actions, prev)
        return torch.minimum(torch.maximum(cand, a_lo), a_hi)

    def _batch_bounds(
        self,
        raw: Any,
        current_weight: Any,
        drawdown: Any,
        shockwave: Any,
        other_gross: Any,
    ) -> tuple[np.ndarray, np.ndarray]:
        lim = self.limits
        shape = np.shape(raw)
        prev = np.broadcast_to(np.asarray(current_weight, dtype=np.float64), shape)
        prev = np.where(np.isfinite(prev), prev, 0.0)
        dd = np.abs(np.broadcast_to(np.asarray(drawdown, dtype=np.float64), shape))
        shock = np.broadcast_to(np.asarray(shockwave, dtype=np.float64), shape)
        og = np.maximum(np.broadcast_to(np.asarray(other_gross, dtype=np.float64), shape), 0.0)

        base_lo = lim.min_position if lim.allow_short else max(lim.min_position, 0.0)
        room = np.maximum(lim.max_leverage - og, 0.0)
        lo = np.minimum(np.maximum(base_lo, -room), 0.0)
        hi = np.maximum(np.minimum(lim.max_position, room), 0.0)

        with np.errstate(invalid="ignore"):
            shock_hit = ~np.isfinite(shock) | (np.abs(shock) >= lim.shock_threshold)
            dd_hit = ~np.isfinite(dd) | (dd >= lim.max_drawdown)
        scale = np.where(shock_hit, lim.shock_scale, 1.0) * np.where(dd_hit, lim.drawdown_scale, 1.0)
        lo, hi = lo * scale, hi * scale

        t_lo, t_hi = prev - lim.max_turnover, prev + lim.max_turnover
        a_lo, a_hi = np.maximum(lo, t_lo), np.minimum(hi, t_hi)
        empty = a_lo > a_hi + _TOL
        nearest = np.minimum(np.maximum(prev, lo), hi)
        a_lo = np.where(empty, nearest, a_lo)
        a_hi = np.where(empty, nearest, np.maximum(a_lo, a_hi))
        return a_lo, a_hi

    # ------------------------------------------------------------------
    # 校验与领域对接
    # ------------------------------------------------------------------
    def check(self, weight: float, ctx: ShieldContext | None = None, *, tol: float = 1e-9) -> bool:
        """后验检查：``weight`` 是否满足全部硬约束（安全区 + 可满足时的换手约束）。"""
        ctx = ctx or ShieldContext()
        if not math.isfinite(weight):
            return False
        lo, hi, _, _ = self.safe_box(ctx)
        if not (lo - tol <= weight <= hi + tol):
            return False
        a_lo, a_hi, relaxed = self.feasible_interval(ctx)
        return relaxed or (a_lo - tol <= weight <= a_hi + tol)

    def to_risk_decision(self, result: ShieldResult) -> RiskDecision:
        """把投影结果映射为领域层 :class:`RiskDecision`。"""
        if result.breaker_scale <= _TOL:
            state = RiskState.HALTED if abs(result.weight) <= _TOL else RiskState.REDUCE_ONLY
        elif result.breaker_scale < 1.0:
            state = RiskState.REDUCE_ONLY
        else:
            state = RiskState.NORMAL
        return RiskDecision(
            approved=True,
            risk_state=state,
            adjusted_target_weight=result.weight,
            reasons=result.reasons,
            shield_clamped=result.clamped,
        )

    def apply_intent(self, intent: OrderIntent, ctx: ShieldContext | None = None) -> tuple[OrderIntent, RiskDecision]:
        """对订单意图执行投影，返回修正后的意图与风控结论（原始权重写入 metadata）。"""
        result = self.project(intent.target_weight, ctx)
        meta = dict(intent.metadata)
        meta.update(
            {
                "shield_raw_target_weight": result.raw_weight,
                "shield_bounds": (result.lower, result.upper),
                "shield_reasons": result.reasons,
            }
        )
        new_intent = dataclasses.replace(intent, target_weight=result.weight, metadata=meta)
        return new_intent, self.to_risk_decision(result)


__all__ = ["ShieldContext", "ShieldResult", "StrategyShield"]

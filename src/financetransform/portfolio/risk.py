"""逐笔目标权重投影与锁存式回撤熔断。"""

from dataclasses import dataclass
from math import isclose, isfinite

from ..domain import PortfolioSnapshot, RiskDecision, RiskState


@dataclass(frozen=True, slots=True)
class RiskLimits:
    max_instrument_weight: float = 1.0
    max_gross_leverage: float = 1.0
    max_turnover: float = 1.0
    reduce_drawdown: float = 0.10
    halt_drawdown: float = 0.20

    def __post_init__(self) -> None:
        limits = self.max_instrument_weight, self.max_gross_leverage, self.max_turnover
        if not all(isfinite(limit) and limit > 0 for limit in limits) or not (
            0 < self.reduce_drawdown < self.halt_drawdown <= 1
        ):
            raise ValueError("风控上限或回撤阈值非法")


class RiskManager:
    """一次决策一次换手预算；熔断不因价格反弹自动解除。"""

    def __init__(self, limits: RiskLimits | None = None) -> None:
        self.limits = limits or RiskLimits()
        self._state = RiskState.NORMAL

    @property
    def state(self) -> RiskState:
        return self._state

    def update(self, snapshot: PortfolioSnapshot) -> RiskState:
        if (not all(map(isfinite, (snapshot.equity, snapshot.drawdown, snapshot.gross_exposure)))
                or snapshot.equity <= 0 or snapshot.drawdown >= self.limits.halt_drawdown):
            self._state = RiskState.HALTED
        elif self._state == RiskState.NORMAL and snapshot.drawdown >= self.limits.reduce_drawdown:
            self._state = RiskState.REDUCE_ONLY
        return self._state

    def check(
        self,
        snapshot: PortfolioSnapshot,
        instrument: str,
        target_weight: float,
        *,
        safe_bounds: tuple[float, float] | None = None,
    ) -> RiskDecision:
        """在当前标记价下限制单品种、动态安全区间、总杠杆及单步换手。"""
        if self.update(snapshot) == RiskState.HALTED:
            return RiskDecision(False, self.state, 0.0, ("halted",), True)
        mark = snapshot.mark_prices.get(instrument, 0.0)
        if not isfinite(mark) or mark <= 0 or not isfinite(target_weight):
            return RiskDecision(False, self.state, 0.0, ("invalid_input",), True)
        current = snapshot.positions.get(instrument, 0.0) * mark / snapshot.equity
        if not isfinite(current):
            return RiskDecision(False, self.state, 0.0, ("invalid_position",), True)
        other = max(0.0, snapshot.gross_exposure / snapshot.equity - abs(current))
        limits = self.limits
        reasons = []
        adjusted = target_weight
        if self.state == RiskState.REDUCE_ONLY:
            if current * target_weight <= 0:
                adjusted = 0.0
            elif abs(target_weight) > abs(current):
                adjusted = current
            if adjusted != target_weight:
                reasons.append("reduce_only")

        for cap, name in (
            (limits.max_instrument_weight, "instrument"),
            (max(0.0, limits.max_gross_leverage - other), "leverage"),
        ):
            if abs(adjusted) > cap:
                adjusted = min(cap, max(-cap, adjusted))
                reasons.append(name)

        lev_cap = max(0.0, limits.max_gross_leverage - other)
        box_lo = max(-limits.max_instrument_weight, -lev_cap)
        box_hi = min(limits.max_instrument_weight, lev_cap)
        if safe_bounds is not None:
            s_lo, s_hi = float(safe_bounds[0]), float(safe_bounds[1])
            if not (isfinite(s_lo) and isfinite(s_hi) and s_lo <= s_hi):
                return RiskDecision(False, self.state, 0.0, ("invalid_safe_bounds",), True)
            box_lo = max(box_lo, s_lo)
            box_hi = min(box_hi, s_hi)
            if box_lo > box_hi:
                box_lo = box_hi = 0.0
            if adjusted < box_lo or adjusted > box_hi:
                adjusted = min(box_hi, max(box_lo, adjusted))
                reasons.append("shield_safe_bounds")

        # 价格漂移或动态熔断可使安全区与换手区间不相交；此时优先恢复安全区硬上限。
        if abs(adjusted - current) > limits.max_turnover:
            adjusted = current + (limits.max_turnover if adjusted > current else -limits.max_turnover)
            if adjusted < box_lo or adjusted > box_hi:
                adjusted = min(box_hi, max(box_lo, adjusted))
                reasons.append("turnover_relaxed")
            else:
                reasons.append("turnover")
        approved = not isclose(adjusted, current, abs_tol=1e-12) or not reasons
        return RiskDecision(approved, self.state, adjusted, tuple(reasons), bool(reasons))

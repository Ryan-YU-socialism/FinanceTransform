"""保守开盘撮合。每个委托只参加下一次开盘竞价，未成交余量撤销。"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, log, sqrt
from statistics import pstdev

from ..causal import CausalMarketView
from ..causal.barrier import validate_bar
from ..domain import ExecutionEvent, Order, OrderSide, OrderStatus, OrderType, PointInTimeBar


@dataclass(frozen=True, slots=True)
class MatchingConfig:
    """费用以基点计。默认 event_ns 为开盘、available_ns 为完整 K 线首次可见时间。

    若 event_ns 为收盘时间，须指定对应的 bar_duration_ns。开盘与提交同刻时
    保守认定错过开盘，不以未来收盘价补成交。
    """

    fee_bps: float = 4.0
    spread_bps: float = 2.0
    slippage_bps: float = 1.0
    impact_coefficient: float = 0.1
    max_participation: float = 0.1
    latency_ns: int = 0
    bar_duration_ns: int = 0

    def __post_init__(self) -> None:
        costs = self.fee_bps, self.spread_bps, self.slippage_bps, self.impact_coefficient
        if not all(isfinite(cost) and cost >= 0 for cost in costs) or not 0 < self.max_participation <= 1:
            raise ValueError("费用参数或成交参与率非法")
        if not all(isinstance(value, int) and value >= 0 for value in (self.latency_ns, self.bar_duration_ns)):
            raise ValueError("延迟和周期必须为非负整数纳秒")


@dataclass(frozen=True, slots=True)
class OpeningQuote:
    """开盘 L1 快照；没有真实深度时使用上一根已知成交量作保守代理。"""

    instrument: str
    timestamp_ns: int
    bid: float
    ask: float
    bid_size: float
    ask_size: float

    def __post_init__(self) -> None:
        if not all(map(isfinite, (self.bid, self.ask, self.bid_size, self.ask_size))) or not (
            0 < self.bid <= self.ask and min(self.bid_size, self.ask_size) >= 0
        ):
            raise ValueError("无效开盘报价")


def validate_order(order: Order) -> None:
    if (not order.instrument or not order.client_order_id or not isinstance(order.side, OrderSide)
            or not isinstance(order.order_type, OrderType) or not isinstance(order.submit_ns, int)
            or order.submit_ns < 0 or not isfinite(order.quantity) or order.quantity <= 0):
        raise ValueError("订单标识、方向、类型、数量或时间非法")
    if order.order_type == OrderType.LIMIT:
        if order.limit_price is None or not isfinite(order.limit_price) or order.limit_price <= 0:
            raise ValueError("限价单须有正的有限限价")
    elif order.limit_price is not None:
        raise ValueError("市价单不可包含限价")


class NextBarMatchingEngine:
    """按提交顺序共享流动性；只使用下一根开盘价，不使用其收盘、极值或全期量。"""

    def __init__(self, config: MatchingConfig | None = None, *, venue: str = "SIM") -> None:
        self.config = config or MatchingConfig()
        self.venue = venue
        self._pending: dict[str, Order] = {}
        self._orders: dict[str, Order] = {}
        self._last: dict[str, ExecutionEvent] = {}
        self._processed: dict[str, int] = {}

    def _event(self, order: Order, status: OrderStatus, timestamp: int, quantity: float = 0.0,
               price: float = 0.0, slippage: float = 0.0, impact: float = 0.0) -> ExecutionEvent:
        event = ExecutionEvent(
            execution_id=f"{self.venue}:{order.client_order_id}:{status.value}",
            client_order_id=order.client_order_id, instrument=order.instrument, side=order.side,
            status=status, filled_qty=quantity, fill_price=price,
            fee=price * quantity * self.config.fee_bps / 10_000,
            slippage_cost=slippage * quantity, impact_cost=impact * quantity,
            timestamp_ns=timestamp, venue=self.venue,
        )
        self._last[order.client_order_id] = event
        return event

    def submit(self, order: Order) -> ExecutionEvent:
        validate_order(order)
        key = order.client_order_id
        if key in self._orders:
            if self._orders[key] != order:
                raise ValueError("同一 client_order_id 不可改变订单内容")
            return self._last[key]
        if order.submit_ns < self._processed.get(order.instrument, -1):
            raise ValueError("不可回填历史订单")
        self._orders[key] = self._pending[key] = order
        return self._event(order, OrderStatus.SUBMITTED, order.submit_ns)

    def on_bar(self, previous: CausalMarketView, bar: PointInTimeBar, *, position: float = 0.0,
               quote: OpeningQuote | None = None) -> tuple[ExecutionEvent, ...]:
        validate_bar(bar)
        symbol = bar.instrument
        if (symbol != previous.instrument or bar.available_ns <= previous.as_of_ns
                or bar.event_ns <= previous.latest.event_ns or not isfinite(position)
                or previous.as_of_ns < self._processed.get(symbol, -1)):
            raise ValueError("非后续行情、重复撮合或品种/持仓非法")
        config = self.config
        opening = bar.event_ns - config.bar_duration_ns
        if quote and (quote.instrument != symbol or quote.timestamp_ns != opening):
            raise ValueError("报价与开盘时点或品种不符")
        volume = previous.latest.volume
        capacity = volume * config.max_participation
        depth = {OrderSide.BUY: quote.ask_size if quote else capacity,
                 OrderSide.SELL: quote.bid_size if quote else capacity}
        closes = [row.close for row in previous.bars]
        returns = [log(after / before) for before, after in zip(closes, closes[1:])]
        volatility = pstdev(returns) if len(returns) > 1 else 0.0
        mid = (quote.ask + quote.bid) / 2 if quote else bar.open
        half_spread = ((quote.ask - quote.bid) / 2 if quote else
                       mid * (previous.latest.spread_bps or config.spread_bps) / 20_000)
        slippage = half_spread + mid * config.slippage_bps / 10_000
        events = []
        for key, order in tuple(self._pending.items()):
            if order.instrument != symbol or order.submit_ns > previous.as_of_ns:
                continue
            del self._pending[key]
            sign = 1 if order.side == OrderSide.BUY else -1
            quantity = min(order.quantity, capacity, depth[order.side])
            if order.reduce_only:
                quantity = min(quantity, max(0.0, -sign * position))
            # 延迟导致错过开盘时不回溯成交；本轮 IOC 在结果可见时作废。
            if opening <= previous.as_of_ns or opening <= order.submit_ns + config.latency_ns:
                events.append(self._event(order, OrderStatus.CANCELLED, bar.available_ns))
                continue
            impact = mid * config.impact_coefficient * volatility * sqrt(quantity / volume) if volume else 0.0
            price = mid + sign * (slippage + impact)
            if quantity <= 0 or not isfinite(price) or price <= 0 or (
                order.limit_price is not None and sign * (price - order.limit_price) > 0
            ):
                events.append(self._event(order, OrderStatus.CANCELLED, opening))
                continue
            capacity -= quantity
            depth[order.side] -= quantity
            position += sign * quantity
            status = OrderStatus.FILLED if quantity == order.quantity else OrderStatus.PARTIAL
            events.append(self._event(order, status, opening, quantity, price, slippage, impact))
            if status == OrderStatus.PARTIAL:
                events.append(self._event(order, OrderStatus.CANCELLED, opening))
        self._processed[symbol] = bar.available_ns
        return tuple(events)

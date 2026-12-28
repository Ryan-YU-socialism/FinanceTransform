"""同步提交适配器。远端返回下单时的回报，而非保证成交；异步回报须另行对账。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from math import isfinite
from threading import Lock
from time import time_ns
from typing import Protocol, runtime_checkable

from ..causal import CausalMarketView
from ..domain import ExecutionEvent, Order, OrderStatus, OrderType, PointInTimeBar, RunMode
from ..simulation.matching import MatchingConfig, NextBarMatchingEngine, OpeningQuote, validate_order


@runtime_checkable
class ExecutionAdapter(Protocol):
    """使用同一份不可变订单和标准回报；调用者必须先通过风控。"""

    mode: RunMode

    def submit(self, order: Order) -> ExecutionEvent: ...


class SimulatedExecutionAdapter:
    mode = RunMode.BACKTEST
    venue = "SIM"

    def __init__(self, config: MatchingConfig | None = None) -> None:
        self._engine = NextBarMatchingEngine(config, venue=self.venue)

    def submit(self, order: Order) -> ExecutionEvent:
        return self._engine.submit(order)

    def on_bar(self, previous: CausalMarketView, bar: PointInTimeBar, *, position: float = 0.0,
               quote: OpeningQuote | None = None) -> tuple[ExecutionEvent, ...]:
        return self._engine.on_bar(previous, bar, position=position, quote=quote)


class LocalPaperAdapter(SimulatedExecutionAdapter):
    """实时行情由调用方推送，绝不访问经纪商或网络。"""

    mode = RunMode.PAPER
    venue = "LOCAL_PAPER"


class _RemoteAdapter(ABC):
    """同实例串行幂等。网络异常时保留占位，禁止在订单状态未知时盲目重送。"""

    def __init__(self, paper: bool, allow_live: bool, venue: str) -> None:
        if not isinstance(paper, bool) or (not paper and allow_live is not True):
            raise PermissionError("默认禁止实盘；需显式关闭纸盘并指定 allow_live=True")
        self.mode = RunMode.PAPER if paper else RunMode.LIVE
        self.venue = venue
        self._lock = Lock()
        self._orders: dict[str, Order] = {}
        self._events: dict[str, ExecutionEvent] = {}

    def submit(self, order: Order) -> ExecutionEvent:
        validate_order(order)
        key = order.client_order_id
        with self._lock:
            if key in self._orders:
                if self._orders[key] != order:
                    raise ValueError("同一 client_order_id 不可改变订单内容")
                if key not in self._events:
                    raise RuntimeError("订单状态未知，请先按 client_order_id 在交易所对账")
                return self._events[key]
            self._orders[key] = order
            event = self._send(order)
            self._events[key] = event
            return event

    @abstractmethod
    def _send(self, order: Order) -> ExecutionEvent: ...

    def _receipt(self, order: Order, status: str, quantity: float, average: float, fee: float,
                 remote_id: str | None) -> ExecutionEvent:
        if remote_id and remote_id != order.client_order_id:
            raise ValueError("回报中的 client_order_id 与请求不符")
        if (not all(map(isfinite, (quantity, average, fee))) or quantity < 0
                or quantity > order.quantity or (quantity > 0 and average <= 0)):
            raise ValueError("成交回报缺失或非法，请先对账")
        if quantity:
            state = OrderStatus.FILLED if quantity == order.quantity else OrderStatus.PARTIAL
        elif status in ("rejected", "denied"):
            state = OrderStatus.REJECTED
        elif status in ("canceled", "cancelled", "expired", "replaced"):
            state = OrderStatus.CANCELLED
        elif status in ("filled", "partially_filled", "closed"):
            raise ValueError("成交回报缺少成交量，请先对账")
        else:
            state = OrderStatus.SUBMITTED
        return ExecutionEvent(
            execution_id=f"{self.venue}:{order.client_order_id}:submit",
            client_order_id=order.client_order_id, instrument=order.instrument, side=order.side,
            status=state, filled_qty=quantity, fill_price=average, fee=fee, slippage_cost=0.0,
            impact_cost=0.0, timestamp_ns=time_ns(), venue=self.venue,
        )


class CCXTExecutionAdapter(_RemoteAdapter):
    """CCXT 统一接口；沙盒不受支持时由交易所实现抛错，不回退到实盘。"""

    def __init__(self, exchange_id: str, *, api_key: str, secret: str,
                 sandbox: bool = True, allow_live: bool = False) -> None:
        super().__init__(sandbox, allow_live, exchange_id)
        import ccxt

        if exchange_id not in ccxt.exchanges:
            raise ValueError("未知 CCXT 交易所")
        self._client = getattr(ccxt, exchange_id)({"apiKey": api_key, "secret": secret, "enableRateLimit": True})
        if sandbox:
            self._client.set_sandbox_mode(True)
            if getattr(self._client, "isSandboxModeEnabled", False) is not True:
                raise PermissionError("交易所未确认启用沙盒，拒绝下单")

    def _send(self, order: Order) -> ExecutionEvent:
        params = {"clientOrderId": order.client_order_id}
        if order.reduce_only:
            params["reduceOnly"] = True
        reply = self._client.create_order(
            symbol=order.instrument, type=order.order_type.value.lower(), side=order.side.value.lower(),
            amount=order.quantity, price=order.limit_price, params=params,
        )
        # 只记录报价币费用，不把其他币种的数额直接加到现金账本。
        fees = reply.get("fees") or ([reply["fee"]] if reply.get("fee") else [])
        quote_currency = order.instrument.split(":")[0].split("/")[-1]
        if any(item.get("currency") not in (None, quote_currency) for item in fees):
            raise ValueError("非报价币手续费需要先换算并对账")
        return self._receipt(
            order, reply.get("status"), float(reply.get("filled") or 0),
            float(reply.get("average") or 0), sum(float(item["cost"]) for item in fees),
            reply.get("clientOrderId"),
        )


class AlpacaExecutionAdapter(_RemoteAdapter):
    """使用 alpaca-py 官方纸盘/实盘端点，不接受自定义 URL 覆盖。"""

    def __init__(self, *, api_key: str, secret_key: str, paper: bool = True,
                 allow_live: bool = False) -> None:
        super().__init__(paper, allow_live, "ALPACA")
        from alpaca.trading.client import TradingClient

        self._client = TradingClient(api_key=api_key, secret_key=secret_key, paper=paper)

    def _send(self, order: Order) -> ExecutionEvent:
        from alpaca.trading.enums import OrderSide, TimeInForce
        from alpaca.trading.requests import LimitOrderRequest, MarketOrderRequest

        if order.reduce_only:
            raise ValueError("Alpaca 普通订单不支持原子 reduce_only，拒绝降级")
        args = dict(symbol=order.instrument, qty=order.quantity, side=OrderSide(order.side.value.lower()),
                    time_in_force=TimeInForce.GTC if "/" in order.instrument else TimeInForce.DAY,
                    client_order_id=order.client_order_id)
        request = (LimitOrderRequest(limit_price=order.limit_price, **args)
                   if order.order_type == OrderType.LIMIT else MarketOrderRequest(**args))
        reply = self._client.submit_order(order_data=request)
        return self._receipt(order, reply.status.value, float(reply.filled_qty or 0),
                             float(reply.filled_avg_price or 0), 0.0, reply.client_order_id)

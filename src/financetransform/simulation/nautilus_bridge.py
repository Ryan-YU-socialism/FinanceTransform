"""在真实 NautilusTrader 内核重放预先确定的订单，校验生命周期而非拟合本地成本。"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from math import isfinite
from typing import TYPE_CHECKING

from ..causal.barrier import validate_bar
from ..domain import Order, OrderSide, OrderType, PointInTimeBar
from .matching import validate_order

if TYPE_CHECKING:
    from nautilus_trader.model.instruments import Instrument


@dataclass(frozen=True, slots=True)
class NautilusOrderTrace:
    client_order_id: str
    status: str
    events: tuple[str, ...]
    filled_qty: float
    average_price: float | None
    last_ns: int


@dataclass(frozen=True, slots=True)
class NautilusReport:
    iterations: int
    total_events: int
    total_orders: int
    total_positions: int
    orders: tuple[NautilusOrderTrace, ...]


class NautilusBacktestBridge:
    """单品种、线性 USDT/USD 等报价币保证金账户的验证适配器。

    外部 Bar 仅用于回放；开盘价单独生成 L1 事件，禁止引擎用同柱收盘成交。
    输入为单一版本、按时发布的 K 线，周期标签默认为一分钟。
    """

    def __init__(self, *, initial_cash: float = 100_000.0, instrument: Instrument | None = None,
                 bar_spec: str = "1-MINUTE-LAST", bar_duration_ns: int = 0) -> None:
        if not isfinite(initial_cash) or initial_cash <= 0 or not isinstance(bar_duration_ns, int) or bar_duration_ns < 0:
            raise ValueError("初始资金或 K 线周期非法")
        self.initial_cash = initial_cash
        self.instrument = instrument
        self.bar_spec = bar_spec
        self.bar_duration_ns = bar_duration_ns

    def run(self, bars: Iterable[PointInTimeBar], orders: Iterable[Order]) -> NautilusReport:
        from nautilus_trader.backtest.engine import BacktestEngine
        from nautilus_trader.config import BacktestEngineConfig, LoggingConfig
        from nautilus_trader.model.data import Bar, BarType, QuoteTick
        from nautilus_trader.model.enums import AccountType, OmsType, TimeInForce
        from nautilus_trader.model.enums import OrderSide as NativeSide
        from nautilus_trader.model.identifiers import ClientOrderId
        from nautilus_trader.model.objects import Money
        from nautilus_trader.test_kit.providers import TestInstrumentProvider
        from nautilus_trader.trading.strategy import Strategy

        instrument = self.instrument or TestInstrumentProvider.btcusdt_binance()
        if max(instrument.size_precision, instrument.price_precision) > 9:
            raise ValueError("当前桥接仅支持最多 9 位小数精度")
        rows = tuple(bars)
        if len(rows) < 2:
            raise ValueError("至少需要两根行情")
        symbol = rows[0].instrument
        if symbol.replace("/", "") not in (str(instrument.id), str(instrument.id.symbol)):
            raise ValueError("行情与 Nautilus 标的不一致")
        bar_type = BarType.from_str(f"{instrument.id}-{self.bar_spec}-EXTERNAL")
        quotes = []
        native_bars = []
        openings = {}
        for index, row in enumerate(rows):
            validate_bar(row)
            if row.instrument != symbol or row.revision:
                raise ValueError("验证回放要求同品种、未修订的行情")
            prices = [instrument.make_price(value) for value in (row.open, row.high, row.low, row.close)]
            if min(map(float, prices)) <= 0:
                raise ValueError("价格小于最小报价增量")
            if index:
                previous = rows[index - 1]
                opening = row.event_ns - self.bar_duration_ns
                if opening <= previous.available_ns:
                    raise ValueError("开盘时点必须晚于前一决策，不能回溯执行")
                openings[previous.available_ns] = opening
                # 不以当根总量伪造开盘深度；只用前一根已发布的数据。
                size = instrument.make_qty(previous.volume, round_down=True)
                spread = previous.spread_bps / 20_000
                bid = instrument.make_price(row.open * (1 - spread))
                ask = instrument.make_price(row.open * (1 + spread))
                if float(bid) <= 0 or float(size) <= 0:
                    raise ValueError("开盘报价或可用深度不足")
                quotes.append(QuoteTick(instrument.id, bid, ask, size, size, opening, opening))
            native_bars.append(Bar(bar_type, *prices, instrument.make_qty(row.volume), row.event_ns, row.available_ns))

        scheduled = defaultdict(list)
        requested = tuple(orders)
        seen = set()
        for order in requested:
            validate_order(order)
            if order.instrument != symbol or order.client_order_id in seen or order.submit_ns not in openings:
                raise ValueError("订单品种、唯一标识或提交时点无效")
            seen.add(order.client_order_id)
            quantity = instrument.make_qty(order.quantity)
            if quantity.as_decimal() != Decimal(str(order.quantity)):
                raise ValueError("订单数量超出标的精度")
            price = None
            if order.order_type == OrderType.LIMIT:
                price = instrument.make_price(order.limit_price)
                if price.as_decimal() != Decimal(str(order.limit_price)):
                    raise ValueError("限价超出标的精度")
            scheduled[openings[order.submit_ns]].append((order, quantity, price))

        class ReplayStrategy(Strategy):
            def on_start(self) -> None:
                self.subscribe_quote_ticks(instrument.id)
                self.subscribe_bars(bar_type)

            def on_quote_tick(self, tick: QuoteTick) -> None:
                for order, quantity, price in scheduled.get(tick.ts_event, ()):
                    args = dict(
                        instrument_id=instrument.id, quantity=quantity, reduce_only=order.reduce_only,
                        client_order_id=ClientOrderId(order.client_order_id), time_in_force=TimeInForce.IOC,
                        order_side=NativeSide.BUY if order.side == OrderSide.BUY else NativeSide.SELL,
                    )
                    native = (self.order_factory.market(**args) if price is None else
                              self.order_factory.limit(price=price, **args))
                    self.submit_order(native)

        engine = BacktestEngine(config=BacktestEngineConfig(
            logging=LoggingConfig(bypass_logging=True), run_analysis=False,
        ))
        try:
            engine.add_venue(
                venue=instrument.id.venue, oms_type=OmsType.NETTING, account_type=AccountType.MARGIN,
                base_currency=instrument.quote_currency, bar_execution=False, use_market_order_acks=True,
                starting_balances=[Money(self.initial_cash, instrument.quote_currency)],
            )
            engine.add_instrument(instrument)
            engine.add_data(quotes, sort=False)
            engine.add_data(native_bars)
            engine.add_strategy(ReplayStrategy())
            engine.run()
            result = engine.get_result()
            traces = []
            for order in requested:
                native = engine.cache.order(ClientOrderId(order.client_order_id))
                if native is None:
                    raise RuntimeError(f"内核未收到订单 {order.client_order_id}")
                traces.append(NautilusOrderTrace(
                    order.client_order_id, native.status_string(),
                    tuple(type(event).__name__ for event in native.events), float(native.filled_qty),
                    float(native.avg_px) if float(native.filled_qty) > 0 else None, native.ts_last,
                ))
            return NautilusReport(result.iterations, result.total_events, result.total_orders,
                                  result.total_positions, tuple(traces))
        finally:
            engine.dispose()

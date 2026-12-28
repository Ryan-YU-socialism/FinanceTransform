"""单结算币、线性标的的平均成本复式账本；正资金费率由多头支付。"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from math import copysign, fsum, isclose, isfinite

from ..domain import ExecutionEvent, OrderSide, OrderStatus, PortfolioSnapshot


@dataclass(frozen=True, slots=True)
class LedgerEntry:
    """借正贷负：现金 + 存货成本 + 费用 + 资金费 − 已实现毛利 = 0。"""

    timestamp_ns: int
    instrument: str
    reference: str
    cash_delta: float
    inventory_delta: float
    realized_pnl: float = 0.0
    fee: float = 0.0
    funding: float = 0.0


class PortfolioLedger:
    """成交增量按 execution_id 去重；收盘盯市按 UTC 日保留最后一次权益。"""

    def __init__(self, initial_cash: float = 100_000.0) -> None:
        if not isfinite(initial_cash) or initial_cash <= 0:
            raise ValueError("初始现金须为正的有限数")
        self.initial_cash = self._cash = self._peak = float(initial_cash)
        self._timestamp = 0
        self._positions: dict[str, float] = {}
        self._averages: dict[str, float] = {}
        self._marks: dict[str, float] = {}
        self._realized = self._fees = self._funding = 0.0
        self._fills: dict[str, ExecutionEvent] = {}
        self._settled: dict[tuple[str, int], tuple[float, float]] = {}
        self._entries: list[LedgerEntry] = []
        self._daily: dict[int, float] = {}

    @property
    def entries(self) -> tuple[LedgerEntry, ...]:
        return tuple(self._entries)

    @property
    def daily_equity(self) -> dict[int, float]:
        return self._daily.copy()

    def _validate_time(self, timestamp_ns: int) -> None:
        if not isinstance(timestamp_ns, int) or timestamp_ns < self._timestamp:
            raise ValueError("账本时间不可倒退")

    def _post(self, entry: LedgerEntry) -> None:
        debit = fsum((entry.inventory_delta, entry.fee, entry.funding, -entry.realized_pnl))
        if not isfinite(debit) or not isclose(-entry.cash_delta, debit, rel_tol=1e-10, abs_tol=1e-8):
            raise ArithmeticError("分录借贷不平")
        self._entries.append(entry)
        self._cash += entry.cash_delta
        self._realized += entry.realized_pnl
        self._fees += entry.fee
        self._funding += entry.funding
        self._timestamp = entry.timestamp_ns

    def apply_fill(self, event: ExecutionEvent) -> None:
        """只入账新增成交量；滑点和冲击已在成交价内，不再次扣费。"""
        if event.execution_id in self._fills:
            if self._fills[event.execution_id] != event:
                raise ValueError("冲突的成交回报")
            return
        self._validate_time(event.timestamp_ns)
        if (not event.execution_id or not event.instrument or not isinstance(event.side, OrderSide)
                or event.status not in (OrderStatus.PARTIAL, OrderStatus.FILLED)
                or not all(map(isfinite, (event.filled_qty, event.fill_price, event.fee)))
                or min(event.filled_qty, event.fill_price) <= 0):
            raise ValueError("无效成交回报")
        symbol, price = event.instrument, event.fill_price
        previous = self._positions.get(symbol, 0.0)
        average = self._averages.get(symbol, 0.0)
        delta = event.filled_qty if event.side == OrderSide.BUY else -event.filled_qty
        current = previous + delta
        realized = 0.0
        if previous * delta < 0:
            closed = min(abs(previous), abs(delta))
            realized = (price - average) * copysign(closed, previous)
            new_average = average if previous * current > 0 else price
            inventory_delta = -copysign(closed, previous) * average + copysign(abs(delta) - closed, delta) * price
        else:
            inventory_delta = delta * price
            new_average = (previous * average + inventory_delta) / current
        self._post(LedgerEntry(
            event.timestamp_ns, symbol, event.execution_id, -delta * price - event.fee,
            inventory_delta, realized, event.fee,
        ))
        self._fills[event.execution_id] = event
        self._marks[symbol] = price
        if current:
            self._positions[symbol] = current
            self._averages[symbol] = new_average
        else:
            self._positions.pop(symbol, None)
            self._averages.pop(symbol, None)
        self._peak = max(self._peak, self.snapshot().equity)

    def mark_to_market(self, timestamp_ns: int, prices: Mapping[str, float], *,
                       funding_rates: Mapping[str, float] | None = None) -> PortfolioSnapshot:
        """按当期持仓收取一次资金费，再按提供的时点价格盯市。"""
        self._validate_time(timestamp_ns)
        rates = funding_rates or {}
        if not prices or not all(symbol and isfinite(price) and price > 0 for symbol, price in prices.items()):
            raise ValueError("盯市价格非法")
        pending = []
        for symbol, rate in rates.items():
            if symbol not in prices or not isfinite(rate):
                raise ValueError("资金费缺少同期标记价格或费率非法")
            key = symbol, timestamp_ns
            if key in self._settled:
                if self._settled[key] != (prices[symbol], rate):
                    raise ValueError("同一时点的资金费结算冲突")
                continue
            amount = self._positions.get(symbol, 0.0) * prices[symbol] * rate
            if not isfinite(amount):
                raise ValueError("资金费溢出")
            pending.append((symbol, rate, amount))
        for symbol, rate, amount in pending:
            if amount:
                self._post(LedgerEntry(timestamp_ns, symbol, f"funding:{symbol}:{timestamp_ns}",
                                       -amount, 0.0, funding=amount))
            self._settled[symbol, timestamp_ns] = (prices[symbol], rate)
        self._timestamp = timestamp_ns
        self._marks.update(prices)
        snapshot = self.snapshot()
        self._peak = snapshot.peak_equity
        self._daily[timestamp_ns // 86_400_000_000_000] = snapshot.equity
        return snapshot

    def snapshot(self) -> PortfolioSnapshot:
        exposure = [qty * self._marks[symbol] for symbol, qty in self._positions.items()]
        net, gross = fsum(exposure), fsum(map(abs, exposure))
        equity = self._cash + net
        peak = max(self._peak, equity)
        unrealized = fsum(qty * (self._marks[symbol] - self._averages[symbol])
                          for symbol, qty in self._positions.items())
        return PortfolioSnapshot(
            timestamp_ns=self._timestamp, cash=self._cash, equity=equity,
            positions=self._positions.copy(), avg_entry_prices=self._averages.copy(),
            mark_prices=self._marks.copy(), unrealized_pnl=unrealized, realized_pnl=self._realized,
            total_fees=self._fees, total_funding=self._funding, peak_equity=peak,
            drawdown=(peak - equity) / peak, gross_exposure=gross, net_exposure=net,
            leverage=gross / equity if equity > 0 else float("inf"),
        )

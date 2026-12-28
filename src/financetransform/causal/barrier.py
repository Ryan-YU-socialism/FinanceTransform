"""按发布时间索引行情版本，避免把修订值回填到历史决策中。"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite

from ..domain import PointInTimeBar


def validate_bar(bar: PointInTimeBar) -> None:
    """拒绝倒置时钟、非法行情及无法确定顺序的版本号。"""
    if not bar.instrument or not all(
        isinstance(value, int) and value >= 0
        for value in (bar.event_ns, bar.available_ns, bar.revision, bar.sequence)
    ) or bar.available_ns < bar.event_ns:
        raise ValueError("行情时间、品种或版本非法")
    if not all(isfinite(value) for value in (
        bar.open, bar.high, bar.low, bar.close, bar.volume, bar.funding_rate, bar.spread_bps
    )) or not (
        0 < bar.low <= min(bar.open, bar.close) <= max(bar.open, bar.close) <= bar.high
        and bar.volume >= 0 and bar.spread_bps >= 0
    ):
        raise ValueError("OHLC、成交量、价差或资金费率非法")


@dataclass(frozen=True, slots=True)
class CausalMarketView:
    """独立的单品种不可变快照；不保存数据源、索引、回调或未来长度。"""

    instrument: str
    as_of_ns: int
    bars: tuple[PointInTimeBar, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "bars", tuple(self.bars))
        previous = -1
        for bar in self.bars:
            if (bar.instrument != self.instrument or bar.available_ns > self.as_of_ns
                    or not previous < bar.event_ns <= bar.available_ns):
                raise ValueError("快照含越界行情或重复事件")
            previous = bar.event_ns

    def history(self, length: int | None = None) -> tuple[PointInTimeBar, ...]:
        if length is None:
            return self.bars
        if length <= 0:
            raise ValueError("窗口长度必须为正")
        return self.bars[-length:]

    @property
    def latest(self) -> PointInTimeBar:
        if not self.bars:
            raise LookupError("当前时点尚无可用行情")
        return self.bars[-1]


class PointInTimeDataFeed:
    """内核专用索引。每个事件独立维护当时已发布的最高版本。"""

    def __init__(self, bars: Iterable[PointInTimeBar]) -> None:
        versions = defaultdict(list)
        events = defaultdict(set)
        for bar in bars:
            validate_bar(bar)
            versions[bar.instrument, bar.event_ns].append(bar)
            events[bar.instrument].add(bar.event_ns)
        if not events:
            raise ValueError("行情不能为空")
        self._events = {symbol: sorted(times) for symbol, times in events.items()}
        self._versions = {}
        for key, rows in versions.items():
            rows.sort(key=lambda row: (row.available_ns, row.revision, row.sequence))
            published = []
            seen = set()
            for row in rows:
                version = (row.revision, row.sequence)
                if version in seen:
                    raise ValueError("重复的行情事件版本")
                seen.add(version)
                if not published or version > (published[-1].revision, published[-1].sequence):
                    published.append(row)
            self._versions[key] = published

    @property
    def instruments(self) -> tuple[str, ...]:
        return tuple(self._events)

    def decision_times(self, instrument: str) -> tuple[int, ...]:
        """仅新行情推进决策时钟；补发旧线或单独修订不触发重复交易。"""
        times = []
        for event in reversed(self._events[instrument]):
            first = self._versions[instrument, event][0].available_ns
            if not times or first < times[-1]:
                times.append(first)
        return tuple(reversed(times))

    def view(self, instrument: str, as_of_ns: int, window: int | None = None) -> CausalMarketView:
        if window is not None and window <= 0:
            raise ValueError("窗口长度必须为正")
        events = self._events[instrument]
        visible = []
        for index in range(bisect_right(events, as_of_ns) - 1, -1, -1):
            versions = self._versions[instrument, events[index]]
            count = bisect_right(versions, as_of_ns, key=lambda row: row.available_ns)
            if count:
                visible.append(versions[count - 1])
                if len(visible) == window:
                    break
        return CausalMarketView(instrument, as_of_ns, tuple(reversed(visible)))

"""由内核推进的单步预测日志，不接受调用方传入的未来价格或收益。"""

from __future__ import annotations

from dataclasses import astuple, dataclass, replace
from hashlib import sha256
from math import isfinite

from ..domain import PredictionRecord
from .barrier import CausalMarketView, PointInTimeDataFeed


@dataclass(frozen=True, slots=True)
class PredictionOutcome:
    record: PredictionRecord
    prediction_error: float


class PredictionJournal:
    """观察 → 封存 → 推进一次 → 揭晓。时间为回测逻辑时钟，非墙钟。"""

    def __init__(
        self, feed: PointInTimeDataFeed, instrument: str, *, window: int = 32,
        start_index: int = 0, run_id: str = "backtest", episode_id: str = "0",
        strategy_id: str = "agent",
    ) -> None:
        self._feed = feed
        self._times = feed.decision_times(instrument)
        if not 0 <= start_index < len(self._times):
            raise ValueError("起始时点超出行情范围")
        self._index = start_index
        self._window = window
        self._view = feed.view(instrument, self._times[start_index], window)
        self._run_id, self._episode_id, self._strategy_id = run_id, episode_id, strategy_id
        self._records: list[PredictionRecord] = []
        self._phase = "observe"

    @property
    def view(self) -> CausalMarketView:
        return self._view

    @property
    def records(self) -> tuple[PredictionRecord, ...]:
        return tuple(self._records)

    @property
    def exhausted(self) -> bool:
        return self._index + 1 >= len(self._times)

    def commit_prediction(
        self, predicted_return: float, target_weight: float, *, predicted_uncertainty: float = 0.0,
        shielded_target_weight: float | None = None, observation: bytes = b"",
    ) -> PredictionRecord:
        if self._phase != "observe" or self.exhausted:
            raise RuntimeError("当前不可封存：已封存、待揭晓或行情结束")
        adjusted = target_weight if shielded_target_weight is None else shielded_target_weight
        values = predicted_return, predicted_uncertainty, target_weight, adjusted
        if not all(map(isfinite, values)) or predicted_uncertainty < 0:
            raise ValueError("预测和权重必须有限，不确定度必须非负")
        now = self._view.as_of_ns
        digest = sha256(repr(astuple(self._view)).encode())
        digest.update(observation)
        record = PredictionRecord(
            run_id=self._run_id, episode_id=self._episode_id,
            decision_id=f"{self._run_id}:{self._episode_id}:{self._view.instrument}:{now}",
            decision_ns=now, watermark_ns=max(row.available_ns for row in self._view.bars),
            observation_hash=digest.hexdigest(), strategy_id=self._strategy_id,
            predicted_return=float(predicted_return), predicted_uncertainty=float(predicted_uncertainty),
            raw_target_weight=float(target_weight), shielded_target_weight=float(adjusted),
            committed_at_ns=now,
        )
        self._records.append(record)
        self._phase = "committed"
        return record

    def advance_market(self) -> CausalMarketView:
        if self._phase != "committed":
            raise RuntimeError("推进前必须且只能调用一次 commit_prediction")
        self._reference_close = self._view.latest.close
        self._index += 1
        self._view = self._feed.view(self._view.instrument, self._times[self._index], self._window)
        self._phase = "advanced"
        return self._view

    def reveal_outcome(self) -> PredictionOutcome:
        if self._phase != "advanced":
            raise RuntimeError("必须先 advance_market 且不得重复揭晓")
        # 基准价固定为封存时看到的值，不能使用下一时点修订后的历史价格。
        realized = self._view.latest.close / self._reference_close - 1.0
        record = replace(self._records[-1], realized_return=realized, outcome_ns=self._view.as_of_ns)
        self._records[-1] = record
        self._phase = "observe"
        return PredictionOutcome(record, record.predicted_return - realized)

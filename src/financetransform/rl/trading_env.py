"""单标的 Gymnasium 回放内核；策略仅应接收观测和安全的 info 字典。"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from math import isfinite

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from ..causal import PointInTimeDataFeed, PredictionJournal
from ..domain import (
    Order, OrderSide, OrderStatus, OrderType, PointInTimeBar, PortfolioSnapshot, PredictionRecord, RiskState,
)
from ..execution import SimulatedExecutionAdapter
from ..portfolio import PortfolioLedger, RiskLimits, RiskManager
from ..signals import CausalSignalConfig, CausalSignalProcessor
from ..simulation import MatchingConfig


def _scalar(value: object) -> float:
    array = np.asarray(value, dtype=np.float64)
    if array.shape not in ((), (1,)) or not np.isfinite(array.item()):
        raise ValueError("动作须为有限标量或单元素向量")
    return float(array.item())


class CausalTradingEnv(gym.Env):
    """以最新可见收盘决策，下一次开盘 IOC，下一时点按收盘盯市。

    history 每行是相对前收的 OHLC 收益、log1p 量、价差比例、资金费率。
    portfolio 为初始资金归一化的现金、净敞口、权益、峰值及回撤、只减仓标志。
    传入 signal_config 可增加仅基于当前窗口的频域特征。episode 结束不虚拟平仓。
    """

    metadata = {"render_modes": []}

    def __init__(
        self, bars: Iterable[PointInTimeBar], *, instrument: str | None = None,
        window_size: int = 32, initial_cash: float = 100_000.0,
        matching_config: MatchingConfig | None = None, risk_limits: RiskLimits | None = None,
        signal_config: CausalSignalConfig | None = None, prediction_action: bool = False,
        prediction_penalty: float = 1.0, risk_penalty: float = 0.01,
        turnover_penalty: float = 0.0,
    ) -> None:
        super().__init__()
        self._feed = PointInTimeDataFeed(bars)
        if instrument is None and len(self._feed.instruments) != 1:
            raise ValueError("多品种数据须明确指定交易品种")
        self._symbol = instrument if instrument is not None else self._feed.instruments[0]
        if self._symbol not in self._feed.instruments:
            raise ValueError("交易品种无行情")
        if not isinstance(window_size, int) or not 1 <= window_size < len(self._feed.decision_times(self._symbol)):
            raise ValueError("历史窗口须为正，且至少保留一个后续决策时点")
        if not isfinite(initial_cash) or initial_cash <= 0 or not all(
            isfinite(weight) and weight >= 0 for weight in (risk_penalty, prediction_penalty, turnover_penalty)
        ):
            raise ValueError("初始资金或奖励惩罚系数非法")
        self._initial_cash = initial_cash
        self._window = window_size
        self._config = matching_config or MatchingConfig()
        self._limits = risk_limits or RiskLimits()
        self._signals = CausalSignalProcessor(signal_config) if signal_config is not None else None
        self._prediction_penalty = prediction_penalty
        self._risk_penalty = risk_penalty
        self._turnover_penalty = float(turnover_penalty)
        self._episode = 0
        self._done = True
        self._signal_cache: dict[int, np.ndarray] = {}
        bounds = np.finfo(np.float32).max
        fields = {
            "history": spaces.Box(-bounds, bounds, shape=(window_size, 7), dtype=np.float32),
            "portfolio": spaces.Box(-bounds, bounds, shape=(6,), dtype=np.float32),
        }
        if self._signals:
            fields["signals"] = spaces.Box(-bounds, bounds, shape=(window_size, self._signals.num_features),
                                          dtype=np.float32)
        self.observation_space = spaces.Dict(fields)
        limit = self._limits.max_instrument_weight
        weight_space = spaces.Box(-limit, limit, shape=(1,), dtype=np.float32)
        self.action_space = spaces.Dict({
            "target_weight": weight_space,
            "predicted_return": spaces.Box(-1.0, 1.0, shape=(1,), dtype=np.float32),
        }) if prediction_action else weight_space

    @property
    def records(self) -> tuple[PredictionRecord, ...]:
        return self._journal.records if self._episode else ()

    @property
    def portfolio(self) -> PortfolioSnapshot:
        return self._ledger.snapshot()

    def _observe(self) -> tuple[dict[str, np.ndarray], dict]:
        rows = self._journal.view.bars
        history = np.empty((self._window, 7), dtype=np.float64)
        reference = rows[0].open
        for index, row in enumerate(rows):
            history[index] = (row.open / reference - 1, row.high / reference - 1,
                              row.low / reference - 1, row.close / reference - 1,
                              np.log1p(row.volume), row.spread_bps / 10_000, row.funding_rate)
            reference = row.close
        snapshot = self.portfolio
        cash = self._initial_cash
        account = np.array([
            snapshot.cash / cash, snapshot.net_exposure / cash, snapshot.equity / cash,
            snapshot.peak_equity / cash, snapshot.drawdown, self._risk.state == RiskState.REDUCE_ONLY,
        ], dtype=np.float32)
        observation = {"history": history.astype(np.float32), "portfolio": account}
        if self._signals:
            as_of_ns = self._journal.view.as_of_ns
            sig_mat = self._signal_cache.get(as_of_ns)
            if sig_mat is None:
                sig_mat = self._signals.transform(
                    np.array([row.close for row in rows]), np.array([row.volume for row in rows]),
                )
                self._signal_cache[as_of_ns] = sig_mat
            observation["signals"] = sig_mat.copy()
        # 固化返回前的字节，避免调用者修改数组后改变封存证据。
        self._observation_bytes = b"".join(values.tobytes() for values in observation.values())
        info = {"as_of_ns": snapshot.timestamp_ns, "equity": snapshot.equity,
                "drawdown": snapshot.drawdown, "risk_state": self._risk.state.value,
                "total_fees": snapshot.total_fees, "total_funding": snapshot.total_funding}
        return observation, info

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[dict, dict]:
        super().reset(seed=seed)
        self._episode += 1
        self._journal = PredictionJournal(self._feed, self._symbol, window=self._window,
                                          start_index=self._window - 1, episode_id=str(self._episode))
        self._risk = RiskManager(self._limits)
        self._ledger = PortfolioLedger(self._initial_cash)
        self._adapter = SimulatedExecutionAdapter(self._config)
        view = self._journal.view
        self._ledger.mark_to_market(view.as_of_ns, {self._symbol: view.latest.close})
        self._done = False
        return self._observe()

    def step(self, action) -> tuple[dict, float, bool, bool, dict]:
        if self._done:
            raise gym.error.ResetNeeded("请先 reset() 或重置已结束的回合")
        safe_bounds = None
        if isinstance(action, Mapping):
            target = _scalar(action["target_weight"])
            prediction = _scalar(action["predicted_return"])
            uncertainty = _scalar(action.get("predicted_uncertainty", 0.0))
            if "safe_bounds" in action and action["safe_bounds"] is not None:
                sb = action["safe_bounds"]
                safe_bounds = (float(sb[0]), float(sb[1]))
        else:
            target, prediction, uncertainty = _scalar(action), 0.0, 0.0
        before = self.portfolio
        previous = self._journal.view
        decision = self._risk.check(before, self._symbol, target, safe_bounds=safe_bounds)
        record = self._journal.commit_prediction(
            prediction, target, predicted_uncertainty=uncertainty,
            shielded_target_weight=decision.adjusted_target_weight, observation=self._observation_bytes,
        )
        position = before.positions.get(self._symbol, 0.0)
        prev_weight = (position * previous.latest.close / before.equity) if abs(before.equity) > 1e-12 else 0.0
        delta = record.shielded_target_weight * before.equity / previous.latest.close - position
        if decision.approved and abs(delta) > 1e-12:
            self._adapter.submit(Order(
                client_order_id=record.decision_id, instrument=self._symbol,
                side=OrderSide.BUY if delta > 0 else OrderSide.SELL, order_type=OrderType.MARKET,
                quantity=abs(delta), submit_ns=record.decision_ns, decision_id=record.decision_id,
                reduce_only=decision.risk_state == RiskState.REDUCE_ONLY,
            ))
        bar = self._journal.advance_market().latest
        for event in self._adapter.on_bar(previous, bar, position=position):
            if event.status in (OrderStatus.FILLED, OrderStatus.PARTIAL):
                self._ledger.apply_fill(event)
        after = self._ledger.mark_to_market(bar.available_ns, {self._symbol: bar.close},
                                            funding_rates={self._symbol: bar.funding_rate})
        outcome = self._journal.reveal_outcome()
        state = self._risk.update(after)
        risk_cost = max(0.0, after.drawdown - before.drawdown) + abs(target - record.shielded_target_weight)
        turnover_cost = self._turnover_penalty * abs(record.shielded_target_weight - prev_weight)
        reward = after.equity / before.equity - 1.0 - self._risk_penalty * risk_cost - turnover_cost
        if isinstance(action, Mapping) and self._prediction_penalty > 0.0:
            reward -= self._prediction_penalty * outcome.prediction_error ** 2
        self._done = self._journal.exhausted or state == RiskState.HALTED
        observation, info = self._observe()
        return observation, float(reward), self._done, False, info

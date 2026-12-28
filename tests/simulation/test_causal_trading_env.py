"""因果性、成交时序、账本和第三方内核契约回归测试；外部经纪商均离线替身。"""

from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from financetransform.causal import CausalMarketView, PointInTimeDataFeed, PredictionJournal
from financetransform.domain import (
    ExecutionEvent, Order, OrderSide, OrderStatus, OrderType, PointInTimeBar, RiskState, RunMode,
)
from financetransform.execution import (
    AlpacaExecutionAdapter, CCXTExecutionAdapter, ExecutionAdapter, LocalPaperAdapter,
    SimulatedExecutionAdapter,
)
from financetransform.portfolio import PortfolioLedger, RiskLimits, RiskManager
from financetransform.rl import CausalTradingEnv
from financetransform.signals import CausalSignalConfig
from financetransform.simulation import MatchingConfig, NautilusBacktestBridge, OpeningQuote


SYMBOL = "BTCUSDT"
START = 1_700_000_000_000_000_000
MINUTE = 60_000_000_000


def bars(count=12):
    rows = []
    for index in range(count):
        event = START + index * MINUTE
        price = 100 + index + (index % 3)
        rows.append(PointInTimeBar(SYMBOL, event, event + 1, price, price + 5, price - 3,
                                   price + 1, 1000.0, spread_bps=4.0))
    return rows


def order(key="order-1", quantity=2.0, index=0, **overrides):
    return replace(Order(key, SYMBOL, OrderSide.BUY, OrderType.MARKET, quantity,
                         START + index * MINUTE + 1), **overrides)


def fill(key, side, quantity, price, timestamp=1, fee=0.0):
    return ExecutionEvent(key, key, SYMBOL, side, OrderStatus.FILLED, quantity, price, fee, 0, 0, timestamp)


def test_delayed_data_revisions_and_scope():
    first, second, third, fourth = bars(4)
    delayed = replace(second, available_ns=third.available_ns + 2)
    revised = replace(first, available_ns=third.available_ns + 1, close=104, revision=1)
    feed = PointInTimeDataFeed([fourth, revised, delayed, first, third, replace(first, instrument="ETH")])
    view = feed.view(SYMBOL, third.available_ns)
    assert view.history() == (first, third)
    assert view.history(1) == (third,)
    assert not hasattr(view, "_feed") and not hasattr(view, "__dict__")
    assert feed.view(SYMBOL, fourth.available_ns).bars == (revised, delayed, third, fourth)
    assert feed.decision_times(SYMBOL) == (first.available_ns, third.available_ns, fourth.available_ns)
    with pytest.raises(FrozenInstanceError):
        view.as_of_ns = fourth.available_ns
    with pytest.raises(ValueError):
        CausalMarketView(SYMBOL, first.available_ns, (first, second))
    with pytest.raises(ValueError):
        PointInTimeDataFeed([first, first])
    with pytest.raises(ValueError):
        PointInTimeDataFeed([replace(first, available_ns=first.event_ns - 1)])


def test_commit_advance_reveal_once_and_original_reference_price():
    first, second = bars(2)
    correction = replace(first, revision=1, available_ns=second.available_ns, close=104)
    journal = PredictionJournal(PointInTimeDataFeed([first, second, correction]), SYMBOL)
    with pytest.raises(RuntimeError, match="commit_prediction"):
        journal.advance_market()
    with pytest.raises(RuntimeError):
        journal.reveal_outcome()
    with pytest.raises(ValueError):
        journal.commit_prediction(np.nan, 1)
    record = journal.commit_prediction(0.05, 1)
    assert record.realized_return is None and record.committed_at_ns == first.available_ns
    with pytest.raises(RuntimeError):
        journal.commit_prediction(0, 0)
    with pytest.raises(RuntimeError):
        journal.reveal_outcome()
    assert journal.advance_market().latest == second
    with pytest.raises(RuntimeError):
        journal.advance_market()
    outcome = journal.reveal_outcome()
    actual = second.close / first.close - 1
    assert outcome.record.realized_return == pytest.approx(actual)
    assert outcome.prediction_error == pytest.approx(0.05 - actual)
    assert record.realized_return is None and journal.records == (outcome.record,)
    with pytest.raises(RuntimeError):
        journal.reveal_outcome()
    with pytest.raises(RuntimeError):
        journal.commit_prediction(0, 0)


def test_future_mutation_invariance_including_signals_rewards_and_hashes():
    original = bars(16)
    cutoff = 8
    changed = original[:cutoff + 1] + [
        replace(row, open=500, high=600, low=50, close=555, volume=2, spread_bps=600, funding_rate=0.2)
        for row in original[cutoff + 1:]
    ]
    left, right = [CausalTradingEnv(rows, window_size=4, signal_config=CausalSignalConfig())
                   for rows in (original, changed)]
    baseline, mutated = left.reset(seed=5), right.reset(seed=5)
    for index in range(3, cutoff + 1):
        for key in ("history", "portfolio", "signals"):
            np.testing.assert_array_equal(baseline[0][key], mutated[0][key])
        assert baseline[1:] == mutated[1:]
        assert baseline[-1]["as_of_ns"] == original[index].available_ns
        assert set(baseline[-1]) == {"as_of_ns", "equity", "drawdown", "risk_state", "total_fees", "total_funding"}
        assert left.records == right.records
        baseline[0]["history"][:] = -7
        action = {"target_weight": 0.5, "predicted_return": 0.015}
        baseline, mutated = left.step(action), right.step(action)
    assert left.records[-1].observation_hash == right.records[-1].observation_hash
    assert left.records[-1].realized_return != right.records[-1].realized_return
    assert baseline[1] != mutated[1]


@pytest.mark.parametrize("adapter_type", [SimulatedExecutionAdapter, LocalPaperAdapter])
def test_next_open_ioc_l1_costs_and_shared_liquidity(adapter_type):
    rows = bars(5)
    previous = PointInTimeDataFeed(rows).view(SYMBOL, rows[3].available_ns)
    bar = rows[4]
    quote = OpeningQuote(SYMBOL, bar.event_ns, 104.9, 105.1, 8, 3)
    adapter = adapter_type(MatchingConfig(fee_bps=10, slippage_bps=2, max_participation=0.01))
    assert isinstance(adapter, ExecutionAdapter)
    request = order(index=3, quantity=5)
    assert adapter.submit(request) == adapter.submit(request)
    with pytest.raises(ValueError):
        adapter.submit(replace(request, quantity=1))
    adapter.submit(order("other", index=3))
    events = adapter.on_bar(previous, bar, quote=quote)
    assert [event.status for event in events] == [OrderStatus.PARTIAL, OrderStatus.CANCELLED, OrderStatus.CANCELLED]
    event = events[0]
    assert event.timestamp_ns == bar.event_ns > request.submit_ns
    assert event.filled_qty == 3 and event.fill_price > quote.ask
    assert event.fee == pytest.approx(event.fill_price * 3 * 0.001)
    assert event.impact_cost > 0 and event.slippage_cost > 0
    assert (event.fill_price - 105) * 3 == pytest.approx(event.impact_cost + event.slippage_cost)
    with pytest.raises(ValueError):
        adapter.on_bar(previous, bar)


def test_no_same_bar_no_future_volume_no_retroactive_execution():
    first, second = bars(2)
    view = CausalMarketView(SYMBOL, first.available_ns, (first,))

    def run(bar, request, **config):
        adapter = LocalPaperAdapter(MatchingConfig(**config))
        adapter.submit(request)
        return adapter.on_bar(view, bar)[0]

    with pytest.raises(ValueError):
        run(first, order())
    actual = run(second, order())
    assert actual == run(replace(second, high=500, close=450, volume=0.1), order())
    assert actual.fill_price == pytest.approx(second.open * 1.0003)
    assert run(second, order(), latency_ns=MINUTE).status == OrderStatus.CANCELLED
    assert run(second, order(), bar_duration_ns=MINUTE).status == OrderStatus.CANCELLED
    assert run(second, order(reduce_only=True)).status == OrderStatus.CANCELLED
    limit = order(order_type=OrderType.LIMIT, limit_price=second.open)
    assert run(second, limit).status == OrderStatus.CANCELLED


def test_double_entry_reverse_funding_and_daily_marks():
    ledger = PortfolioLedger(1000)
    buy = fill("one", OrderSide.BUY, 2, 100, fee=1)
    ledger.apply_fill(buy)
    ledger.apply_fill(buy)
    with pytest.raises(ValueError):
        ledger.apply_fill(replace(buy, filled_qty=3))
    ledger.apply_fill(fill("two", OrderSide.BUY, 2, 110, 2))
    mark = ledger.mark_to_market(3, {SYMBOL: 120}, funding_rates={SYMBOL: 0.01})
    assert mark == ledger.mark_to_market(3, {SYMBOL: 120}, funding_rates={SYMBOL: 0.01})
    assert mark.unrealized_pnl == 60 and mark.total_funding == pytest.approx(4.8)
    mark.positions[SYMBOL] = 1e9
    ledger.apply_fill(fill("three", OrderSide.SELL, 6, 115, 4, 1))
    final = ledger.mark_to_market(86_400_000_000_000, {SYMBOL: 100}, funding_rates={SYMBOL: 0.01})
    assert final.positions == {SYMBOL: -2} and final.avg_entry_prices == {SYMBOL: 115}
    assert final.realized_pnl == 40 and final.unrealized_pnl == 30
    assert final.total_fees == 2 and final.total_funding == pytest.approx(2.8)
    assert final.equity == pytest.approx(1000 + 40 + 30 - 2 - 2.8)
    assert final.equity == pytest.approx(final.cash + final.positions[SYMBOL] * 100)
    assert ledger.daily_equity == {0: mark.equity, 1: final.equity}
    for entry in ledger.entries:
        assert entry.cash_delta + entry.inventory_delta + entry.fee + entry.funding == pytest.approx(entry.realized_pnl)
    with pytest.raises(ValueError):
        ledger.mark_to_market(1, {SYMBOL: 100})


def test_risk_projection_and_latched_breakers():
    ledger = PortfolioLedger(1000)
    ledger.apply_fill(fill("one", OrderSide.BUY, 8, 100))
    snapshot = ledger.mark_to_market(2, {SYMBOL: 100, "ETH": 1})
    manager = RiskManager(RiskLimits(max_instrument_weight=0.6, max_turnover=0.15))
    decision = manager.check(snapshot, "ETH", 3)
    assert decision.reasons == ("instrument", "leverage", "turnover")
    assert decision.adjusted_target_weight == pytest.approx(0.15)
    drift = manager.check(snapshot, SYMBOL, 0)
    assert drift.adjusted_target_weight == pytest.approx(0.6)
    assert "turnover_relaxed" in drift.reasons
    manager = RiskManager()
    reduced = ledger.mark_to_market(3, {SYMBOL: 85})
    assert manager.update(reduced) == RiskState.REDUCE_ONLY
    assert not manager.check(reduced, SYMBOL, 1).approved
    assert manager.check(reduced, SYMBOL, -1).adjusted_target_weight == 0.0
    assert manager.update(snapshot) == RiskState.REDUCE_ONLY
    assert manager.update(ledger.mark_to_market(4, {SYMBOL: 70})) == RiskState.HALTED
    assert not manager.check(snapshot, SYMBOL, 0).approved


@pytest.mark.parametrize("prediction_action", [False, True])
def test_gymnasium_checker_and_terminal_behavior(prediction_action):
    env = CausalTradingEnv(bars(), window_size=4, prediction_action=prediction_action)
    check_env(env, skip_render_check=True)
    env.reset(seed=42)
    with pytest.raises(ValueError):
        env.step(np.nan)
    assert not env.records
    for index in range(8):
        obs, reward, done, truncated, info = env.step(env.action_space.sample())
        assert env.observation_space.contains(obs) and np.isfinite(reward)
        assert done == (index == 7) and not truncated
        assert info["as_of_ns"] == env.records[-1].outcome_ns
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)


def test_reward_accounts_for_gap_fees_funding_and_prediction_error():
    first, second = bars(2)
    second = replace(second, funding_rate=0.01)
    env = CausalTradingEnv([first, second], window_size=1, initial_cash=1010, risk_penalty=0,
                           matching_config=MatchingConfig(fee_bps=10, slippage_bps=1))
    env.reset()
    _, reward, done, _, info = env.step({"target_weight": 1, "predicted_return": 0.01})
    expected = 1010 + 10 * (second.close - second.open * 1.0003 * 1.001) - 10 * second.close * 0.01
    assert done and info["equity"] == pytest.approx(expected)
    assert reward == pytest.approx(expected / 1010 - 1 - (0.01 - (second.close / first.close - 1)) ** 2)


def test_turnover_penalty_and_zero_prediction_penalty_decoupling():
    rows = bars(4)
    with pytest.raises(ValueError, match="奖励惩罚系数"):
        CausalTradingEnv(rows, window_size=1, turnover_penalty=-0.01)

    env = CausalTradingEnv(
        rows,
        window_size=1,
        initial_cash=1000.0,
        risk_penalty=0.0,
        prediction_penalty=0.0,
        turnover_penalty=0.002,
        matching_config=MatchingConfig(fee_bps=5, slippage_bps=1),
    )
    env.reset()
    before_eq_1 = env.portfolio.equity
    _, r1, done1, _, info1 = env.step({"target_weight": 0.5, "predicted_return": 0.9})
    assert not done1
    # prediction_penalty=0.0 时巨大预测误差不应污染 RL 交易奖励，同时换手惩罚精确扣减
    assert r1 == pytest.approx(info1["equity"] / before_eq_1 - 1.0 - 0.002 * abs(0.5 - 0.0))
    assert env.records[-1].predicted_return == pytest.approx(0.9)
    assert env.records[-1].realized_return is not None

    before_snap_2 = env.portfolio
    prev_pos = before_snap_2.positions.get(SYMBOL, 0.0)
    prev_weight = prev_pos * rows[1].close / before_snap_2.equity
    _, r2, _, _, info2 = env.step({"target_weight": 0.2, "predicted_return": -0.8})
    assert r2 == pytest.approx(info2["equity"] / before_snap_2.equity - 1.0 - 0.002 * abs(0.2 - prev_weight))


def test_drawdown_stops_episode_before_last_bar():
    rows = bars(5)
    rows[1] = replace(rows[1], low=45, close=50)
    env = CausalTradingEnv(rows, window_size=1, initial_cash=1010)
    env.reset()
    _, reward, terminated, truncated, info = env.step(1)
    assert terminated and not truncated and info["risk_state"] == "HALTED"
    assert info["as_of_ns"] == rows[1].available_ns and reward < -0.5
    with pytest.raises(gym.error.ResetNeeded):
        env.step(0)


def test_nautilus_real_engine_order_lifecycle():
    rows = [replace(row, open=row.open + 0.123456789123, volume=100.123456789123) for row in bars(3)]
    bridge = NautilusBacktestBridge()
    report = bridge.run(rows, [order(), order("limit", index=1, order_type=OrderType.LIMIT, limit_price=80)])
    assert report.total_orders == 2 and report.total_positions == 1 and report.iterations == 5
    market, limit = report.orders
    assert market.status == "FILLED" and market.filled_qty == 2
    assert market.events == ("OrderInitialized", "OrderSubmitted", "OrderAccepted", "OrderFilled")
    assert market.last_ns == rows[1].event_ns and market.average_price == pytest.approx(102.14)
    assert limit.status == "CANCELED" and limit.average_price is None
    with pytest.raises(ValueError, match="精度"):
        bridge.run(rows, [order(quantity=0.123456789123)])


def test_remote_protection_and_ccxt_idempotency(monkeypatch):
    import ccxt

    with pytest.raises(PermissionError):
        CCXTExecutionAdapter("binance", api_key="test", secret="test", sandbox=False)
    with pytest.raises(PermissionError):
        AlpacaExecutionAdapter(api_key="test", secret_key="test", paper=False)
    calls = []

    class Exchange:
        def set_sandbox_mode(self, enabled):
            calls.append(enabled)
            self.isSandboxModeEnabled = enabled

        def create_order(self, **kwargs):
            calls.append(kwargs)
            if kwargs["params"]["clientOrderId"] == "timeout":
                raise TimeoutError
            return {"clientOrderId": "order-1", "status": "closed", "filled": 2,
                    "average": 100, "fee": {"currency": "USDT", "cost": 0.2}}

    monkeypatch.setattr(ccxt, "binance", lambda config: Exchange())
    adapter = CCXTExecutionAdapter("binance", api_key="test", secret="test")
    request = order(instrument="BTC/USDT")
    event = adapter.submit(request)
    assert event == adapter.submit(request) and event.fee == 0.2 and event.status == OrderStatus.FILLED
    assert adapter.mode == RunMode.PAPER and len(calls) == 2 and calls[0] is True
    assert calls[1]["params"] == {"clientOrderId": request.client_order_id}
    with pytest.raises(ValueError):
        adapter.submit(replace(request, quantity=3))
    with pytest.raises(TimeoutError):
        adapter.submit(order("timeout"))
    with pytest.raises(RuntimeError, match="对账"):
        adapter.submit(order("timeout"))
    assert len(calls) == 3
    monkeypatch.setattr(Exchange, "set_sandbox_mode", lambda self, enabled: None)
    with pytest.raises(PermissionError, match="沙盒"):
        CCXTExecutionAdapter("binance", api_key="test", secret="test")


def test_alpaca_paper_uses_real_request_schema(monkeypatch):
    import alpaca.trading.client as client
    from alpaca.trading.enums import OrderStatus as AlpacaStatus
    from alpaca.trading.requests import LimitOrderRequest

    calls = []

    class TradingClient:
        def __init__(self, **kwargs):
            assert kwargs["paper"] is True

        def submit_order(self, order_data):
            calls.append(order_data)
            return SimpleNamespace(status=AlpacaStatus.NEW, client_order_id=order_data.client_order_id,
                                   filled_qty="0", filled_avg_price=None)

    monkeypatch.setattr(client, "TradingClient", TradingClient)
    adapter = AlpacaExecutionAdapter(api_key="test", secret_key="test")
    request = order(instrument="AAPL", order_type=OrderType.LIMIT, limit_price=100)
    assert adapter.submit(request) == adapter.submit(request)
    assert len(calls) == 1 and isinstance(calls[0], LimitOrderRequest)
    assert calls[0].client_order_id == request.client_order_id and calls[0].limit_price == 100
    with pytest.raises(ValueError, match="reduce_only"):
        adapter.submit(order("unsupported", reduce_only=True))

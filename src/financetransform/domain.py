"""核心领域契约：双时间戳行情、订单意图、成交事件、账户快照与预测封存记录。"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class RunMode(str, Enum):
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    SUBMITTED = "SUBMITTED"
    PARTIAL = "PARTIAL"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


class RiskState(str, Enum):
    NORMAL = "NORMAL"
    REDUCE_ONLY = "REDUCE_ONLY"
    HALTED = "HALTED"
    RECOVERY_PENDING = "RECOVERY_PENDING"


@dataclass(frozen=True, slots=True)
class PointInTimeBar:
    """严格双时间戳K线事件：模型只允许在 as_of_ns >= available_ns 时观测。"""

    instrument: str
    event_ns: int
    available_ns: int
    open: float
    high: float
    low: float
    close: float
    volume: float
    revision: int = 0
    sequence: int = 0
    funding_rate: float = 0.0
    spread_bps: float = 0.0


@dataclass(frozen=True, slots=True)
class OrderIntent:
    """模型与组合构建层输出的标准化目标仓位意图（经 Shield 与 Risk 校验前）。"""

    decision_id: str
    instrument: str
    target_weight: float
    timestamp_ns: int
    predicted_return: float
    predicted_uncertainty: float
    strategy_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Order:
    """经风控与不变量护盾校验后的可执行订单。"""

    client_order_id: str
    instrument: str
    side: OrderSide
    order_type: OrderType
    quantity: float
    submit_ns: int
    limit_price: float | None = None
    reduce_only: bool = False
    decision_id: str = ""


@dataclass(frozen=True, slots=True)
class ExecutionEvent:
    """撮合或实盘交易所回报的标准化成交事件。"""

    execution_id: str
    client_order_id: str
    instrument: str
    side: OrderSide
    status: OrderStatus
    filled_qty: float
    fill_price: float
    fee: float
    slippage_cost: float
    impact_cost: float
    timestamp_ns: int
    venue: str = "SIM"


@dataclass(frozen=True, slots=True)
class PortfolioSnapshot:
    """某一时点的只读账户账本快照。"""

    timestamp_ns: int
    cash: float
    equity: float
    positions: dict[str, float]
    avg_entry_prices: dict[str, float]
    mark_prices: dict[str, float]
    unrealized_pnl: float
    realized_pnl: float
    total_fees: float
    total_funding: float
    peak_equity: float
    drawdown: float
    gross_exposure: float
    net_exposure: float
    leverage: float


@dataclass(frozen=True, slots=True)
class RiskDecision:
    """风控前置检查与护盾投影结论。"""

    approved: bool
    risk_state: RiskState
    adjusted_target_weight: float
    reasons: tuple[str, ...] = ()
    shield_clamped: bool = False


@dataclass(frozen=True, slots=True)
class PredictionRecord:
    """预测封存记录：证明预测先于未来结果释放。"""

    run_id: str
    episode_id: str
    decision_id: str
    decision_ns: int
    watermark_ns: int
    observation_hash: str
    strategy_id: str
    predicted_return: float
    predicted_uncertainty: float
    raw_target_weight: float
    shielded_target_weight: float
    committed_at_ns: int
    realized_return: float | None = None
    outcome_ns: int | None = None

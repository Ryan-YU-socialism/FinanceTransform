"""统一下单接口，实盘必须显式双重授权。"""

from .adapters import (
    AlpacaExecutionAdapter,
    CCXTExecutionAdapter,
    ExecutionAdapter,
    LocalPaperAdapter,
    SimulatedExecutionAdapter,
)

__all__ = ["ExecutionAdapter", "SimulatedExecutionAdapter", "LocalPaperAdapter",
           "CCXTExecutionAdapter", "AlpacaExecutionAdapter"]

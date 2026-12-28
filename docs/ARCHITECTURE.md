# FinanceTransform 架构设计蓝图

本项目由多 AI（Gemini Hydrogen / Codex GPT-6.3-Astra / Claude Opus 5.5）协同设计与审查，旨在构建一套**防未来函数泄露、融合信号处理与 AI4MATH 形式化策略、基于 Causal DiT 去噪与 Looped Transformer 隐式推理、可从虚拟盘 RL 无缝切换至实盘**的量化交易研究与执行系统。

## 1. 开源底座与职责划分

| 模块层级 | 选型 / 借鉴开源项目 | 职责定位 |
|---|---|---|
| 专业撮合与实盘内核 | `nautilus_trader==1.231.0` | Rust/Cython 事件驱动订单状态机、撮合、风控与回测/实盘同构执行 |
| RL 标准环境与基线 | `gymnasium`, `stable-baselines3` | 标准化 POMDP 交易环境接口与 PPO/SAC 基准对齐 |
| 实盘/模拟盘路由 | `ccxt`, `alpaca-py`, `exchange-calendars` | 多交易所数据/下单适配器与交易日历约束 |
| 因果信号处理与频域 | `scipy`, `PyWavelets` | 因果 STFT、因果小波多尺度分解、Hilbert 包络与频谱冲击波算子 |
| AI4MATH 策略形式化 | `lark`, `pydantic`, `sympy`, `z3-solver`, `hypothesis` | Typed AST、因果性/量纲证明义务、Z3 约束可满足性验证、波兰前缀序列化 |
| 深度学习与去噪主干 | `torch` (参考 `DiT`, `Diffusion-TS`, `diffusion-forcing`, `Looped-Transformer`, `flamingo-pytorch`) | 因果多尺度 DiT 信号去噪、tanh 门控策略交叉注意力、权重共享 Looped Transformer |

## 2. 严格防偷看机制（Point-in-Time Causal Barrier）

核心状态机（由受信交易内核独占时钟推进权）：

```text
OBSERVE(<= t)
  → SIGNAL_AND_DIT_DENOISE(<= t)
  → LOOPED_TRANSFORMER_PREDICT(<= t)
  → COMMIT_PREDICTION(t)         # 锁定观测哈希、预测分布与目标仓位
  → AI4MATH_SHIELD_AND_RISK(t)   # 不变量硬投影 + 账户风控
  → SUBMIT_ORDER(t + latency)    # 保守撮合：仅能在后续真实行情/下一根开盘成交
  → ADVANCE_MARKET(t -> t+1)
  → REVEAL_OUTCOME(t+1)          # 对比预测值与真实收益，计算 RL Reward 与预测损失
```

所有特征、归一化（Expanding / Causal EMA）、频域变换（Causal STFT / Causal Wavelet）与 DiT 去噪**严格只接收 $[t-L+1, t]$ 窗口**，并通过**未来数据扰动不变性测试（Future Mutation Invariance）**在 CI 中强制验证。

## 3. 多尺度（短/中/长盘）与频域冲击波流水线

1. **短盘（Short Horizon, $1\times$）**：微观动量、买卖价差/成交量脉冲、高频噪声与瞬时激波。
2. **中盘（Medium Horizon, $4\times$ 因果聚合）**：波段趋势、中频周期共振与均值回归。
3. **长盘（Long Horizon, $16\times$ 因果聚合）**：宏观体制（Regime）、低频主趋势与波动率周期。
4. **频域与冲击波特征**：
   - 因果滑窗 FFT / STFT（低/中/高频带能量比、频谱熵、主频周期、相位斜率）
   - 因果小波分解（近似趋势 + 多尺度细节能量）
   - 因果 Hilbert 包络与冲击波指数（Spectral Flux 突跃 + 瞬时包络 Z-Score + 成交量脉冲）

## 4. AI4MATH 形式化策略 + 因果 DiT + Looped Transformer

- **策略三档语义**：
  - **Hard Invariant（硬约束）**：杠杆、单品种仓位、回撤止损、换手上限 → Z3 静态验证 + 运行时 Shield 强制投影。
  - **Soft Objective（软偏好）**：风险预算与参考信号一致性 → CMDP / Lagrangian 奖励惩罚。
  - **Hint / Conditioning（提示）**：AST 前缀 Token 序列 + 结构编码 → `StrategyEncoder` → 每层每轮循环 **Tanh-Gated Cross-Attention + AdaLN-Zero** 持续引导 Looped Transformer。

<div align="center">

<img src="assets/icon.svg" width="64" height="64" alt="FinanceTransform logo">

# FinanceTransform

**严格因果的零前视量化交易系统：AI4MATH 形式化策略 × 因果信号处理 × 量化 Transformer 融合**

*Causal Zero-Lookahead Quantitative Trading with AI4MATH Formal Strategies, Causal Signal Processing and Quant Transformer Fusion*

[![CI](https://github.com/Ryan-YU-socialism/FinanceTransform/actions/workflows/ci.yml/badge.svg)](https://github.com/Ryan-YU-socialism/FinanceTransform/actions/workflows/ci.yml)
[![Interactive Report](https://img.shields.io/badge/Live_Report-GitHub_Pages-0D9488?logo=githubpages&logoColor=white)](https://ryan-yu-socialism.github.io/FinanceTransform/)
[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![NautilusTrader](https://img.shields.io/badge/NautilusTrader-1.231.0-1F2937)](https://nautilustrader.io/)
[![Z3 Solver](https://img.shields.io/badge/Z3_Solver-4.13%2B-6A1B9A)](https://github.com/Z3Prover/z3)
[![Tests](https://img.shields.io/badge/tests-103_passed-2EA44F?logo=pytest&logoColor=white)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

[在线交互式看板 (GitHub Pages)](https://ryan-yu-socialism.github.io/FinanceTransform/) · [技术报告 V3](docs/TECHNICAL_REPORT_V3.md) · [本地 HTML 看板](docs/v3_final_report.html) · [架构蓝图](docs/ARCHITECTURE.md) · [技术报告 V2](docs/TECHNICAL_REPORT_V2.md) · [引用](#引用--citation)

</div>

---

## 摘要 · Abstract

金融时间序列信噪比极低，回测结论又极易被**未来函数泄露（look-ahead bias）**污染。FinanceTransform 把"防偷看"作为第一性约束：从数据加载、归一化、频域变换、扩散去噪、Transformer 注意力到撮合结算，**所有算子在位置 $t$ 只依赖 $[0, t]$ 的信息**，并在 CI 中用"未来数据扰动不变性"测试强制验证。

在这一约束下，系统融合四条技术路线：(1) **AI4MATH 形式化策略**：Lean 4 风格 DSL → 量纲类型 AST → 因果性归纳证明 + Z3 SMT 约束检查 → 运行时数学护盾；(2) **因果信号处理**：短/中/长三尺度统计、因果 STFT、小波、Hilbert 冲击波、Causal RevIN 与 Causal DiT；(3) **量化 Transformer 融合**：在严格因果掩码下改写 MASTER、PatchTST、DLinear/TimeMixer、iTransformer/TimeXer、Differential Transformer，并以策略条件 Looped Transformer 为主干；(4) **零前视 RL 与执行**：双时间戳 Point-in-Time 屏障、先提交预测再揭示结果、下一根开盘价 IOC 撮合、NautilusTrader 1.231 桥接、Paper/Live 同构执行。

V3 在 6 个真实市场场景（BTC/ETH 1h、A 股 510300、港股 0700、美股 SPY/QQQ 日线）上完成了 **12 因子系统消融**。基于消融证据剪除 Causal DiT、差分注意力、多轮循环、策略交叉注意力与 PPO 微调后得到 **P2 UltraLite**（`PipelineConfig.pruned_best()`）：平均 Sharpe 与 V3 Full 持平（+0.21），最大回撤更低（8.60% vs 8.80%），方向准确率更高（50.36% vs 49.63%），**墙钟耗时降低 8.2 倍**（105.62 s vs 863.45 s）。

> [!IMPORTANT]
> 两种配置的 6 场景平均收益均为负（V3 Full −1.43%，P2 −1.74%），在美股牛市段跑输买入持有。本仓库是研究系统，所有结果均为单随机种子的样本外回测，**不构成投资建议**。详见[局限性](#局限性--limitations)。

## 核心创新 · Key Innovations

| 方向 | 关键设计 | 代码位置 |
|---|---|---|
| **AI4MATH 形式化策略** | Lean 4 风格 DSL（Lark 文法）→ 带量纲类型系统的 Typed AST；因果性归纳证明；Z3 SMT 检查硬约束冲突；波兰前缀结构编码 → `StrategyEncoder`；硬不变量（杠杆、仓位、回撤、换手）在运行时由 Shield 投影强制执行 | `strategy/grammar.py` `ast_ir.py` `verifier.py` `encoder.py` `shield.py` |
| **因果信号处理** | 短/中/长（1× / 4× / 16× 因果聚合）多尺度统计；因果滑窗 FFT/STFT、小波、Hilbert 包络冲击波指数；逐步滚动窗口的 Causal RevIN；Causal DiT（AdaLN-Zero + SDEdit + 3 步 DDIM + 频域幅度对齐） | `signals/causal_spectral.py` `models/causal_dit.py` |
| **量化 Transformer 融合** | MASTER 市场引导特征门控、PatchTST 因果 Patch 与通道独立分支、DLinear/TimeMixer 因果多尺度分解、iTransformer 倒置跨变量注意力 + TimeXer 外生策略注意力、Differential Attention；权重共享 Looped Transformer + Input Injection + 三层策略 Tanh 门控交叉注意力 | `models/looped_transformer.py` |
| **零前视 RL 与执行** | 双时间戳 PIT 屏障；`commit_prediction` 先于 `advance_market`；下一根开盘价 IOC 保守撮合；NautilusTrader 1.231.0 桥接；Gymnasium 环境；可微 IC + 净收益监督校准 → 可选 PPO 微调；Sim / LocalPaper / CCXT / Alpaca 统一执行契约 | `causal/` `simulation/` `rl/` `pipeline/` `execution/` |

## 系统架构 · System Architecture

![Architecture](assets/architecture_v3.png)

```text
OBSERVE(≤t) → SIGNAL(+DiT)(≤t) → LOOPED_TRANSFORMER(≤t) → COMMIT_PREDICTION(t)
           → AI4MATH_SHIELD & RISK(t) → SUBMIT_ORDER(t+latency) → ADVANCE_MARKET(t→t+1)
           → REVEAL_OUTCOME(t+1)  # 对比预测与真实收益，计算损失 / RL 奖励
```

数据切分采用时间顺序三段式 `DiT 训练段 | 24 根 Embargo | 监督/RL 训练段 | 24 根 Embargo | 样本外评估段`，后一阶段的最早可用时间戳必须严格晚于前一阶段，否则直接抛出异常。

### P2 UltraLite 剪枝结论 · Pruning Findings

| 组件 | V3 Full | P2 UltraLite | 剪枝依据（4 场景消融，ΔSharpe 为剔除后相对 V3 Full 的变化） |
|---|:---:|:---:|---|
| Causal DiT 去噪器 | ✓ | ✗ | 剔除后 ΔSharpe **+1.51**，耗时 −26% |
| Differential Attention | ✓ | ✗ | 剔除后 ΔSharpe **+1.46** |
| PPO RL 微调 | ✓ | ✗ | 剔除后 ΔSharpe **+1.38**，耗时 −55% |
| 多轮循环（4 → 1） | ✓ | ✗ | 剔除后 ΔSharpe +0.72，耗时 −41%（增益部分来自 BTC 空仓） |
| 策略交叉注意力 | ✓ | ✗ | 剔除后 ΔSharpe +0.75（增益部分来自 BTC 空仓） |
| MASTER 特征门控 | ✓ | ✓ | 剔除后 ΔSharpe −0.19 |
| DLinear/TimeMixer 分解 | ✓ | ✓ | 剔除后 ΔSharpe −0.33 |
| iTransformer/TimeXer | ✓ | ✓ | 剔除后 ΔSharpe −0.16 |
| PatchTST 通道独立分支 | ✓ | ✓ | 剔除后 BTC 完全空仓，Sharpe 增益不可信，保留 |
| 监督预训练（IC + 净收益） | ✓ | ✓ | 仅用 RL 时 ΔSharpe **−0.91**，换手升至 7.14 |
| 目标波动率 + 置信门控 | ✓ | ✓ | 作为风控保留 |
| AI4MATH 护盾 | ✓ | ✓ | 硬约束，不参与消融 |

## 主要实验结果 · Main Empirical Results

**实验设置**：6 个核心场景，样本外滚动评估（walk-forward），随机种子 2026。加密资产使用 4,320 根 1h K 线（约 6 个月）；股票/ETF 使用 5 年日线。收益为样本外区间总收益，Sharpe/Calmar/MaxDD/DirAcc/Turnover 为 6 场景算术平均。数据来源：[`artifacts/v3_core_benchmark.json`](artifacts/v3_core_benchmark.json)、[`artifacts/v3_pruned_comparison.json`](artifacts/v3_pruned_comparison.json)。

### 表 1：6 核心场景总体结果

| 配置 | 耗时 (s) | 加速比 | 平均收益 | 平均 Sharpe | 平均 Calmar | 平均 MaxDD | DirAcc | Turnover | 正收益场景 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| V3 Full | 863.45 | 1.0× | **−1.43%** | **+0.21** | **+2.62** | 8.80% | 49.63% | 1.66 | **4/6** |
| P1 NoDiT·NoDiff·SupOnly | 220.60 | 3.9× | −3.17% | −0.59 | +0.81 | 12.96% | 48.40% | 4.07 | 3/6 |
| **P2 UltraLite** (`pruned_best()`) | **105.62** | **8.2×** | −1.74% | **+0.21** | +1.98 | **8.60%** | **50.36%** | **1.53** | 3/6 |
| P3 NoDiT·NoDiff·WithRL | 597.96 | 1.4× | −2.05% | −0.11 | +0.35 | 9.41% | 49.20% | 1.87 | 3/6 |

### 表 2：逐场景结果（收益 / Sharpe）

| 场景 | V3 Full | P2 UltraLite | Buy & Hold | 纯规则策略 |
|---|---:|---:|---:|---:|
| BTC_1h_Spectral | **+3.10% / +3.17** | +3.68% / +2.58 | −25.11% / −19.65 | +0.58% / +0.68 |
| ETH_1h_Spectral | +0.08% / +0.30 | +0.00% / +0.00 ¹ | −7.98% / −1.82 | −1.35% / −1.96 |
| CN_510300_1d | −6.25% / −0.78 | −6.40% / −0.78 | −9.15% / −0.50 | −8.35% / −0.84 |
| HK_0700_1d | −19.84% / −2.68 | −19.93% / −1.70 | −19.68% / −2.52 | −13.85% / −1.26 |
| US_SPY_1d | +5.31% / +0.61 | +5.72% / +0.61 | +7.91% / +0.55 | +4.04% / +0.49 |
| US_QQQ_1d | **+9.02% / +0.62** | +6.47% / +0.58 | +12.87% / +0.60 | +7.96% / +0.63 |

¹ P2 在 ETH 样本外段未发出任何交易（换手 0），收益与 Sharpe 记为 0。

![Pruned Comparison](assets/pruned_comparison.png)

### 表 3：12 因子消融实验 · 12-Factor Ablation Study

4 场景子集（BTC_1h_Spectral、CN_510300_1d、HK_0700_1d、US_SPY_1d），每次只关闭一个组件。数据来源：[`artifacts/v3_ablation_report.json`](artifacts/v3_ablation_report.json)。

| 变体 | 耗时 (s) | 平均收益 | 平均 Sharpe | 平均 Calmar | 平均 MaxDD | DirAcc | Turnover | 正收益 | ΔSharpe | 结论 |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---|
| 00_V3_Full | 421.81 | −6.70% | −1.20 | −1.48 | 12.32% | 50.72% | 2.13 | 1/4 | — | 基线 |
| 01_No_CausalDiT | 311.95 | −5.42% | **+0.31** | **+3.73** | 11.25% | 47.65% | 2.24 | 2/4 | **+1.51** | 剪除 |
| 02_No_FeatureGate_MASTER | 413.12 | −4.53% | −1.39 | −1.94 | 8.07% | 50.96% | 1.02 | 1/4 | −0.19 | 保留 |
| 03_No_CIBranch_PatchTST | 359.81 | −4.92% | −0.42 | −0.14 | 8.78% | 52.36% | 1.09 | 1/4 | +0.78 | 保留 ² |
| 04_No_MultiScaleDecomp_DLinear | 406.11 | −5.96% | −1.53 | −2.25 | 9.79% | 48.02% | 1.33 | 1/4 | −0.33 | 保留 |
| 05_No_InvertedVariate_iTrans | 387.31 | −6.45% | −1.36 | −1.76 | 11.44% | 51.92% | 1.93 | 1/4 | −0.16 | 保留 |
| 06_No_DiffAttention | 390.86 | −4.87% | +0.26 | +2.89 | 10.84% | 51.21% | 2.02 | 2/4 | **+1.46** | 剪除 |
| 07_No_Looping_1Loop | 250.00 | −5.38% | −0.48 | −0.20 | 9.75% | 50.81% | 1.52 | 1/4 | +0.72 | 剪除 ² |
| 08_No_StrategyCrossAttn | 315.55 | −5.86% | −0.45 | −0.21 | 10.25% | 52.81% | 1.75 | 1/4 | +0.75 | 剪除 ² |
| 09_No_RL_SupervisedOnly | 188.39 | −4.81% | +0.17 | +2.90 | 10.97% | 50.79% | 1.92 | 2/4 | **+1.38** | 剪除 |
| 10_No_SupervisedPretrain_RLOnly | 324.70 | −9.01% | −2.11 | −1.78 | 14.02% | 50.56% | 7.14 | 1/4 | **−0.91** | 保留（必要） |
| 11_No_VolTarget_NoConfGate | 408.64 | −5.82% | −0.83 | −1.25 | 9.79% | 48.50% | 0.99 | 1/4 | +0.37 | 保留（风控） |

² 03/07/08 在 BTC 上完全空仓（收益、Sharpe、换手均为 0），平均 Sharpe 的提升主要来自回避 BTC 亏损而非预测能力提升。07/08 被剪除是出于效率考虑，其效果由表 1 的 P2 联合配置验证；03 则予以保留。

![Ablation Benchmark](assets/ablation_benchmark.png)

**主要发现**：

1. **低信噪比下"做减法"更有效**：去掉 Causal DiT、差分注意力、PPO 微调都让平均 Sharpe 提升 1.4 以上；三者都是高容量或高方差模块，在只有数千个样本的单资产场景中容易过拟合。
2. **结构先验模块有正贡献**：MASTER 门控、DLinear/TimeMixer 分解、iTransformer/TimeXer 的剔除均导致 Sharpe 下降，这些都是参数量小、带强归纳偏置的模块。
3. **监督校准不可或缺**：只用 RL 训练时 Sharpe 降至 −2.11，BTC 换手达到 20.17，说明可微 IC + 净收益监督是策略稳定的基础。
4. **组件交互是非加性的**：P1 只剔除了 DiT 和差分注意力并关闭 RL，结果反而劣于 V3 Full（换手 4.07，ETH 单场景换手 13.45）；再剪除循环与策略交叉注意力得到的 P2 才恢复到 V3 Full 的 Sharpe 水平。

<details>
<summary><b>V2 → V3 演进对比（9 场景，V3 早期快照）</b></summary>

数据来源：[`artifacts/v3_vs_v2_benchmark.json`](artifacts/v3_vs_v2_benchmark.json)。

| 版本 | 耗时 (s) | 平均收益 | 平均 Sharpe | 平均 Calmar | 平均 MaxDD | DirAcc | Turnover | 正收益 |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| V2 Legacy | 955.86 | −1.68% | −1.36 | −1.41 | 4.16% | 48.31% | 15.93 | 3/9 |
| V3 早期快照 | 1255.67 | −3.19% | −0.23 | −0.12 | 8.99% | 49.60% | 0.96 | 2/9 |

V3 早期快照把平均换手从 15.93 降到 0.96（−94%），平均 Sharpe 从 −1.36 提升到 −0.23，但 3 个加密场景全部空仓（动作坍缩）。V3 Full 的尺度不变可微 IC 损失与真实摩擦（约 7 bps）净收益损失正是针对这种平凡解设计的，最终在 BTC 上取得 +3.10% / Sharpe +3.17。演进细节见[技术报告 V3 §2](docs/TECHNICAL_REPORT_V3.md#2-演进路径v2--v3--p2-ultralite)。

</details>

## 快速开始 · Quickstart

### 安装

```bash
# Python 3.12（pyproject 约束 >=3.12,<3.13），推荐 uv；PyTorch 默认从 CUDA 13.0 索引安装
uv sync --extra dev
```

### 使用 P2 UltraLite 与任意可扩展策略

系统**不绑定任何单一策略**（`BuyLowSellHigh` 仅为内置示例之一）。`EndToEndPipeline` 原生支持 **4 种可扩展接入方式**：内置注册名（如 `spectral_trend`、`volatility_breakout`、`buy_low_sell_high`、`shockwave_reversion`、`equity_long_timing`）、`.dsl` 文件路径、Lean4 风格 DSL 源码，或任意继承 [`BasePythonStrategy`](src/financetransform/pipeline/strategies.py) 的纯 Python 策略（自动执行未来数据扰动因果校验并挂载 `StrategyShield` 硬护盾）。

```python
from pathlib import Path
import numpy as np

from financetransform.data import load_bars_json
from financetransform.pipeline import (
    BasePythonStrategy,
    EndToEndPipeline,
    PipelineConfig,
    list_strategies,
    register_strategy,
)
from financetransform.strategy.verifier import HardLimits

print("内置策略列表:", list_strategies())

# 方式 1：按注册名或 .dsl 文件路径加载任意策略
cfg = PipelineConfig.pruned_best(target_volatility=0.008, seed=2026)
pipe = EndToEndPipeline("volatility_breakout", pipeline_config=cfg)  # 或 Path("my_alpha.dsl")

# 方式 2：自定义纯 Python 策略类（自动验证因果性 + Z3/Shield 护盾投影）
class MyMomentumAlpha(BasePythonStrategy):
    name = "MyMomentumAlpha"
    limits = HardLimits(max_position=0.85, min_position=-0.85, allow_short=True)

    def compute_alpha(self, close, volume, *, open_=None, high=None, low=None, features=None):
        ret = np.zeros_like(close, dtype=np.float64)
        if len(close) > 1:
            ret[1:] = np.diff(np.log(np.maximum(close, 1e-8)))
        return np.tanh(ret * 30.0)

register_strategy("my_momentum", MyMomentumAlpha(), overwrite=True)
pipe_custom = EndToEndPipeline("my_momentum", pipeline_config=cfg)

bars = load_bars_json(Path("data/cache/binance_btcusdt_1h_4320.json"))
embargo = 24
pipe_custom.train_causal_dit(bars[:1200])
pipe_custom.train_virtual_rl(bars[1200 + embargo : 3576])
summary, _ = pipe_custom.evaluate_walkforward(bars[3576 + embargo :])
print(f"Ret={summary.total_return:+.2%}  Sharpe={summary.sharpe_like:+.2f}  MaxDD={summary.max_drawdown:.2%}")
```

`pruned_best(**overrides)` 接受任意 `PipelineConfig` 字段覆盖，例如日线场景传入 `annualization_periods=252.0`。

### 测试与复现

```bash
# 全量单元 / 属性 / 端到端集成测试（含未来数据扰动不变性 & 可扩展策略测试）
uv run pytest -q

# 用任意策略运行端到端闭环演示（可传注册名或 .dsl 文件路径）
uv run python scripts/run_e2e_pipeline.py --strategy spectral_trend --pruned
uv run python scripts/run_e2e_pipeline.py --list-strategies

# 6 核心场景 V3 Full 基准 → artifacts/v3_core_benchmark.json
uv run python scripts/run_v3_ablation.py --mode benchmark --subset core

# 12 因子消融（可用 --strategy 替换为任意自定义策略）→ artifacts/v3_ablation_report.json
uv run python scripts/run_v3_ablation.py --mode ablation --subset ablation4
#   只跑部分变体 / 快速模式：--variants 00,01,06 --fast

# P1/P2/P3 精简配置对比 → artifacts/v3_pruned_comparison.json
uv run python scripts/run_v3_ablation.py --mode pruned --subset core

# 生成 V3 交互式 HTML 技术报告
uv run python scripts/build_v3_html_report.py
```

> [!NOTE]
> `data/cache/` 与 `artifacts/` 已加入 `.gitignore`。复现前请先准备好行情缓存（`binance_*_1h_4320.json`、`em_*_1d.json`、`yahoo_*_1d_5y.json`），实验脚本从仓库根目录读取 `data/cache/`。

## 仓库结构 · Repository Structure

```text
financetransform/
├── src/financetransform/
│   ├── domain.py                 # 领域契约：PointInTimeBar、订单/风控枚举
│   ├── causal/                   # barrier.py 双时间戳 PIT 屏障 · journal.py 预测先提交日志
│   ├── data/                     # market_loader.py 真实行情加载、清洗与时间戳校准
│   ├── signals/                  # causal_spectral.py 多尺度因果统计 + STFT/小波/Hilbert 冲击波
│   ├── models/
│   │   ├── causal_dit.py         # Causal RevIN · 因果 Patch · CI-TCN · Causal DiT 去噪器
│   │   └── looped_transformer.py # MASTER · DLinear/TimeMixer · iTransformer/TimeXer · DiffAttn · Looped TF
│   ├── strategy/                 # grammar · ast_ir · verifier(Z3) · compiler · encoder · shield
│   ├── simulation/               # matching.py 下一根开盘 IOC 撮合 · nautilus_bridge.py
│   ├── rl/                       # trading_env.py Gymnasium 防偷看交易环境
│   ├── portfolio/                # ledger.py 复式账本 · risk.py 锁存熔断风控
│   ├── execution/                # adapters.py Sim / LocalPaper / CCXT / Alpaca
│   └── pipeline/                 # workflow.py PipelineConfig / EndToEndPipeline · strategies.py 策略 DSL 库
├── tests/                        # data / models / simulation / strategy / integration（103 项）
├── scripts/                      # run_v3_ablation.py · build_v3_html_report.py · run_e2e_pipeline.py · ...
├── docs/                         # TECHNICAL_REPORT_V3.md · TECHNICAL_REPORT_V2.md · ARCHITECTURE.md
├── assets/                       # icon.svg · architecture_v3.png · ablation_benchmark.png · pruned_comparison.png
├── artifacts/                    # 实验 JSON / HTML 报告（本地生成，git 忽略）
├── data/cache/                   # 行情缓存（本地，git 忽略）
├── pyproject.toml · uv.lock
├── CITATION.cff · LICENSE
└── README.md
```

## 局限性 · Limitations

- **绝对收益仍为负**：V3 Full 与 P2 的 6 场景平均收益分别为 −1.43% 与 −1.74%；在 SPY/QQQ 牛市段分别跑输买入持有 2.60 与 3.86 个百分点，HK_0700 的 −19.84% 与买入持有基本一致。系统目前的优势主要体现在下跌市场的回撤控制（BTC 相对买入持有超额 +28.22%）。
- **统计显著性有限**：所有结果都来自单随机种子（2026），场景数量少（消融 4 个、核心 6 个），也没有报告置信区间。同名的 `00_V3_Full` 在消融批次与核心基准批次中 BTC 结果差异很大（−4.87% vs +3.10%），说明运行间方差不可忽略，消融结论应视为方向性证据。
- **跨频率平均**：1h 加密场景与日线股票场景的 Sharpe 年化口径不同，直接算术平均会让高频场景（尤其 BTC）主导均值。
- **空仓效应**：部分配置在部分场景完全不交易（P2 的 ETH、消融 03/07/08 的 BTC），Sharpe 为 0 会抬高平均值。

## 多 AI 协作署名 · Multi-AI Collaboration Attribution

本项目由多个 AI 智能体在人类维护者的指导下协作完成，遵循"方案设计 → 实现 → 交叉审查 → 实测验证"的流程：

| 参与者 | 贡献 |
|---|---|
| Gemini Hydrogen | 架构设计、实现与交叉审查 |
| Codex GPT-6.3-Astra | 架构设计、实现与交叉审查 |
| Claude Opus 5.5 | 架构设计、实现、交叉审查、文档与技术报告 |
| 人类维护者 | 目标设定、方案取舍、实验执行与最终验收 |

V3 的发布材料（README、技术报告、架构图与基准图）由多智能体团队并行产出。所有数值都直接取自 `artifacts/` 下的实验 JSON，没有经过人工修改。

## 引用 · Citation

如果本项目对你的研究有帮助，请按 [`CITATION.cff`](CITATION.cff) 引用：

```bibtex
@software{financetransform2026,
  title   = {{FinanceTransform}: Causal Zero-Lookahead Quantitative Trading with
             {AI4MATH} Formal Strategies and Quant Transformer Fusion},
  author  = {{Ryan-YU-socialism and FinanceTransform Contributors}},
  year    = {2026},
  version = {0.3.0},
  url     = {https://github.com/Ryan-YU-socialism/FinanceTransform},
  license = {MIT},
  note    = {Technical Report V3: 12-factor ablation and P2 UltraLite pruning}
}
```

### 致谢 · Acknowledgements

本项目参考并因果化改写了以下开源工作的思想：PatchTST (ICLR 2023)、MASTER (AAAI 2024)、iTransformer (ICLR 2024)、TimeXer (NeurIPS 2024)、DLinear (AAAI 2023)、TimeMixer (ICLR 2024)、Differential Transformer (ICLR 2025)、DiT、Diffusion-TS、Looped Transformer、Flamingo，以及 NautilusTrader、Gymnasium、Stable-Baselines3、Z3。

## 许可证 · License

本项目以 [MIT License](LICENSE) 发布。

# FinanceTransform V2 完整技术报告

> **版本与验证基准**：本文档基于当前工作区代码实况与本机（Windows / Python 3.12 / RTX 5060 CUDA）全量 99 项自动化测试及最新实时拉取的长周期真实行情实测结果撰写，涵盖系统从 V1（合成数据原型）演进至 V2（`PatchTST + MASTER + 全球量化机构风控叠加层`）的全部工程与算法细节。

---

## 一、项目定位与总体架构

**FinanceTransform** 是一个面向**严格防未来信息泄露（Zero Look-Ahead）**的端到端智能量化研究与交易执行框架。项目将四个通常独立发展的领域严密焊接在同一条因果流水线上：

1. **AI4MATH 策略形式化范式**：用 Lean 4 风格 DSL 描述交易策略，通过静态量纲检查、Z3 结构归纳因果证明、Z3 硬约束可满足性验证、树结构神经编码与运行时数学投影护盾，让策略“可证明、可编码、可兜底”。
2. **多时间尺度频域信号处理 + Causal DiT 因果去噪**：在严格 $\le t$ 因果窗内提取短盘/中盘/长盘、STFT 频谱、小波多尺度能量与 Hilbert 冲击波特征，再经引入 `PatchTST` 思想（`CausalRevIN` + 因果 Patch + 通道独立编码）的 `CausalDiTDenoiser` 提升信噪比且不压缩幅值。
3. **策略条件化 Looped Transformer（融合 `MASTER` + `PatchTST` + 三层次多头激活）**：在权重共享循环思考的每一层中，通过市场状态引导特征门控（`MarketGuidedFeatureGate`）和三层次多头交叉注意力（`GatedStrategyCrossAttention`），动态激活当前市场体制下生效的策略条款，并同步输出下一时刻收益预测、不确定度与 RL 动作分布。
4. **防偷看虚拟交易底座与机构级同构执行**：以双时间戳隔离、`PredictionJournal` 强制先封存后揭晓状态机、下一根开盘价保守撮合、`NautilusTrader` 真实引擎生命周期校验、复式账本与锁存风控构成虚拟盘 RL 底座，并与 `LocalPaper / CCXT / Alpaca` 实盘接口共享同一套决策与风控契约。

### 系统端到端数据流

```mermaid
flowchart TD
    DSL["AI4MATH 策略 DSL (strategies.py)"] --> Parse["Lark 解析与量纲类型检查 (grammar.py / ast_ir.py)"]
    Parse --> Z3["Z3 因果证明 + 硬约束求解 (verifier.py)"]
    Z3 --> Comp["因果算子编译器 F_s(t) (compiler.py)"]
    Z3 --> Enc["StrategyEncoder 树编码 + FiLM (encoder.py)"]
    Z3 --> Shield["StrategyShield 欧氏投影护盾 (shield.py)"]

    Market["PointInTimeBar 双时间戳行情 (market_loader.py / barrier.py)"] --> Sig["CausalSignalProcessor 24维因果多尺度/频域特征 (causal_spectral.py)"]
    Sig --> DiT["CausalDiTDenoiser: CausalRevIN + Patch + CI + Causal DiT (causal_dit.py)"]

    DiT -->|"去噪特征 denoised_market"| Looped["StrategyLoopedTransformer (looped_transformer.py)"]
    Sig -->|"原始特征 raw_market (保留冲击波)"| Looped
    Comp -->|"4维因果策略参考信号"| Looped
    Enc -->|"strategy_mem / strategy_global / role_tags"| Looped
    Port["Portfolio 状态 (ledger.py / risk.py)"] --> Looped

    Looped -->|"pred_return, pred_std, action_mean"| Overlay["机构叠加层: Vol-Targeting + SNR成本门控 + 执行惯性 (workflow.py)"]
    Overlay --> Shield
    Shield -->|"投影后目标仓位 + safe_bounds"| Journal["PredictionJournal 先封存预测 -> 推进市场 -> 揭晓收益 (journal.py)"]
    Journal --> Match["NextBarMatchingEngine 保守开盘撮合 / LivePaperRunner (matching.py / adapters.py)"]
    Match -->|"真实收益 & 账本状态"| RL["虚拟环境 RL (PPO + 深监督预测校准) (trading_env.py / workflow.py)"]
```

### V1 到 V2 的核心演进对比

在首次接入真实历史行情（`BTC/USDT 1h` 1,000 根与 `SPY 日线` 501 根）时，系统暴露出 4 类真实市场问题；V2 针对性完成了全部修复与架构升级：

| 诊断暴露的问题 (V1) | 根本原因定位 | V2 对应升级方案 |
|---|---|---|
| **特征幅值被 DiT 压扁**（`SPY` 跌入死区、`BTC` 短线拐点滞后） | `train_causal_dit` 使用重度 `alpha_ema=0.35` 目标；DiT 缺少归一化/反归一化机制 | 引入 `PatchTST` 风格严格因果 **`CausalRevIN`**（`denormalize` 恢复原始幅度）+ 保幅 3 抽头因果低通/滚动标准差匹配目标 `_build_amplitude_preserving_causal_target` |
| **高频无效换手吞噬毛利**（RL 组换手达 `95~206` 倍，手续费消耗数千美元） | 初始探索噪声 `actor_log_std=-0.5`（std≈`0.606`）；RL 无换手惩罚；策略先验过弱 (`0.05`)；无执行惯性 | `actor_log_std` 初值降至 `-1.6`（std≈`0.202`）并钳制 `[-4.0,-0.5]`；Env 新增 `turnover_penalty`；加入 `execution_inertia`、`action_deadband`、`min_confidence_ratio` 与强策略先验 `0.35` |
| **RL 奖励被预测误差淹没、训练策略漂移** | `CausalTradingEnv` 默认将 `prediction_penalty * error^2` 计入交易奖励，早期误差比交易收益大 `8~40` 倍；单段短序列反复训练过拟合 | `EndToEndPipeline._make_env` 将交易奖励中 `prediction_penalty` 解耦设为 `0.0`（预测头由 `pred_mse + pred_nll + loop_mse` 独立监督）；新增 `rl_episode_bars` 分层随机分段采样 |
| **相邻切分体制剧变与跨期分布漂移** | 短周期样本（13 天）难以覆盖牛熊震荡切换；无切分隔离带；特征对体制切换不敏感 | 拉长真实行情至 **4,320 根（6 个月 1h）与 5 年日线** + `24` 根 **Purged Embargo** 隔离带；引入 `MASTER` 风格 `MarketGuidedFeatureGate` + `CausalRevIN` + `Causal Vol-Targeting` |

---

## 二、数据层与防偷看因果内核

### 2.1 真实行情加载、清洗与时间戳校准

模块：[market_loader.py](../src/financetransform/data/market_loader.py)

1. **多源支持与重试保护**：
   - `fetch_binance_klines`：访问 Binance 公开现货 REST `/api/v3/klines`（自动遵守系统代理，无需 API Key），按 `event_ns` 去重分页拉取 4,000～6,000+ 根历史 K 线，内置 `_http_get_with_retry`（对 HTTP `429/5xx`、`URLError`、`TimeoutError`、`OSError` 指数退避重试并解析 `Retry-After`），实盘分页间加 `0.15s` 限流保护。
   - `fetch_yahoo_klines`：访问 Yahoo Finance v8 Chart API，支持 `range_="5y"` 日线，自动跳过缺失空值 Bar。
   - `save_bars_json` / `load_bars_json` / `load_bars_csv`：本地缓存序列化并在读回时通过 `_finalize_bars` 强制排序、去重与重编 `sequence`。
2. **严格因果时间戳与未收盘过滤**：
   - **未收盘过滤**：若接口返回的 K 线 `close_ms > cur_now_ms`，直接丢弃尚未走完的当前实时 Bar，绝不使用未定型极值。
   - **双时间戳精确对齐**：`event_ns = open_ms * 1_000_000`，`available_ns = close_ms * 1_000_000`（如 Binance 1 小时线 `close_ms = next_open_ms - 1`）。这样当前 K 线在收盘最后一毫秒才对外可见，下一根 K 线开盘（`next_open_ms`）严格晚于前一决策时点，既不偷看当根收盘也不被保守撮合引擎误判为错过开盘。
   - **`sanitize_and_build_bar`**：剔除 `NaN/Inf` 或非正价格，对极少数数据源因舍入引起的轻微越界做 `high = max(h, o, c)`、`low = min(l, o, c)` 清洗，确保每一根输出 Bar 严格通过 `validate_bar`。

### 2.2 核心领域契约与因果屏障

- **领域契约**（[domain.py](../src/financetransform/domain.py)）：
  - `PointInTimeBar`：含 `instrument`、`event_ns`、`available_ns`、`open/high/low/close/volume`、`revision`、`sequence`、`funding_rate`、`spread_bps`。
  - `OrderIntent`、`Order`、`ExecutionEvent`、`PortfolioSnapshot`、`RiskDecision`、`PredictionRecord` 全部采用 `@dataclass(frozen=True, slots=True)` 不可变契约。
- **双时间戳历史版本屏障**（[barrier.py](../src/financetransform/causal/barrier.py)）：
  - `PointInTimeDataFeed` 按 `(instrument, event_ns)` 维护历史发布版本，使用 `bisect_right` 只返回 `available_ns <= as_of_ns` 的最高可用版本。
  - `decision_times` 仅随新行情推进，补发旧 K 线或单独修订历史不触发重复交易。
  - `CausalMarketView` 为只读不可变窗口快照，不保存底层 `DataFeed` 引用、回调或任何未来序列长度信息。
- **强制预测封存状态机**（[journal.py](../src/financetransform/causal/journal.py)）：
  - `PredictionJournal` 强制执行 `observe → committed → advanced → observe` 四步状态机：
    1. `commit_prediction`：在决策时点 `as_of_ns` 计算 `sha256(astuple(view) + observation_bytes)` 指纹，封存预测收益率、不确定度、原始/护盾后权重。
    2. `advance_market`：在推动市场时钟前锁定基准价 `self._reference_close = self._view.latest.close`，推进至下一决策时点。
    3. `reveal_outcome`：以封存时锁定的基准价计算真实收益 `next_close / reference_close - 1.0`（不受后续数据修订回填影响）并返回 `PredictionOutcome`。

---

## 三、专业级虚拟交易、复式账本与实盘同构底座

### 3.1 保守开盘撮合与 NautilusTrader 引擎桥接

1. **`NextBarMatchingEngine`**（[matching.py](../src/financetransform/simulation/matching.py)）：
   - 仅使用下一根 K 线的 `open` 价（或外部 L1 `OpeningQuote`）按 IOC（Immediate-Or-Cancel）方式撮合，绝不使用下一根 `high / low / close` 或当根未来成交量。
   - **成交深度上限**：`capacity = previous.latest.volume * max_participation`（默认 `0.1`），同方向订单共享流动性，未成交余量即刻撤销。
   - **三项摩擦建模**：
     - 半买卖价差与滑点：`slippage = half_spread + mid * slippage_bps / 10_000`
     - 平方根波动率冲击：`impact = mid * impact_coefficient * volatility * sqrt(quantity / volume)`（`volatility` 仅由历史已收盘对数收益计算）
     - 成交手续费：`fee = price * quantity * fee_bps / 10_000`
   - **迟到拒单**：若 `opening <= previous.as_of_ns` 或 `opening <= order.submit_ns + latency_ns`，直接标记为 `CANCELLED`，杜绝回溯成交。
2. **`NautilusBacktestBridge`**（[nautilus_bridge.py](../src/financetransform/simulation/nautilus_bridge.py)）：
   - 直接实例化 `nautilus_trader==1.231.0` 的 `BacktestEngine`（`OmsType.NETTING`, `AccountType.MARGIN`, `bar_execution=False`），把开盘时刻转换为独立 `QuoteTick`（用前一根已发布成交量作深度），重放订单以校验官方第三方撮合生命周期与 `client_order_id` 状态流转。

### 3.2 复式账本、锁存熔断风控与同构执行适配器

1. **`PortfolioLedger`**（[ledger.py](../src/financetransform/portfolio/ledger.py)）：
   - 每笔成交与资金费结算生成 `LedgerEntry`，在 `_post` 中强制校验复式借贷平衡：`cash_delta + inventory_delta + fee + funding - realized_pnl == 0`（精度容差 `1e-10`）。
   - 支持按 `execution_id` 幂等去重、多空反手加权平均成本核算、资金费率逐期结算（正费率由多头支付）及按 UTC 日记录日末权益。
2. **`RiskManager`**（[risk.py](../src/financetransform/portfolio/risk.py)）：
   - 三态锁存熔断：`NORMAL` → `REDUCE_ONLY`（回撤 $\ge$ `reduce_drawdown`）→ `HALTED`（回撤 $\ge$ `halt_drawdown`），熔断后不因价格反弹自动解除。
   - 支持将来自 `StrategyShield` 的 `safe_bounds` 与组合杠杆/单标的限额取交集；若价格漂移导致换手窗口与安全箱不交，优先恢复安全箱硬上限（`turnover_relaxed`）。
3. **同构执行适配器**（[adapters.py](../src/financetransform/execution/adapters.py)）：
   - 统一实现 `ExecutionAdapter` 协议：`SimulatedExecutionAdapter`（`BACKTEST`）、`LocalPaperAdapter`（`PAPER`）、`CCXTExecutionAdapter`、`AlpacaExecutionAdapter`。
   - 所有远程适配器默认 `paper=True, allow_live=False`，未经显式授权直接抛出 `PermissionError`；支持 `client_order_id` 线程锁幂等校验、非报价币手续费隔离检查以及沙盒状态强校验。

### 3.3 Gymnasium 防偷看 RL 环境

模块：[trading_env.py](../src/financetransform/rl/trading_env.py)

- **观测空间 `observation_space`**：
  - `history` `(window_size, 7)`：相对前收盘价的 `(O, H, L, C)` 收益率、`log1p(volume)`、`spread_bps / 10_000`、`funding_rate`（尺度不变）。
  - `portfolio` `(6,)`：归一化后的 `(cash, net_exposure, equity, peak_equity, drawdown, is_reduce_only)`。
  - `signals` `(window_size, 24)`：仅在当前可见窗口内现场计算的 24 维因果多尺度/频域特征。
  - 每次返回观测前将字节固化进 `self._observation_bytes`，防止外部修改数组篡改哈希证据。
- **V2 奖励函数**：
  $$\text{reward}_t = \left(\frac{\text{equity}_{t+1}}{\text{equity}_t} - 1\right) - \lambda_{\text{risk}} \cdot \text{risk\_cost}_t - \lambda_{\text{turn}} \cdot |w^{\text{shield}}_t - w_{t-1}| - \lambda_{\text{pred}} \cdot (e^{\text{pred}}_t)^2$$
  其中在 RL 交易训练时默认配置 $\lambda_{\text{pred}} = 0$（预测校准完全交给端到端监督损失），并设置显式 $\lambda_{\text{turn}} = 0.0025$ 惩罚无效换手。

---

## 四、AI4MATH 范式策略形式化与护盾系统

### 4.1 Lean 4 风格策略语法与量纲类型论内核

1. **策略 DSL 语法**（[grammar.py](../src/financetransform/strategy/grammar.py)）：
   - 基于 `lark` LALR 解析器，支持 5 大区段：`parameters`（参数名、类型与 `[lower, upper]` 区间）、`preconditions`（前置布尔条件）、`alpha_expr`（主信号表达式）、`invariants`（`hard / soft / hint` 分层纪律）与 `sizing`（`target / scale / deadband / smoothing`）。
2. **7 种物理量纲与树结构编码**（[ast_ir.py](../src/financetransform/strategy/ast_ir.py)）：
   - 定义 `Dim` 枚举：`PRICE`, `RETURN`, `VOLUME`, `RATIO`, `FREQ`, `BOOL`, `SCALAR`，静态拒绝如 `close + short_ret`（价格 + 收益）等非法量纲组合。
   - **波兰前缀序列化与 8 通道树编码**（`encode_strategy`）：把整份策略按 `[CLS] [PARAMS].. [PRE].. [ALPHA].. [HARD].. [SOFT].. [HINT].. [SIZING].. [EOS]` 展开，输出长度对齐的 `token_ids`、`node_depths`、`sibling_indices`、`role_tags`（`Role`）、`node_types`（`NodeType`）、`dim_ids`、`values`、`parent_indices`。

### 4.2 Z3 形式化证明与因果算子编译

1. **Z3 定理证明器**（[verifier.py](../src/financetransform/strategy/verifier.py)）：
   - **`verify_causality`**：对 AST 做结构归纳，验证证明义务 $\forall \theta \in \Theta.\ \forall t.\ \forall X,X'.\ X[0..t] = X'[0..t] \implies F_\theta(X)(t) = F_\theta(X')(t)$，计算每个算子的时间足迹 `lead(node)` 并交由 Z3 判定在整个参数域 $\Theta$ 上是否存在 `lead > 0` 的反例，同时估算预热步数 `warmup`。
   - **`verify_invariants_z3`**：结合领域公理（如 `max_position <= max_leverage`、`not allow_short => min_position >= 0`）验证所有 `hard` 不变量的可满足性，冲突时提取最小 `unsat core`，存在参数破坏鲁棒性时给出反例；`derive_hard_limits` 用 `z3.Optimize` 导出运行时护盾限额 `HardLimits`。
2. **因果算子编译器**（[compiler.py](../src/financetransform/strategy/compiler.py)）：
   - 所有滑窗算子采用左侧补 `NaN` + `sliding_window_view`、递归 `EMA` 采用 `scipy.signal.lfilter`，输出 `(T, 4)` 参考策略信号：`alpha_signal`、`precondition_ok`、`trend_confidence`、`momentum_reversion`。

### 4.3 树结构神经编码器与运行时数学护盾

1. **`StrategyEncoder`**（[encoder.py](../src/financetransform/strategy/encoder.py)）：
   - 融合词元、树深度、兄弟序号、角色、句法类别、量纲、绝对位置、对数压缩数值通道及**父节点嵌入线性投影**；
   - 构造 16 维 `constraint_feature_vector`（9 维 Z3 `HardLimits` + 7 维 AST 结构统计），经**零初始化 FiLM** 全局调制所有节点；
   - 经 2 层 Pre-LN `TransformerEncoder` 输出 `strategy_mem (B, M, D_s)`、`strategy_global (B, D_s)` 与 `strategy_role_tags (B, M)`。
2. **`StrategyShield`**（[shield.py](../src/financetransform/strategy/shield.py)）：
   - 构造静态安全箱 $B$（仓位/多空/杠杆交集）、熔断缩放 $B_{cb} = s \cdot B$（回撤/冲击波熔断）、换手区间 $T = [w_{\text{prev}} - \tau, w_{\text{prev}} + \tau]$，执行欧氏投影 $\Pi(a) = \text{clip}(a, B_{cb} \cap T)$，并经 `hypothesis` 属性测试验证安全性、换手约束、最小干预、幂等性与单调性。

### 4.4 内置形式化策略库（实测主力策略）

模块：[strategies.py](../src/financetransform/pipeline/strategies.py)

- **`BuyLowSellHigh`**：`alpha_expr := tanh((-0.65 * short_z - 0.35 * med_ret * 20.0) / z_scale)`，要求 `volume > 0` 与 `abs(shockwave) < 0.92`，配合 `smoothing := 3`、`deadband := 0.22`、`max_position <= 0.85`、`max_turnover <= 0.6`。
- **`MultiScaleSpectralTrend`**：结合中/长盘斜率、短盘 z-score、低高频能量比与跨周期方向一致性门控：
  `tanh(0.45 * med_slope + 0.35 * long_slope + 0.20 * ts_zscore(close, fast_win)) * if_else(fft_low >= fft_high, 1.0, 0.4) * if_else(med_slope * long_slope > 0, 1.0, 0.5)`，并附加 `fft_entropy < 0.94`、`abs(shockwave) < 0.92` 等前置及软约束。
- 另有 **`SimpleTrendDemo`**（最简趋势演示）与 **`ShockwaveSpectralReversion`**（冲击波均值回归）。

---

## 五、多尺度因果信号处理与 PatchTST + MASTER + Looped Transformer

### 5.1 24 维因果多时间尺度频域与冲击波特征

模块：[causal_spectral.py](../src/financetransform/signals/causal_spectral.py)

`CausalSignalProcessor` 对任意时刻 $t$ 严格仅使用 `[0..t]` 切片提取 24 维特征：
- **短盘（4 维，`short_window=6`）**：`short_log_ret`、`short_zscore`、`short_vol`、`short_volume_z`
- **中盘（4 维，`medium_window=16`）**：`med_cum_ret`、`med_trend_slope`（归一化线性斜率）、`med_efficiency_ratio`（Kaufman 效率比）、`med_vol`
- **长盘（4 维，`long_window=32`）**：`long_cum_ret`、`long_trend_slope`、`long_drawdown`、`long_vol_regime`（中长波比）
- **因果 STFT 频域（5 维，`fft_window=16`）**：汉宁窗 `rfft` 计算低/中/高频能量比（`fft_low/mid/high_energy_ratio`）、归一化频谱熵（`fft_spectral_entropy`）、谱质心（`fft_spectral_centroid`）
- **因果离散小波（3 维，`PyWavelets db2`）**：`wav_approx_energy_ratio`、`wav_detail_mid_ratio`、`wav_detail_high_ratio`
- **因果 Hilbert 与冲击波（4 维）**：瞬时包络 z-score（`hilbert_envelope_z`）、瞬时频率（`hilbert_inst_freq`）、正频谱通量（`spectral_flux_shock`）与有符号综合冲击波强度（`shockwave_intensity`）。

### 5.2 PatchTST 风格严格因果 DiT 去噪器 (`CausalDiTDenoiser`)

模块：[causal_dit.py](../src/financetransform/models/causal_dit.py)

V2 保留了 `AdaLN-Zero` 因果残差块与上三角 $-\infty$ 因果自注意力掩码，并将 `yuqinie98/PatchTST`（ICLR 2023）的核心组件全面改写为严格因果形式：

1. **严格因果滚动统计与可逆实例归一化（`CausalRevIN`）**：
   - `causal_rolling_moments` 采用左侧零填充 + `unfold` + 有效计数掩码计算两遍法总体均值与方差（覆盖窗口 `[max(0, t-w+1)..t]`，绝不用前缀和相减，避免浮点抵消误差），统计量 `detach`。
   - 训练与推理都在 `CausalRevIN` 归一化空间执行扩散去噪；`denoise()` 结束时通过 `revin.denormalize` 与 `revin.denormalize_scale` 将去噪结果与不确定度**精准恢复到原始幅度空间**，彻底解决不同行情尺度下特征塌缩进死区的问题。
2. **因果时间 Patch 嵌入（`CausalPatchEmbedding`）与通道独立分支（`ChannelIndependentTemporalEncoder`）**：
   - `CausalConv1d` 仅在左侧填充 `(kernel_size - 1) * dilation`，默认 `patch_len = 4`，每个 token $t$ 捕捉子序列 $[t-3..t]$ 的局部斜率与形态。
   - `ChannelIndependentTemporalEncoder` 让全部特征通道共享同一套膨胀因果残差卷积权重（`dilations=(1, 2, 4)`，带零初始化时间步 FiLM 调制），并给出独立噪声预测 $\epsilon_{\text{CI}}$，再与跨特征主干预测 $\epsilon_{\text{trunk}}$ 按可学习逐通道权重 $\sigma(\text{ci\_mix\_logit})$ 融合。
3. **联合训练损失与少步确定性推理**：
   - 训练损失 = 时域噪声重构 MSE + `0.15` × Tweedie 一步干净估计的 `rfft` 频域幅度谱 L1 对齐 + `0.05` × 异方差不确定度 NLL 校准。
   - 推理采用 `SDEdit` 起点（`sdedit_start_step=6`）+ `ddim_infer_steps=3` 确定性去噪（无随机采样抖动，保证未来扰动不变性）。

### 5.3 MASTER + PatchTST + 三层次多头策略 Looped Transformer

模块：[looped_transformer.py](../src/financetransform/models/looped_transformer.py)

`StrategyLoopedTransformer` 是整个决策与预测的核心主干：

1. **MASTER 风格市场状态引导特征门控（`MarketGuidedFeatureGate`）**：
   - 在每个时刻 $t$ 拼接 5 组严格因果市场上下文向量（共 $5 F_{\text{mkt}}$ 维）：
     $$m_t = \big[\tilde{x}_t,\ x_t,\ \mu_{\text{roll}}(x)_t,\ \log \sigma_{\text{roll}}(x)_t,\ \log \text{rms}_{\text{roll}}(x - \tilde{x})_t\big]$$
     （分别刻画去噪趋势水平、原始突发信号、长期均值基准、波动率体制与高频噪声/残差能量），加上持仓状态投影 `portfolio_state`。
   - 经 `SiLU` MLP 输出逐通道重要性权重 $g_t = F_{\text{mkt}} \cdot \text{softmax}(\text{logits}_t / \tau)$（通道均值恒为 1，输出层零初始化 $\implies$ 初始恒等门控），在牛市/熊市/高波震荡间动态调整各特征权重，并同时作用于 `denoised_market` 与 `raw_market`。
2. **PatchTST 因果 Patch + 门控加权通道独立编码**：
   - 主干入口同时融合逐点线性投影、因果 Patch 卷积 `market_patch`，以及基于 `gates / F_mkt` 作为软通道池化权重的通道独立分支 `ci_encoder`。
3. **权重共享循环推理与每层三层次多头策略交叉注意力（`LoopedStrategyLayer` / `GatedStrategyCrossAttention`）**：
   - `num_layers_per_loop=2` 层网络循环执行 `num_loops=4` 轮（训练期 `grad_last_k_loops=2` 梯度截断）。每轮开始通过 `h_in = h + input_inj_proj(h0)` 重新注入市场与策略基准，并用 `cond_vec = port_vec + strat_vec + loop_emb(r)` 驱动每层 `AdaLN-Zero` 全局调制。
   - **三层次多头策略交叉注意力**：根据 `strategy_role_tags` 将 `strategy_mem` 切分为 **Tier 0（硬规定与前置条件：`PRECONDITION=3, HARD=5`）**、**Tier 1（主 Alpha 与仓位：`PARAM_DECL=2, ALPHA=4, SIZING=8`）**、**Tier 2（软约束与提示：`SPECIAL=1, SOFT=6, HINT=7`）**。每个注意力头根据当前市场隐状态由 `tier_router` 实时计算三层激活分布并加权融合，通过零初始化可学习门控 `x + tanh(attn_gate) * out` 写回主干，并对外暴露 `rule_activations` 与 `rule_token_attention`。
4. **RL 探索稳定性改造**：
   - `actor_log_std` 初始值设定为 **`-1.6`**（std $\approx 0.202$），并在 `forward()` 中钳制至 **`[-4.0, -0.5]`**。

---

## 六、端到端工作流与全球量化机构执行叠加层

模块：[workflow.py](../src/financetransform/pipeline/workflow.py)

1. **严格跨阶段因果边界水印与 Purged Embargo**：
   - `train_causal_dit` 记录 `_dit_max_available_ns`；`train_virtual_rl` 校验 `min_avail > _dit_max_available_ns`；`evaluate_walkforward` 校验测试期严格晚于所有训练水印；验证脚本额外在切分间预留 `embargo = 24` 根 K 线隔离带。
2. **保幅因果 DiT 去噪目标（`_build_amplitude_preserving_causal_target`）**：
   - 采用严格因果 3 抽头低通滤波（$0.55\,x_t + 0.30\,x_{t-1} + 0.15\,x_{t-2}$），再用 `roll_window=8` 的因果滚动标准差做方差匹配缩放（安全截断 `[0.75, 1.8]`），滤除高频毛刺同时保留真实趋势与冲击幅度。
3. **分层多体制采样 RL + 深监督联合优化**：
   - `rl_episode_bars` 开启时，`_select_rl_episode_starts` 使用分层随机排列从长历史中为不同回合抽取连续片段，确保模型同时经历牛市、熊市与震荡期。
   - PPO 更新支持 mini-batch（`ppo_batch_size=128`），与未来收益预测损失（`pred_mse + 0.1 * pred_nll + 0.5 * loop_mse`）及策略先验正则（`strategy_prior_weight * mse(action_mean, alpha_signal)`）联合优化。
4. **全球量化机构执行叠加层（`_apply_institutional_overlay` + `_apply_action_deadband`）**：
   - **因果波动率目标缩放（Vol-Targeting）**：仅利用观测窗口内 `history[1:, 3]` 收益率计算因果实现波动率 $\sigma_t$，按 `clip(target_volatility / sigma_t, 0.25, 1.25)` 缩放目标仓位。
   - **成本敏感置信度门控（SNR Hurdle）**：若 `|pred_ret| / pred_std < min_confidence_ratio` 且动作试图放大或反向开仓，维持原仓位以避免无谓手续费摩擦。
   - **L2 最优执行惯性（`execution_inertia`）与死区过滤（`action_deadband`）**：执行 `adjusted = (1 - inertia) * adjusted + inertia * prev_weight` 平滑换手，再过 `StrategyShield.project`，最后由死区抑制微小抖动（当安全箱收窄触发减仓时绝不拦截）。
5. **`LivePaperRunner`**：以完全相同的模型推理、机构叠加层、护盾、风控链条对接 `LocalPaper / CCXT / Alpaca`，支持挂单阻塞保护与 `settle_on_bar` 撮合/资金费结算闭环。

---

## 七、全量验证与长周期真实历史行情实测分析

### 7.1 自动化测试套件（99 项全数通过）

执行 `.venv\Scripts\python.exe -m pytest -v`：**99 passed, 2 warnings**（耗时 `26.18s`，2 条 warning 为 `nautilus_trader` 内部调用 `Pandas4Warning: Timestamp.utcnow`）。

- [test_market_loader.py](../tests/data/test_market_loader.py)（4 项）：OHLCV 清洗、Binance 未收盘过滤、Yahoo 空值跳过、JSON/CSV 往返。
- [test_causal_signals_and_models.py](../tests/models/test_causal_signals_and_models.py)（19 项）：24 维因果信号未来不变性、`causal_rolling_moments` 与朴素实现一致性、`CausalRevIN` 往返与小幅值保留、`CausalPatchEmbedding` 有限因果感受野、通道独立严格隔离、`CausalDiT` 幅度等变性、`MarketGuidedFeatureGate` 恒等初始化与体制自适应、`+50 / +1e-5` 未来扰动逐位不变性及零未来梯度。
- [test_causal_trading_env.py](../tests/simulation/test_causal_trading_env.py)（16 项）：双时间戳修订隔离、`PredictionJournal` 状态机、IOC 撮合、复式账本资金费、锁存熔断、Gymnasium `check_env`、`NautilusBacktestBridge` 真实引擎生命周期、`turnover_penalty` 验证与远程适配器实盘保护。
- [test_ai4math_strategy.py](../tests/strategy/test_ai4math_strategy.py)（53 项）：DSL 语法往返、量纲类型检查、波兰前缀可逆性、Z3 因果证明与反例构造、Z3 冲突检测、编译器因果性、`StrategyEncoder` 融合、`StrategyShield` `hypothesis` 随机性质测试。
- [test_end_to_end_pipeline.py](../tests/integration/test_end_to_end_pipeline.py)（7 项）：端到端闭环、护盾-风控联合边界、已训练模型未来扰动不变性、保幅去噪目标能量测试、RL 分段采样与死区、`4320` 根 Binance 分页与 `5y` Yahoo 测试、机构 `Vol-Targeting` 与置信度门控。

### 7.2 最新长周期真实历史行情样本外实测（RTX 5060 CUDA）

运行 [run_real_data_validation.py](../scripts/run_real_data_validation.py) 强制拉取截至 `2026-12-28` 的最新已收盘真实行情，全部在**同一防偷看 `CausalTradingEnv`（下一根开盘价 IOC、单边 `5 bps` 手续费、`2 bps` 滑点、`impact=0.05` 与硬护盾）**与 **`24` 根 Embargo 隔离带**下测试（`initial_cash = 100,000.00`）：

#### 场景 1：`BTC/USDT 1h`（6 个月 `4,320` 根）· 高卖低买 (`BuyLowSellHigh`)
> DiT `1200` 根 (`2026-07-01 ~ 08-20`) → RL `2352` 根 (`08-21 ~ 11-27`) → **样本外 `720` 根 (`2026-11-28 ~ 12-28`)，标的暴跌 `-19.41%` (`59572.34 -> 48008.42`)**；DiT Loss `67.0330 -> 0.5232`

| 模型 / 策略 | 期末净值 | 总收益率 | 最大回撤 | 年化夏普 | Calmar | 盈亏比 | 换手倍数 | 毛利 | 手续费 | 方向准确率 | 预测 MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Buy & Hold | 82,082.57 | -17.92% | 20.31% | -16.31 | -4.92 | 0.58 | 2.55 | -17,795.81 | 121.63 | 36.96% | 0.000121 |
| Pure Rule | 88,350.44 | -11.65% | 13.67% | -6.42 | -5.77 | 0.52 | 29.48 | -10,206.54 | 1,443.02 | 52.30% | 0.000080 |
| Rule + DiT 去噪 | 87,775.59 | -12.22% | 12.52% | -7.01 | -6.44 | 0.58 | 39.23 | -10,344.02 | 1,880.39 | 51.01% | 0.000082 |
| DiT+Looped (RL 前) | 93,349.94 | -6.65% | 9.80% | -6.26 | -5.91 | 0.80 | 83.73 | -2,562.57 | 4,087.50 | 51.29% | 0.136743 |
| **DiT+Looped (虚拟 RL 后)** | **99,944.39** | **-0.06%** | **0.85%** | **-0.19** | **-0.82** | **0.99** | **6.73** | **+273.69** | **329.30** | 49.86% | **0.000397** |

> 关键指标：`SNR = 10.04 dB`，相对 Buy & Hold 超额收益 **`+17.86%`**，规则激活 `(hard/alpha/soft) = (0.499, 0.509, 0.479)`，护盾截断 `0`。

#### 场景 2：`BTC/USDT 1h`（6 个月 `4,320` 根）· 多尺度频域趋势 (`MultiScaleSpectralTrend`)
> 同上样本外 `-19.41%` 暴跌区间；DiT Loss `67.0332 -> 0.5492`

| 模型 / 策略 | 期末净值 | 总收益率 | 最大回撤 | 年化夏普 | Calmar | 盈亏比 | 换手倍数 | 毛利 | 手续费 | 方向准确率 | 预测 MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Buy & Hold | 74,885.54 | -25.11% | 27.23% | -19.65 | -3.67 | 0.52 | 2.64 | -24,985.33 | 129.12 | 37.58% | 0.000137 |
| Pure Rule | 100,583.00 | +0.58% | 4.09% | 0.68 | 1.85 | 1.04 | 25.23 | +1,871.63 | 1,288.63 | 49.71% | 0.000071 |
| Rule + DiT 去噪 | 100,764.63 | +0.76% | 4.40% | 0.83 | 2.29 | 1.05 | 23.24 | +1,955.74 | 1,191.11 | 50.00% | 0.000071 |
| DiT+Looped (RL 前) | 92,573.42 | -7.43% | 9.79% | -7.27 | -6.35 | 0.77 | 80.14 | -3,534.05 | 3,892.53 | 50.72% | 0.143182 |
| **DiT+Looped (虚拟 RL 后)** | **103,330.43** | **+3.33%** | **3.08%** | **3.41** | **16.57** | **1.14** | **8.46** | **+3,746.54** | **416.11** | 50.00% | **0.002150** |

> 关键指标：`SNR = 10.70 dB`，相对 Buy & Hold 超额收益 **`+28.44%`**，规则激活 `(0.498, 0.512, 0.478)`，护盾截断 `0`。

#### 场景 3：`ETH/USDT 1h`（6 个月 `4,320` 根 · **全新未调参独立币种** · `MultiScaleSpectralTrend`）
> 样本外 `720` 根 (`2026-11-28 ~ 12-28`)，标的下跌 **`-7.37%` (`1653.02 -> 1531.21`)**；DiT Loss `66.2798 -> 0.6118`

| 模型 / 策略 | 期末净值 | 总收益率 | 最大回撤 | 年化夏普 | Calmar | 盈亏比 | 换手倍数 | 毛利 | 手续费 | 方向准确率 | 预测 MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Buy & Hold | 92,022.03 | -7.98% | 21.06% | -1.82 | -3.08 | 0.93 | 4.51 | -7,782.50 | 195.47 | 50.57% | 0.000075 |
| Pure Rule | 98,654.78 | -1.35% | 2.60% | -1.96 | -6.04 | 0.91 | 24.83 | -107.36 | 1,237.85 | 46.98% | 0.000075 |
| Rule + DiT 去噪 | 99,056.59 | -0.94% | 2.38% | -1.30 | -4.72 | 0.94 | 25.53 | +330.90 | 1,274.32 | 47.70% | 0.000075 |
| DiT+Looped (RL 前) | 95,270.07 | -4.73% | 7.02% | -4.02 | -6.50 | 0.86 | 79.57 | -812.64 | 3,917.29 | 50.29% | 0.146229 |
| **DiT+Looped (虚拟 RL 后)** | **102,372.64** | **+2.37%** | **4.02%** | **2.12** | **8.54** | **1.09** | **28.84** | **+3,824.97** | **1,452.33** | 49.57% | **0.000385** |

> 关键指标：`SNR = 10.53 dB`，相对 Buy & Hold 超额收益 **`+10.35%`**，规则激活 `(0.496, 0.511, 0.479)`，护盾截断 `1`。

#### 场景 4：`SPY 日线`（5 年 `1,255` 根 · `MultiScaleSpectralTrend`）
> DiT `400` 根 (`2021-12-27 ~ 2023-07-31`) → RL `506` 根 (`2023-09-05 ~ 2025-09-10`) → **样本外 `301` 个交易日 (`2025-10-15 ~ 2026-12-24`)，标的上行 `+11.28%` (`665.17 -> 740.23`)**；DiT Loss `211.5122 -> 1.2454`

| 模型 / 策略 | 期末净值 | 总收益率 | 最大回撤 | 年化夏普 | Calmar | 换手倍数 | 毛利 | 手续费 | 方向准确率 | 预测 MSE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Buy & Hold | 106,601.30 | +6.60% | 9.37% | 0.64 | 0.94 | 4.20 | +6,836.12 | 234.83 | 51.26% | 0.000095 |
| Pure Rule | 99,009.16 | -0.99% | 1.70% | -0.67 | -0.76 | 9.61 | -508.68 | 482.15 | 48.01% | 0.000096 |
| Rule + DiT 去噪 | 98,563.04 | -1.44% | 1.73% | -0.96 | -1.09 | 9.53 | -960.65 | 476.30 | 47.29% | 0.000097 |
| DiT+Looped (RL 前) | 94,263.63 | -5.74% | 7.10% | -1.98 | -1.05 | 35.95 | -3,999.53 | 1,736.84 | 48.38% | 0.156910 |
| **DiT+Looped (虚拟 RL 后)** | **99,420.89** | **-0.58%** | **3.43%** | **-0.18** | **-0.22** | **19.34** | **+377.38** | **956.49** | **52.35%** | **0.001227** |

> 关键指标：`SNR = 9.50 dB`，在 `SPY` 上取得了所有交易策略组中最高方向准确率（`52.35%`）与唯一正毛利（`+377.38`），但受多空对称高频摩擦及美股慢牛客观特征影响，未跑赢纯多头 `Buy & Hold (+6.60%)`。

---

## 八、技术溯源与参考来源明细（开源项目、前沿论文与全球量化方法）

下表详细列出本系统各核心模块具体参考了哪些开源项目、顶会论文与全球量化机构方法，以及本项目为其做的**防未来信息泄露（因果化）改造**与源码落点：

| 所属层级 | 参考来源（开源项目 / 论文 / 机构） | 借鉴的核心技术 | 本项目的因果化改造与源码实现 |
|---|---|---|---|
| **扩散去噪骨干** | [`facebookresearch/DiT`](https://github.com/facebookresearch/DiT) | `AdaLN-Zero` 自适应层归一化与零初始化残差门控 | 在 [causal_dit.py](../src/financetransform/models/causal_dit.py) 的 `CausalDiTBlock` 中引入时间步嵌入条件调制 |
| **因果扩散滤波** | [`buoyancy99/diffusion-forcing`](https://github.com/buoyancy99/diffusion-forcing) | 序列因果掩码条件扩散去噪框架 | 在 `CausalDiTDenoiser` 中使用上三角 $-\infty$ 因果注意力掩码 + 确定性少步 `DDIM / SDEdit`，杜绝向后 attend |
| **时频联合去噪损失** | [`Y-debug-sys/Diffusion-TS`](https://github.com/Y-debug-sys/Diffusion-TS) | 时域重构 + 频域幅度谱联合约束 | `compute_denoising_loss` 基于 Tweedie 一步估计 `x0_hat` 计算 `rfft` 幅度谱 L1 对齐 + 异方差不确定度 NLL 校准 |
| **长序列归一化与 Patch** | [`yuqinie98/PatchTST`](https://github.com/yuqinie98/PatchTST) (ICLR 2023) | `RevIN` 可逆实例归一化、时间 `Patching`、通道独立 (`Channel-Independence`) | 原版 RevIN 统计整窗导致泄露未来；本项目改写为 `causal_rolling_moments` + `CausalRevIN`、左填充 `CausalPatchEmbedding` 与共享 TCN `ChannelIndependentTemporalEncoder`（落于 `causal_dit.py` 与 `looped_transformer.py`） |
| **市场体制特征门控** | [`SJTU-DMTai/MASTER`](https://github.com/SJTU-DMTai/MASTER) (AAAI 2024) | 市场状态引导的动态特征门控 (`Market-Guided Gating`) | 在 [looped_transformer.py](../src/financetransform/models/looped_transformer.py) 实现严格因果 `MarketGuidedFeatureGate`，用因果滚动均值/波动率/去噪残差能量与持仓构造上下文重加权 24 维特征 |
| **循环推理 Transformer** | [`Leiay/looped_transformer`](https://github.com/Leiay/looped_transformer) | 权重共享循环体与每轮 `Input Injection` | `StrategyLoopedTransformer` 用 2 层网络循环 4 轮，每轮开头注入 `input_inj_proj(h0)` 防遗忘 |
| **循环深监督与截断** | [`seal-rg/recurrent-pretraining`](https://github.com/seal-rg/recurrent-pretraining) | 循环过程深监督 (`loop_preds`) 与梯度截断 | 训练阶段仅保留最后 `grad_last_k_loops=2` 轮梯度，同时对每轮输出计算 `loop_mse` 深监督 |
| **门控交叉注意力** | [`lucidrains/flamingo-pytorch`](https://github.com/lucidrains/flamingo-pytorch) | 零初始化 `Tanh` 门控交叉注意力 | 升级为 `GatedStrategyCrossAttention`（三层次规则路由 + `x + tanh(attn_gate) * out` 零初始化融合） |
| **AI4MATH 策略形式化** | `Lean 4 / Mathlib`、`lark`、`z3-solver`、`sympy`、`hypothesis` | Typed AST、波兰前缀序列、Z3 结构归纳证明与 `unsat core`、属性随机测试 | 落于 [grammar.py](../src/financetransform/strategy/grammar.py)、[ast_ir.py](../src/financetransform/strategy/ast_ir.py)、[verifier.py](../src/financetransform/strategy/verifier.py)、[encoder.py](../src/financetransform/strategy/encoder.py)、[shield.py](../src/financetransform/strategy/shield.py) |
| **因果频域与冲击波** | `scipy` (`hilbert`, `lfilter`)、`PyWavelets` (`db2`)、`numpy.fft` | 短时傅里叶功率谱、离散小波多尺度分解、Hilbert 瞬时包络 | 在 [causal_spectral.py](../src/financetransform/signals/causal_spectral.py) 全部改写为滑窗 `[0..t]` 计算并结合 `spectral_flux` 定义有符号冲击波 |
| **撮合内核与实盘路由** | `nautilus_trader==1.231.0`、`gymnasium`、`stable-baselines3`、`ccxt`、`alpaca-py` | 事件驱动订单状态机、POMDP 环境规范、多交易所统一适配 | 落于 [nautilus_bridge.py](../src/financetransform/simulation/nautilus_bridge.py)、[matching.py](../src/financetransform/simulation/matching.py)、[trading_env.py](../src/financetransform/rl/trading_env.py)、[adapters.py](../src/financetransform/execution/adapters.py) |
| **全球量化机构方法** | Man AHL / AQR / Two Sigma / Jane Street / *Advances in Financial Machine Learning* | `Vol-Targeting` 波动率目标缩放、信噪比过成本门控、L2 执行惯性平滑、`Purged Embargo` 隔离带 | 落于 [workflow.py](../src/financetransform/pipeline/workflow.py) (`_apply_institutional_overlay`、`turnover_penalty`) 与 [run_real_data_validation.py](../scripts/run_real_data_validation.py) (`embargo=24`) |

---

## 九、已知局限性与下一阶段路线图

1. **当前验证主要为单品种独立序列**：`MASTER` 论文的“多资产截面交互聚合（Inter-Stock Aggregation）”目前通过单资产内各特征通道与 `MarketGuidedFeatureGate` 实现；若后续接入多币种/CSI300 截面数据池，可进一步扩展跨标的截面注意力模块。
2. **多策略联合泛化仍待压测**：当前每次实验针对单个 DSL 规约端到端训练；下一步可用 6～10 个不同风格的 DSL 策略混合训练 `StrategyEncoder + StrategyLoopedTransformer`，验证对未见过新策略的 Zero-Shot 泛化能力。
3. **美股日线慢牛适配**：针对 `SPY` 等长期上行资产，后续可在 AI4MATH 策略层面加入做空严格条件门控（`allow_short` 动态体制条件）或降低日频调仓频率以进一步减少摩擦成本。
4. **实盘前瞻验证路径**：建议先以 `LocalPaperAdapter` 或交易所沙盒运行 `LivePaperRunner` 连续记录 1～2 周实盘行情的 `PredictionJournal` 封存与结算对账，再逐步接入小资金实盘。

---

**关联产物**：
- 实测完整 JSON 数据：[real_data_report.json](../artifacts/real_data_report.json)
- 实测交互式曲线看板：[real_data_chart.html](../artifacts/real_data_chart.html)
- 总体架构蓝图：[ARCHITECTURE.md](../docs/ARCHITECTURE.md)

# FinanceTransform 技术报告 V3

**V2 → V3 → P2 UltraLite：严格因果量化 Transformer 融合、12 因子消融与结构剪枝**

*Technical Report V3 — Causal Quant Transformer Fusion, 12-Factor Ablation and Structural Pruning*

---

## 摘要 · Abstract

本报告记录 FinanceTransform 从 V2 到 V3 再到 P2 UltraLite 的演进。V3 在 V2（PatchTST + MASTER + Looped Transformer）的基础上加入了三类结构先验，并把它们全部改写为严格因果形式：DLinear/TimeMixer 多尺度趋势-残差分解、iTransformer/TimeXer 倒置跨变量与外生策略注意力，以及 Differential Transformer 差分注意力。训练目标也重构为"可微 IC + 摩擦后净收益"的金融监督校准，之后可接 PPO 微调。每个组件都有独立开关，支持系统消融。

在 4 场景 12 因子消融和 6 场景精简对比中，我们发现：Causal DiT、差分注意力、PPO 微调这三个高容量/高方差模块被剔除后，平均 Sharpe 都提升了 1.4 以上；MASTER 门控、多尺度分解、倒置跨变量注意力这类低参数强先验模块则有稳定的正贡献；监督校准是必要条件。据此得到的 P2 UltraLite（`PipelineConfig.pruned_best()`）在 6 个真实市场核心场景上与 V3 Full 的平均 Sharpe 持平（+0.21），最大回撤更低（8.60% vs 8.80%），方向准确率更高（50.36% vs 49.63%），换手更低（1.53 vs 1.66），墙钟耗时降低 8.2 倍（105.62 s vs 863.45 s）。两种配置的平均收益均为负（−1.43% / −1.74%），统计证据仅限单随机种子，我们在 §9 中如实讨论这些有效性威胁。

---

## 目录

1. [问题设定与因果约束](#1-问题设定与因果约束)
2. [演进路径：V2 → V3 → P2 UltraLite](#2-演进路径v2--v3--p2-ultralite)
3. [因果信号处理与 Causal RevIN](#3-因果信号处理与-causal-revin)
4. [Causal DiT 去噪器](#4-causal-dit-去噪器)
5. [策略条件量化 Transformer 主干](#5-策略条件量化-transformer-主干)
6. [训练目标：可微 IC + 净收益监督与 PPO 微调](#6-训练目标可微-ic--净收益监督与-ppo-微调)
7. [实验设置](#7-实验设置)
8. [结果、消融与剪枝分析](#8-结果消融与剪枝分析)
9. [局限性与有效性威胁](#9-局限性与有效性威胁)
10. [复现指南](#10-复现指南)
11. [参考文献](#11-参考文献)

---

## 1. 问题设定与因果约束

### 1.1 决策过程

设市场 K 线序列为 $\{b_t\}_{t=0}^{T}$，每根 K 线带两个时间戳：事件时间与**最早可用时间** $\tau^{\text{avail}}_t$。在决策时刻 $t$，智能体只能看到过滤 $\mathcal{F}_t=\sigma(b_0,\dots,b_t)$，输出：

- 下一期收益预测 $\hat r_{t+1}$ 与不确定度 $\hat\sigma_{t+1}$；
- 目标仓位 $a_t\in[\underline a,\overline a]$，区间由策略可行域决定（例如只做多策略为 $[0,0.95]$）。

执行协议为**先提交、后揭示**：`COMMIT_PREDICTION(t)` 锁定观测哈希、预测分布和目标仓位，经 AI4MATH Shield 投影与账户风控之后才提交订单，订单只能以 $t+1$ 根 K 线的开盘价 IOC 成交；随后 `REVEAL_OUTCOME(t+1)` 揭示真实收益 $r_{t+1}$，用于计算损失或 RL 奖励。

### 1.2 未来数据扰动不变性

对系统中的任意算子 $\Phi$（特征、归一化、频域变换、去噪器、注意力、策略编译器），都要求

$$
\forall\,t,\;\forall\,x,x' \text{ 满足 } x_{0:t}=x'_{0:t}:\qquad \Phi(x)_t=\Phi(x')_t .
$$

测试套件通过随机篡改 $t$ 之后的数据并断言输出逐位相等来检验这一性质，覆盖前向值与梯度路径。注意力类算子统一使用上三角 $-\infty$ 掩码 $M_{ij}=-\infty\cdot\mathbb 1[j>i]$。

### 1.3 跨阶段时间隔离

训练流程分为三个时间段，段与段之间留 24 根 K 线的 Embargo：

$$
\underbrace{[0,\,T_1)}_{\text{DiT / 信号段}}\;\Big|\;\text{embargo}\;\Big|\;\underbrace{[T_1+24,\,T_2)}_{\text{监督 / RL 段}}\;\Big|\;\text{embargo}\;\Big|\;\underbrace{[T_2+24,\,T]}_{\text{样本外评估}}
$$

`train_virtual_rl` 会检查 $\min \tau^{\text{avail}}_{\text{RL}} > \max \tau^{\text{avail}}_{\text{DiT}}$，不满足时直接抛出异常，从工程上杜绝跨阶段泄露。

---

## 2. 演进路径：V2 → V3 → P2 UltraLite

```mermaid
flowchart LR
    V2["V2 Legacy<br/>PatchTST + MASTER<br/>+ Looped Transformer"] --> V3e["V3 早期快照<br/>+ DLinear/TimeMixer<br/>+ iTransformer/TimeXer<br/>+ DiffAttention"]
    V3e --> V3["V3 Full<br/>+ 可微 IC / 净收益监督<br/>+ 真实摩擦 7bps<br/>+ 消融开关"]
    V3 --> ABL["12 因子消融<br/>(4 场景)"]
    ABL --> P["P1 / P2 / P3<br/>联合剪枝对比 (6 场景)"]
    P --> P2["P2 UltraLite<br/>PipelineConfig.pruned_best()"]
```

| 阶段 | 主要变化 | 观测到的问题 / 收益 |
|---|---|---|
| **V2 Legacy** | Causal RevIN + 因果 Patch + CI-TCN 的 Causal DiT；MASTER 门控；三层策略交叉注意力 Looped Transformer；24 维多尺度频域特征 | 9 场景平均换手 15.93，手续费侵蚀严重（例如 BTC_1h_Spectral 单场景手续费 2,022） |
| **V3 早期快照** | 加入 DLinear/TimeMixer、iTransformer/TimeXer、Differential Attention 等因果结构先验 | 换手降至 0.96（−94%），平均 Sharpe 从 −1.36 提升到 −0.23；但 3 个加密场景**全部空仓**（动作坍缩） |
| **V3 Full** | 监督目标改为尺度不变的可微 IC 加摩擦后净收益（单边约 7 bps），替代过重的换手惩罚；动作区间对齐；12 个消融开关 | 6 场景平均 Sharpe +0.21，BTC +3.10% / Sharpe +3.17 |
| **P2 UltraLite** | 剪除 DiT、DiffAttention、多轮循环、策略交叉注意力、PPO | Sharpe 持平 +0.21，MaxDD 8.60%，**8.2× 加速** |

**表 2.1　V2 与 V3 早期快照（9 场景）**　数据：`artifacts/v3_vs_v2_benchmark.json`

| 场景 | V2：收益 / Sharpe / 换手 | V3 早期：收益 / Sharpe / 换手 |
|---|---:|---:|
| BTC_1h_Spectral | +0.84% / +0.89 / 39.76 | +0.00% / +0.00 / 0.00 |
| BTC_1h_BuyLowSellHigh | −3.38% / −8.06 / 14.97 | +0.00% / +0.00 / 0.00 |
| ETH_1h_Spectral | −1.65% / −1.98 / 30.28 | +0.00% / +0.00 / 0.00 |
| CN_510300_1d | −2.90% / −1.31 / 9.28 | −6.26% / −0.77 / 0.97 |
| CN_159915_1d | −2.51% / −0.64 / 7.59 | −6.57% / −0.43 / 1.59 |
| HK_2800_1d | −2.16% / −1.32 / 5.34 | −8.48% / −0.69 / 1.64 |
| HK_0700_1d | −6.01% / −0.83 / 15.60 | −19.66% / −1.46 / 1.77 |
| US_SPY_1d | +1.31% / +0.65 / 7.58 | +5.52% / +0.70 / 1.05 |
| US_QQQ_1d | +1.34% / +0.36 / 13.00 | +6.70% / +0.55 / 1.66 |
| **均值** | −1.68% / −1.36 / 15.93 | −3.19% / −0.23 / 0.96 |

V2 的问题是**过度交易**，V3 早期的问题是**过度保守**。在低信噪比场景里，均方误差加上较重的换手惩罚存在 $a\equiv 0$ 的平凡最优解。V3 Full 引入的 IC 项对动作尺度不变，净收益项又按真实摩擦计费，两者合在一起才同时避开了这两个极端（§6.1）。

> 注：上表中 V3 早期快照与 V3 Full 之间的改动，是根据 `pipeline/workflow.py` 中损失函数注释记录的设计动机（"防止 action → 0 平凡解""避免高波短周期动作坍缩为 0"）整理的；两次基准的场景集合不同（9 vs 6），数值不可直接横向比较。

---

## 3. 因果信号处理与 Causal RevIN

### 3.1 多尺度因果特征

`signals/causal_spectral.py` 在三种时间尺度上提取 24 维特征，所有窗口都以 $t$ 为右端点：

- **短盘（1×）**：微观动量、成交量脉冲、瞬时激波；
- **中盘（4× 因果聚合）**：波段趋势、中频周期与均值回归；
- **长盘（16× 因果聚合）**：体制（regime）、低频趋势与波动率周期；
- **频域与冲击波**：因果滑窗 FFT/STFT（频带能量比、频谱熵、主频周期、相位斜率）、因果小波近似/细节能量，以及 Hilbert 包络与 Spectral Flux 突跃合成的冲击波指数。

### 3.2 因果滚动矩

记 $W_t^{(w)}=[\max(0,t-w+1),\,t]$，$w\le 0$ 表示扩张窗口 $[0,t]$。逐通道计算

$$
\mu_t^{(w)}=\frac{1}{|W_t^{(w)}|}\sum_{\tau\in W_t^{(w)}}x_\tau,\qquad
\sigma_t^{(w)}=\sqrt{\frac{1}{|W_t^{(w)}|}\sum_{\tau\in W_t^{(w)}}\big(x_\tau-\mu_t^{(w)}\big)^2+\epsilon}.
$$

实现上采用左侧零填充、`unfold` 加有效计数掩码的两遍法，不做前缀和相减，因此没有数值抵消误差，位置 $t$ 的计算图中也不含任何 $\tau>t$ 的元素（`causal_rolling_moments`）。

### 3.3 Causal RevIN

原版 RevIN/PatchTST 在整段输入上求均值与方差，早期位置因此会看到未来统计量。Causal RevIN 改为逐位置使用因果统计量（默认 $w=32$）：

$$
\tilde x_t=\gamma\odot\frac{x_t-\mu_t}{\sigma_t}+\beta,\qquad
\hat x_t=\frac{\tilde y_t-\beta}{\gamma}\odot\sigma_t+\mu_t,
$$

其中 $(\mu_t,\sigma_t)$ 按 RevIN 惯例 `detach`，$\gamma$ 的绝对值下限截断在 $10^{-4}$。不确定度这类尺度量只做尺度还原：$\hat s_t=s_t\,\sigma_t/|\gamma|$。去归一化把信号恢复到原始幅度，避免趋势信号被压进下游执行死区。

---

## 4. Causal DiT 去噪器

`CausalDiTDenoiser` 在 Causal RevIN 的归一化空间中运行条件扩散。主干为因果自注意力 DiT 块，用 AdaLN-Zero 注入时间步条件。另有一条通道独立（CI）因果 TCN 分支，其噪声预测与主干预测按逐通道可学习权重融合：

$$
\hat\epsilon=(1-m)\odot\hat\epsilon_{\text{trunk}}+m\odot\hat\epsilon_{\text{CI}},\qquad m=\operatorname{sigmoid}(\ell),\;\ell_0=0 .
$$

**训练**：余弦 $\beta$ 调度（12 步）。对干净目标 $x_0$ 加噪 $x_k=\sqrt{\bar\alpha_k}x_0+\sqrt{1-\bar\alpha_k}\,\epsilon$，损失为

$$
\mathcal L_{\text{DiT}}=\big\|\hat\epsilon-\epsilon\big\|_2^2
+0.15\,\big\|\,|\mathrm{rFFT}(\hat x_0)|-|\mathrm{rFFT}(x_0)|\,\big\|_1
+0.05\,\mathcal L_{\text{NLL}}(\hat x_0,\hat\sigma),
$$

其中 $\hat x_0$ 为 Tweedie 一步估计，频域项借鉴 Diffusion-TS 的幅度谱对齐。

**推理**：SDEdit 从中间噪声步开始，执行 3 步确定性 DDIM（初始噪声置零），保证相同输入得到逐位相同的输出，从而满足未来扰动不变性。

> 消融显示，在每个场景只有约 400–1,200 根训练 K 线的条件下，DiT 去噪对下游交易反而有害（剔除后 ΔSharpe +1.51），因此 P2 默认关闭（§8.2）。

---

## 5. 策略条件量化 Transformer 主干

主干 `StrategyLoopedTransformer` 的输入包括：去噪特征 $D\in\mathbb R^{L\times F}$、原始特征 $R\in\mathbb R^{L\times F}$、AI4MATH 策略编译出的因果信号 $S\in\mathbb R^{L\times F_s}$、持仓状态 $p$，以及策略 AST 记忆 $\mathcal M$ 与全局向量 $s_g$。若关闭 DiT，则 $D=R$。

### 5.1 MASTER 市场引导特征门控

构造逐时刻因果市场上下文

$$
m_t=\big[D_t,\;R_t,\;\mu^{(16)}_t(R),\;\log\sigma^{(16)}_t(R),\;\log\mathrm{rms}^{(16)}_t(R-D)\big]\in\mathbb R^{5F},
$$

门控为

$$
g_t=F\cdot\operatorname{softmax}\!\Big(\tfrac{1}{\tau}W_o\,\mathrm{SiLU}\big(W_c\,\mathrm{LN}(m_t)+W_p\,p\big)\Big),\qquad \tfrac1F\textstyle\sum_i g_{t,i}=1 .
$$

$W_o$ 零初始化，所以训练开始时 $g_t\equiv\mathbf 1$，不扰动原始特征流。之后用 $D\odot g$、$R\odot g$ 替代原始输入。

### 5.2 PatchTST 因果 Patch 与通道独立分支

记 $X_t=[D_t\odot g_t,\,R_t\odot g_t,\,S_t]$。因果 Patch 嵌入用左填充卷积编码 $[t-P+1,t]$ 的局部形态（$P=4$）。CI 分支对每个市场通道 $i$ 的 $(D_{\cdot,i},R_{\cdot,i})$ 共享同一组膨胀因果 TCN（膨胀率 1, 2, 4），再按门控权重池化：

$$
h^{\text{CI}}_t=W_{\text{ci}}\sum_{i=1}^{F}\frac{g_{t,i}}{F}\,\mathrm{TCN}\big(D_{\le t,i},R_{\le t,i}\big).
$$

### 5.3 DLinear / TimeMixer 因果多尺度分解

对窗口集合 $\mathcal W=\{4,12\}$，把趋势定义为因果滚动均值，季节/残差项为二者之差：

$$
T^{(w)}_t=\mu^{(w)}_t(X),\qquad S^{(w)}_t=X_t-T^{(w)}_t,
$$

$$
h^{\text{dec}}_t=\tanh(\alpha_{\text{dec}})\cdot\mathrm{MLP}\Big(\mathrm{LN}\big[T^{(4)}_t,S^{(4)}_t,T^{(12)}_t,S^{(12)}_t\big]\Big),\qquad\alpha_{\text{dec}}^{(0)}=0 .
$$

零初始化的 $\tanh$ 门控让该模块以残差形式渐进接入。

### 5.4 iTransformer + TimeXer 因果倒置注意力

在**每个时间步内部**把变量当作 token。内生 token $V_t\in\mathbb R^{F\times d_v}$ 由各市场通道的因果卷积摘要加上变量嵌入得到；外生 token $E_t\in\mathbb R^{(F_s+1)\times d_v}$ 由 $F_s$ 个策略信号和 1 个持仓 token 组成：

$$
\begin{aligned}
V_t &\leftarrow V_t+\mathrm{MHSA}\big(\mathrm{LN}(V_t)\big) &&\text{(iTransformer：因子间联动)}\\
V_t &\leftarrow V_t+\mathrm{MHA}\big(\mathrm{LN}(V_t),\,\mathrm{LN}(E_t),\,\mathrm{LN}(E_t)\big) &&\text{(TimeXer：外生策略条件)}\\
V_t &\leftarrow V_t+\mathrm{FFN}\big(\mathrm{LN}(V_t)\big)\\
h^{\text{var}}_t &=\tanh(\alpha_{\text{var}})\,W_{\text{out}}\textstyle\sum_i \frac{g_{t,i}}{F}V_{t,i}
\end{aligned}
$$

注意力被展开为 $(B\cdot L,\,F,\,d_v)$ 张量，在单个时刻内计算，**从不跨越时间维**，因果性由逐通道因果卷积保证。

### 5.5 入口融合

$$
h^{(0)}_t=\mathrm{Enc}(X_t)+\mathrm{Patch}(X)_t+h^{\text{dec}}_t+h^{\text{var}}_t+h^{\text{CI}}_t+e^{\text{pos}}_t+0.25\,(W_p p+W_s s_g).
$$

### 5.6 Differential Attention（因果差分注意力）

把每个头的 $Q,K$ 拆成两半（$d'=d_h/2$），分别计算两张因果注意力图：

$$
A_j=\operatorname{softmax}\!\Big(\tfrac{Q_jK_j^\top}{\sqrt{d'}}+M\Big),\quad j\in\{1,2\},
$$

$$
\lambda=\operatorname{clip}\!\Big(e^{\langle\lambda_{q1},\lambda_{k1}\rangle}-e^{\langle\lambda_{q2},\lambda_{k2}\rangle}+\lambda_{\text{init}},\;0,\;0.95\Big),\qquad\lambda_{\text{init}}=0.4,
$$

$$
\mathrm{DiffAttn}(X)=W_O\Big[(1-\lambda_{\text{init}})\cdot\mathrm{SubLN}\big((A_1-\lambda A_2)V\big)\Big].
$$

设计初衷是用两张注意力图的差抵消共模注意力噪声。但在金融低信噪比和小样本条件下，消融显示它带来的方差大于收益（剔除后 ΔSharpe +1.46），P2 中退回标准因果 MHSA。

### 5.7 Looped Transformer 与三层策略门控交叉注意力

权重共享的循环体 $f_\theta$ 由 $N=2$ 层组成，每轮都做 Input Injection 并加入循环轮次嵌入：

$$
h^{(r+1)}=f_\theta\big(h^{(r)}+W_{\text{inj}}h^{(0)};\;c_r\big),\qquad c_r=W_p p+W_s s_g+e^{\text{loop}}_r,\quad r=0,\dots,R-1 .
$$

每层的结构为 AdaLN-Zero 调制（$c_r\mapsto(s_1,\gamma_1,g_1,s_2,\gamma_2,g_2)$，零初始化）→ 因果（差分）自注意力 → 策略交叉注意力 → SwiGLU FFN，各残差支路都带 $\tanh(g)$ 门控。

**策略交叉注意力**把 AST 记忆按角色划分为三层：硬约束/前置条件、Alpha/仓位、软约束/提示。由隐状态驱动的路由器给出每个头在三层上的激活权重：

$$
\pi_{t,h,k}=\frac{\operatorname{sigmoid}(u_{t,h,k})}{\sum_{k'}\operatorname{sigmoid}(u_{t,h,k'})},\qquad
\mathrm{XA}(x)_t=x_t+\tanh(\alpha_{\text{xa}})\,W_O\Big[\textstyle\sum_{k=1}^{3}\pi_{t,\cdot,k}\,\mathrm{Attn}\big(Q_t,K_{\mathcal M_k},V_{\mathcal M_k}\big)\Big],
$$

其中 $\alpha_{\text{xa}}^{(0)}=0$（Flamingo 式零门控）。

**截断反传与深监督**：训练时只有最后 $k$ 轮（`grad_last_k_loops`）保留梯度，进入梯度区时 detach 历史状态；每轮都由预测头输出 $\hat r^{(r)}$，用于深监督项 $\mathcal L_{\text{loop}}$。

### 5.8 输出头

$$
\hat r_{t+1}=w_\mu^\top z,\quad \hat\sigma_{t+1}=\operatorname{softplus}(w_\sigma^\top z)+10^{-4},\quad
\bar a=\underline a+(\overline a-\underline a)\operatorname{sigmoid}(w_a^\top z),
$$

其中 $z=\mathrm{LN}(h^{(R)}_L)$。当动作区间为 $[-1,1]$ 时 $\bar a=\tanh(w_a^\top z)$。Actor 对数标准差初始化为 $-1.6$，并钳制在 $[-4,-0.5]$；Critic 头输出 $V(z)$。

---

## 6. 训练目标：可微 IC + 净收益监督与 PPO 微调

### 6.1 因果金融监督校准

对一个按时间顺序排列的 mini-batch $\{(a_i,\hat r_i,\hat\sigma_i,r_i)\}_{i=1}^{B}$，令 $c=7\,\text{bps}$ 为单边摩擦：

$$
\rho_i=a_i r_i-c\,|a_i-a_{i-1}| \qquad(\text{摩擦后组合收益})
$$

$$
\mathrm{IC}=\frac{\frac1B\sum_i(a_i-\bar a)(r_i-\bar r)}{\sigma_a\,\sigma_r+10^{-5}},\qquad
\widetilde{R}=\frac{\bar\rho}{\sigma_r+10^{-4}},\qquad
\widetilde{V}=\frac{\sigma_\rho}{\sigma_r+10^{-4}}
$$

$$
\mathcal L_{\text{fin}}=-0.6\,\mathrm{IC}-0.6\,\widetilde R+0.15\,\widetilde V .
$$

$\mathrm{IC}$ 对动作缩放 $a\mapsto\kappa a$（$\kappa>0$）不变，所以 $a\equiv 0$ 不再是可行的低损失解；$\widetilde R$ 用真实摩擦计费，惩罚无效换手；两者都按市场波动率 $\sigma_r$ 归一化，可以跨资产共享权重。完整损失为

$$
\mathcal L=w_{\text{pred}}\Big(\mathrm{MSE}(\hat r,r)+0.05\,\mathrm{NLL}(\hat r,\hat\sigma;r)+0.5\,\mathcal L_{\text{loop}}\Big)
+w_{\text{dir}}\,\mathrm{BCE}\big(\hat r/s_r,\;\mathbb 1[r>0]\big)
+w_{\text{fin}}\,\mathcal L_{\text{fin}}
+0.15\,w_{\text{prior}}\,\big\|a-\operatorname{clip}(a^{\text{rule}})\big\|_2^2,
$$

其中 $\mathrm{NLL}=\tfrac12\big[((\hat r-r)/\hat\sigma)^2+2\log\hat\sigma\big]$，$s_r$ 为训练段收益标准差，$a^{\text{rule}}$ 为策略编译出的参考仓位。V3 默认 $w_{\text{pred}}=3.0$、$w_{\text{dir}}=0.25$、$w_{\text{fin}}=0.25$、$w_{\text{prior}}=0.25$，优化器为 AdamW（lr $8\times10^{-4}$，weight decay $2\times10^{-4}$，梯度裁剪 1.0）。

### 6.2 PPO 微调（V3 Full 启用，P2 关闭）

在 Gymnasium 防偷看环境中按回合采样，奖励由预测误差、扣费后收益与回撤惩罚组成。使用 GAE（$\gamma=0.99$，$\lambda=0.95$）与 clip PPO（$\epsilon=0.2$，3 个 epoch，价值损失系数 0.5，熵系数 0.01）。

### 6.3 执行叠加层

评估与 Paper 执行时，模型给出的原始仓位 $a^{\text{raw}}_t$ 依次经过以下处理（`_apply_institutional_overlay` → `shield.project` → `_apply_action_deadband`）：

$$
\begin{aligned}
a^{(1)}_t &= a^{\text{raw}}_t\cdot\operatorname{clip}\!\big(\sigma^\star/\hat\sigma^{\text{real}}_t,\;0.25,\;1.25\big) &&\text{目标波动率缩放}\\
a^{(2)}_t &= \begin{cases} a_{t-1}, & |\hat r_{t+1}|/\hat\sigma_{t+1}<\kappa\ \text{且}\ a^{(1)}_t\ \text{加仓或反向}\\ a^{(1)}_t, & \text{否则}\end{cases} &&\text{置信度成本门控}\\
a^{(3)}_t &= (1-\eta)\,a^{(2)}_t+\eta\,a_{t-1} &&\text{执行惯性 (L2 换手平滑)}\\
a^{(4)}_t &= \Pi_{\mathcal C}\big(a^{(3)}_t\big) &&\text{AI4MATH Shield 硬约束投影}\\
a_t &= \begin{cases} a_{t-1}, & |a^{(4)}_t-a_{t-1}|<\delta\ \text{且}\ a_{t-1}\in\mathcal C\\ a^{(4)}_t, & \text{否则}\end{cases} &&\text{动作死区}
\end{aligned}
$$

其中 $\hat\sigma^{\text{real}}_t$ 为窗口内已实现收益波动率，$\sigma^\star$ 为目标波动率（加密 0.008/bar，股票 0.011–0.018/day），V3/P2 取 $\kappa=0.03$、$\eta=0.50$、$\delta=0.05$，$\mathcal C$ 为 Shield 定义的可行集。死区只会把仓位保持在已通过 Shield 校验的旧值上，因此不会越过硬边界。撮合层按 5 bps 手续费、2 bps 滑点和冲击系数 0.05 计费。

---

## 7. 实验设置

### 7.1 数据与切分

| 场景 | 资产 / 频率 | 策略 DSL | 目标波动率 | 切分 |
|---|---|---|---:|---|
| BTC_1h_Spectral | BTC/USDT 1h，4,320 根 | MultiScaleSpectralTrend | 0.008 | DiT [0,1200) · RL [1224,3576) · Eval [3600,4320) |
| ETH_1h_Spectral | ETH/USDT 1h，4,320 根 | MultiScaleSpectralTrend | 0.008 | 同上 |
| CN_510300_1d | 沪深 300 ETF 日线 | EquityLongTiming | 0.011 | DiT ≤400 · Eval 220–300 根 · Embargo 24 |
| HK_0700_1d | 腾讯控股日线 5 年 | EquityLongTiming | 0.018 | 同上 |
| US_SPY_1d | SPY 日线 5 年 | EquityLongTiming | 0.011 | 同上 |
| US_QQQ_1d | QQQ 日线 5 年 | EquityLongTiming | 0.014 | 同上 |

消融使用其中 4 个场景（BTC、CN_510300、HK_0700、US_SPY）。V2 对比额外包含 BTC_1h_BuyLowSellHigh、CN_159915_1d、HK_2800_1d。

### 7.2 关键超参数

| 参数 | V3 Full（实验脚本） | P2 UltraLite（`pruned_best()`） |
|---|---|---|
| 窗口 / 隐藏维 / 头数 | 24 / 96 / 4 | 24 / 96 / 4 |
| 每轮层数 × 循环轮数（梯度轮数） | 2 × 4（2） | 2 × 1（1） |
| Causal DiT | ✓（12 步训练，3 步 DDIM，10 epoch） | ✗ |
| MASTER / CI / Decomp / iTrans | ✓ / ✓ / ✓ / ✓ | ✓ / ✓ / ✓ / ✓ |
| DiffAttention / 策略交叉注意力 | ✓ / ✓ | ✗ / ✗ |
| 监督 epoch / lr | 10 / 8e-4 | 10 / 8e-4 |
| PPO | ✓（加密 8 回合 × 320 根，股票 6 × 280） | ✗ |
| 换手惩罚 / 死区 / 惯性 / 置信阈值 | 0.0015 / 0.05 / 0.50 / 0.03 | 0.0015 / 0.05 / 0.50 / 0.03 |
| 随机种子 | 2026 | 由调用方覆盖（实验中为 2026） |

实验脚本中的 P2 为 `_build_cfg(...)` 加剪枝覆盖项，与 `PipelineConfig.pruned_best(target_volatility=..., annualization_periods=..., seed=2026)` 在所有生效字段上等价。

### 7.3 评估指标

总收益（样本外区间）、Sharpe（按场景频率年化）、Calmar（收益/最大回撤类指标）、最大回撤 MaxDD、方向准确率 DirAcc（$\operatorname{sign}\hat r$ 与 $\operatorname{sign}r$ 一致的比例）、总换手 Turnover（$\sum_t|\Delta a_t|$）。汇总指标为各场景的算术平均。基线为 Buy & Hold 与纯规则策略（直接执行 DSL 编译信号，不使用模型）。

---

## 8. 结果、消融与剪枝分析

### 8.1 主结果（6 核心场景）

数据：`artifacts/v3_core_benchmark.json`、`artifacts/v3_pruned_comparison.json`

| 配置 | 耗时 (s) | 加速 | 收益 | Sharpe | Calmar | MaxDD | DirAcc | Turnover | 正收益 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| V3 Full | 863.45 | 1.0× | **−1.43%** | **+0.21** | **+2.62** | 8.80% | 49.63% | 1.66 | **4/6** |
| P1 NoDiT·NoDiff·SupOnly | 220.60 | 3.9× | −3.17% | −0.59 | +0.81 | 12.96% | 48.40% | 4.07 | 3/6 |
| **P2 UltraLite** | **105.62** | **8.2×** | −1.74% | **+0.21** | +1.98 | **8.60%** | **50.36%** | **1.53** | 3/6 |
| P3 NoDiT·NoDiff·WithRL | 597.96 | 1.4× | −2.05% | −0.11 | +0.35 | 9.41% | 49.20% | 1.87 | 3/6 |

**V3 Full 逐场景明细**

| 场景 | 收益 | Sharpe | Calmar | MaxDD | DirAcc | Turnover | B&H 收益 | 规则收益 | 相对 B&H 超额 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| BTC_1h_Spectral | +3.10% | +3.17 | +15.82 | 2.97% | 50.00% | 0.96 | −25.11% | +0.58% | **+28.22%** |
| ETH_1h_Spectral | +0.08% | +0.30 | +0.73 | 1.36% | 50.14% | 0.78 | −7.98% | −1.35% | +8.06% |
| CN_510300_1d | −6.25% | −0.78 | −0.56 | 10.14% | 48.19% | 1.40 | −9.15% | −8.35% | +2.90% |
| HK_0700_1d | −19.84% | −2.68 | −1.74 | 20.03% | 46.92% | 1.66 | −19.68% | −13.85% | −0.16% |
| US_SPY_1d | +5.31% | +0.61 | +0.81 | 5.95% | 49.28% | 2.17 | +7.91% | +4.04% | −2.60% |
| US_QQQ_1d | +9.02% | +0.62 | +0.67 | 12.33% | 53.26% | 3.01 | +12.87% | +7.96% | −3.86% |

**P2 UltraLite 逐场景明细**

| 场景 | 收益 | Sharpe | Calmar | MaxDD | DirAcc | Turnover |
|---|---:|---:|---:|---:|---:|---:|
| BTC_1h_Spectral | +3.68% | +2.58 | +12.08 | 4.77% | 52.59% | 1.93 |
| ETH_1h_Spectral | +0.00% | +0.00 | +0.00 | 0.00% | 49.57% | 0.00 |
| CN_510300_1d | −6.40% | −0.78 | −0.57 | 10.31% | 48.19% | 1.46 |
| HK_0700_1d | −19.93% | −1.70 | −1.00 | 20.07% | 47.81% | 1.65 |
| US_SPY_1d | +5.72% | +0.61 | +0.78 | 6.68% | 50.72% | 2.24 |
| US_QQQ_1d | +6.47% | +0.58 | +0.60 | 9.80% | 53.26% | 1.90 |

**解读**：

- **下跌市场的防御性**：BTC 样本外段买入持有下跌 25.11%，V3 Full 取得 +3.10%（Sharpe +3.17），P2 取得 +3.68%；ETH 段买入持有下跌 7.98%，两者都基本保住本金。
- **上涨市场的参与不足**：SPY/QQQ 上系统 Sharpe 与买入持有接近甚至略高（例如 SPY +0.61 vs +0.55），但只做多择时降低了仓位暴露，绝对收益跑输买入持有。
- **单一标的的体制风险**：HK_0700 段两者均与买入持有同步下跌约 20%，说明目前的择时信号无法识别该段的持续下行。
- **P2 与 V3 Full 的差异**主要在 QQQ（+6.47% vs +9.02%）和 ETH（P2 空仓）；P2 在 HK_0700 的 Sharpe 明显更好（−1.70 vs −2.68）。

### 8.2 12 因子消融（4 场景）

数据：`artifacts/v3_ablation_report.json`。ΔSharpe、ΔRet 为相对 `00_V3_Full` 的变化。

| 变体 | 耗时 (s) | 收益 | Sharpe | Calmar | MaxDD | DirAcc | Turnover | 正收益 | ΔSharpe | ΔRet |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|---:|
| 00_V3_Full | 421.81 | −6.70% | −1.20 | −1.48 | 12.32% | 50.72% | 2.13 | 1/4 | — | — |
| 01_No_CausalDiT | 311.95 | −5.42% | **+0.31** | **+3.73** | 11.25% | 47.65% | 2.24 | 2/4 | **+1.51** | +1.29% |
| 02_No_FeatureGate_MASTER | 413.12 | −4.53% | −1.39 | −1.94 | 8.07% | 50.96% | 1.02 | 1/4 | −0.19 | +2.17% |
| 03_No_CIBranch_PatchTST | 359.81 | −4.92% | −0.42 | −0.14 | 8.78% | 52.36% | 1.09 | 1/4 | +0.78 | +1.78% |
| 04_No_MultiScaleDecomp_DLinear | 406.11 | −5.96% | −1.53 | −2.25 | 9.79% | 48.02% | 1.33 | 1/4 | −0.33 | +0.74% |
| 05_No_InvertedVariate_iTrans | 387.31 | −6.45% | −1.36 | −1.76 | 11.44% | 51.92% | 1.93 | 1/4 | −0.16 | +0.26% |
| 06_No_DiffAttention | 390.86 | −4.87% | +0.26 | +2.89 | 10.84% | 51.21% | 2.02 | 2/4 | **+1.46** | +1.83% |
| 07_No_Looping_1Loop | 250.00 | −5.38% | −0.48 | −0.20 | 9.75% | 50.81% | 1.52 | 1/4 | +0.72 | +1.32% |
| 08_No_StrategyCrossAttn | 315.55 | −5.86% | −0.45 | −0.21 | 10.25% | 52.81% | 1.75 | 1/4 | +0.75 | +0.84% |
| 09_No_RL_SupervisedOnly | 188.39 | −4.81% | +0.17 | +2.90 | 10.97% | 50.79% | 1.92 | 2/4 | **+1.38** | +1.89% |
| 10_No_SupervisedPretrain_RLOnly | 324.70 | −9.01% | −2.11 | −1.78 | 14.02% | 50.56% | 7.14 | 1/4 | **−0.91** | −2.31% |
| 11_No_VolTarget_NoConfGate | 408.64 | −5.82% | −0.83 | −1.25 | 9.79% | 48.50% | 0.99 | 1/4 | +0.37 | +0.88% |

**逐场景（收益 / Sharpe）**

| 变体 | BTC_1h_Spectral | CN_510300_1d | HK_0700_1d | US_SPY_1d |
|---|---:|---:|---:|---:|
| 00_V3_Full | −4.87% / −3.03 | −7.80% / −0.74 | −20.21% / −1.65 | +6.07% / +0.61 |
| 01_No_CausalDiT | +3.12% / +3.17 | −9.31% / −0.74 | −20.33% / −1.75 | +4.85% / +0.56 |
| 02_No_FeatureGate_MASTER | −1.11% / −3.96 | −5.41% / −0.80 | −15.58% / −1.45 | +3.99% / +0.63 |
| 03_No_CIBranch_PatchTST | +0.00% / +0.00 | −7.24% / −0.82 | −17.34% / −1.54 | +4.88% / +0.68 |
| 04_No_MultiScaleDecomp_DLinear | −1.03% / −4.24 | −6.94% / −0.79 | −20.86% / −1.74 | +4.99% / +0.63 |
| 05_No_InvertedVariate_iTrans | −2.43% / −2.91 | −8.84% / −0.79 | −19.83% / −2.31 | +5.32% / +0.56 |
| 06_No_DiffAttention | +3.01% / +2.85 | −7.95% / −0.78 | −20.08% / −1.62 | +5.53% / +0.59 |
| 07_No_Looping_1Loop | +0.00% / +0.00 | −6.52% / −0.78 | −21.23% / −1.75 | +6.21% / +0.61 |
| 08_No_StrategyCrossAttn | +0.00% / +0.00 | −9.05% / −0.79 | −19.93% / −1.62 | +5.52% / +0.60 |
| 09_No_RL_SupervisedOnly | +3.37% / +2.59 | −7.62% / −0.80 | −20.52% / −1.70 | +5.53% / +0.60 |
| 10_No_SupervisedPretrain_RLOnly | −12.06% / −5.55 | −8.42% / −0.78 | −20.08% / −2.56 | +4.54% / +0.46 |
| 11_No_VolTarget_NoConfGate | −0.46% / −1.64 | −7.00% / −0.77 | −20.96% / −1.59 | +5.14% / +0.67 |

**分析**：

1. **平均 Sharpe 的差异几乎全部来自 BTC**。CN_510300、US_SPY 两个场景中，所有变体的 Sharpe 都落在 $[-0.82,-0.74]$ 与 $[+0.46,+0.68]$ 的窄带内；BTC 的 Sharpe 则在 $[-5.55,+3.17]$ 之间大幅波动。因此，"组件对平均 Sharpe 的贡献"基本等同于"组件对 1h 加密高波动场景的贡献"。
2. **高容量/高方差模块是负贡献**。DiT（01）、DiffAttention（06）、PPO（09）剔除后 BTC 都由亏转盈（+3.0% 到 +3.4%）。三者共同点是增加了可学习自由度或训练方差，而 BTC 场景只有约 2,350 根监督/RL 训练 K 线（日线场景约 500 根）。
3. **强先验低参数模块是正贡献**。MASTER 门控（02）、多尺度分解（04）、倒置跨变量注意力（05）被剔除后 BTC Sharpe 降到 −2.9 至 −4.2。其中 02 的平均收益反而更高（+2.17%），原因是换手减半（1.02），但风险调整后表现更差。
4. **"空仓型"伪增益**。03、07、08 在 BTC 上完全不交易，Sharpe 记为 0，相对基线的 −3.03 看起来是"提升"。这说明这些组件在 BTC 上决定了模型是否敢于出手，而不是改善了预测质量。
5. **监督校准是稳定的前提**。只用 RL 的 10 号变体 BTC 换手达到 20.17、手续费 923，平均 Sharpe −2.11，是 12 个变体中最差的。
6. **风控叠加层降低了风险暴露**。11 号变体去掉目标波动率与置信门控后 Sharpe 略升（+0.37），但方向准确率降到 48.50%（12 个变体中倒数第三）。考虑到它在 BTC 上几乎不交易（换手 0.21），这一提升同样主要来自空仓，因此保留风控层。

### 8.3 联合剪枝：P1 / P2 / P3

单因子消融假设各组件效应可加，联合剪枝实验表明**这一假设不成立**：

| 观察 | 证据 |
|---|---|
| 只剪 DiT + DiffAttn + RL（P1）反而变差 | Sharpe −0.59，换手 4.07，ETH 单场景换手 13.45、手续费 548，BTC −9.69% |
| 在 P1 基础上保留 RL（P3）部分恢复，但代价高 | Sharpe −0.11，耗时 597.96 s（P2 的 5.7 倍） |
| 再剪除 4 轮循环与策略交叉注意力（P2）才达到最优 | Sharpe +0.21，换手 1.53，MaxDD 8.60% |

一种合理的解释是：去掉 DiT 平滑与差分降噪之后，4 轮循环加三层策略交叉注意力的高容量主干直接暴露在原始噪声特征上，在监督阶段过拟合出高频翻转信号（P1 的高换手）。PPO 的熵正则与回合级奖励部分抑制了这一现象（P3），而把主干容量降到 1 轮、去掉交叉注意力（P2），从源头上消除了过拟合，同时获得最高的效率。这与"低信噪比任务中模型容量应与有效样本量匹配"的经验一致。

### 8.4 计算效率

| 配置 | 6 场景耗时 | 相对 V3 Full |
|---|---:|---:|
| V3 Full | 863.45 s | 1.00× |
| P3 | 597.96 s | 1.44× |
| P1 | 220.60 s | 3.91× |
| **P2 UltraLite** | **105.62 s** | **8.18×** |

P2 的加速来自四个方面：跳过 DiT 训练与推理；循环从 4 轮降为 1 轮；去掉每层的三路策略交叉注意力；去掉 PPO 回合采样。

---

## 9. 局限性与有效性威胁

1. **绝对收益为负**：V3 Full 与 P2 的 6 场景平均收益分别为 −1.43% 与 −1.74%，并非可直接部署的盈利策略。
2. **单种子、小样本**：所有实验只用了一个随机种子（2026），没有报告置信区间或多种子方差；消融只覆盖 4 个场景，核心评估 6 个场景。
3. **运行间方差**：同名配置 `00_V3_Full` 在消融批次中 BTC 为 −4.87% / Sharpe −3.03，在核心基准批次中为 +3.10% / Sharpe +3.17。可能的来源包括 GPU 非确定性算子、批次间代码迭代和训练动态的混沌性。因此单因子 ΔSharpe 应视为方向性证据，而非精确的效应量。
4. **均值被单一场景主导**：如 §8.2 所述，跨场景算术平均的 Sharpe 主要反映 BTC 1h 的结果；1h 与日线 Sharpe 的年化口径也不同。
5. **空仓偏差**：Sharpe 为 0 的空仓结果会抬高平均值，后续应同时报告"有效交易场景数"或采用暴露加权指标。
6. **评估窗口与市场体制**：加密样本外段恰好处于下跌行情（BTC −25%），股票样本外段多为上涨行情，体制覆盖有限；尚未做滚动多窗口或 CPCV 检验。
7. **执行假设**：下一根开盘价 IOC 加固定摩擦已经比收盘价成交保守，但没有建模冲击成本与流动性约束。

**后续工作**：多种子（≥5）与 bootstrap 置信区间；滚动多窗口 walk-forward / CPCV；跨资产截面训练（MASTER 原生设定）以扩大有效样本；对 P2 做逐项"加回"（add-back）消融，验证剪枝结论的稳健性。

---

## 10. 复现指南

```bash
uv sync --extra dev
uv run pytest -q                                                        # 102 passed
uv run python scripts/run_v3_ablation.py --mode benchmark --subset core      # 表 8.1 V3 Full
uv run python scripts/run_v3_ablation.py --mode pruned    --subset core      # 表 8.1 P1/P2/P3
uv run python scripts/run_v3_ablation.py --mode ablation  --subset ablation4 # 表 8.2
uv run python scripts/build_v3_html_report.py                                # HTML 报告
```

```python
from financetransform.pipeline import PipelineConfig

cfg = PipelineConfig.pruned_best(target_volatility=0.011, annualization_periods=252.0, seed=2026)
```

依赖：Python 3.12、PyTorch ≥ 2.10（CUDA 13.0 索引）、NautilusTrader 1.231.0、z3-solver ≥ 4.13、Gymnasium ≥ 1.0、Stable-Baselines3 ≥ 2.4。行情缓存需放在 `data/cache/`（已被 git 忽略）。

---

## 11. 参考文献

1. Nie, Y. et al. *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers* (PatchTST). ICLR 2023.
2. Kim, T. et al. *Reversible Instance Normalization for Accurate Time-Series Forecasting against Distribution Shift* (RevIN). ICLR 2022.
3. Li, T. et al. *MASTER: Market-Guided Stock Transformer for Stock Price Forecasting*. AAAI 2024.
4. Liu, Y. et al. *iTransformer: Inverted Transformers Are Effective for Time Series Forecasting*. ICLR 2024.
5. Wang, Y. et al. *TimeXer: Empowering Transformers for Time Series Forecasting with Exogenous Variables*. NeurIPS 2024.
6. Zeng, A. et al. *Are Transformers Effective for Time Series Forecasting?* (DLinear). AAAI 2023.
7. Wang, S. et al. *TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting*. ICLR 2024.
8. Ye, T. et al. *Differential Transformer*. ICLR 2025.
9. Peebles, W. & Xie, S. *Scalable Diffusion Models with Transformers* (DiT). ICCV 2023.
10. Yuan, X. & Qiao, Y. *Diffusion-TS: Interpretable Diffusion for General Time Series Generation*. ICLR 2024.
11. Meng, C. et al. *SDEdit: Guided Image Synthesis and Editing with Stochastic Differential Equations*. ICLR 2022.
12. Song, J. et al. *Denoising Diffusion Implicit Models* (DDIM). ICLR 2021.
13. Yang, L. et al. *Looped Transformers are Better at Learning Learning Algorithms*. ICLR 2024.
14. Alayrac, J.-B. et al. *Flamingo: a Visual Language Model for Few-Shot Learning*. NeurIPS 2022.
15. Schulman, J. et al. *Proximal Policy Optimization Algorithms*. arXiv:1707.06347, 2017.
16. de Moura, L. & Bjørner, N. *Z3: An Efficient SMT Solver*. TACAS 2008.
17. López de Prado, M. *Advances in Financial Machine Learning* (Purged / Embargoed CV). Wiley, 2018.
18. Nautech Systems. *NautilusTrader* 1.231.0. https://nautilustrader.io

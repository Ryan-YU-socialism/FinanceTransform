"""AI4MATH 策略条件注入的 Looped Transformer 决策与预测主干网络。

参考：
- Leiay/looped_transformer: 权重共享循环体 + 每轮 Input Injection
- seal-rg/recurrent-pretraining: 深监督循环推理与可配置梯度截断
- lucidrains/flamingo-pytorch: Tanh 门控交叉注意力（初始门控为 0）
- SJTU-DMTai/MASTER (AAAI 2024): 市场状态引导的特征门控 (Market-Guided Gating)
- yuqinie98/PatchTST (ICLR 2023): 因果时间 Patch 嵌入 + 通道独立 (CI) 共享时间分支
- Liu et al. / iTransformer (ICLR 2024) & TimeXer (NeurIPS 2024): 严格因果倒置跨变量注意力 + 外生策略交叉注意力
- Zeng et al. / DLinear & Wang et al. / TimeMixer (ICLR 2024): 因果多尺度趋势-季节分解混合
- Ye et al. / Differential Transformer (ICLR 2025): 因果差分注意力降噪，抵消金融低信噪比共模噪声

核心设计：
1. 接收 Causal DiT 去噪后的多尺度特征 + 原始冲击波特征 + 策略因果算子参考信号 + 持仓状态；
2. 入口融合 MASTER 市场引导特征门控、PatchTST 因果 Patch/CI、DLinear/TimeMixer 多尺度因果趋势残差分解、
   以及 iTransformer+TimeXer 严格因果跨变量与外生策略注意力；
3. 每层每轮循环采用因果差分自注意力 (Differential Attention) + AdaLN-Zero + 多层次多头策略交叉注意力；
4. 输出下一时刻收益预测、不确定度、按策略可行域对齐的 RL Actor-Critic 输出与可解释门控；
5. RL 探索稳定：actor_log_std 初始 -1.6 (std≈0.20)，前向中钳制到 [-4.0, -0.5]。

全部算子严格因果：位置 t 的隐状态只依赖 X[0..t]（前向值与梯度均不泄露未来）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from financetransform.models.causal_dit import (
    CausalConv1d,
    CausalPatchEmbedding,
    ChannelIndependentTemporalEncoder,
    causal_rolling_moments,
)


# 策略 AST Role 枚举到 3 大语义层次的映射（与 strategy/ast_ir.py 的 Role 对齐）
# 0: 硬规定与前置条件层 (PRECONDITION=3, HARD=5)
# 1: 主 Alpha 与仓位规则层 (PARAM_DECL=2, ALPHA=4, SIZING=8)
# 2: 软约束与提示层 (SPECIAL=1, SOFT=6, HINT=7)
_TIER_HARD_PRE = (3, 5)
_TIER_ALPHA_SIZING = (2, 4, 8)
_TIER_SOFT_HINT = (1, 6, 7)


@dataclass(frozen=True, slots=True)
class LoopedTransformerConfig:
    """策略条件 Looped Transformer 配置（8GB 显存友好默认尺寸）。"""

    market_dim: int = 24
    strategy_signal_dim: int = 4
    portfolio_dim: int = 8
    strategy_token_dim: int = 128
    hidden_dim: int = 128
    num_heads: int = 4
    num_layers_per_loop: int = 2
    num_loops: int = 4
    grad_last_k_loops: int = 2
    dropout: float = 0.1
    max_seq_len: int = 128
    # --- MASTER 市场引导特征门控 ---
    use_feature_gate: bool = True
    gate_context_window: int = 16
    gate_temperature: float = 1.0
    # --- PatchTST 因果 Patch + 通道独立分支 ---
    patch_len: int = 4
    use_ci_branch: bool = True
    ci_hidden_dim: int = 32
    ci_dilations: tuple[int, ...] = (1, 2, 4)
    # --- DLinear / TimeMixer 因果多尺度趋势-季节分解 ---
    use_multiscale_decomp: bool = True
    decomp_windows: tuple[int, ...] = (4, 12)
    # --- iTransformer + TimeXer 因果倒置跨变量与外生策略注意力 ---
    use_inverted_variate: bool = True
    variate_dim: int = 32
    # --- Differential Transformer 因果差分注意力降噪 ---
    use_diff_attention: bool = True
    # --- 策略交叉注意力开关 (用于消融验证) ---
    use_strategy_cross_attn: bool = True
    # --- 动作可行域对齐（如只做多策略 [0.0, 0.95]） ---
    action_bounds: tuple[float, float] = (-1.0, 1.0)
    # --- RL 探索稳定性 ---
    actor_log_std_init: float = -1.6
    actor_log_std_min: float = -4.0
    actor_log_std_max: float = -0.5


class MarketGuidedFeatureGate(nn.Module):
    """MASTER 风格的市场状态引导特征门控（严格因果版本）。

    在每个时刻 t 由因果市场状态上下文
        m_t = [denoised_t, raw_t, rolling_mean(raw)_t, log rolling_std(raw)_t, log rolling_rms(raw - denoised)_t]
    （滚动窗口均为 ``[max(0, t-w+1) .. t]``，分别刻画趋势水平、波动率状态与去噪残差/频谱噪声能量）
    加上持仓状态投影，经 MLP 得到特征重要性 logits，再用
        g_t = F_mkt * softmax(logits_t / temperature)
    得到逐通道门控（均值恒为 1，输出层零初始化 => 初始 g_t ≡ 1，不破坏原始特征流）。
    牛市/熊市/震荡等不同 regime 会产生不同的特征重加权。
    """

    def __init__(
        self,
        market_dim: int,
        portfolio_dim: int,
        hidden_dim: int,
        context_window: int = 16,
        temperature: float = 1.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("gate_temperature 必须 > 0")
        self.market_dim = market_dim
        self.context_window = int(context_window)
        self.temperature = float(temperature)
        self.eps = float(eps)
        ctx_dim = market_dim * 5
        gate_hidden = max(16, hidden_dim // 2)
        self.ctx_norm = nn.LayerNorm(ctx_dim, eps=1e-6)
        self.ctx_proj = nn.Linear(ctx_dim, gate_hidden)
        self.port_proj = nn.Linear(portfolio_dim, gate_hidden)
        self.gate_out = nn.Linear(gate_hidden, market_dim)
        nn.init.zeros_(self.gate_out.weight)
        nn.init.zeros_(self.gate_out.bias)

    def market_context(self, denoised_market: torch.Tensor, raw_market: torch.Tensor) -> torch.Tensor:
        """构建逐时刻严格因果市场状态上下文 (B, L, 5*F_mkt)。"""
        roll_mean, roll_std = causal_rolling_moments(raw_market, self.context_window, self.eps)
        resid = raw_market - denoised_market
        res_mean, res_std = causal_rolling_moments(resid, self.context_window, self.eps)
        res_rms = torch.sqrt(res_mean.pow(2) + res_std.pow(2))
        return torch.cat(
            [denoised_market, raw_market, roll_mean, torch.log(roll_std), torch.log(res_rms)],
            dim=-1,
        )

    def forward(
        self,
        denoised_market: torch.Tensor,
        raw_market: torch.Tensor,
        portfolio_state: torch.Tensor,
    ) -> torch.Tensor:
        """返回逐时刻特征门控 (B, L, F_mkt)，每个时刻在通道维上均值为 1。"""
        ctx = self.ctx_norm(self.market_context(denoised_market, raw_market))
        m = self.ctx_proj(ctx) + self.port_proj(portfolio_state).unsqueeze(1)
        logits = self.gate_out(F.silu(m)) / self.temperature
        return self.market_dim * F.softmax(logits, dim=-1)


class CausalMultiScaleDecomposition(nn.Module):
    """DLinear / TimeMixer 风格严格因果多尺度趋势-残差分解混合模块。

    对每个特征通道使用多尺度因果移动平均（仅依赖 [max(0, t-w+1)..t]）拆分为
    低频趋势项与高频季节/波动残差项，经轻量线性混合后以零初始化门控残差注入主干。
    """

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        windows: tuple[int, ...] = (4, 12),
    ) -> None:
        super().__init__()
        self.windows = tuple(max(1, int(w)) for w in windows)
        decomp_dim = in_dim * len(self.windows) * 2
        self.norm = nn.LayerNorm(decomp_dim, eps=1e-6)
        self.proj = nn.Sequential(
            nn.Linear(decomp_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts: list[torch.Tensor] = []
        for w in self.windows:
            trend, _ = causal_rolling_moments(x, w, eps=1e-8)
            resid = x - trend
            parts.append(trend)
            parts.append(resid)
        feat = self.norm(torch.cat(parts, dim=-1))
        return torch.tanh(self.gate) * self.proj(feat)


class CausalInvertedVariateBlock(nn.Module):
    """iTransformer + TimeXer 风格严格因果倒置跨变量与外生策略注意力。

    在每个时间步 t 上（严格仅基于各通道的因果历史特征 [0..t]）：
    1. 将 F_mkt 个市场特征视作独立 Token，做倒置自注意力 (iTransformer) 捕获因子间动态联动；
    2. 将 F_sig 个 AI4MATH 策略信号与持仓状态作为外生变量 Token，做外生-内生交叉注意力 (TimeXer)；
    3. 经门控池化与零初始化残差门控注入主干 token，完全无未来泄露。
    """

    def __init__(
        self,
        market_dim: int,
        strategy_signal_dim: int,
        portfolio_dim: int,
        hidden_dim: int,
        variate_dim: int = 32,
        patch_len: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.market_dim = market_dim
        self.strategy_signal_dim = strategy_signal_dim
        self.variate_dim = variate_dim
        use_heads = num_heads if variate_dim % num_heads == 0 else 1

        k = max(1, int(patch_len))
        self.mkt_conv = CausalConv1d(2, variate_dim, k)
        self.exo_conv = CausalConv1d(1, variate_dim, k)
        self.port_tok_proj = nn.Linear(portfolio_dim, variate_dim)

        self.mkt_var_emb = nn.Parameter(torch.randn(1, 1, market_dim, variate_dim) * 0.02)
        self.exo_var_emb = nn.Parameter(torch.randn(1, 1, strategy_signal_dim + 1, variate_dim) * 0.02)

        self.norm_sa = nn.LayerNorm(variate_dim, eps=1e-6)
        self.var_self_attn = nn.MultiheadAttention(
            embed_dim=variate_dim, num_heads=use_heads, dropout=dropout, batch_first=True
        )
        self.norm_xa_q = nn.LayerNorm(variate_dim, eps=1e-6)
        self.norm_xa_kv = nn.LayerNorm(variate_dim, eps=1e-6)
        self.exo_cross_attn = nn.MultiheadAttention(
            embed_dim=variate_dim, num_heads=use_heads, dropout=dropout, batch_first=True
        )
        self.norm_ffn = nn.LayerNorm(variate_dim, eps=1e-6)
        self.var_ffn = nn.Sequential(
            nn.Linear(variate_dim, variate_dim * 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(variate_dim * 2, variate_dim),
        )
        self.out_proj = nn.Linear(variate_dim, hidden_dim)
        self.var_gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        denoised_g: torch.Tensor,
        raw_g: torch.Tensor,
        strategy_signal: torch.Tensor,
        portfolio_state: torch.Tensor,
        gates: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, n_mkt = denoised_g.shape
        n_sig = strategy_signal.shape[-1]

        # 每个内生市场通道独立经因果卷积汇总 [t-k+1..t]
        mkt_in = torch.stack([denoised_g, raw_g], dim=-1)  # (B, L, F_mkt, 2)
        mkt_z = mkt_in.permute(0, 2, 3, 1).reshape(bsz * n_mkt, 2, seq_len)
        v_mkt = self.mkt_conv(mkt_z).transpose(1, 2).view(bsz, n_mkt, seq_len, self.variate_dim).transpose(1, 2)
        v_mkt = v_mkt + self.mkt_var_emb

        # 外生策略信号各自因果编码 + 持仓 Token
        exo_z = strategy_signal.permute(0, 2, 1).reshape(bsz * n_sig, 1, seq_len)
        v_sig = self.exo_conv(exo_z).transpose(1, 2).view(bsz, n_sig, seq_len, self.variate_dim).transpose(1, 2)
        v_port = self.port_tok_proj(portfolio_state).view(bsz, 1, 1, self.variate_dim).expand(-1, seq_len, 1, -1)
        v_exo = torch.cat([v_sig, v_port], dim=2) + self.exo_var_emb

        # 在每个时刻 t 内做跨变量注意力：展开 (B*L, F, D_v)，绝对不跨越时间步
        vm = v_mkt.reshape(bsz * seq_len, n_mkt, self.variate_dim)
        ve = v_exo.reshape(bsz * seq_len, n_sig + 1, self.variate_dim)

        h_sa = self.norm_sa(vm)
        sa_out, _ = self.var_self_attn(h_sa, h_sa, h_sa, need_weights=False)
        vm = vm + sa_out

        xa_out, _ = self.exo_cross_attn(
            self.norm_xa_q(vm), self.norm_xa_kv(ve), self.norm_xa_kv(ve), need_weights=False
        )
        vm = vm + xa_out
        vm = vm + self.var_ffn(self.norm_ffn(vm))

        vm = vm.view(bsz, seq_len, n_mkt, self.variate_dim)
        pool_w = (gates / float(n_mkt)).unsqueeze(-1)
        pooled = torch.sum(vm * pool_w, dim=2)
        return torch.tanh(self.var_gate) * self.out_proj(pooled)


class CausalDiffSelfAttention(nn.Module):
    """Differential Transformer (ICLR 2025) 严格因果差分自注意力。

    通过计算两组独立因果注意力图的差值 (A1 - lambda * A2) 来抵消低信噪比
    金融序列中的共模注意力噪声，仅保留真正显著的跨期结构。
    """

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        lambda_init: float = 0.4,
    ) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} 必须能被 num_heads={num_heads} 整除")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError(f"Differential Attention 要求 head_dim={self.head_dim} 为偶数")
        self.sub_dim = self.head_dim // 2
        self.lambda_init = float(lambda_init)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.attn_drop = nn.Dropout(dropout)
        self.subln = nn.LayerNorm(self.head_dim, eps=1e-5)

        self.lambda_q1 = nn.Parameter(torch.zeros(self.sub_dim).normal_(0.0, 0.1))
        self.lambda_k1 = nn.Parameter(torch.zeros(self.sub_dim).normal_(0.0, 0.1))
        self.lambda_q2 = nn.Parameter(torch.zeros(self.sub_dim).normal_(0.0, 0.1))
        self.lambda_k2 = nn.Parameter(torch.zeros(self.sub_dim).normal_(0.0, 0.1))

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        q = self.q_proj(x).view(bsz, seq_len, self.num_heads, 2, self.sub_dim).permute(0, 2, 3, 1, 4)
        k = self.k_proj(x).view(bsz, seq_len, self.num_heads, 2, self.sub_dim).permute(0, 2, 3, 1, 4)
        v = self.v_proj(x).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        q1, q2 = q[:, :, 0], q[:, :, 1]
        k1, k2 = k[:, :, 0], k[:, :, 1]
        scale = self.sub_dim ** -0.5

        s1 = torch.matmul(q1, k1.transpose(-2, -1)) * scale + causal_mask
        s2 = torch.matmul(q2, k2.transpose(-2, -1)) * scale + causal_mask
        a1 = F.softmax(s1, dim=-1)
        a2 = F.softmax(s2, dim=-1)

        lam1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1))
        lam2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1))
        lam = torch.clamp(lam1 - lam2 + self.lambda_init, 0.0, 0.95)

        attn = self.attn_drop(a1 - lam * a2)
        ctx = torch.matmul(attn, v)  # (B, H, L, head_dim)
        ctx = self.subln(ctx) * (1.0 - self.lambda_init)
        merged = ctx.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim)
        return self.out_proj(merged)


class GatedStrategyCrossAttention(nn.Module):
    """多层次策略的多头注意力激活与零初始化 Tanh 门控交叉注意力。

    把形式化策略记忆划分为三层：
    - Tier 0 (Hard & Preconditions)
    - Tier 1 (Alpha & Sizing)
    - Tier 2 (Soft & Hints)
    由市场隐状态驱动多头规则激活路由器 (Multi-Head Rule Activation Gate)
    动态激活各注意力头对对应策略层次的响应，实现“按市场状态激活规定”。
    """

    NUM_TIERS = 3

    def __init__(self, hidden_dim: int, strategy_dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(f"hidden_dim={hidden_dim} 必须能被 num_heads={num_heads} 整除")
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads

        self.q_norm = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.kv_proj = nn.Linear(strategy_dim, hidden_dim)
        self.kv_norm = nn.LayerNorm(hidden_dim, eps=1e-6)

        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.attn_drop = nn.Dropout(dropout)

        # 多头层次激活门控：为每个注意力头在 3 个策略层次上计算独立激活强度 ∈ (0, 1)
        self.tier_router = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, num_heads * self.NUM_TIERS),
        )
        # 初始门控为 0：训练早期不破坏主干流，随梯度逐步放大策略约束引导
        self.attn_gate = nn.Parameter(torch.zeros(1))

    @staticmethod
    def _tier_padding_masks(
        strategy_role_tags: torch.Tensor | None,
        base_pad_mask: torch.Tensor | None,
        bsz: int,
        mem_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, ...]:
        """构建三层策略记忆的 key_padding_mask（True 表示屏蔽）；若某层为空则安全回退到全策略记忆。"""
        if base_pad_mask is None:
            base_pad = torch.zeros(bsz, mem_len, dtype=torch.bool, device=device)
        else:
            base_pad = base_pad_mask.to(torch.bool)

        if strategy_role_tags is None:
            return (base_pad, base_pad, base_pad)

        masks: list[torch.Tensor] = []
        for tier_ids in (_TIER_HARD_PRE, _TIER_ALPHA_SIZING, _TIER_SOFT_HINT):
            in_tier = torch.zeros_like(base_pad)
            for rid in tier_ids:
                in_tier = in_tier | (strategy_role_tags == rid)
            tier_pad = base_pad | (~in_tier)
            # 若某条样本完全缺失该层 token，则回退到 base_pad 以避免全 -inf softmax NaN
            empty_rows = tier_pad.all(dim=1, keepdim=True)
            tier_pad = torch.where(empty_rows, base_pad, tier_pad)
            masks.append(tier_pad)
        return tuple(masks)

    def _mha_for_mask(
        self,
        q_heads: torch.Tensor,
        k_heads: torch.Tensor,
        v_heads: torch.Tensor,
        key_pad_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """执行多头缩放点积注意力，返回 per-head 输出 (B, H, L, D_h) 与注意力权重 (B, H, L, M)。"""
        scale = self.head_dim ** -0.5
        scores = torch.matmul(q_heads, k_heads.transpose(-2, -1)) * scale
        scores = scores.masked_fill(key_pad_mask[:, None, None, :], float("-inf"))
        weights = F.softmax(scores, dim=-1)
        weights = torch.nan_to_num(weights, nan=0.0)
        weights_drop = self.attn_drop(weights)
        ctx = torch.matmul(weights_drop, v_heads)
        return ctx, weights

    def forward(
        self,
        x: torch.Tensor,
        strategy_mem: torch.Tensor,
        strategy_key_padding_mask: torch.Tensor | None = None,
        strategy_role_tags: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, seq_len, _ = x.shape
        mem_len = strategy_mem.shape[1]

        q_in = self.q_norm(x)
        kv_in = self.kv_norm(self.kv_proj(strategy_mem))

        q_heads = self.q_proj(q_in).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k_heads = self.k_proj(kv_in).view(bsz, mem_len, self.num_heads, self.head_dim).transpose(1, 2)
        v_heads = self.v_proj(kv_in).view(bsz, mem_len, self.num_heads, self.head_dim).transpose(1, 2)

        tier_masks = self._tier_padding_masks(
            strategy_role_tags, strategy_key_padding_mask, bsz, mem_len, x.device
        )
        # 激活门控: (B, L, H, 3) -> (B, H, L, 3)
        act_gates = torch.sigmoid(self.tier_router(q_in)).view(
            bsz, seq_len, self.num_heads, self.NUM_TIERS
        ).permute(0, 2, 1, 3)
        # 归一化为各头在 3 个策略层次上的相对激活分布，保持梯度幅值稳定
        act_weights = act_gates / torch.clamp(act_gates.sum(dim=-1, keepdim=True), min=1e-6)

        tier_outputs: list[torch.Tensor] = []
        tier_attns: list[torch.Tensor] = []
        for k_mask in tier_masks:
            ctx_k, attn_k = self._mha_for_mask(q_heads, k_heads, v_heads, k_mask)
            tier_outputs.append(ctx_k)
            tier_attns.append(attn_k)

        stacked_ctx = torch.stack(tier_outputs, dim=-2)  # (B, H, L, 3, D_h)
        fused_heads = torch.sum(stacked_ctx * act_weights.unsqueeze(-1), dim=-2)  # (B, H, L, D_h)
        merged = fused_heads.transpose(1, 2).contiguous().view(bsz, seq_len, self.hidden_dim)
        out = self.out_proj(merged)

        # 汇总最后时刻的层次激活与 Token 关注度供可解释分析
        tier_act_last = act_gates[:, :, -1, :].mean(dim=1)  # (B, 3)
        stacked_attn = torch.stack(tier_attns, dim=-2)[:, :, -1, :, :]  # (B, H, 3, M)
        token_attn_last = torch.sum(stacked_attn * act_weights[:, :, -1, :].unsqueeze(-1), dim=2).mean(dim=1)  # (B, M)
        return x + torch.tanh(self.attn_gate) * out, tier_act_last, token_attn_last


class LoopedStrategyLayer(nn.Module):
    """单层循环块：AdaLN-Zero + 因果(差分)自注意力 + 多层次策略交叉注意力 + SwiGLU FFN。"""

    def __init__(
        self,
        hidden_dim: int,
        strategy_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        use_diff_attention: bool = True,
        use_strategy_cross_attn: bool = True,
    ) -> None:
        super().__init__()
        self.norm_sa = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        head_dim = hidden_dim // num_heads
        self.use_diff_attention = bool(use_diff_attention and (head_dim % 2 == 0))
        if self.use_diff_attention:
            self.diff_attn: CausalDiffSelfAttention | None = CausalDiffSelfAttention(
                hidden_dim=hidden_dim, num_heads=num_heads, dropout=dropout
            )
            self.self_attn: nn.MultiheadAttention | None = None
        else:
            self.diff_attn = None
            self.self_attn = nn.MultiheadAttention(
                embed_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                batch_first=True,
            )
        self.use_strategy_cross_attn = bool(use_strategy_cross_attn)
        self.cross_strategy = GatedStrategyCrossAttention(
            hidden_dim=hidden_dim,
            strategy_dim=strategy_dim,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.norm_ffn = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.ffn_w1 = nn.Linear(hidden_dim, hidden_dim * 3)
        self.ffn_w2 = nn.Linear(hidden_dim, hidden_dim * 3)
        self.ffn_out = nn.Linear(hidden_dim * 3, hidden_dim)
        self.drop = nn.Dropout(dropout)

        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 6),
        )
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond_vec: torch.Tensor,
        causal_mask: torch.Tensor,
        strategy_mem: torch.Tensor,
        strategy_key_padding_mask: torch.Tensor | None = None,
        strategy_role_tags: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mod = self.ada_ln(cond_vec).unsqueeze(1)
        s1, sc1, g1, s2, sc2, g2 = mod.chunk(6, dim=-1)

        h1 = self.norm_sa(x) * (1.0 + sc1) + s1
        if self.diff_attn is not None:
            sa_out = self.diff_attn(h1, causal_mask)
        else:
            assert self.self_attn is not None
            sa_out, _ = self.self_attn(h1, h1, h1, attn_mask=causal_mask, need_weights=False)
        x = x + torch.tanh(g1) * sa_out

        # 每层均通过多层次多头 Cross-Attention 动态激活策略规定（消融可关闭）
        if self.use_strategy_cross_attn:
            x, tier_act, token_attn = self.cross_strategy(
                x,
                strategy_mem,
                strategy_key_padding_mask=strategy_key_padding_mask,
                strategy_role_tags=strategy_role_tags,
            )
        else:
            bsz = x.shape[0]
            mem_len = strategy_mem.shape[1]
            tier_act = torch.zeros(bsz, 3, device=x.device, dtype=x.dtype)
            token_attn = torch.zeros(bsz, mem_len, device=x.device, dtype=x.dtype)

        h2 = self.norm_ffn(x) * (1.0 + sc2) + s2
        ffn_hidden = F.silu(self.ffn_w1(h2)) * self.ffn_w2(h2)
        x = x + torch.tanh(g2) * self.ffn_out(self.drop(ffn_hidden))
        return x, tier_act, token_attn


class StrategyLoopedTransformer(nn.Module):
    """结合去噪信号、多层次策略多头交叉注意力与循环隐式推理的预测 + RL 策略网络。"""

    def __init__(self, config: LoopedTransformerConfig | None = None) -> None:
        super().__init__()
        self.config = config or LoopedTransformerConfig()
        cfg = self.config

        if not (cfg.actor_log_std_min <= cfg.actor_log_std_init <= cfg.actor_log_std_max):
            raise ValueError(
                f"actor_log_std_init={cfg.actor_log_std_init} 必须位于 "
                f"[{cfg.actor_log_std_min}, {cfg.actor_log_std_max}]"
            )

        in_dim = cfg.market_dim * 2 + cfg.strategy_signal_dim
        self.feature_gate: MarketGuidedFeatureGate | None = (
            MarketGuidedFeatureGate(
                market_dim=cfg.market_dim,
                portfolio_dim=cfg.portfolio_dim,
                hidden_dim=cfg.hidden_dim,
                context_window=cfg.gate_context_window,
                temperature=cfg.gate_temperature,
            )
            if cfg.use_feature_gate
            else None
        )
        self.market_encoder = nn.Sequential(
            nn.Linear(in_dim, cfg.hidden_dim),
            nn.LayerNorm(cfg.hidden_dim),
            nn.GELU(),
            nn.Linear(cfg.hidden_dim, cfg.hidden_dim),
        )
        # 因果 Patch 嵌入：每个 token 额外编码以 t 为右端点的局部子序列形态
        self.market_patch: CausalPatchEmbedding | None = (
            CausalPatchEmbedding(in_dim, cfg.hidden_dim, cfg.patch_len) if cfg.patch_len > 1 else None
        )
        # DLinear / TimeMixer 因果多尺度趋势-残差分解混合
        self.multiscale_decomp: CausalMultiScaleDecomposition | None = (
            CausalMultiScaleDecomposition(in_dim, cfg.hidden_dim, cfg.decomp_windows)
            if cfg.use_multiscale_decomp
            else None
        )
        # iTransformer + TimeXer 因果倒置跨变量与外生策略注意力
        self.inverted_variate: CausalInvertedVariateBlock | None = (
            CausalInvertedVariateBlock(
                market_dim=cfg.market_dim,
                strategy_signal_dim=cfg.strategy_signal_dim,
                portfolio_dim=cfg.portfolio_dim,
                hidden_dim=cfg.hidden_dim,
                variate_dim=cfg.variate_dim,
                patch_len=cfg.patch_len,
                num_heads=cfg.num_heads,
                dropout=cfg.dropout,
            )
            if cfg.use_inverted_variate
            else None
        )
        # 通道独立共享时间分支：对 (denoised, raw) 每个市场通道使用同一组因果 TCN 权重
        if cfg.use_ci_branch:
            self.ci_encoder: ChannelIndependentTemporalEncoder | None = ChannelIndependentTemporalEncoder(
                in_channels=2,
                hidden_dim=cfg.ci_hidden_dim,
                patch_len=max(1, cfg.patch_len),
                dilations=cfg.ci_dilations,
                cond_dim=None,
                dropout=cfg.dropout,
            )
            self.ci_to_hidden: nn.Linear | None = nn.Linear(cfg.ci_hidden_dim, cfg.hidden_dim)
        else:
            self.ci_encoder = None
            self.ci_to_hidden = None
        self.portfolio_proj = nn.Linear(cfg.portfolio_dim, cfg.hidden_dim)
        self.strategy_global_proj = nn.Linear(cfg.strategy_token_dim, cfg.hidden_dim)

        self.pos_emb = nn.Parameter(torch.randn(1, cfg.max_seq_len, cfg.hidden_dim) * 0.02)
        self.loop_emb = nn.Embedding(cfg.num_loops + 4, cfg.hidden_dim)
        self.input_inj_proj = nn.Linear(cfg.hidden_dim, cfg.hidden_dim)

        self.layers = nn.ModuleList(
            [
                LoopedStrategyLayer(
                    hidden_dim=cfg.hidden_dim,
                    strategy_dim=cfg.strategy_token_dim,
                    num_heads=cfg.num_heads,
                    dropout=cfg.dropout,
                    use_diff_attention=cfg.use_diff_attention,
                    use_strategy_cross_attn=cfg.use_strategy_cross_attn,
                )
                for _ in range(cfg.num_layers_per_loop)
            ]
        )
        self.final_norm = nn.LayerNorm(cfg.hidden_dim, eps=1e-6)

        # 未来收益预测头（用于与真实 t+1 结果对比计算误差与方向校准）
        self.pred_head = nn.Linear(cfg.hidden_dim, 2)  # mean, log_std
        # RL Actor-Critic 头
        self.actor_mean = nn.Linear(cfg.hidden_dim, 1)
        # 初始 std = exp(-1.6) ≈ 0.20（原 -0.5 => 0.61 会在每回合因随机换手损失 10%+ 手续费）
        self.actor_log_std = nn.Parameter(torch.full((1,), float(cfg.actor_log_std_init)))
        self.critic_head = nn.Linear(cfg.hidden_dim, 1)

    @staticmethod
    def _build_causal_mask(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
        return torch.triu(mask, diagonal=1)

    def forward(
        self,
        denoised_market: torch.Tensor,
        raw_market: torch.Tensor,
        strategy_signal: torch.Tensor,
        portfolio_state: torch.Tensor,
        strategy_mem: torch.Tensor,
        strategy_global: torch.Tensor,
        strategy_key_padding_mask: torch.Tensor | None = None,
        num_loops: int | None = None,
        strategy_role_tags: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """执行权重共享循环推理。

        输入形状:
            denoised_market: (B, L, F_mkt) - Causal DiT 去噪后的多尺度特征
            raw_market: (B, L, F_mkt) - 原始因果特征（保留突发激波细节）
            strategy_signal: (B, L, F_sig) - AI4MATH 策略算子编译出的因果信号
            portfolio_state: (B, F_port) - 当前仓位/净值/回撤/风控状态
            strategy_mem: (B, M, D_s) - 策略 AST Token 记忆序列
            strategy_global: (B, D_s) - 策略全局嵌入向量
            strategy_role_tags: (B, M) - 可选 AST 角色标签，用于多层次规则路由

        额外输出:
            feature_gates: (B, F_mkt) - 最后时刻的市场引导特征门控（均值为 1）
            feature_gates_seq: (B, L, F_mkt) - 逐时刻特征门控
        """
        bsz, seq_len, n_mkt = denoised_market.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"序列长度 {seq_len} 超出 max_seq_len={self.config.max_seq_len}")

        # MASTER 市场引导特征门控：逐时刻因果重加权 F_mkt 通道（去噪与原始特征共享同一门控）
        if self.feature_gate is not None:
            gates = self.feature_gate(denoised_market, raw_market, portfolio_state)
        else:
            gates = torch.ones(bsz, seq_len, n_mkt, device=denoised_market.device, dtype=denoised_market.dtype)
        den_g = denoised_market * gates
        raw_g = raw_market * gates

        merged = torch.cat([den_g, raw_g, strategy_signal], dim=-1)
        port_vec = self.portfolio_proj(portfolio_state)
        strat_vec = self.strategy_global_proj(strategy_global)
        market_tok = self.market_encoder(merged)
        if self.market_patch is not None:
            market_tok = market_tok + self.market_patch(merged)
        if self.multiscale_decomp is not None:
            market_tok = market_tok + self.multiscale_decomp(merged)
        if self.inverted_variate is not None:
            market_tok = market_tok + self.inverted_variate(
                den_g, raw_g, strategy_signal, portfolio_state, gates
            )
        if self.ci_encoder is not None and self.ci_to_hidden is not None:
            ci_h = self.ci_encoder(torch.stack([den_g, raw_g], dim=-1))  # (B, L, F, D_ci)
            pool_w = (gates / n_mkt).unsqueeze(-1)  # 门控归一化为通道池化权重（和为 1）
            market_tok = market_tok + self.ci_to_hidden(torch.sum(ci_h * pool_w, dim=2))
        h0 = (
            market_tok
            + self.pos_emb[:, :seq_len, :]
            + 0.25 * (port_vec + strat_vec).unsqueeze(1)
        )
        causal_mask = self._build_causal_mask(seq_len, h0.device, h0.dtype)

        total_loops = num_loops if num_loops is not None else self.config.num_loops
        grad_k = min(total_loops, self.config.grad_last_k_loops)
        h = h0

        loop_preds: list[torch.Tensor] = []
        last_tier_act = torch.zeros(bsz, 3, device=h0.device, dtype=h0.dtype)
        last_token_attn = torch.zeros(bsz, strategy_mem.shape[1], device=h0.device, dtype=h0.dtype)

        for r in range(total_loops):
            loop_idx = torch.full((bsz,), min(r, self.loop_emb.num_embeddings - 1), device=h0.device)
            cond_vec = port_vec + strat_vec + self.loop_emb(loop_idx)

            use_grad = (not self.training) or (r >= total_loops - grad_k)
            ctx = torch.enable_grad() if use_grad else torch.no_grad()
            with ctx:
                if not use_grad:
                    h_in = h + self.input_inj_proj(h0)
                else:
                    h_in = (
                        h.detach() + self.input_inj_proj(h0)
                        if (self.training and r == total_loops - grad_k and r > 0)
                        else h + self.input_inj_proj(h0)
                    )

                for layer in self.layers:
                    h_in, tier_act, tok_attn = layer(
                        h_in,
                        cond_vec=cond_vec,
                        causal_mask=causal_mask,
                        strategy_mem=strategy_mem,
                        strategy_key_padding_mask=strategy_key_padding_mask,
                        strategy_role_tags=strategy_role_tags,
                    )
                    last_tier_act = tier_act
                    last_token_attn = tok_attn
                h = h_in
                last_h = self.final_norm(h[:, -1, :])
                loop_preds.append(self.pred_head(last_h)[:, 0])

        final_repr = self.final_norm(h[:, -1, :])
        pred_raw = self.pred_head(final_repr)
        pred_return = pred_raw[:, 0]
        pred_std = F.softplus(pred_raw[:, 1]) + 1e-4

        raw_actor = self.actor_mean(final_repr).squeeze(-1)
        lo_a, hi_a = self.config.action_bounds
        if math.isclose(lo_a, -1.0) and math.isclose(hi_a, 1.0):
            action_mean = torch.tanh(raw_actor)
        else:
            # 将动作平滑映射到策略允许区间 [lo_a, hi_a]，避免只做多策略在负半轴饱和浪费探索
            action_mean = lo_a + (hi_a - lo_a) * torch.sigmoid(raw_actor)
        log_std = torch.clamp(
            self.actor_log_std, self.config.actor_log_std_min, self.config.actor_log_std_max
        )
        action_std = torch.exp(log_std).expand_as(action_mean)
        value = self.critic_head(final_repr).squeeze(-1)

        return {
            "pred_return": pred_return,
            "pred_std": pred_std,
            "action_mean": action_mean,
            "action_std": action_std,
            "value": value,
            "latent": final_repr,
            "loop_preds": torch.stack(loop_preds, dim=1),
            "rule_activations": last_tier_act,
            "rule_token_attention": last_token_attn,
            "feature_gates": gates[:, -1, :],
            "feature_gates_seq": gates,
        }

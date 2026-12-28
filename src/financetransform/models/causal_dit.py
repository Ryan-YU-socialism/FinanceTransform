"""严格因果的多尺度 DiT (Diffusion Transformer) 金融信号去噪器。

参考：
- facebookresearch/DiT: AdaLN-Zero 调制残差块
- buoyancy99/diffusion-forcing: 严格因果注意力掩码下的条件去噪滤波
- Y-debug-sys/Diffusion-TS: 时域 + 因果频域幅度谱联合重构损失
- yuqinie98/PatchTST (ICLR 2023): RevIN 可逆实例归一化、时间 Patch 化与通道独立 (CI) 共享主干
  （本实现全部改写为严格因果版本：滚动窗口统计 + 仅左侧填充的因果 Patch 卷积）

防偷看保证：
所有层均采用 Causal Self-Attention、因果位置编码、仅左填充的因果卷积与因果滚动窗口统计，
在序列长度 L 内位置 t 绝对不会使用 t' > t 的任何信息（前向值与梯度均不泄露）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True, slots=True)
class CausalDiTConfig:
    """Causal DiT 去噪器超参数配置（针对 8GB 显存友好优化）。

    新增字段全部带默认值，旧调用方式保持兼容：
    - ``use_revin`` / ``revin_window`` / ``revin_affine`` / ``revin_eps``：严格因果 RevIN；
      ``revin_window <= 0`` 表示使用扩张窗口 ``[0..t]``。
    - ``patch_len``：因果 Patch 卷积核长度（``<= 1`` 关闭 Patch 嵌入）。
    - ``use_ci_branch`` / ``ci_hidden_dim`` / ``ci_dilations``：通道独立共享时间分支。
    """

    feature_dim: int = 24
    hidden_dim: int = 128
    num_heads: int = 4
    num_layers: int = 3
    dropout: float = 0.1
    num_diffusion_steps: int = 20
    ddim_infer_steps: int = 4
    sdedit_start_step: int = 6
    max_seq_len: int = 128
    use_revin: bool = True
    revin_window: int = 32
    revin_affine: bool = True
    revin_eps: float = 1e-8
    patch_len: int = 4
    use_ci_branch: bool = True
    ci_hidden_dim: int = 32
    ci_dilations: tuple[int, ...] = (1, 2, 4)


# ---------------------------------------------------------------------------
# 严格因果基础算子
# ---------------------------------------------------------------------------


def causal_rolling_moments(
    x: torch.Tensor,
    window: int,
    eps: float = 1e-8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """逐时间步严格因果滚动均值与标准差。

    对每个位置 t 仅使用窗口 ``[max(0, t - window + 1) .. t]`` 内的样本（``window <= 0``
    表示扩张窗口 ``[0..t]``）。实现采用左侧零填充 + ``unfold`` + 有效计数掩码，
    不做前缀和相减，因此无数值抵消误差，且位置 t 的计算图中不含任何 t' > t 的元素。

    参数:
        x: (B, L, F)
    返回:
        mean, std: 均为 (B, L, F)，``std = sqrt(var + eps)``（两遍法总体方差）。
    """
    if x.dim() != 3:
        raise ValueError(f"causal_rolling_moments 期望 (B, L, F) 输入，实际 {tuple(x.shape)}")
    seq_len = x.shape[1]
    w = seq_len if window <= 0 else min(int(window), seq_len)
    w = max(1, w)

    xt = x.transpose(1, 2)  # (B, F, L)
    padded = F.pad(xt, (w - 1, 0))
    win = padded.unfold(-1, w, 1)  # (B, F, L, w)；第 t 个窗口覆盖原始位置 [t-w+1 .. t]

    valid = torch.ones(seq_len + w - 1, device=x.device, dtype=x.dtype)
    if w > 1:
        valid[: w - 1] = 0.0
    vwin = valid.unfold(0, w, 1)  # (L, w)
    count = vwin.sum(dim=-1)  # (L,)

    mean = (win * vwin).sum(dim=-1) / count
    centered = (win - mean.unsqueeze(-1)) * vwin
    var = centered.pow(2).sum(dim=-1) / count
    std = torch.sqrt(var + eps)
    return mean.transpose(1, 2), std.transpose(1, 2)


class CausalRevIN(nn.Module):
    """严格因果可逆实例归一化 (Causal RevIN)。

    PatchTST/RevIN 原版在整段输入上求均值方差（会把未来信息泄露给早期位置）。
    这里在每个位置 t 只用因果窗口 ``[max(0, t-norm_win+1) .. t]`` 的统计量：

        x_norm[t] = (x[t] - mu[t]) / sigma[t] * gamma + beta
        x_den[t]  = (y[t] - beta) / gamma * sigma[t] + mu[t]

    统计量按 RevIN 惯例 ``detach``；去归一化把输出恢复到原始幅度，
    避免信号幅值被压缩进策略死区 (deadband)。
    """

    def __init__(
        self,
        num_features: int,
        window: int = 32,
        eps: float = 1e-8,
        affine: bool = True,
    ) -> None:
        super().__init__()
        self.num_features = num_features
        self.window = int(window)
        self.eps = float(eps)
        self.affine = affine
        if affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)

    def compute_stats(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mean, std = causal_rolling_moments(x, self.window, self.eps)
        return mean.detach(), std.detach()

    def _safe_weight(self) -> torch.Tensor:
        w = self.affine_weight
        return torch.where(w >= 0, w.clamp_min(1e-4), w.clamp_max(-1e-4))

    def normalize(
        self,
        x: torch.Tensor,
        stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """归一化；若给定 ``stats`` 则复用（例如用观测序列的统计量归一化 clean 目标）。"""
        if stats is None:
            stats = self.compute_stats(x)
        mean, std = stats
        x_n = (x - mean) / std
        if self.affine:
            x_n = x_n * self.affine_weight + self.affine_bias
        return x_n, stats

    def denormalize(self, y: torch.Tensor, stats: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        mean, std = stats
        if self.affine:
            y = (y - self.affine_bias) / self._safe_weight()
        return y * std + mean

    def denormalize_scale(self, s: torch.Tensor, stats: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        """把归一化空间中的尺度量（标准差/不确定度）映射回原始幅度（不加均值偏移）。"""
        _, std = stats
        if self.affine:
            s = s / self._safe_weight().abs()
        return s * std

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        return self.normalize(x)


class CausalConv1d(nn.Module):
    """仅左侧填充的因果 1D 卷积：输出位置 t 只依赖输入 ``[t-(k-1)*d .. t]``。"""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, dilation: int = 1) -> None:
        super().__init__()
        if kernel_size < 1 or dilation < 1:
            raise ValueError("kernel_size 与 dilation 必须 >= 1")
        self.left_pad = (kernel_size - 1) * dilation
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (N, C, L)
        return self.conv(F.pad(x, (self.left_pad, 0)))


class CausalPatchEmbedding(nn.Module):
    """因果时间 Patch 嵌入（PatchTST 的 stride=1 因果版本）。

    每个 token t 由以 t 为右端点的子序列 ``[t-P+1 .. t]`` 经卷积投影得到，
    从而捕获局部斜率/形态，同时不引入任何未来位置。输入/输出均为 (B, L, C)。
    """

    def __init__(self, in_dim: int, out_dim: int, patch_len: int = 4) -> None:
        super().__init__()
        self.patch_len = int(patch_len)
        self.conv = CausalConv1d(in_dim, out_dim, self.patch_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x.transpose(1, 2)).transpose(1, 2)


class ChannelIndependentTemporalEncoder(nn.Module):
    """通道独立 (Channel-Independent) 共享时间分支。

    PatchTST 的核心发现：各特征通道共享同一套时间编码权重、互不混合，
    可显著减轻对噪声跨通道相关性的过拟合。这里每个通道的单变量序列
    经同一组 因果 Patch 卷积 + 膨胀因果残差卷积 (TCN) 编码，
    可选地由全局条件向量 (如扩散时间步嵌入) 做 FiLM 调制（零初始化）。

    输入 (B, L, F, C_in) -> 输出 (B, L, F, D_ci)。
    """

    def __init__(
        self,
        in_channels: int,
        hidden_dim: int = 32,
        patch_len: int = 4,
        dilations: tuple[int, ...] = (1, 2, 4),
        cond_dim: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        k = max(1, int(patch_len))
        self.hidden_dim = hidden_dim
        self.patch = CausalConv1d(in_channels, hidden_dim, k)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim, eps=1e-6) for _ in dilations])
        self.convs = nn.ModuleList([CausalConv1d(hidden_dim, hidden_dim, k, dilation=int(d)) for d in dilations])
        self.drop = nn.Dropout(dropout)
        if cond_dim is not None:
            self.cond_proj = nn.Linear(cond_dim, hidden_dim * 2)
            nn.init.zeros_(self.cond_proj.weight)
            nn.init.zeros_(self.cond_proj.bias)
        else:
            self.cond_proj = None
        self.out_norm = nn.LayerNorm(hidden_dim, eps=1e-6)

    def forward(self, x: torch.Tensor, cond: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len, n_feat, n_in = x.shape
        z = x.permute(0, 2, 3, 1).reshape(bsz * n_feat, n_in, seq_len)
        h = self.patch(z).transpose(1, 2)  # (B*F, L, D)
        if self.cond_proj is not None and cond is not None:
            scale, shift = self.cond_proj(cond).chunk(2, dim=-1)  # (B, D)
            scale = scale.repeat_interleave(n_feat, dim=0).unsqueeze(1)
            shift = shift.repeat_interleave(n_feat, dim=0).unsqueeze(1)
            h = h * (1.0 + scale) + shift
        for norm, conv in zip(self.norms, self.convs):
            u = F.gelu(norm(h)).transpose(1, 2)
            h = h + self.drop(conv(u).transpose(1, 2))
        h = self.out_norm(h)
        return h.view(bsz, n_feat, seq_len, self.hidden_dim).transpose(1, 2)


# ---------------------------------------------------------------------------
# DiT 主干
# ---------------------------------------------------------------------------


class SinusoidalTimestepEmbedding(nn.Module):
    """标准扩散时间步正弦位置编码 + MLP 映射。"""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim),
        )

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=timesteps.device, dtype=torch.float32) / max(1, half)
        )
        args = timesteps.float().unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class CausalDiTBlock(nn.Module):
    """带 AdaLN-Zero 条件调制的严格因果 DiT 块。"""

    def __init__(self, hidden_dim: int, num_heads: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(approximate="tanh"),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        # AdaLN-Zero 输出 6 组调制参数: shift1, scale1, gate1, shift2, scale2, gate2
        self.ada_ln = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim * 6),
        )
        nn.init.zeros_(self.ada_ln[-1].weight)
        nn.init.zeros_(self.ada_ln[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        causal_mask: torch.Tensor,
    ) -> torch.Tensor:
        # cond: (B, D) -> (B, 1, 6*D)
        mod = self.ada_ln(cond).unsqueeze(1)
        shift1, scale1, gate1, shift2, scale2, gate2 = mod.chunk(6, dim=-1)

        h1 = self.norm1(x) * (1.0 + scale1) + shift1
        attn_out, _ = self.attn(
            h1,
            h1,
            h1,
            attn_mask=causal_mask,
            need_weights=False,
        )
        x = x + torch.tanh(gate1) * attn_out

        h2 = self.norm2(x) * (1.0 + scale2) + shift2
        x = x + torch.tanh(gate2) * self.mlp(h2)
        return x


class CausalDiTDenoiser(nn.Module):
    """基于扩散模型的因果金融信号去噪与信噪比增强网络。

    结构（全部严格因果）：
    1. Causal RevIN：逐步因果窗口归一化，扩散过程在归一化空间进行，输出再因果去归一化；
    2. 跨特征主干：逐点投影 + 因果 Patch 卷积嵌入 -> AdaLN-Zero 因果自注意力 DiT 块；
    3. 通道独立分支：所有特征共享的因果 TCN 时间编码，既为主干提供局部形态摘要，
       又给出逐通道独立的噪声预测，并与主干噪声预测按可学习逐通道权重融合。

    ``predict_noise`` 工作在模型（归一化）空间；``denoise`` / ``compute_denoising_loss``
    接受原始幅度输入并在内部完成因果归一化/去归一化。
    """

    def __init__(self, config: CausalDiTConfig | None = None) -> None:
        super().__init__()
        self.config = config or CausalDiTConfig()
        cfg = self.config

        self.revin: CausalRevIN | None = (
            CausalRevIN(cfg.feature_dim, cfg.revin_window, cfg.revin_eps, cfg.revin_affine)
            if cfg.use_revin
            else None
        )

        self.noisy_proj = nn.Linear(cfg.feature_dim, cfg.hidden_dim)
        self.cond_proj = nn.Linear(cfg.feature_dim, cfg.hidden_dim)
        self.fuse_proj = nn.Linear(cfg.hidden_dim * 2, cfg.hidden_dim)
        self.patch_embed: CausalPatchEmbedding | None = (
            CausalPatchEmbedding(cfg.feature_dim * 2, cfg.hidden_dim, cfg.patch_len) if cfg.patch_len > 1 else None
        )
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.max_seq_len, cfg.hidden_dim) * 0.02)
        self.time_emb = SinusoidalTimestepEmbedding(cfg.hidden_dim)

        if cfg.use_ci_branch:
            self.ci_encoder: ChannelIndependentTemporalEncoder | None = ChannelIndependentTemporalEncoder(
                in_channels=2,
                hidden_dim=cfg.ci_hidden_dim,
                patch_len=max(1, cfg.patch_len),
                dilations=cfg.ci_dilations,
                cond_dim=cfg.hidden_dim,
                dropout=cfg.dropout,
            )
            self.ci_to_trunk: nn.Linear | None = nn.Linear(cfg.ci_hidden_dim, cfg.hidden_dim)
            self.ci_eps_head: nn.Linear | None = nn.Linear(cfg.ci_hidden_dim, 1)
            # 逐通道融合权重 sigmoid(0)=0.5：主干与 CI 预测初始等权
            self.ci_mix_logit: nn.Parameter | None = nn.Parameter(torch.zeros(cfg.feature_dim))
        else:
            self.ci_encoder = None
            self.ci_to_trunk = None
            self.ci_eps_head = None
            self.ci_mix_logit = None

        self.blocks = nn.ModuleList(
            [CausalDiTBlock(cfg.hidden_dim, cfg.num_heads, cfg.dropout) for _ in range(cfg.num_layers)]
        )
        self.out_norm = nn.LayerNorm(cfg.hidden_dim, eps=1e-6)
        self.eps_head = nn.Linear(cfg.hidden_dim, cfg.feature_dim)
        self.uncertainty_head = nn.Sequential(
            nn.Linear(cfg.hidden_dim, cfg.feature_dim),
            nn.Softplus(),
        )

        # 线性余弦调度缓冲区
        betas = self._cosine_beta_schedule(cfg.num_diffusion_steps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))

    @staticmethod
    def _cosine_beta_schedule(steps: int, s: float = 0.008) -> torch.Tensor:
        t = torch.linspace(0, steps, steps + 1, dtype=torch.float64)
        f = torch.cos(((t / steps) + s) / (1 + s) * (math.pi * 0.5)) ** 2
        alphas_cumprod = f / f[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return torch.clamp(betas, 1e-4, 0.999).float()

    @staticmethod
    def _build_causal_mask(seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        mask = torch.full((seq_len, seq_len), float("-inf"), device=device, dtype=dtype)
        return torch.triu(mask, diagonal=1)

    # ------------------------------------------------------------------
    # Causal RevIN 便捷接口
    # ------------------------------------------------------------------

    def normalize_inputs(
        self,
        x: torch.Tensor,
        stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """原始幅度 -> 模型空间（未启用 RevIN 时为恒等映射）。"""
        if self.revin is None:
            return x, None
        return self.revin.normalize(x, stats)

    def denormalize_outputs(
        self,
        y: torch.Tensor,
        stats: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> torch.Tensor:
        """模型空间 -> 原始幅度（因果去归一化）。"""
        if self.revin is None or stats is None:
            return y
        return self.revin.denormalize(y, stats)

    def predict_noise(
        self,
        x_noisy: torch.Tensor,
        x_obs_cond: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """在模型（归一化）空间预测注入噪声 eps_hat 以及逐时间步不确定度 sigma_hat。"""
        bsz, seq_len, _ = x_noisy.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(f"序列长度 {seq_len} 超出 max_seq_len={self.config.max_seq_len}")

        h_noisy = self.noisy_proj(x_noisy)
        h_cond = self.cond_proj(x_obs_cond)
        h = self.fuse_proj(torch.cat([h_noisy, h_cond], dim=-1))
        if self.patch_embed is not None:
            h = h + self.patch_embed(torch.cat([x_noisy, x_obs_cond], dim=-1))

        t_vec = self.time_emb(timesteps)

        ci_h: torch.Tensor | None = None
        if self.ci_encoder is not None and self.ci_to_trunk is not None:
            ci_in = torch.stack([x_noisy, x_obs_cond], dim=-1)  # (B, L, F, 2)
            ci_h = self.ci_encoder(ci_in, cond=t_vec)  # (B, L, F, D_ci)
            h = h + self.ci_to_trunk(ci_h.mean(dim=2))

        h = h + self.pos_emb[:, :seq_len, :]
        causal_mask = self._build_causal_mask(seq_len, x_noisy.device, h.dtype)

        for blk in self.blocks:
            h = blk(h, t_vec, causal_mask)

        h = self.out_norm(h)
        eps_hat = self.eps_head(h)
        if ci_h is not None and self.ci_eps_head is not None and self.ci_mix_logit is not None:
            eps_ci = self.ci_eps_head(ci_h).squeeze(-1)  # (B, L, F)
            mix = torch.sigmoid(self.ci_mix_logit)
            eps_hat = (1.0 - mix) * eps_hat + mix * eps_ci
        return eps_hat, self.uncertainty_head(h) + 1e-4

    def compute_denoising_loss(
        self,
        x_clean: torch.Tensor,
        x_obs_cond: torch.Tensor,
        spectral_weight: float = 0.15,
    ) -> torch.Tensor:
        """训练阶段损失：时域噪声重构 MSE + Diffusion-TS 风格频域幅度谱对齐。

        启用 RevIN 时，clean 目标与观测条件均使用**观测序列**的因果统计量归一化
        （推理时只能拿到观测），扩散在归一化空间中进行。
        """
        x_obs_n, stats = self.normalize_inputs(x_obs_cond)
        x_clean_n, _ = self.normalize_inputs(x_clean, stats)

        bsz = x_clean_n.shape[0]
        device = x_clean_n.device
        t = torch.randint(0, self.config.num_diffusion_steps, (bsz,), device=device)
        noise = torch.randn_like(x_clean_n)

        s_alpha = self.sqrt_alphas_cumprod[t].view(bsz, 1, 1)
        s_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(bsz, 1, 1)
        x_noisy = s_alpha * x_clean_n + s_one_minus * noise

        eps_hat, unc_hat = self.predict_noise(x_noisy, x_obs_n, t)
        mse_loss = F.mse_loss(eps_hat, noise)

        # Tweedie 一步估计 clean 序列，附加窗口内 FFT 幅度谱一致性损失与异方差不确定度校准
        # （仅训练损失使用目标序列，推理路径不涉及）
        x0_hat = (x_noisy - s_one_minus * eps_hat) / torch.clamp(s_alpha, min=1e-4)
        fft_pred = torch.abs(torch.fft.rfft(x0_hat, dim=1))
        fft_true = torch.abs(torch.fft.rfft(x_clean_n, dim=1))
        spec_loss = F.l1_loss(fft_pred, fft_true)

        residual_sq = (x0_hat.detach() - x_clean_n).pow(2)
        var = torch.clamp(unc_hat.pow(2), min=1e-6)
        nll_loss = 0.5 * torch.mean(residual_sq / var + torch.log(var))
        return mse_loss + spectral_weight * spec_loss + 0.05 * nll_loss

    @torch.no_grad()
    def denoise(
        self,
        x_obs: torch.Tensor,
        deterministic: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """对严格因果窗口执行 Causal RevIN + SDEdit + DDIM 少步去噪滤波。

        返回（均为原始幅度空间）:
            denoised: 去噪后的多尺度信号 (B, L, F)
            uncertainty: 逐位置不确定度估计 (B, L, F)
            snr_gain_db: 估计的平滑后残差比增益指标 (B,)
        """
        x_in, stats = self.normalize_inputs(x_obs)

        bsz = x_in.shape[0]
        device = x_in.device
        start_step = min(self.config.sdedit_start_step, self.config.num_diffusion_steps - 1)
        steps = torch.linspace(
            start_step,
            0,
            self.config.ddim_infer_steps,
            device=device,
            dtype=torch.long,
        )

        # 确定性模式不引入随机抖动，保证同输入完全可复现与未来扰动不变性
        t0 = torch.full((bsz,), int(steps[0].item()), device=device, dtype=torch.long)
        s_alpha0 = self.sqrt_alphas_cumprod[t0].view(bsz, 1, 1)
        s_one_minus0 = self.sqrt_one_minus_alphas_cumprod[t0].view(bsz, 1, 1)
        init_noise = torch.zeros_like(x_in) if deterministic else torch.randn_like(x_in)
        x_cur = s_alpha0 * x_in + s_one_minus0 * init_noise

        last_unc = torch.ones_like(x_in) * 1e-2
        for idx, step_tensor in enumerate(steps):
            t_cur = torch.full((bsz,), int(step_tensor.item()), device=device, dtype=torch.long)
            eps_hat, unc = self.predict_noise(x_cur, x_in, t_cur)
            last_unc = unc

            alpha_bar_t = self.alphas_cumprod[t_cur].view(bsz, 1, 1)
            x0_pred = (x_cur - torch.sqrt(1.0 - alpha_bar_t) * eps_hat) / torch.sqrt(
                torch.clamp(alpha_bar_t, min=1e-5)
            )
            if idx == len(steps) - 1:
                x_cur = x0_pred
            else:
                next_step = int(steps[idx + 1].item())
                t_next = torch.full((bsz,), next_step, device=device, dtype=torch.long)
                alpha_bar_next = self.alphas_cumprod[t_next].view(bsz, 1, 1)
                x_cur = (
                    torch.sqrt(alpha_bar_next) * x0_pred
                    + torch.sqrt(1.0 - alpha_bar_next) * eps_hat
                )

        # 因果去归一化：恢复原始幅度，避免信号被压缩进下游策略死区
        if self.revin is not None and stats is not None:
            x_out = self.revin.denormalize(x_cur, stats)
            unc_out = self.revin.denormalize_scale(last_unc, stats)
        else:
            x_out = x_cur
            unc_out = last_unc

        # 估计信噪比改善代理（高能量保留 / 残差收敛比），在原始幅度空间计算
        sig_power = torch.mean(x_out * x_out, dim=(1, 2)) + 1e-6
        noise_power = torch.mean((x_obs - x_out) ** 2, dim=(1, 2)) + 1e-6
        snr_db = 10.0 * torch.log10(sig_power / noise_power)
        return x_out, unc_out, snr_db

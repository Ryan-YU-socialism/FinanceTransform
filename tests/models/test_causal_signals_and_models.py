"""多尺度因果信号处理、Causal DiT 与 Looped Transformer 防偷看与梯度流测试。"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from financetransform.models.causal_dit import (
    CausalConv1d,
    CausalDiTConfig,
    CausalDiTDenoiser,
    CausalPatchEmbedding,
    CausalRevIN,
    ChannelIndependentTemporalEncoder,
    causal_rolling_moments,
)
from financetransform.models.looped_transformer import (
    LoopedTransformerConfig,
    MarketGuidedFeatureGate,
    StrategyLoopedTransformer,
)
from financetransform.signals.causal_spectral import (
    CausalSignalConfig,
    CausalSignalProcessor,
)


def test_causal_signal_future_mutation_invariance() -> None:
    rng = np.random.default_rng(7)
    n = 120
    cutoff = 80
    returns = rng.normal(0.0005, 0.015, size=n)
    close_a = 100.0 * np.exp(np.cumsum(returns))
    vol_a = rng.uniform(1000.0, 5000.0, size=n)

    close_b = close_a.copy()
    vol_b = vol_a.copy()
    close_b[cutoff:] *= 3.5
    vol_b[cutoff:] *= 50.0

    proc = CausalSignalProcessor(
        CausalSignalConfig(short_window=6, medium_window=16, long_window=32, fft_window=16)
    )
    feat_a = proc.transform(close_a, vol_a)
    feat_b = proc.transform(close_b, vol_b)

    assert feat_a.shape == (n, proc.num_features)
    np.testing.assert_allclose(feat_a[:cutoff], feat_b[:cutoff], rtol=0.0, atol=0.0)


def test_causal_dit_no_future_leakage_and_gradient_zero() -> None:
    torch.manual_seed(42)
    cfg = CausalDiTConfig(
        feature_dim=24,
        hidden_dim=64,
        num_heads=4,
        num_layers=2,
        num_diffusion_steps=10,
        ddim_infer_steps=3,
        sdedit_start_step=4,
        max_seq_len=64,
    )
    dit = CausalDiTDenoiser(cfg).eval()

    x_a = torch.randn(2, 40, 24)
    x_b = x_a.clone()
    x_b[:, 25:, :] += 50.0

    den_a, unc_a, _ = dit.denoise(x_a, deterministic=True)
    den_b, unc_b, _ = dit.denoise(x_b, deterministic=True)
    torch.testing.assert_close(den_a[:, :25, :], den_b[:, :25, :], rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(unc_a[:, :25, :], unc_b[:, :25, :], rtol=1e-5, atol=1e-6)

    # 梯度检查：t >= 25 的输入扰动对 t < 25 噪声预测的梯度必须严格为 0
    x_req = x_a.clone().detach().requires_grad_(True)
    t_step = torch.tensor([2, 2], dtype=torch.long)
    eps_hat, _ = dit.predict_noise(x_req, x_req, t_step)
    eps_hat[:, :25, :].sum().backward()
    assert x_req.grad is not None
    assert torch.max(torch.abs(x_req.grad[:, 25:, :])).item() == 0.0

    # 不确定度头监督检查：compute_denoising_loss 应对 uncertainty_head 产生有效梯度
    dit.train()
    dit.zero_grad()
    loss = dit.compute_denoising_loss(x_a, x_a)
    loss.backward()
    unc_grads = [p.grad.abs().sum().item() for p in dit.uncertainty_head.parameters() if p.grad is not None]
    assert sum(unc_grads) > 0.0


def test_looped_transformer_strategy_cross_attention_and_gradients() -> None:
    torch.manual_seed(11)
    cfg = LoopedTransformerConfig(
        market_dim=24,
        strategy_signal_dim=4,
        portfolio_dim=8,
        strategy_token_dim=64,
        hidden_dim=64,
        num_heads=4,
        num_layers_per_loop=2,
        num_loops=3,
        grad_last_k_loops=2,
        max_seq_len=64,
    )
    model = StrategyLoopedTransformer(cfg)
    # 模拟门控已开启一部分，验证梯度能够从输出回传到策略记忆 S_mem
    for layer in model.layers:
        torch.nn.init.constant_(layer.cross_strategy.attn_gate, 0.25)

    bsz, seq_len, mem_len = 2, 32, 12
    denoised = torch.randn(bsz, seq_len, 24)
    raw = torch.randn(bsz, seq_len, 24)
    strat_sig = torch.randn(bsz, seq_len, 4)
    port_state = torch.randn(bsz, 8)
    strat_mem = torch.randn(bsz, mem_len, 64, requires_grad=True)
    strat_global = torch.randn(bsz, 64, requires_grad=True)
    role_tags = torch.tensor([[3, 5, 5, 4, 4, 4, 8, 8, 6, 7, 1, 0], [3, 5, 4, 4, 8, 6, 7, 0, 0, 0, 0, 0]])

    out = model(denoised, raw, strat_sig, port_state, strat_mem, strat_global, strategy_role_tags=role_tags)
    assert out["pred_return"].shape == (bsz,)
    assert out["action_mean"].shape == (bsz,)
    assert out["value"].shape == (bsz,)
    assert out["loop_preds"].shape == (bsz, 3)
    assert out["rule_activations"].shape == (bsz, 3)
    assert out["rule_token_attention"].shape == (bsz, mem_len)
    assert torch.all((out["rule_activations"] > 0.0) & (out["rule_activations"] < 1.0))

    loss = out["pred_return"].pow(2).sum() + out["action_mean"].pow(2).sum() + out["value"].pow(2).sum()
    loss.backward()
    assert strat_mem.grad is not None and strat_mem.grad.abs().sum().item() > 0.0
    assert strat_global.grad is not None and strat_global.grad.abs().sum().item() > 0.0
    # 新增 PatchTST / MASTER 组件在默认配置下同样获得有效梯度
    assert out["feature_gates"].shape == (bsz, 24)
    assert out["feature_gates_seq"].shape == (bsz, seq_len, 24)
    for mod in (model.feature_gate, model.market_patch, model.ci_encoder, model.ci_to_hidden):
        grads = [p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None]
        assert grads and sum(grads) > 0.0


# ===========================================================================
# PatchTST: Causal RevIN / 因果 Patch / 通道独立分支
# ===========================================================================

CUT = 25


def _perturb_zero_inits(module: torch.nn.Module, std: float = 0.05) -> None:
    """把零初始化参数（AdaLN-Zero、门控输出层、RevIN 偏置等）随机化，确保所有路径都被真正测试。"""
    with torch.no_grad():
        for p in module.parameters():
            if torch.count_nonzero(p) == 0:
                p.normal_(0.0, std)


@pytest.mark.parametrize("window", [1, 5, 0])
def test_causal_rolling_moments_matches_naive_window_and_is_causal(window: int) -> None:
    torch.manual_seed(0)
    seq_len = 30
    x = torch.randn(2, seq_len, 3, dtype=torch.float64)
    mean, std = causal_rolling_moments(x, window, eps=1e-8)
    for t in range(seq_len):
        lo = 0 if window <= 0 else max(0, t - window + 1)
        seg = x[:, lo : t + 1, :]
        torch.testing.assert_close(mean[:, t], seg.mean(dim=1))
        torch.testing.assert_close(std[:, t], torch.sqrt(seg.var(dim=1, unbiased=False) + 1e-8))

    for delta in (50.0, 1e-5):
        xb = x.clone()
        xb[:, 18:] += delta
        mb, sb = causal_rolling_moments(xb, window, eps=1e-8)
        assert torch.equal(mean[:, :18], mb[:, :18])
        assert torch.equal(std[:, :18], sb[:, :18])

    xr = x.clone().requires_grad_(True)
    m_r, s_r = causal_rolling_moments(xr, window, eps=1e-8)
    (m_r[:, :18].sum() + s_r[:, :18].sum()).backward()
    assert xr.grad is not None
    assert torch.max(torch.abs(xr.grad[:, 18:])).item() == 0.0


def test_causal_revin_roundtrip_amplitude_and_no_future_leakage() -> None:
    torch.manual_seed(1)
    revin = CausalRevIN(6, window=8, eps=1e-8, affine=True)
    with torch.no_grad():
        revin.affine_weight.uniform_(0.5, 1.5)
        revin.affine_bias.normal_(0.0, 0.3)
    scales = torch.tensor([1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0])
    offsets = torch.tensor([0.0, 5.0, -3.0, 100.0, 0.0, 1.0])
    x = torch.randn(3, 40, 6) * scales + offsets

    xn, stats = revin.normalize(x)
    torch.testing.assert_close(revin.denormalize(xn, stats), x, rtol=1e-4, atol=1e-6)

    # 小幅度通道（如 1e-3 量级收益）归一化后不被压缩：全窗口区间内 z 分数标准差 ~O(1)
    z = (xn - revin.affine_bias) / revin.affine_weight
    z_std = z[:, 8:].detach().std(dim=(0, 1))
    assert torch.all(z_std > 0.5) and torch.all(z_std < 2.0)

    # 因果：未来扰动不改变过去的统计量与归一化值（逐位相同）
    for delta in (50.0, 1e-5):
        xb = x.clone()
        xb[:, CUT:] += delta
        xnb, stats_b = revin.normalize(xb)
        assert torch.equal(stats[0][:, :CUT], stats_b[0][:, :CUT])
        assert torch.equal(stats[1][:, :CUT], stats_b[1][:, :CUT])
        assert torch.equal(xn[:, :CUT], xnb[:, :CUT])
        assert not torch.equal(xn[:, CUT:], xnb[:, CUT:])


def test_causal_patch_conv_and_ci_encoder_receptive_field_and_causality() -> None:
    torch.manual_seed(2)
    patch = CausalPatchEmbedding(5, 16, patch_len=4).eval()
    x = torch.randn(2, 20, 5)
    xp = x.clone()
    xp[:, 10] += 1.0
    diff = (patch(xp) - patch(x)).abs().amax(dim=(0, 2))
    # 位置 10 的扰动只影响以其为左侧历史的 [10, 13] 四个 Patch token
    assert torch.all(diff[:10] == 0.0)
    assert torch.all(diff[10:14] > 0.0)
    assert torch.all(diff[14:] == 0.0)

    conv = CausalConv1d(3, 4, kernel_size=3, dilation=2)
    assert conv(torch.randn(1, 3, 17)).shape == (1, 4, 17)

    ci = ChannelIndependentTemporalEncoder(2, hidden_dim=8, patch_len=4, dilations=(1, 2), cond_dim=6).eval()
    _perturb_zero_inits(ci)
    xc = torch.randn(2, 30, 5, 2)
    cond = torch.randn(2, 6)
    h = ci(xc, cond)
    assert h.shape == (2, 30, 5, 8)

    # 通道独立：只扰动通道 1，其余通道表示逐位不变
    xc_ch = xc.clone()
    xc_ch[:, :, 1, :] += 3.0
    h_ch = ci(xc_ch, cond)
    keep = [0, 2, 3, 4]
    assert torch.equal(h[:, :, keep], h_ch[:, :, keep])
    assert not torch.equal(h[:, :, 1], h_ch[:, :, 1])

    # 严格因果：未来扰动（大/小）不影响过去，且未来位置梯度严格为 0
    for delta in (50.0, 1e-5):
        xf = xc.clone()
        xf[:, CUT - 5 :] += delta
        assert torch.equal(h[:, : CUT - 5], ci(xf, cond)[:, : CUT - 5])
    xr = xc.clone().requires_grad_(True)
    ci(xr, cond)[:, : CUT - 5].sum().backward()
    assert xr.grad is not None
    assert torch.max(torch.abs(xr.grad[:, CUT - 5 :])).item() == 0.0
    assert xr.grad[:, : CUT - 5].abs().sum().item() > 0.0


def _small_dit_cfg(**overrides: object) -> CausalDiTConfig:
    base: dict[str, object] = dict(
        feature_dim=24,
        hidden_dim=64,
        num_heads=4,
        num_layers=2,
        num_diffusion_steps=10,
        ddim_infer_steps=3,
        sdedit_start_step=4,
        max_seq_len=64,
        revin_window=16,
    )
    base.update(overrides)
    return CausalDiTConfig(**base)  # type: ignore[arg-type]


def test_causal_dit_config_defaults_and_legacy_mode() -> None:
    cfg = CausalDiTConfig()
    assert cfg.use_revin and cfg.revin_window == 32 and cfg.patch_len == 4 and cfg.use_ci_branch

    dit = CausalDiTDenoiser(_small_dit_cfg())
    assert isinstance(dit.revin, CausalRevIN)
    assert dit.patch_embed is not None and dit.ci_encoder is not None

    legacy = CausalDiTDenoiser(_small_dit_cfg(use_revin=False, patch_len=1, use_ci_branch=False)).eval()
    assert legacy.revin is None and legacy.patch_embed is None and legacy.ci_encoder is None
    den, unc, snr = legacy.denoise(torch.randn(1, 20, 24))
    assert den.shape == (1, 20, 24) and unc.shape == (1, 20, 24) and snr.shape == (1,)


@pytest.mark.parametrize("delta", [50.0, 1e-5])
def test_causal_dit_revin_patch_ci_bitwise_future_invariance(delta: float) -> None:
    torch.manual_seed(3)
    dit = CausalDiTDenoiser(_small_dit_cfg()).eval()
    _perturb_zero_inits(dit)

    x_a = torch.randn(2, 40, 24)
    x_b = x_a.clone()
    x_b[:, CUT:] += delta
    den_a, unc_a, _ = dit.denoise(x_a, deterministic=True)
    den_b, unc_b, _ = dit.denoise(x_b, deterministic=True)
    assert torch.equal(den_a[:, :CUT], den_b[:, :CUT])
    assert torch.equal(unc_a[:, :CUT], unc_b[:, :CUT])
    assert not torch.equal(den_a[:, CUT:], den_b[:, CUT:])


def test_causal_dit_full_revin_path_zero_future_gradient_and_branch_training() -> None:
    torch.manual_seed(4)
    dit = CausalDiTDenoiser(_small_dit_cfg()).eval()
    _perturb_zero_inits(dit)

    x = torch.randn(2, 40, 24, requires_grad=True)
    xn, stats = dit.normalize_inputs(x)
    noise = torch.randn(2, 40, 24)
    x_noisy = 0.9 * xn + 0.1 * noise
    eps_hat, unc_hat = dit.predict_noise(x_noisy, xn, torch.tensor([3, 3]))
    out = dit.denormalize_outputs(eps_hat, stats) + unc_hat
    out[:, :CUT].sum().backward()
    assert x.grad is not None
    assert torch.max(torch.abs(x.grad[:, CUT:])).item() == 0.0
    assert x.grad[:, :CUT].abs().sum().item() > 0.0

    # 训练损失对 RevIN 仿射、因果 Patch 与 CI 分支均产生有效梯度
    dit.train()
    dit.zero_grad()
    x_obs = x.detach()
    loss = dit.compute_denoising_loss(0.5 * x_obs, x_obs)
    loss.backward()
    assert torch.isfinite(loss)
    for mod in (dit.revin, dit.patch_embed, dit.ci_encoder, dit.ci_eps_head, dit.ci_to_trunk):
        grads = [p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None]
        assert grads and sum(grads) > 0.0
    assert dit.ci_mix_logit is not None and dit.ci_mix_logit.grad is not None
    assert dit.ci_mix_logit.grad.abs().sum().item() > 0.0


@pytest.mark.parametrize(("scale", "shift"), [(100.0, 5.0), (0.05, -2.0)])
def test_causal_dit_revin_preserves_signal_amplitude(scale: float, shift: float) -> None:
    """Causal RevIN 使去噪器对输入仿射变换等变：输出幅度随输入同比例缩放，不会被压进死区。"""
    torch.manual_seed(5)
    dit = CausalDiTDenoiser(_small_dit_cfg()).eval()
    _perturb_zero_inits(dit)

    x = torch.randn(2, 40, 24)
    den, unc, _ = dit.denoise(x)
    den_s, unc_s, _ = dit.denoise(x * scale + shift)
    torch.testing.assert_close(den_s, den * scale + shift, rtol=2e-3, atol=2e-3 * scale)
    torch.testing.assert_close(unc_s[:, 1:], unc[:, 1:] * scale, rtol=2e-3, atol=2e-3 * scale)

    ratio_ref = (den.std() / x.std()).item()
    ratio_scaled = (den_s.std() / (x * scale).std()).item()
    assert math.isclose(ratio_ref, ratio_scaled, rel_tol=1e-2)


# ===========================================================================
# MASTER: 市场引导特征门控 + Looped Transformer 严格因果与 RL 稳定性
# ===========================================================================


def test_market_guided_feature_gate_identity_init_regime_adaptive_and_causal() -> None:
    torch.manual_seed(6)
    n_mkt = 10
    gate = MarketGuidedFeatureGate(n_mkt, portfolio_dim=4, hidden_dim=32, context_window=8).eval()
    den = torch.randn(2, 30, n_mkt)
    raw = den + 0.3 * torch.randn(2, 30, n_mkt)
    port = torch.randn(2, 4)

    g0 = gate(den, raw, port)
    assert g0.shape == (2, 30, n_mkt)
    torch.testing.assert_close(g0, torch.ones_like(g0))  # 零初始化 => 恒等门控

    torch.nn.init.normal_(gate.gate_out.weight, std=0.5)
    g = gate(den, raw, port)
    assert torch.all(g > 0.0)
    torch.testing.assert_close(g.sum(dim=-1), torch.full((2, 30), float(n_mkt)))

    # Regime 自适应：低波上涨 (bull) 与高波下跌 (bear) 产生不同的特征重加权
    t_axis = torch.linspace(0.0, 1.0, 30).view(1, 30, 1)
    bull = (2.0 * t_axis).expand(1, 30, n_mkt) + 0.05 * torch.randn(1, 30, n_mkt)
    bear = (-2.0 * t_axis).expand(1, 30, n_mkt) + 0.8 * torch.randn(1, 30, n_mkt)
    g_bull = gate(bull, bull + 0.01 * torch.randn_like(bull), port[:1])
    g_bear = gate(bear, bear + 0.5 * torch.randn_like(bear), port[:1])
    assert (g_bull[:, -1] - g_bear[:, -1]).abs().max().item() > 1e-3
    # 持仓状态同样调制门控
    g_port = gate(den, raw, port + 2.0)
    assert not torch.allclose(g_port, g)

    # 严格因果：未来大幅扰动不改变过去门控（逐位相同），未来梯度严格为 0
    den_b = den.clone()
    raw_b = raw.clone()
    den_b[:, 18:] -= 30.0
    raw_b[:, 18:] *= 7.0
    g_b = gate(den_b, raw_b, port)
    assert torch.equal(g[:, :18], g_b[:, :18])
    assert not torch.equal(g[:, 18:], g_b[:, 18:])

    den_r = den.clone().requires_grad_(True)
    raw_r = raw.clone().requires_grad_(True)
    gate(den_r, raw_r, port)[:, :18].pow(2).sum().backward()
    assert den_r.grad is not None and raw_r.grad is not None
    assert torch.max(torch.abs(den_r.grad[:, 18:])).item() == 0.0
    assert torch.max(torch.abs(raw_r.grad[:, 18:])).item() == 0.0
    assert den_r.grad[:, :18].abs().sum().item() > 0.0


def _small_looped_cfg(**overrides: object) -> LoopedTransformerConfig:
    base: dict[str, object] = dict(
        market_dim=24,
        strategy_signal_dim=4,
        portfolio_dim=8,
        strategy_token_dim=64,
        hidden_dim=64,
        num_heads=4,
        num_layers_per_loop=2,
        num_loops=3,
        grad_last_k_loops=2,
        max_seq_len=64,
    )
    base.update(overrides)
    return LoopedTransformerConfig(**base)  # type: ignore[arg-type]


def _looped_inputs(seed: int, bsz: int = 2, seq_len: int = 32, mem_len: int = 12) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    raw = torch.randn(bsz, seq_len, 24, generator=g)
    den = raw + 0.2 * torch.randn(bsz, seq_len, 24, generator=g)
    sig = torch.randn(bsz, seq_len, 4, generator=g)
    port = torch.randn(bsz, 8, generator=g)
    mem = torch.randn(bsz, mem_len, 64, generator=g)
    glob = torch.randn(bsz, 64, generator=g)
    return [den, raw, sig, port, mem, glob]


_EXPECTED_KEYS = {
    "pred_return",
    "pred_std",
    "action_mean",
    "action_std",
    "value",
    "latent",
    "loop_preds",
    "rule_activations",
    "rule_token_attention",
    "feature_gates",
    "feature_gates_seq",
}


def test_looped_transformer_rl_log_std_init_clamp_and_outputs() -> None:
    default_cfg = LoopedTransformerConfig()
    assert default_cfg.actor_log_std_init == -1.6
    assert (default_cfg.actor_log_std_min, default_cfg.actor_log_std_max) == (-4.0, -0.5)
    assert default_cfg.use_feature_gate and default_cfg.patch_len == 4 and default_cfg.use_ci_branch

    torch.manual_seed(7)
    model = StrategyLoopedTransformer(_small_looped_cfg()).eval()
    assert math.isclose(model.actor_log_std.item(), -1.6, abs_tol=1e-6)
    inputs = _looped_inputs(0)
    out = model(*inputs)
    assert set(out.keys()) == _EXPECTED_KEYS
    torch.testing.assert_close(out["action_std"], torch.full((2,), math.exp(-1.6)))
    assert abs(out["action_std"][0].item() - 0.2019) < 1e-3
    assert out["feature_gates"].shape == (2, 24)
    assert out["feature_gates_seq"].shape == (2, 32, 24)
    torch.testing.assert_close(out["feature_gates"], torch.ones(2, 24))

    with torch.no_grad():
        model.actor_log_std.fill_(1.0)
    torch.testing.assert_close(model(*inputs)["action_std"], torch.full((2,), math.exp(-0.5)))
    with torch.no_grad():
        model.actor_log_std.fill_(-9.0)
    torch.testing.assert_close(model(*inputs)["action_std"], torch.full((2,), math.exp(-4.0)))

    with pytest.raises(ValueError):
        StrategyLoopedTransformer(_small_looped_cfg(actor_log_std_init=0.0))

    legacy = StrategyLoopedTransformer(
        _small_looped_cfg(use_feature_gate=False, patch_len=1, use_ci_branch=False)
    ).eval()
    assert legacy.feature_gate is None and legacy.market_patch is None and legacy.ci_encoder is None
    out_legacy = legacy(*inputs)
    assert set(out_legacy.keys()) == _EXPECTED_KEYS
    torch.testing.assert_close(out_legacy["feature_gates"], torch.ones(2, 24))


def _capture_last_layer_hidden(model: StrategyLoopedTransformer) -> tuple[list[torch.Tensor], object]:
    captured: list[torch.Tensor] = []

    def _hook(_m: torch.nn.Module, _i: object, o: tuple[torch.Tensor, ...]) -> None:
        captured.append(o[0])

    handle = model.layers[-1].register_forward_hook(_hook)
    return captured, handle


@pytest.mark.parametrize("delta", [50.0, 1e-5])
def test_looped_transformer_hidden_states_strictly_causal(delta: float) -> None:
    torch.manual_seed(8)
    model = StrategyLoopedTransformer(_small_looped_cfg()).eval()
    _perturb_zero_inits(model)
    captured, handle = _capture_last_layer_hidden(model)
    try:
        den, raw, sig, port, mem, glob = _looped_inputs(1)
        out_a = model(den, raw, sig, port, mem, glob)
        h_a = captured[-1]

        den_b, raw_b, sig_b = den.clone(), raw.clone(), sig.clone()
        den_b[:, CUT:] += delta
        raw_b[:, CUT:] -= delta
        sig_b[:, CUT:] += delta
        out_b = model(den_b, raw_b, sig_b, port, mem, glob)
        h_b = captured[-1]

        # X[0..t] 变异不变性：t < CUT 的最终循环隐状态与特征门控逐位相同
        assert torch.equal(h_a[:, :CUT], h_b[:, :CUT])
        assert torch.equal(out_a["feature_gates_seq"][:, :CUT], out_b["feature_gates_seq"][:, :CUT])
        assert not torch.equal(h_a[:, CUT:], h_b[:, CUT:])

        # 截断等价：仅输入前缀 X[0..CUT-1] 得到的决策输出 == 全序列在 CUT-1 处的隐状态读出
        out_prefix = model(den[:, :CUT], raw[:, :CUT], sig[:, :CUT], port, mem, glob)
        repr_full = model.final_norm(h_a[:, CUT - 1, :])
        torch.testing.assert_close(out_prefix["latent"], repr_full, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(
            out_prefix["pred_return"], model.pred_head(repr_full)[:, 0], rtol=1e-5, atol=1e-5
        )
        torch.testing.assert_close(
            out_prefix["feature_gates"], out_a["feature_gates_seq"][:, CUT - 1], rtol=1e-5, atol=1e-5
        )
    finally:
        handle.remove()


def test_looped_transformer_zero_future_gradient() -> None:
    torch.manual_seed(9)
    model = StrategyLoopedTransformer(_small_looped_cfg()).eval()
    _perturb_zero_inits(model)
    captured, handle = _capture_last_layer_hidden(model)
    try:
        den, raw, sig, port, mem, glob = _looped_inputs(2)
        den.requires_grad_(True)
        raw.requires_grad_(True)
        sig.requires_grad_(True)
        out = model(den, raw, sig, port, mem, glob)
        (captured[-1][:, :CUT].sum() + out["feature_gates_seq"][:, :CUT].pow(2).sum()).backward()
        for tns in (den, raw, sig):
            assert tns.grad is not None
            assert torch.max(torch.abs(tns.grad[:, CUT:])).item() == 0.0
            assert tns.grad[:, :CUT].abs().sum().item() > 0.0
    finally:
        handle.remove()


def test_v3_mechanisms_gradient_flow_and_action_bounds() -> None:
    """验证 V3 新增模块 (DLinear分解/iTransformer+TimeXer跨变量/差分注意力/非对称动作区间) 的因果性与梯度流。"""
    torch.manual_seed(10)
    cfg = _small_looped_cfg(
        use_multiscale_decomp=True,
        use_inverted_variate=True,
        use_diff_attention=True,
        action_bounds=(0.0, 0.95),
    )
    model = StrategyLoopedTransformer(cfg).eval()
    _perturb_zero_inits(model)

    den, raw, sig, port, mem, glob = _looped_inputs(3)
    out = model(den, raw, sig, port, mem, glob)
    assert torch.all((out["action_mean"] > 0.0) & (out["action_mean"] < 0.95))

    # 严格因果与梯度流检查
    den.requires_grad_(True)
    raw.requires_grad_(True)
    sig.requires_grad_(True)
    captured, handle = _capture_last_layer_hidden(model)
    try:
        out2 = model(den, raw, sig, port, mem, glob)
        loss = (
            captured[-1][:, :CUT].sum()
            + out2["feature_gates_seq"][:, :CUT].pow(2).sum()
        )
        loss.backward()
        for tns in (den, raw, sig):
            assert tns.grad is not None
            assert torch.max(torch.abs(tns.grad[:, CUT:])).item() == 0.0
            assert tns.grad[:, :CUT].abs().sum().item() > 0.0
        for mod in (model.multiscale_decomp, model.inverted_variate):
            assert mod is not None
            grads = [p.grad.abs().sum().item() for p in mod.parameters() if p.grad is not None]
            assert grads and sum(grads) > 0.0
    finally:
        handle.remove()


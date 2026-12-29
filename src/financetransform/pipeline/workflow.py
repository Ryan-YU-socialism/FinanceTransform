"""端到端工作流编排：
1. 给定与形式化验证策略 (AI4MATH DSL -> Z3 / 因果证明 / Shield / StrategyEncoder)
2. 严格按时间切分训练 Causal DiT 因果去噪器（提高信号信噪比 + 不确定度校准）
3. 在防偷看虚拟盘 RL 环境 (CausalTradingEnv) 中联合训练注入策略的 Looped Transformer
   - 先拉取 <= t 历史数据 -> DiT 去噪 -> 模型预测未来收益与目标仓位
   - 护盾与风控统一可行域硬投影 -> 封存预测 -> 推进环境到 t+1 撮合 -> 对比预测与真实收益计算 RL Reward 与预测损失
4. 样本外 Walk-Forward 评估 + NautilusTrader/Paper 完整成交闭环运行器
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from financetransform.causal import CausalMarketView
from financetransform.causal.barrier import validate_bar
from financetransform.domain import (
    ExecutionEvent,
    Order,
    OrderSide,
    OrderStatus,
    OrderType,
    PointInTimeBar,
    PortfolioSnapshot,
    RiskState,
)
from financetransform.execution import ExecutionAdapter, SimulatedExecutionAdapter
from financetransform.models.causal_dit import CausalDiTConfig, CausalDiTDenoiser
from financetransform.models.looped_transformer import (
    LoopedTransformerConfig,
    StrategyLoopedTransformer,
)
from financetransform.pipeline.strategies import (
    BasePythonStrategy,
    CallablePythonStrategy,
    StrategyInput,
    resolve_strategy_input,
)
from financetransform.portfolio import PortfolioLedger, RiskLimits, RiskManager
from financetransform.rl.trading_env import CausalTradingEnv
from financetransform.signals.causal_spectral import FEATURE_NAMES, CausalSignalConfig, CausalSignalProcessor
from financetransform.simulation import MatchingConfig
from financetransform.strategy.ast_ir import StrategySpec
from financetransform.strategy.compiler import (
    CompiledStrategy,
    StrategySignals,
    causal_rolling_autocorr,
    compile_strategy,
)
from financetransform.strategy.encoder import StrategyEncoder, StrategyEncoderConfig
from financetransform.strategy.grammar import parse_strategy
from financetransform.strategy.shield import ShieldContext, StrategyShield
from financetransform.strategy.verifier import (
    CAUSALITY_THEOREM,
    CausalityError,
    CausalityProof,
    HardLimits,
    InvariantReport,
    ProofStep,
    verify_invariants_z3,
)

PRED_RETURN_CLIP = 0.5


@dataclass(frozen=True, slots=True)
class PipelineConfig:
    """端到端训练与验证超参数配置。"""

    window_size: int = 32
    initial_cash: float = 100_000.0
    hidden_dim: int = 96
    num_heads: int = 4
    dit_layers: int = 2
    dit_steps: int = 12
    dit_infer_steps: int = 3
    dit_epochs: int = 8
    dit_batch_size: int = 16
    dit_lr: float = 1e-3
    looped_layers: int = 2
    num_loops: int = 4
    grad_last_k_loops: int = 2
    # --- V3 架构与消融开关 ---
    use_dit_denoiser: bool = True
    use_feature_gate: bool = True
    use_ci_branch: bool = True
    use_multiscale_decomp: bool = True
    use_inverted_variate: bool = True
    use_diff_attention: bool = True
    use_strategy_cross_attn: bool = True
    align_action_bounds: bool = True
    # --- V3 因果金融监督校准 + PPO 微调 ---
    supervised_epochs: int = 8
    supervised_lr: float = 8e-4
    sharpe_loss_weight: float = 0.25
    direction_loss_weight: float = 0.25
    use_rl_finetune: bool = True
    rl_episodes: int = 4
    rl_episode_bars: int | None = None
    rl_lr: float = 5e-4
    ppo_clip: float = 0.2
    ppo_epochs: int = 3
    ppo_batch_size: int = 128
    gamma: float = 0.99
    gae_lambda: float = 0.95
    turnover_penalty: float = 0.0012
    action_deadband: float = 0.04
    execution_inertia: float = 0.0
    target_volatility: float | None = None
    min_confidence_ratio: float = 0.0
    pred_loss_weight: float = 2.0
    value_loss_weight: float = 0.5
    entropy_coef: float = 0.01
    strategy_prior_weight: float = 0.25
    annualization_periods: float | None = None
    seed: int = 42
    device: str | None = None

    @classmethod
    def pruned_best(cls, **overrides: Any) -> "PipelineConfig":
        """返回经多市场消融实验验证的精简最强配置 (P2 UltraLite)。

        省略 CausalDiT、DiffAttention、多层 StrategyCrossAttn、多轮循环与高方差 PPO RL，
        保留 MASTER 特征门控 + PatchTST + DLinear/TimeMixer + iTransformer/TimeXer + 因果 IC/净收益监督校准 + AI4MATH 护盾。
        """
        defaults: dict[str, Any] = dict(
            window_size=24,
            num_loops=1,
            grad_last_k_loops=1,
            use_dit_denoiser=False,
            use_feature_gate=True,
            use_ci_branch=True,
            use_multiscale_decomp=True,
            use_inverted_variate=True,
            use_diff_attention=False,
            use_strategy_cross_attn=False,
            align_action_bounds=True,
            supervised_epochs=10,
            supervised_lr=8e-4,
            sharpe_loss_weight=0.25,
            direction_loss_weight=0.25,
            use_rl_finetune=False,
            rl_episodes=0,
            turnover_penalty=0.0015,
            action_deadband=0.05,
            execution_inertia=0.50,
            min_confidence_ratio=0.03,
            pred_loss_weight=3.0,
            strategy_prior_weight=0.25,
        )
        defaults.update(overrides)
        return cls(**defaults)


@dataclass
class PreparedStrategy:
    """经过 AI4MATH 解析/适配、因果证明、Z3 验证与编译的完整策略包。"""

    spec: StrategySpec
    compiled: Any
    causality_proof: CausalityProof
    invariant_report: InvariantReport | None
    shield: StrategyShield


def _sanitize_strategy_ident(raw_name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in raw_name.strip())
    if not cleaned or not cleaned[0].isalpha():
        cleaned = "Py_" + cleaned
    return cleaned


def _build_python_anchor_spec(py_strat: BasePythonStrategy) -> StrategySpec:
    """为纯 Python 自定义策略构造形式化 HardLimits 锚定 Spec，供 Z3 与 StrategyEncoder 使用。"""
    lim = py_strat.limits
    ident = _sanitize_strategy_ident(py_strat.name)
    hint_text = (py_strat.description or f"custom python strategy {ident}").replace('"', "'")
    dsl = f"""
strategy {ident} {{
  parameters {{
    scale_anchor : float := 1.0 in [0.5, 2.0];
  }}
  preconditions {{
    require has_liq : volume > 0;
  }}
  alpha_expr := tanh(short_z * 0.0);
  invariants {{
    hard h_lev   : max_leverage <= {lim.max_leverage};
    hard h_pos   : max_position <= {lim.max_position};
    hard h_min   : min_position >= {lim.min_position};
    hard h_short : allow_short == {"true" if lim.allow_short else "false"};
    hard h_turn  : max_turnover <= {lim.max_turnover};
    hard h_dd    : max_drawdown <= {lim.max_drawdown};
    hard h_shk   : shock_threshold <= {lim.shock_threshold};
    hint "{hint_text}";
  }}
  sizing {{
    target := clip(alpha, -1.0, 1.0);
    scale  := 1.0;
  }}
}}
"""
    return parse_strategy(dsl)


def _verify_python_strategy_causality(
    py_strat: BasePythonStrategy,
    processor: CausalSignalProcessor,
) -> CausalityProof:
    """通过未来数据扰动不变性检验纯 Python 自定义策略是否严格因果（不偷看未来）。"""
    rng = np.random.default_rng(2026)
    n = 80
    cutoff = 50
    ret = rng.normal(0.0, 0.015, size=n)
    c_a = 100.0 * np.exp(np.cumsum(ret))
    v_a = rng.uniform(50.0, 500.0, size=n)
    o_a = c_a * (1.0 + rng.normal(0.0, 0.002, size=n))
    h_a = np.maximum(o_a, c_a) * 1.005
    l_a = np.minimum(o_a, c_a) * 0.995
    f_a = processor.transform(c_a, v_a)

    c_b, v_b = c_a.copy(), v_a.copy()
    o_b, h_b, l_b = o_a.copy(), h_a.copy(), l_a.copy()
    c_b[cutoff:] *= 3.0
    v_b[cutoff:] *= 25.0
    o_b[cutoff:] *= 3.0
    h_b[cutoff:] *= 3.2
    l_b[cutoff:] *= 2.8
    f_b = processor.transform(c_b, v_b)

    sig_a = np.asarray(
        py_strat.compute_alpha(c_a, v_a, open_=o_a, high=h_a, low=l_a, features=f_a),
        dtype=np.float64,
    )
    sig_b = np.asarray(
        py_strat.compute_alpha(c_b, v_b, open_=o_b, high=h_b, low=l_b, features=f_b),
        dtype=np.float64,
    )
    ok = sig_a.shape == (n,) and sig_b.shape == (n,) and bool(
        np.allclose(sig_a[:cutoff], sig_b[:cutoff], rtol=1e-7, atol=1e-7)
    )
    violations: tuple[str, ...] = () if ok else (
        f"自定义策略 {py_strat.name!r} 未通过未来扰动不变性检验：修改 t >= {cutoff} 后影响了前序输出",
    )
    step = ProofStep(
        path=f"{py_strat.name}.compute_alpha",
        node="python_callable",
        rule="FutureMutationInvariance",
        obligation=f"cutoff={cutoff}: X[0..t]=X'[0..t] => alpha(X)[:cutoff]==alpha(X')[:cutoff]",
        discharged=ok,
        lead=0 if ok else 1,
        lookback=processor.config.long_window,
    )
    proof = CausalityProof(
        ok=ok,
        theorem=CAUSALITY_THEOREM,
        steps=(step,),
        violations=violations,
        max_lookback=processor.config.long_window,
        warmup=processor.config.long_window,
    )
    if not ok:
        raise CausalityError(proof)
    return proof


class CausalPythonStrategyWrapper:
    """将任意 BasePythonStrategy 包装为与 CompiledStrategy 同构的因果执行器。"""

    signal_dim: int = 4

    def __init__(
        self,
        py_strategy: BasePythonStrategy,
        spec: StrategySpec,
        causality: CausalityProof,
        limits: HardLimits,
        invariants: InvariantReport | None,
        signal_config: CausalSignalConfig,
    ) -> None:
        self.py_strategy = py_strategy
        self.spec = spec
        self.causality = causality
        self.limits = limits
        self.invariants = invariants
        self.signal_config = signal_config
        self.processor = CausalSignalProcessor(signal_config)
        self._feat_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
        self.warmup = int(signal_config.long_window)

    @property
    def name(self) -> str:
        return self.spec.name

    def run(
        self,
        close: np.ndarray,
        volume: np.ndarray | None = None,
        *,
        open_: np.ndarray | None = None,
        high: np.ndarray | None = None,
        low: np.ndarray | None = None,
        features: np.ndarray | None = None,
        mask_warmup: bool = False,
    ) -> StrategySignals:
        close_arr = np.asarray(close, dtype=np.float64)
        n = close_arr.shape[0]
        vol_arr = np.ones(n, dtype=np.float64) if volume is None else np.asarray(volume, dtype=np.float64)
        feats = (
            self.processor.transform(close_arr, vol_arr)
            if features is None
            else np.asarray(features, dtype=np.float64)
        )
        raw_alpha = np.asarray(
            self.py_strategy.compute_alpha(
                close_arr,
                vol_arr,
                open_=open_,
                high=high,
                low=low,
                features=feats,
            ),
            dtype=np.float64,
        )
        if raw_alpha.shape != (n,):
            raise ValueError(f"策略 {self.name} 返回形状应为 ({n},)，实际 {raw_alpha.shape}")
        alpha_clean = np.nan_to_num(raw_alpha, nan=0.0, posinf=1.0, neginf=-1.0)
        target = np.clip(alpha_clean, -1.0, 1.0)
        pre = vol_arr > 0.0
        if mask_warmup:
            pre &= np.arange(n) >= self.warmup
        alpha_sig = np.where(pre, target, 0.0)

        er = np.clip(feats[:, self._feat_idx["med_efficiency_ratio"]], 0.0, 1.0)
        ms = np.tanh(feats[:, self._feat_idx["med_trend_slope"]])
        ls = np.tanh(feats[:, self._feat_idx["long_trend_slope"]])
        trend_conf = np.clip(er * 0.5 * (np.abs(ms) + np.abs(ls)) * np.where(ms * ls > 0, 1.0, 0.5), 0.0, 1.0)

        lp = np.log(np.maximum(close_arr, 1e-12))
        lr = np.zeros_like(lp)
        if n > 1:
            lr[1:] = np.diff(lp)
        mom_rev = causal_rolling_autocorr(lr, self.signal_config.medium_window)

        sig_mat = np.stack([alpha_sig, pre.astype(np.float64), trend_conf, mom_rev], axis=1)
        sig_mat = np.nan_to_num(sig_mat, nan=0.0, posinf=1.0, neginf=-1.0).astype(np.float32)
        return StrategySignals(
            signal=sig_mat,
            alpha_raw=alpha_clean,
            target=target,
            precondition=pre,
            soft_satisfaction=np.zeros((n, 0), dtype=bool),
            soft_labels=(),
            features=feats,
        )

    def __call__(self, close: np.ndarray, volume: np.ndarray | None = None, **kwargs: Any) -> np.ndarray:
        return self.run(close, volume, **kwargs).signal

    def latest(self, close: np.ndarray, volume: np.ndarray | None = None, **kwargs: Any) -> np.ndarray:
        return self.run(close, volume, **kwargs).signal[-1]


@dataclass(frozen=True, slots=True)
class EvaluationSummary:
    """严格样本外虚拟盘评估指标。"""

    steps: int
    initial_equity: float
    final_equity: float
    total_return: float
    max_drawdown: float
    sharpe_like: float
    prediction_mse: float
    directional_accuracy: float
    mean_snr_db: float
    shield_clamp_count: int
    records_count: int
    mean_rule_activations: tuple[float, float, float] = (0.0, 0.0, 0.0)
    equity_curve: tuple[float, ...] = ()
    total_fees: float = 0.0
    gross_pnl: float = 0.0
    total_turnover: float = 0.0
    sortino_like: float = 0.0
    calmar_like: float = 0.0
    profit_factor: float = 0.0


def _compute_institutional_metrics(
    step_returns: Sequence[float],
    weights: Sequence[float],
    final_equity: float,
    initial_cash: float,
    total_fees: float,
    max_drawdown: float,
    ann_periods: float,
) -> dict[str, float]:
    """计算机构级绩效指标：年化夏普、Sortino、Calmar、盈亏比、毛利与总换手。"""
    ret_arr = np.asarray(step_returns, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    total_return = float(final_equity / max(initial_cash, 1e-8) - 1.0)
    net_pnl = float(final_equity - initial_cash)
    gross_pnl = float(net_pnl + total_fees)
    turnover = float(np.abs(np.diff(np.concatenate([[0.0], w_arr]))).sum()) if w_arr.size else 0.0

    sharpe_like = (
        float(np.mean(ret_arr) / (np.std(ret_arr) + 1e-8) * np.sqrt(ann_periods))
        if ret_arr.size > 1
        else 0.0
    )
    downside = ret_arr[ret_arr < 0.0]
    downside_std = float(np.sqrt(np.mean(downside**2))) if downside.size > 0 else 0.0
    sortino_like = (
        float(np.mean(ret_arr) / (downside_std + 1e-8) * np.sqrt(ann_periods))
        if ret_arr.size > 1
        else 0.0
    )
    n_steps = max(1, ret_arr.size)
    growth = max(final_equity, 1e-8) / max(initial_cash, 1e-8)
    ann_log_ret = float(np.clip(np.log(growth) * (ann_periods / n_steps), -50.0, 50.0))
    ann_ret = float(np.expm1(ann_log_ret))
    calmar_like = float(ann_ret / max(max_drawdown, 1e-4)) if max_drawdown > 1e-6 else 0.0
    pos_sum = float(np.sum(ret_arr[ret_arr > 0.0]))
    neg_sum = float(-np.sum(ret_arr[ret_arr < 0.0]))
    profit_factor = float(pos_sum / max(neg_sum, 1e-8)) if neg_sum > 1e-8 else (99.0 if pos_sum > 0.0 else 0.0)
    return {
        "total_fees": float(total_fees),
        "gross_pnl": gross_pnl,
        "total_turnover": turnover,
        "sharpe_like": sharpe_like,
        "sortino_like": sortino_like,
        "calmar_like": calmar_like,
        "profit_factor": min(profit_factor, 99.0),
    }


def reconstruct_ohlcv_from_history(
    history: np.ndarray,
    base_price: float = 100.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """仅由 Gymnasium 观测 history (W, 7) 还原尺度不变的 OHLCV 序列，不触碰外部原始序列。"""
    w = history.shape[0]
    opens = np.empty(w, dtype=np.float64)
    highs = np.empty(w, dtype=np.float64)
    lows = np.empty(w, dtype=np.float64)
    closes = np.empty(w, dtype=np.float64)
    ref = float(base_price)
    for i in range(w):
        opens[i] = max(1e-6, ref * (1.0 + float(history[i, 0])))
        highs[i] = max(1e-6, ref * (1.0 + float(history[i, 1])))
        lows[i] = max(1e-6, ref * (1.0 + float(history[i, 2])))
        closes[i] = max(1e-6, ref * (1.0 + float(history[i, 3])))
        ref = closes[i]
    volumes = np.maximum(0.0, np.expm1(history[:, 4].astype(np.float64)))
    return opens, highs, lows, closes, volumes


def _extract_shockwave_from_signals(signals_mat: np.ndarray) -> float:
    """由 CausalSignalProcessor 特征矩阵末行提取冲击波强度（第 24 列索引 -1）。"""
    return float(signals_mat[-1, -1]) if signals_mat.shape[0] > 0 else 0.0


def _portfolio_weight_from_obs(obs_portfolio: np.ndarray) -> float:
    """由当前观测组合向量计算实际净敞口权重 net_exposure / equity。"""
    equity_ratio = float(obs_portfolio[2])
    if abs(equity_ratio) <= 1e-8:
        return 0.0
    return float(obs_portfolio[1]) / equity_ratio


def _disable_dropout_modules(module: nn.Module) -> None:
    """在 PPO 训练阶段保持截断梯度开关，同时禁用随机 Dropout 掩码漂移。"""
    for sub in module.modules():
        if isinstance(sub, nn.Dropout):
            sub.eval()


def _build_amplitude_preserving_causal_target(
    win_feats: np.ndarray,
    *,
    roll_window: int = 8,
    min_scale: float = 0.75,
    max_scale: float = 1.8,
) -> np.ndarray:
    """构造保幅因果去噪目标：3 抽头因果低通滤波 + 因果滚动标准差匹配（安全截断）。

    仅依赖 <= t 时刻的观测特征，去除高频锯齿噪声同时保持信号能量与趋势斜率幅度，
    避免传统重度 EMA 将信号压缩到策略死区以下。
    """
    x = np.asarray(win_feats, dtype=np.float64)
    w = x.shape[0]
    if w == 0:
        return x.astype(np.float32)

    lp = np.empty_like(x)
    lp[0] = x[0]
    if w > 1:
        lp[1] = (0.55 / 0.85) * x[1] + (0.30 / 0.85) * x[0]
    if w > 2:
        lp[2:] = 0.55 * x[2:] + 0.30 * x[1:-1] + 0.15 * x[:-2]

    clean = np.empty_like(lp)
    clean[0] = lp[0]
    rw = max(2, int(roll_window))
    for t in range(1, w):
        s = max(0, t - rw + 1)
        raw_seg = x[s : t + 1]
        lp_seg = lp[s : t + 1]
        lp_mean = lp_seg.mean(axis=0)
        raw_std = raw_seg.std(axis=0)
        lp_std = lp_seg.std(axis=0)
        scale = np.where(lp_std > 1e-6, raw_std / (lp_std + 1e-6), 1.0)
        scale = np.clip(scale, min_scale, max_scale)
        clean[t] = lp_mean + scale * (lp[t] - lp_mean)
    return clean.astype(np.float32)


def _infer_annualization_periods(bars: Sequence[PointInTimeBar], override: float | None) -> float:
    if override is not None and override > 0:
        return float(override)
    if len(bars) < 2:
        return 252.0
    dts = np.diff([b.available_ns for b in bars])
    pos = dts[dts > 0]
    if pos.size == 0:
        return 252.0
    median_ns = float(np.median(pos))
    ns_per_year = 365.0 * 24.0 * 3600.0 * 1e9
    return float(np.clip(ns_per_year / median_ns, 1.0, 525_600.0))


def _validate_causal_sequence(bars: Sequence[PointInTimeBar], stage_name: str) -> tuple[str, int, int]:
    """校验传入 K 线序列的单品种、双时间戳、修订版本号与时间单调性。"""
    if len(bars) == 0:
        raise ValueError(f"{stage_name}: 行情序列不能为空")
    symbol = bars[0].instrument
    prev_avail = -1
    for bar in bars:
        validate_bar(bar)
        if bar.instrument != symbol:
            raise ValueError(f"{stage_name}: 期望单品种 {symbol}，发现 {bar.instrument}")
        if bar.revision != 0:
            raise ValueError(f"{stage_name}: 拒绝未经处理的多版本修订行情 revision={bar.revision}")
        if bar.available_ns < prev_avail:
            raise ValueError(f"{stage_name}: available_ns 必须单调非减")
        prev_avail = bar.available_ns
    return symbol, bars[0].available_ns, bars[-1].available_ns


class EndToEndPipeline:
    """串联任意可扩展策略（DSL / 文件 / 注册名 / Python 类）、信号处理与 Quant Transformer 的完整引擎。"""

    def __init__(
        self,
        strategy: StrategyInput,
        *,
        pipeline_config: PipelineConfig | None = None,
        signal_config: CausalSignalConfig | None = None,
        strategy_params: Mapping[str, Any] | None = None,
        verify_custom_causality: bool = True,
    ) -> None:
        self.cfg = pipeline_config or PipelineConfig()
        self.signal_cfg = signal_config or CausalSignalConfig(
            short_window=6,
            medium_window=16,
            long_window=32,
            fft_window=16,
        )
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)

        if self.cfg.device is not None:
            self.device = torch.device(self.cfg.device)
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.signal_proc = CausalSignalProcessor(self.signal_cfg)
        self.strategy = self.prepare_strategy(
            strategy,
            params=strategy_params,
            verify_custom_causality=verify_custom_causality,
        )
        self._dit_max_available_ns: int | None = None
        self._rl_max_available_ns: int | None = None

        feat_dim = self.signal_proc.num_features
        self.dit = CausalDiTDenoiser(
            CausalDiTConfig(
                feature_dim=feat_dim,
                hidden_dim=self.cfg.hidden_dim,
                num_heads=self.cfg.num_heads,
                num_layers=self.cfg.dit_layers,
                num_diffusion_steps=self.cfg.dit_steps,
                ddim_infer_steps=self.cfg.dit_infer_steps,
                sdedit_start_step=max(2, self.cfg.dit_steps // 2),
                max_seq_len=max(64, self.cfg.window_size * 2),
            )
        ).to(self.device)

        self.strategy_encoder = StrategyEncoder(
            StrategyEncoderConfig(d_model=self.cfg.hidden_dim, num_heads=self.cfg.num_heads)
        ).to(self.device)

        action_bounds = (-1.0, 1.0)
        if self.cfg.align_action_bounds and self.strategy.shield.limits.min_position >= 0.0:
            action_bounds = (
                float(self.strategy.shield.limits.min_position),
                float(self.strategy.shield.limits.max_position),
            )

        self.looped_model = StrategyLoopedTransformer(
            LoopedTransformerConfig(
                market_dim=feat_dim,
                strategy_signal_dim=4,
                portfolio_dim=6,
                strategy_token_dim=self.cfg.hidden_dim,
                hidden_dim=self.cfg.hidden_dim,
                num_heads=self.cfg.num_heads,
                num_layers_per_loop=self.cfg.looped_layers,
                num_loops=self.cfg.num_loops,
                grad_last_k_loops=self.cfg.grad_last_k_loops,
                max_seq_len=max(64, self.cfg.window_size * 2),
                use_feature_gate=self.cfg.use_feature_gate,
                use_ci_branch=self.cfg.use_ci_branch,
                use_multiscale_decomp=self.cfg.use_multiscale_decomp,
                use_inverted_variate=self.cfg.use_inverted_variate,
                use_diff_attention=self.cfg.use_diff_attention,
                use_strategy_cross_attn=self.cfg.use_strategy_cross_attn,
                action_bounds=action_bounds,
            )
        ).to(self.device)

    def prepare_strategy(
        self,
        strategy: StrategyInput,
        *,
        params: Mapping[str, Any] | None = None,
        verify_custom_causality: bool = True,
    ) -> PreparedStrategy:
        """阶段 1：解析任意策略（注册名 / `.dsl` 文件 / DSL 文本 / StrategySpec / Python 策略）并完成验证。"""
        resolved = resolve_strategy_input(strategy)
        if callable(resolved) and not isinstance(resolved, (BasePythonStrategy, StrategySpec, str)):
            fn_name = getattr(resolved, "__name__", "CustomCallableStrategy")
            resolved = CallablePythonStrategy(fn_name, resolved)

        if isinstance(resolved, BasePythonStrategy):
            spec = _build_python_anchor_spec(resolved)
            inv_report = verify_invariants_z3(spec)
            inv_report.raise_if_failed()
            causality_proof = (
                _verify_python_strategy_causality(resolved, self.signal_proc)
                if verify_custom_causality
                else CausalityProof(
                    ok=True,
                    theorem=CAUSALITY_THEOREM,
                    steps=(),
                    violations=(),
                    max_lookback=self.signal_cfg.long_window,
                    warmup=self.signal_cfg.long_window,
                )
            )
            shield = StrategyShield.from_spec(spec)
            compiled = CausalPythonStrategyWrapper(
                resolved,
                spec=spec,
                causality=causality_proof,
                limits=shield.limits,
                invariants=inv_report,
                signal_config=self.signal_cfg,
            )
            return PreparedStrategy(
                spec=spec,
                compiled=compiled,
                causality_proof=causality_proof,
                invariant_report=inv_report,
                shield=shield,
            )

        spec = parse_strategy(resolved) if isinstance(resolved, str) else resolved
        if not isinstance(spec, StrategySpec):
            raise TypeError(f"不支持的策略类型: {type(resolved)!r}")
        compiled_dsl = compile_strategy(
            spec,
            signal_config=self.signal_cfg,
            params=params,
            check_invariants=True,
        )
        shield = StrategyShield.from_spec(compiled_dsl.spec)
        return PreparedStrategy(
            spec=compiled_dsl.spec,
            compiled=compiled_dsl,
            causality_proof=compiled_dsl.causality,
            invariant_report=compiled_dsl.invariants,
            shield=shield,
        )

    def _encode_strategy_tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc_out = self.strategy_encoder.encode_specs(
            [self.strategy.spec],
            limits=[self.strategy.shield.limits],
        )
        return (
            enc_out.strategy_mem,
            enc_out.strategy_global,
            enc_out.strategy_key_padding_mask,
            enc_out.strategy_role_tags,
        )

    def train_causal_dit(self, train_bars: Sequence[PointInTimeBar]) -> list[float]:
        """阶段 2：仅使用训练期滑窗构造（与推理完全同源）训练 Causal DiT 信号去噪器。"""
        _, _, max_avail = _validate_causal_sequence(train_bars, "train_causal_dit")
        if not self.cfg.use_dit_denoiser:
            self._dit_max_available_ns = max_avail
            return [0.0]

        w = self.cfg.window_size
        if len(train_bars) <= w + 2:
            raise ValueError("训练期 K 线数量不足以切分 Causal DiT 窗口")

        closes = np.array([b.close for b in train_bars], dtype=np.float64)
        volumes = np.array([b.volume for b in train_bars], dtype=np.float64)

        # 与 RL/实盘完全一致：逐窗提取长度为 window_size 的局部因果特征
        windows_obs_list: list[np.ndarray] = []
        windows_clean_list: list[np.ndarray] = []
        for i in range(len(train_bars) - w):
            win_feats = self.signal_proc.transform(closes[i : i + w], volumes[i : i + w])
            clean_feats = _build_amplitude_preserving_causal_target(win_feats)
            windows_obs_list.append(win_feats)
            windows_clean_list.append(clean_feats)

        obs_tensor = torch.as_tensor(np.stack(windows_obs_list), dtype=torch.float32, device=self.device)
        clean_tensor = torch.as_tensor(np.stack(windows_clean_list), dtype=torch.float32, device=self.device)

        optimizer = torch.optim.AdamW(self.dit.parameters(), lr=self.cfg.dit_lr, weight_decay=1e-4)
        self.dit.train()
        losses: list[float] = []
        n_samples = obs_tensor.shape[0]

        for _ in range(self.cfg.dit_epochs):
            perm = torch.randperm(n_samples, device=self.device)
            epoch_loss = 0.0
            batches = 0
            for start in range(0, n_samples, self.cfg.dit_batch_size):
                idx = perm[start : start + self.cfg.dit_batch_size]
                optimizer.zero_grad()
                loss = self.dit.compute_denoising_loss(clean_tensor[idx], obs_tensor[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.dit.parameters(), 1.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                batches += 1
            losses.append(epoch_loss / max(1, batches))

        self.dit.eval()
        self._dit_max_available_ns = max_avail
        return losses

    def _obs_to_model_inputs(
        self,
        obs: dict[str, np.ndarray],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, float]:
        """将当前观测窗转化为因果 DiT 去噪特征、策略编译信号与持仓张量。"""
        raw_sig = obs["signals"]  # (W, 24)
        hist = obs["history"]  # (W, 7)
        port = obs["portfolio"]  # (6,)

        opens, highs, lows, closes, vols = reconstruct_ohlcv_from_history(hist)
        strat_sig = self.strategy.compiled.run(
            closes,
            vols,
            open_=opens,
            high=highs,
            low=lows,
            features=raw_sig,
            mask_warmup=False,
        ).signal  # (W, 4)

        raw_t = torch.as_tensor(raw_sig, dtype=torch.float32, device=self.device).unsqueeze(0)
        if self.cfg.use_dit_denoiser:
            with torch.no_grad():
                den_t, _, snr_db = self.dit.denoise(raw_t, deterministic=True)
            snr_val = float(snr_db.item())
        else:
            den_t = raw_t
            snr_val = 0.0

        strat_t = torch.as_tensor(strat_sig, dtype=torch.float32, device=self.device).unsqueeze(0)
        port_t = torch.as_tensor(port, dtype=torch.float32, device=self.device).unsqueeze(0)
        return den_t, raw_t, strat_t, port_t, snr_val

    def _make_env(
        self,
        bars: Sequence[PointInTimeBar],
        prediction_penalty: float = 0.0,
        *,
        turnover_penalty: float | None = None,
    ) -> CausalTradingEnv:
        limits = self.strategy.shield.limits
        halt_dd = min(max(limits.max_drawdown, 0.02), 1.0)
        reduce_dd = max(0.01, min(halt_dd * 0.6, halt_dd - 1e-4))
        risk_limits = RiskLimits(
            max_instrument_weight=max(abs(limits.min_position), abs(limits.max_position)),
            max_gross_leverage=limits.max_leverage,
            max_turnover=limits.max_turnover,
            reduce_drawdown=reduce_dd,
            halt_drawdown=halt_dd,
        )
        eff_turnover_penalty = (
            self.cfg.turnover_penalty if turnover_penalty is None else float(turnover_penalty)
        )
        return CausalTradingEnv(
            bars,
            window_size=self.cfg.window_size,
            initial_cash=self.cfg.initial_cash,
            matching_config=MatchingConfig(fee_bps=5.0, slippage_bps=2.0, impact_coefficient=0.05),
            risk_limits=risk_limits,
            signal_config=self.signal_cfg,
            prediction_action=True,
            prediction_penalty=prediction_penalty,
            risk_penalty=0.02,
            turnover_penalty=eff_turnover_penalty,
        )

    def _apply_institutional_overlay(
        self,
        raw_w: float,
        prev_weight: float,
        history_mat: np.ndarray,
        pred_ret: float,
        pred_unc: float,
    ) -> float:
        """全球对冲基金常用执行叠加层：因果波动率目标缩放 (Vol-Targeting) + 信噪比成本门控。"""
        adjusted = raw_w
        if self.cfg.target_volatility is not None and history_mat.shape[0] > 3:
            bar_rets = history_mat[1:, 3].astype(np.float64)
            realized_vol = float(np.std(bar_rets))
            if realized_vol > 1e-6:
                vol_scale = float(np.clip(self.cfg.target_volatility / realized_vol, 0.25, 1.25))
                adjusted *= vol_scale

        min_conf = float(self.cfg.min_confidence_ratio)
        if min_conf > 0.0:
            conf_ratio = abs(pred_ret) / max(pred_unc, 1e-4)
            # 当置信度低于成本门槛且动作试图放大/反向开仓时，维持原仓位避免无谓摩擦
            is_expanding = abs(adjusted) > abs(prev_weight) + 1e-6 or (adjusted * prev_weight < 0.0)
            if conf_ratio < min_conf and is_expanding:
                adjusted = prev_weight

        inertia = float(np.clip(self.cfg.execution_inertia, 0.0, 0.95))
        if inertia > 0.0:
            # 机构最优执行惯性 (L2 换手平滑)：抑制相邻 bar 高频抖动同时保留趋势推进
            adjusted = (1.0 - inertia) * adjusted + inertia * prev_weight
        return adjusted

    def _apply_action_deadband(
        self,
        target_weight: float,
        prev_weight: float,
        safe_lo: float,
        safe_hi: float,
        ctx: ShieldContext,
    ) -> float:
        """执行/评估期死区过滤：抑制微小预测抖动换手，同时绝不越过安全护盾硬边界。"""
        deadband = float(self.cfg.action_deadband)
        if deadband > 0.0 and abs(target_weight - prev_weight) < deadband:
            if safe_lo <= prev_weight <= safe_hi and self.strategy.shield.check(prev_weight, ctx, tol=1e-7):
                return prev_weight
        return target_weight

    def _select_rl_episode_starts(self, total_bars: int) -> list[tuple[int, int]]:
        """按分层随机策略为各 RL 回合分配连续时间片段 (start, length)，覆盖多种行情状态。"""
        seg_len = self.cfg.rl_episode_bars
        if seg_len is None:
            return [(0, total_bars) for _ in range(self.cfg.rl_episodes)]
        if seg_len <= self.cfg.window_size + 1:
            raise ValueError("rl_episode_bars 必须大于 window_size + 1")
        if total_bars <= seg_len:
            return [(0, total_bars) for _ in range(self.cfg.rl_episodes)]

        max_start = total_bars - seg_len
        n_eps = max(1, self.cfg.rl_episodes)
        order_rng = np.random.default_rng(self.cfg.seed)
        strata = order_rng.permutation(n_eps)
        segments: list[tuple[int, int]] = []
        for ep in range(self.cfg.rl_episodes):
            k = int(strata[ep])
            lo = int(k * max_start / n_eps)
            hi = int((k + 1) * max_start / n_eps)
            ep_rng = np.random.default_rng(self.cfg.seed + ep)
            start = int(ep_rng.integers(lo, max(lo + 1, hi + 1)))
            start = min(max(0, start), max_start)
            segments.append((start, seg_len))
        return segments

    def _run_supervised_financial_pretrain(self, rl_bars: Sequence[PointInTimeBar]) -> list[float]:
        """阶段 2.5：严格因果 Walk-Forward 金融多任务监督校准（预测 + 方向 + 可微 Sharpe 净收益）。"""
        w = self.cfg.window_size
        if len(rl_bars) <= w + 2 or self.cfg.supervised_epochs <= 0:
            return []

        closes_all = np.array([b.close for b in rl_bars], dtype=np.float64)
        opens_all = np.array([b.open for b in rl_bars], dtype=np.float64)
        highs_all = np.array([b.high for b in rl_bars], dtype=np.float64)
        lows_all = np.array([b.low for b in rl_bars], dtype=np.float64)
        vols_all = np.array([b.volume for b in rl_bars], dtype=np.float64)

        raw_list: list[np.ndarray] = []
        strat_list: list[np.ndarray] = []
        ret_list: list[float] = []
        for idx in range(w - 1, len(rl_bars) - 1):
            s = idx - w + 1
            e = idx + 1
            c_win = closes_all[s:e]
            v_win = vols_all[s:e]
            feats = self.signal_proc.transform(c_win, v_win)
            strat_sig = self.strategy.compiled.run(
                c_win,
                v_win,
                open_=opens_all[s:e],
                high=highs_all[s:e],
                low=lows_all[s:e],
                features=feats,
                mask_warmup=False,
            ).signal
            raw_list.append(feats)
            strat_list.append(strat_sig)
            ret_list.append(float(np.clip(closes_all[idx + 1] / max(closes_all[idx], 1e-8) - 1.0, -PRED_RETURN_CLIP, PRED_RETURN_CLIP)))

        if len(ret_list) < 4:
            return []

        raw_t = torch.as_tensor(np.stack(raw_list), dtype=torch.float32, device=self.device)
        strat_t = torch.as_tensor(np.stack(strat_list), dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(np.array(ret_list, dtype=np.float32), device=self.device)
        if self.cfg.use_dit_denoiser:
            self.dit.eval()
            with torch.no_grad():
                den_chunks = [
                    self.dit.denoise(raw_t[s : s + 64], deterministic=True)[0]
                    for s in range(0, raw_t.shape[0], 64)
                ]
                den_t = torch.cat(den_chunks, dim=0)
        else:
            den_t = raw_t

        lo_a, hi_a = self.looped_model.config.action_bounds
        port_base = torch.tensor([1.0, 0.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float32, device=self.device)
        params = list(self.looped_model.parameters()) + list(self.strategy_encoder.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.cfg.supervised_lr, weight_decay=2e-4)

        self.looped_model.train()
        self.strategy_encoder.train()
        _disable_dropout_modules(self.looped_model)
        _disable_dropout_modules(self.strategy_encoder)

        n_samples = raw_t.shape[0]
        chunk_size = min(64, max(8, n_samples // 2))
        ret_scale = max(float(ret_t.std().item()), 1e-4)
        losses: list[float] = []

        for _ in range(self.cfg.supervised_epochs):
            chunks = [slice(s, min(s + chunk_size, n_samples)) for s in range(0, n_samples, chunk_size)]
            perm_order = torch.randperm(len(chunks)).tolist()
            ep_loss = 0.0
            for ci in perm_order:
                sl = chunks[ci]
                mb = int(sl.stop - sl.start)
                if mb < 2:
                    continue
                optimizer.zero_grad()
                s_mem, s_glob, s_mask, s_roles = self._encode_strategy_tensors()
                out = self.looped_model(
                    den_t[sl],
                    raw_t[sl],
                    strat_t[sl],
                    port_base.unsqueeze(0).expand(mb, -1),
                    s_mem.expand(mb, -1, -1),
                    s_glob.expand(mb, -1),
                    s_mask.expand(mb, -1),
                    strategy_role_tags=s_roles.expand(mb, -1),
                )
                real_mb = ret_t[sl]
                pred_ret = torch.clamp(out["pred_return"], -PRED_RETURN_CLIP, PRED_RETURN_CLIP)
                pred_std = torch.clamp(out["pred_std"], min=1e-4)
                pred_mse = F.mse_loss(pred_ret, real_mb)
                pred_nll = 0.5 * torch.mean(((out["pred_return"] - real_mb) / pred_std) ** 2 + 2.0 * torch.log(pred_std))
                loop_mse = F.mse_loss(out["loop_preds"], real_mb.unsqueeze(1).expand_as(out["loop_preds"]))

                dir_logits = out["pred_return"] / ret_scale
                dir_targets = (real_mb > 0.0).float()
                dir_loss = F.binary_cross_entropy_with_logits(dir_logits, dir_targets)

                acts = out["action_mean"]
                prev_acts = torch.cat([acts[:1].detach(), acts[:-1]])
                # 使用真实单边交易摩擦 (~7bps) 替代过重的惩罚，避免高波短周期动作坍缩为 0
                eff_tc = 0.0007
                port_rets = acts * real_mb - eff_tc * torch.abs(acts - prev_acts)
                # 1) 可微 Information Coefficient (IC): 尺度不变，防止 action -> 0 平凡解
                a_centered = acts - acts.mean()
                r_centered = real_mb - real_mb.mean()
                ic = (a_centered * r_centered).mean() / (
                    a_centered.std(unbiased=False) * r_centered.std(unbiased=False) + 1e-5
                )
                # 2) 按市场波动率归一化的净收益与波动率控制（Differentiable Risk-Adjusted Net Return）
                mkt_vol = r_centered.std(unbiased=False) + 1e-4
                net_ret_norm = port_rets.mean() / mkt_vol
                port_vol_norm = port_rets.std(unbiased=False) / mkt_vol
                sharpe_loss = -0.6 * ic - 0.6 * net_ret_norm + 0.15 * port_vol_norm

                prior_action = torch.clamp(strat_t[sl, -1, 0], lo_a, hi_a)
                prior_loss = F.mse_loss(acts, prior_action)

                loss = (
                    self.cfg.pred_loss_weight * (pred_mse + 0.05 * pred_nll + 0.5 * loop_mse)
                    + self.cfg.direction_loss_weight * dir_loss
                    + self.cfg.sharpe_loss_weight * sharpe_loss
                    + 0.15 * self.cfg.strategy_prior_weight * prior_loss
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                ep_loss += float(loss.item())
            losses.append(ep_loss / max(1, len(chunks)))

        self.looped_model.eval()
        self.strategy_encoder.eval()
        return losses

    def train_virtual_rl(
        self,
        rl_bars: Sequence[PointInTimeBar],
        *,
        enforce_split_boundary: bool = True,
    ) -> list[dict[str, float]]:
        """阶段 3：在防偷看虚拟盘 RL 环境中训练策略条件 Looped Transformer 与 StrategyEncoder。"""
        _, min_avail, max_avail = _validate_causal_sequence(rl_bars, "train_virtual_rl")
        if enforce_split_boundary and self._dit_max_available_ns is not None:
            if min_avail <= self._dit_max_available_ns:
                raise ValueError("RL 训练集与 DiT 训练集存在时间重叠，禁止跨阶段数据泄露")

        if self.cfg.supervised_epochs > 0:
            self._run_supervised_financial_pretrain(rl_bars)

        if not self.cfg.use_rl_finetune or self.cfg.rl_episodes <= 0:
            self._rl_max_available_ns = max_avail
            return []

        segments = self._select_rl_episode_starts(len(rl_bars))
        use_full_seq = all(start == 0 and length == len(rl_bars) for start, length in segments)
        shared_env = self._make_env(rl_bars) if use_full_seq else None
        params = list(self.looped_model.parameters()) + list(self.strategy_encoder.parameters())
        optimizer = torch.optim.AdamW(params, lr=self.cfg.rl_lr, weight_decay=1e-4)

        history_stats: list[dict[str, float]] = []
        for ep in range(self.cfg.rl_episodes):
            seg_start, seg_len = segments[ep]
            env = shared_env if shared_env is not None else self._make_env(rl_bars[seg_start : seg_start + seg_len])
            obs, _ = env.reset(seed=self.cfg.seed + ep)
            done = False

            traj_den: list[torch.Tensor] = []
            traj_raw: list[torch.Tensor] = []
            traj_strat: list[torch.Tensor] = []
            traj_port: list[torch.Tensor] = []
            traj_actions: list[torch.Tensor] = []
            traj_logprobs: list[torch.Tensor] = []
            traj_values: list[torch.Tensor] = []
            traj_rewards: list[float] = []
            traj_realized_rets: list[float] = []

            self.looped_model.eval()
            self.strategy_encoder.eval()
            with torch.no_grad():
                s_mem, s_glob, s_mask, s_roles = self._encode_strategy_tensors()
                while not done:
                    prev_weight = _portfolio_weight_from_obs(obs["portfolio"])
                    den_t, raw_t, strat_t, port_t, _ = self._obs_to_model_inputs(obs)
                    out = self.looped_model(
                        den_t, raw_t, strat_t, port_t, s_mem, s_glob, s_mask, strategy_role_tags=s_roles
                    )
                    dist = torch.distributions.Normal(out["action_mean"], out["action_std"])
                    sampled_action = dist.sample()
                    log_prob = dist.log_prob(sampled_action)

                    lo_a, hi_a = self.looped_model.config.action_bounds
                    raw_w = float(torch.clamp(sampled_action, lo_a, hi_a).item())
                    pred_ret = float(np.clip(out["pred_return"].item(), -PRED_RETURN_CLIP, PRED_RETURN_CLIP))
                    pred_unc = float(out["pred_std"].item())

                    ctx = ShieldContext(
                        current_weight=prev_weight,
                        drawdown=float(obs["portfolio"][4]),
                        shockwave=_extract_shockwave_from_signals(obs["signals"]),
                    )
                    shield_res = self.strategy.shield.project(raw_w, ctx)
                    safe_lo, safe_hi, _, _ = self.strategy.shield.safe_box(ctx)

                    next_obs, reward, terminated, truncated, _ = env.step(
                        {
                            "target_weight": np.array([shield_res.weight], dtype=np.float64),
                            "predicted_return": np.array([pred_ret], dtype=np.float64),
                            "predicted_uncertainty": np.array([pred_unc], dtype=np.float64),
                            "safe_bounds": (safe_lo, safe_hi),
                        }
                    )
                    done = terminated or truncated
                    latest_rec = env.records[-1]
                    realized = float(latest_rec.realized_return or 0.0)

                    traj_den.append(den_t.squeeze(0))
                    traj_raw.append(raw_t.squeeze(0))
                    traj_strat.append(strat_t.squeeze(0))
                    traj_port.append(port_t.squeeze(0))
                    traj_actions.append(sampled_action.squeeze(0))
                    traj_logprobs.append(log_prob.squeeze(0))
                    traj_values.append(out["value"].squeeze(0))
                    traj_rewards.append(float(reward))
                    traj_realized_rets.append(realized)

                    obs = next_obs

            if len(traj_rewards) < 2:
                continue

            # 计算 GAE 优势函数与真实收益对照目标
            rewards_t = torch.tensor(traj_rewards, dtype=torch.float32, device=self.device)
            values_t = torch.stack(traj_values)
            advantages = torch.zeros_like(rewards_t)
            gae = 0.0
            for t in reversed(range(len(traj_rewards))):
                next_val = values_t[t + 1] if t + 1 < len(traj_rewards) else torch.tensor(0.0, device=self.device)
                delta = rewards_t[t] + self.cfg.gamma * next_val - values_t[t]
                gae = float(delta.item()) + self.cfg.gamma * self.cfg.gae_lambda * gae
                advantages[t] = gae
            returns_t = advantages + values_t
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-6)

            b_den = torch.stack(traj_den)
            b_raw = torch.stack(traj_raw)
            b_strat = torch.stack(traj_strat)
            b_port = torch.stack(traj_port)
            b_act = torch.stack(traj_actions)
            b_old_lp = torch.stack(traj_logprobs)
            b_real_ret = torch.tensor(traj_realized_rets, dtype=torch.float32, device=self.device)

            # 保持 train() 以启用循环梯度截断，但锁定 Dropout 确定性以避免策略分布漂移
            self.looped_model.train()
            self.strategy_encoder.train()
            _disable_dropout_modules(self.looped_model)
            _disable_dropout_modules(self.strategy_encoder)

            last_total_loss = 0.0
            last_pred_mse = 0.0
            n_steps = b_den.shape[0]
            batch_size = max(1, int(self.cfg.ppo_batch_size))
            for _ in range(self.cfg.ppo_epochs):
                if n_steps <= batch_size:
                    batch_indices = [torch.arange(n_steps, device=self.device)]
                else:
                    perm = torch.randperm(n_steps, device=self.device)
                    batch_indices = [perm[s : s + batch_size] for s in range(0, n_steps, batch_size)]

                epoch_total_loss = 0.0
                epoch_pred_mse = 0.0
                for idx in batch_indices:
                    mb_size = int(idx.shape[0])
                    optimizer.zero_grad()
                    s_mem, s_glob, s_mask, s_roles = self._encode_strategy_tensors()
                    s_mem_b = s_mem.expand(mb_size, -1, -1)
                    s_glob_b = s_glob.expand(mb_size, -1)
                    s_mask_b = s_mask.expand(mb_size, -1)
                    s_roles_b = s_roles.expand(mb_size, -1)

                    out = self.looped_model(
                        b_den[idx],
                        b_raw[idx],
                        b_strat[idx],
                        b_port[idx],
                        s_mem_b,
                        s_glob_b,
                        s_mask_b,
                        strategy_role_tags=s_roles_b,
                    )
                    dist = torch.distributions.Normal(out["action_mean"], out["action_std"])
                    new_lp = dist.log_prob(b_act[idx])
                    ratio = torch.exp(new_lp - b_old_lp[idx])
                    adv_mb = advantages[idx]
                    surr1 = ratio * adv_mb
                    surr2 = torch.clamp(ratio, 1.0 - self.cfg.ppo_clip, 1.0 + self.cfg.ppo_clip) * adv_mb
                    actor_loss = -torch.min(surr1, surr2).mean()
                    critic_loss = F.mse_loss(out["value"], returns_t[idx])
                    entropy_bonus = dist.entropy().mean()

                    # 预测-真实结果对照损失（含每轮 Loop 深监督与异方差不确定度 NLL 校准）
                    real_mb = b_real_ret[idx]
                    pred_ret = torch.clamp(out["pred_return"], -PRED_RETURN_CLIP, PRED_RETURN_CLIP)
                    pred_std = torch.clamp(out["pred_std"], min=1e-4)
                    pred_mse = F.mse_loss(pred_ret, real_mb)
                    pred_nll = 0.5 * torch.mean(((out["pred_return"] - real_mb) / pred_std) ** 2 + 2.0 * torch.log(pred_std))
                    loop_mse = F.mse_loss(out["loop_preds"], real_mb.unsqueeze(1).expand_as(out["loop_preds"]))
                    # AI4MATH 软偏好对齐正则：引导动作先对齐策略形式化 alpha_signal，同时保留 RL 探索调节空间
                    lo_a, hi_a = self.looped_model.config.action_bounds
                    prior_action = torch.clamp(b_strat[idx, -1, 0], lo_a, hi_a)
                    prior_loss = F.mse_loss(out["action_mean"], prior_action)
                    loss = (
                        actor_loss
                        + self.cfg.value_loss_weight * critic_loss
                        - self.cfg.entropy_coef * entropy_bonus
                        + self.cfg.pred_loss_weight * (pred_mse + 0.1 * pred_nll + 0.5 * loop_mse)
                        + self.cfg.strategy_prior_weight * prior_loss
                    )
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params, 1.0)
                    optimizer.step()
                    epoch_total_loss += float(loss.item())
                    epoch_pred_mse += float(pred_mse.item())
                last_total_loss = epoch_total_loss / len(batch_indices)
                last_pred_mse = epoch_pred_mse / len(batch_indices)

            history_stats.append(
                {
                    "episode": float(ep + 1),
                    "segment_start": float(seg_start),
                    "steps": float(len(traj_rewards)),
                    "final_equity": float(env.portfolio.equity),
                    "total_loss": last_total_loss,
                    "pred_mse": last_pred_mse,
                }
            )

        self.looped_model.eval()
        self.strategy_encoder.eval()
        self._rl_max_available_ns = max_avail
        return history_stats

    @torch.no_grad()
    def evaluate_walkforward(
        self,
        eval_bars: Sequence[PointInTimeBar],
        *,
        enforce_split_boundary: bool = True,
    ) -> tuple[EvaluationSummary, CausalTradingEnv]:
        """阶段 4：冻结模型在严格样本外虚拟盘运行并对比真实结果。"""
        _, min_avail, _ = _validate_causal_sequence(eval_bars, "evaluate_walkforward")
        if enforce_split_boundary:
            train_watermarks = [w for w in (self._dit_max_available_ns, self._rl_max_available_ns) if w is not None]
            if train_watermarks and min_avail <= max(train_watermarks):
                raise ValueError("样本外评估数据早于或重叠于训练截止时间，禁止数据泄露")

        env = self._make_env(eval_bars, prediction_penalty=0.0, turnover_penalty=0.0)
        obs, _ = env.reset(seed=self.cfg.seed + 999)
        self.dit.eval()
        self.looped_model.eval()
        self.strategy_encoder.eval()

        s_mem, s_glob, s_mask, s_roles = self._encode_strategy_tensors()
        done = False
        snrs: list[float] = []
        rule_acts: list[np.ndarray] = []
        step_returns: list[float] = []
        equities: list[float] = [float(env.portfolio.equity)]
        clamp_count = 0
        prev_eq = env.portfolio.equity
        max_dd = float(env.portfolio.drawdown)

        while not done:
            prev_weight = _portfolio_weight_from_obs(obs["portfolio"])
            den_t, raw_t, strat_t, port_t, snr_db = self._obs_to_model_inputs(obs)
            snrs.append(snr_db)
            out = self.looped_model(
                den_t, raw_t, strat_t, port_t, s_mem, s_glob, s_mask, strategy_role_tags=s_roles
            )
            rule_acts.append(out["rule_activations"].squeeze(0).detach().cpu().numpy())
            raw_w = float(out["action_mean"].item())
            pred_ret = float(np.clip(out["pred_return"].item(), -PRED_RETURN_CLIP, PRED_RETURN_CLIP))
            pred_unc = float(out["pred_std"].item())

            ctx = ShieldContext(
                current_weight=prev_weight,
                drawdown=float(obs["portfolio"][4]),
                shockwave=_extract_shockwave_from_signals(obs["signals"]),
            )
            overlay_w = self._apply_institutional_overlay(
                raw_w, prev_weight, obs["history"], pred_ret, pred_unc
            )
            shield_res = self.strategy.shield.project(overlay_w, ctx)
            safe_lo, safe_hi, _, _ = self.strategy.shield.safe_box(ctx)
            if shield_res.clamped:
                clamp_count += 1
            exec_weight = self._apply_action_deadband(shield_res.weight, prev_weight, safe_lo, safe_hi, ctx)

            obs, _, terminated, truncated, _ = env.step(
                {
                    "target_weight": np.array([exec_weight], dtype=np.float64),
                    "predicted_return": np.array([pred_ret], dtype=np.float64),
                    "predicted_uncertainty": np.array([pred_unc], dtype=np.float64),
                    "safe_bounds": (safe_lo, safe_hi),
                }
            )
            rec = env.records[-1]
            # obs["portfolio"] 为 float32，允许 1e-6 浮点容差
            if not self.strategy.shield.check(rec.shielded_target_weight, ctx, tol=1e-6):
                raise AssertionError(f"最终执行权重违反策略硬约束: {rec.shielded_target_weight}")

            done = terminated or truncated
            cur_eq = env.portfolio.equity
            equities.append(float(cur_eq))
            max_dd = max(max_dd, float(env.portfolio.drawdown))
            step_returns.append(cur_eq / max(prev_eq, 1e-8) - 1.0)
            prev_eq = cur_eq

        recs = env.records
        preds = np.array([r.predicted_return for r in recs], dtype=np.float64)
        reals = np.array([r.realized_return if r.realized_return is not None else 0.0 for r in recs], dtype=np.float64)
        pred_mse = float(np.mean((preds - reals) ** 2)) if len(recs) else 0.0
        dir_acc = float(np.mean((preds >= 0.0) == (reals >= 0.0))) if len(recs) else 0.0

        ann_periods = _infer_annualization_periods(eval_bars, self.cfg.annualization_periods)
        mean_acts = (
            tuple(float(v) for v in np.mean(np.stack(rule_acts, axis=0), axis=0))
            if rule_acts
            else (0.0, 0.0, 0.0)
        )
        final_snap = env.portfolio
        inst_metrics = _compute_institutional_metrics(
            step_returns,
            [r.shielded_target_weight for r in recs],
            float(final_snap.equity),
            self.cfg.initial_cash,
            float(final_snap.total_fees),
            max_dd,
            ann_periods,
        )
        summary = EvaluationSummary(
            steps=len(recs),
            initial_equity=self.cfg.initial_cash,
            final_equity=float(final_snap.equity),
            total_return=float(final_snap.equity / self.cfg.initial_cash - 1.0),
            max_drawdown=max_dd,
            sharpe_like=inst_metrics["sharpe_like"],
            prediction_mse=pred_mse,
            directional_accuracy=dir_acc,
            mean_snr_db=float(np.mean(snrs)) if snrs else 0.0,
            shield_clamp_count=clamp_count,
            records_count=len(recs),
            mean_rule_activations=(mean_acts[0], mean_acts[1], mean_acts[2]),
            equity_curve=tuple(equities),
            total_fees=inst_metrics["total_fees"],
            gross_pnl=inst_metrics["gross_pnl"],
            total_turnover=inst_metrics["total_turnover"],
            sortino_like=inst_metrics["sortino_like"],
            calmar_like=inst_metrics["calmar_like"],
            profit_factor=inst_metrics["profit_factor"],
        )
        return summary, env

    def evaluate_baseline(
        self,
        eval_bars: Sequence[PointInTimeBar],
        *,
        mode: str = "rule",
        use_dit_denoised: bool = False,
    ) -> tuple[EvaluationSummary, list[float]]:
        """在完全同一虚拟盘环境下评估基线（'buy_and_hold' 或 'rule'）及各步净值曲线。"""
        _validate_causal_sequence(eval_bars, f"evaluate_baseline:{mode}")
        env = self._make_env(eval_bars, prediction_penalty=0.0, turnover_penalty=0.0)
        obs, _ = env.reset(seed=self.cfg.seed + 999)
        done = False
        equities = [float(env.portfolio.equity)]
        step_returns: list[float] = []
        clamp_count = 0
        snrs: list[float] = []
        prev_eq = env.portfolio.equity
        max_dd = float(env.portfolio.drawdown)

        while not done:
            prev_weight = _portfolio_weight_from_obs(obs["portfolio"])
            if mode == "buy_and_hold":
                raw_w = float(self.strategy.shield.limits.max_position)
                pred_ret = 0.0
            elif mode == "rule":
                raw_sig = obs["signals"]
                if use_dit_denoised and self.cfg.use_dit_denoiser:
                    raw_t = torch.as_tensor(raw_sig, dtype=torch.float32, device=self.device).unsqueeze(0)
                    with torch.no_grad():
                        den_t, _, snr_db = self.dit.denoise(raw_t, deterministic=True)
                    snrs.append(float(snr_db.item()))
                    use_sig = den_t.squeeze(0).detach().cpu().numpy()
                else:
                    use_sig = raw_sig
                opens, highs, lows, closes, vols = reconstruct_ohlcv_from_history(obs["history"])
                strat_sig = self.strategy.compiled.run(
                    closes, vols, open_=opens, high=highs, low=lows, features=use_sig, mask_warmup=False
                ).signal
                raw_w = float(strat_sig[-1, 0])
                pred_ret = float(np.clip(0.01 * raw_w, -PRED_RETURN_CLIP, PRED_RETURN_CLIP))
            else:
                raise ValueError(f"未知基线模式: {mode}")

            ctx = ShieldContext(
                current_weight=prev_weight,
                drawdown=float(obs["portfolio"][4]),
                shockwave=_extract_shockwave_from_signals(obs["signals"]),
            )
            shield_res = self.strategy.shield.project(raw_w, ctx)
            safe_lo, safe_hi, _, _ = self.strategy.shield.safe_box(ctx)
            if shield_res.clamped:
                clamp_count += 1

            obs, _, terminated, truncated, _ = env.step(
                {
                    "target_weight": np.array([shield_res.weight], dtype=np.float64),
                    "predicted_return": np.array([pred_ret], dtype=np.float64),
                    "predicted_uncertainty": np.array([0.01], dtype=np.float64),
                    "safe_bounds": (safe_lo, safe_hi),
                }
            )
            done = terminated or truncated
            cur_eq = float(env.portfolio.equity)
            equities.append(cur_eq)
            max_dd = max(max_dd, float(env.portfolio.drawdown))
            step_returns.append(cur_eq / max(prev_eq, 1e-8) - 1.0)
            prev_eq = cur_eq

        recs = env.records
        preds = np.array([r.predicted_return for r in recs], dtype=np.float64)
        reals = np.array([r.realized_return if r.realized_return is not None else 0.0 for r in recs], dtype=np.float64)
        pred_mse = float(np.mean((preds - reals) ** 2)) if len(recs) else 0.0
        dir_acc = float(np.mean((preds >= 0.0) == (reals >= 0.0))) if len(recs) else 0.0
        ann_periods = _infer_annualization_periods(eval_bars, self.cfg.annualization_periods)
        final_snap = env.portfolio
        inst_metrics = _compute_institutional_metrics(
            step_returns,
            [r.shielded_target_weight for r in recs],
            float(final_snap.equity),
            self.cfg.initial_cash,
            float(final_snap.total_fees),
            max_dd,
            ann_periods,
        )
        summary = EvaluationSummary(
            steps=len(recs),
            initial_equity=self.cfg.initial_cash,
            final_equity=float(final_snap.equity),
            total_return=float(final_snap.equity / self.cfg.initial_cash - 1.0),
            max_drawdown=max_dd,
            sharpe_like=inst_metrics["sharpe_like"],
            prediction_mse=pred_mse,
            directional_accuracy=dir_acc,
            mean_snr_db=float(np.mean(snrs)) if snrs else 0.0,
            shield_clamp_count=clamp_count,
            records_count=len(recs),
            total_fees=inst_metrics["total_fees"],
            gross_pnl=inst_metrics["gross_pnl"],
            total_turnover=inst_metrics["total_turnover"],
            sortino_like=inst_metrics["sortino_like"],
            calmar_like=inst_metrics["calmar_like"],
            profit_factor=inst_metrics["profit_factor"],
        )
        return summary, equities


class LivePaperRunner:
    """实盘 / 纸盘同构执行运行器：含完整挂单跟踪、成交结算、资金费与硬约束校验。"""

    def __init__(
        self,
        pipeline: EndToEndPipeline,
        adapter: ExecutionAdapter,
        *,
        initial_cash: float = 100_000.0,
    ) -> None:
        self.pipeline = pipeline
        self.adapter = adapter
        self.ledger = PortfolioLedger(initial_cash)
        limits = pipeline.strategy.shield.limits
        halt_dd = min(max(limits.max_drawdown, 0.02), 1.0)
        reduce_dd = max(0.01, min(halt_dd * 0.6, halt_dd - 1e-4))
        self.risk = RiskManager(
            RiskLimits(
                max_instrument_weight=max(abs(limits.min_position), abs(limits.max_position)),
                max_gross_leverage=limits.max_leverage,
                max_turnover=limits.max_turnover,
                reduce_drawdown=reduce_dd,
                halt_drawdown=halt_dd,
            )
        )
        self._step_idx = 0
        self._pending_orders: list[Order] = []
        self._last_view: CausalMarketView | None = None

    @property
    def pending_orders(self) -> tuple[Order, ...]:
        return tuple(self._pending_orders)

    @torch.no_grad()
    def decide_and_submit(self, view: CausalMarketView) -> dict[str, Any]:
        """仅接收只读 CausalMarketView（<= t），完成去噪、策略推理、联合护盾风控并下单。"""
        w = self.pipeline.cfg.window_size
        rows = view.bars[-w:]
        if len(rows) < 2:
            raise ValueError("LivePaperRunner 至少需要 2 根已发布历史 K 线")
        closes = np.array([b.close for b in rows], dtype=np.float64)
        volumes = np.array([b.volume for b in rows], dtype=np.float64)
        opens = np.array([b.open for b in rows], dtype=np.float64)
        highs = np.array([b.high for b in rows], dtype=np.float64)
        lows = np.array([b.low for b in rows], dtype=np.float64)

        snap: PortfolioSnapshot = self.ledger.mark_to_market(view.as_of_ns, {view.instrument: float(closes[-1])})
        sig_feats = self.pipeline.signal_proc.transform(closes, volumes)
        strat_sig = self.pipeline.strategy.compiled.run(
            closes, volumes, open_=opens, high=highs, low=lows, features=sig_feats, mask_warmup=False
        ).signal

        init_c = max(self.pipeline.cfg.initial_cash, 1e-8)
        port_vec = np.array(
            [
                snap.cash / init_c,
                snap.net_exposure / init_c,
                snap.equity / init_c,
                snap.peak_equity / init_c,
                snap.drawdown,
                float(self.risk.state == RiskState.REDUCE_ONLY),
            ],
            dtype=np.float32,
        )

        raw_t = torch.as_tensor(sig_feats, dtype=torch.float32, device=self.pipeline.device).unsqueeze(0)
        if self.pipeline.cfg.use_dit_denoiser:
            den_t, _, _ = self.pipeline.dit.denoise(raw_t, deterministic=True)
        else:
            den_t = raw_t
        strat_t = torch.as_tensor(strat_sig, dtype=torch.float32, device=self.pipeline.device).unsqueeze(0)
        port_t = torch.as_tensor(port_vec, dtype=torch.float32, device=self.pipeline.device).unsqueeze(0)
        s_mem, s_glob, s_mask, s_roles = self.pipeline._encode_strategy_tensors()

        out = self.pipeline.looped_model(
            den_t, raw_t, strat_t, port_t, s_mem, s_glob, s_mask, strategy_role_tags=s_roles
        )
        raw_w = float(out["action_mean"].item())
        pred_ret = float(np.clip(out["pred_return"].item(), -PRED_RETURN_CLIP, PRED_RETURN_CLIP))
        pred_unc = float(out["pred_std"].item())

        ctx = ShieldContext.from_snapshot(snap, view.instrument, shockwave=_extract_shockwave_from_signals(sig_feats))
        prev_weight = float(snap.net_exposure / snap.equity) if abs(snap.equity) > 1e-8 else 0.0
        hist_ret = np.zeros((len(closes), 4), dtype=np.float64)
        if len(closes) > 1:
            hist_ret[1:, 3] = closes[1:] / np.maximum(closes[:-1], 1e-8) - 1.0
        overlay_w = self.pipeline._apply_institutional_overlay(
            raw_w, prev_weight, hist_ret, pred_ret, pred_unc
        )
        shielded = self.pipeline.strategy.shield.project(overlay_w, ctx)
        safe_lo, safe_hi, _, _ = self.pipeline.strategy.shield.safe_box(ctx)
        exec_weight = self.pipeline._apply_action_deadband(shielded.weight, prev_weight, safe_lo, safe_hi, ctx)
        risk_dec = self.risk.check(snap, view.instrument, exec_weight, safe_bounds=(safe_lo, safe_hi))
        if not self.pipeline.strategy.shield.check(risk_dec.adjusted_target_weight, ctx):
            raise AssertionError("风控调整后权重违反策略硬约束")

        self._last_view = view
        if self._pending_orders:
            return {
                "as_of_ns": view.as_of_ns,
                "pred_return": pred_ret,
                "raw_weight": raw_w,
                "shielded_weight": risk_dec.adjusted_target_weight,
                "risk_approved": False,
                "delta_qty": 0.0,
                "event": None,
                "pending_blocked": True,
            }

        self._step_idx += 1
        cur_pos = snap.positions.get(view.instrument, 0.0)
        delta_qty = risk_dec.adjusted_target_weight * snap.equity / float(closes[-1]) - cur_pos
        event: ExecutionEvent | None = None
        if risk_dec.approved and abs(delta_qty) > 1e-12:
            order = Order(
                client_order_id=f"live-{self._step_idx}-{view.as_of_ns}",
                instrument=view.instrument,
                side=OrderSide.BUY if delta_qty > 0 else OrderSide.SELL,
                order_type=OrderType.MARKET,
                quantity=abs(delta_qty),
                submit_ns=view.as_of_ns,
                reduce_only=(risk_dec.risk_state == RiskState.REDUCE_ONLY),
                decision_id=f"live-dec-{self._step_idx}",
            )
            event = self.adapter.submit(order)
            if event.status in (OrderStatus.FILLED, OrderStatus.PARTIAL) and event.filled_qty > 0:
                self.ledger.apply_fill(event)
            elif event.status == OrderStatus.SUBMITTED:
                self._pending_orders.append(order)

        return {
            "as_of_ns": view.as_of_ns,
            "pred_return": pred_ret,
            "raw_weight": raw_w,
            "shielded_weight": risk_dec.adjusted_target_weight,
            "risk_approved": risk_dec.approved,
            "delta_qty": delta_qty,
            "event": event,
            "pending_blocked": False,
        }

    def settle_on_bar(self, new_bar: PointInTimeBar) -> tuple[PortfolioSnapshot, tuple[ExecutionEvent, ...]]:
        """在下一根行情到达时完成纸盘/模拟撮合回报处理、资金费结算与账本更新。"""
        if self._last_view is None:
            raise RuntimeError("请先调用 decide_and_submit()")
        validate_bar(new_bar)
        events: tuple[ExecutionEvent, ...] = ()
        if isinstance(self.adapter, SimulatedExecutionAdapter):
            cur_pos = self.ledger.snapshot().positions.get(new_bar.instrument, 0.0)
            events = self.adapter.on_bar(self._last_view, new_bar, position=cur_pos)
            for ev in events:
                if ev.status in (OrderStatus.FILLED, OrderStatus.PARTIAL) and ev.filled_qty > 0:
                    self.ledger.apply_fill(ev)
            self._pending_orders.clear()

        snap = self.ledger.mark_to_market(
            new_bar.available_ns,
            {new_bar.instrument: new_bar.close},
            funding_rates={new_bar.instrument: new_bar.funding_rate},
        )
        self.risk.update(snap)
        return snap, events

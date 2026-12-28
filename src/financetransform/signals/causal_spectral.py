"""严格因果的多时间尺度（短盘/中盘/长盘）信号处理与频域冲击波分析。

所有算子在任意时刻 t 仅允许依赖历史窗口 [0..t]，严禁跨过 t 使用未来样本。
融合了：
1. 短盘 (1x)、中盘 (medium_scale)、长盘 (long_scale) 因果多尺度特征；
2. 因果滑窗 STFT / 傅里叶频域能量分布、频谱熵与频谱通量 (Spectral Flux)；
3. 因果滑动窗口小波 (PyWavelets) 多尺度能量分解；
4. 因果 Hilbert 解析包络与金融冲击波 (Shockwave) 检测算子。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pywt
from scipy.signal import hilbert

FEATURE_NAMES: tuple[str, ...] = (
    # 短盘特征 (Short Horizon)
    "short_log_ret",
    "short_zscore",
    "short_vol",
    "short_volume_z",
    # 中盘特征 (Medium Horizon)
    "med_cum_ret",
    "med_trend_slope",
    "med_efficiency_ratio",
    "med_vol",
    # 长盘特征 (Long Horizon)
    "long_cum_ret",
    "long_trend_slope",
    "long_drawdown",
    "long_vol_regime",
    # 傅里叶频域特征 (Causal STFT)
    "fft_low_energy_ratio",
    "fft_mid_energy_ratio",
    "fft_high_energy_ratio",
    "fft_spectral_entropy",
    "fft_spectral_centroid",
    # 小波多尺度能量特征 (Causal Wavelet)
    "wav_approx_energy_ratio",
    "wav_detail_mid_ratio",
    "wav_detail_high_ratio",
    # Hilbert 包络与冲击波特征 (Shockwave)
    "hilbert_envelope_z",
    "hilbert_inst_freq",
    "spectral_flux_shock",
    "shockwave_intensity",
)


@dataclass(frozen=True, slots=True)
class CausalSignalConfig:
    """多尺度与因果频域分析超参数配置。"""

    short_window: int = 8
    medium_window: int = 24
    long_window: int = 64
    fft_window: int = 32
    wavelet_name: str = "db2"
    wavelet_level: int = 3
    eps: float = 1e-8


def _causal_rolling_mean_std(x: np.ndarray, window: int, eps: float) -> tuple[np.ndarray, np.ndarray]:
    """计算严格因果滑动均值与标准差（仅使用 <= t 的最多 window 个点）。"""
    n = x.shape[0]
    means = np.empty(n, dtype=np.float64)
    stds = np.empty(n, dtype=np.float64)
    for t in range(n):
        start = max(0, t - window + 1)
        seg = x[start : t + 1]
        means[t] = float(np.mean(seg))
        stds[t] = float(np.std(seg)) + eps
    return means, stds


def _causal_rolling_slope(x: np.ndarray, window: int, eps: float) -> np.ndarray:
    """计算因果窗口线性回归斜率，并用局部尺度归一化。"""
    n = x.shape[0]
    slopes = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        start = max(0, t - window + 1)
        seg = x[start : t + 1]
        m = seg.shape[0]
        if m < 2:
            continue
        idx = np.arange(m, dtype=np.float64)
        idx_centered = idx - idx.mean()
        denom = float(np.dot(idx_centered, idx_centered)) + eps
        seg_centered = seg - seg.mean()
        raw_slope = float(np.dot(idx_centered, seg_centered)) / denom
        scale = float(np.std(seg)) + eps
        slopes[t] = raw_slope / scale
    return slopes


def _causal_efficiency_ratio(close: np.ndarray, window: int, eps: float) -> np.ndarray:
    """Kaufman 效率比 (净位移 / 路径总长度)，衡量趋势有序度。"""
    n = close.shape[0]
    er = np.zeros(n, dtype=np.float64)
    diffs = np.abs(np.diff(close, prepend=close[0]))
    for t in range(1, n):
        start = max(0, t - window + 1)
        net = abs(float(close[t] - close[start]))
        path = float(np.sum(diffs[start + 1 : t + 1])) + eps
        er[t] = np.clip(net / path, 0.0, 1.0)
    return er


def _window_spectrum_and_shock(
    ret_seg: np.ndarray,
    hann: np.ndarray,
    eps: float,
) -> tuple[np.ndarray, float, float, float, float, float, float, float]:
    """对单条严格历史切片计算归一化功率谱、频段能量、频谱熵及 Hilbert 瞬时量。"""
    w = hann.shape[0]
    if ret_seg.shape[0] < w:
        padded = np.zeros(w, dtype=np.float64)
        padded[-ret_seg.shape[0] :] = ret_seg
    else:
        padded = ret_seg[-w:]

    centered = padded - np.mean(padded)
    scale = float(np.std(centered)) + eps
    normed = centered / scale

    # 1) 汉宁窗 RFFT 频域功率谱
    windowed = normed * hann
    spec = np.abs(np.fft.rfft(windowed))
    power = spec * spec
    total_power = float(np.sum(power)) + eps
    prob = power / total_power

    n_bins = power.shape[0]
    low_end = max(2, n_bins // 5)
    mid_end = max(low_end + 1, (n_bins * 3) // 5)

    low_ratio = float(np.sum(prob[1:low_end])) if n_bins > 2 else 0.0
    mid_ratio = float(np.sum(prob[low_end:mid_end])) if mid_end > low_end else 0.0
    high_ratio = float(np.sum(prob[mid_end:])) if n_bins > mid_end else 0.0

    # 忽略直流分量计算频谱熵
    ac_power = power[1:]
    ac_sum = float(np.sum(ac_power)) + eps
    ac_prob = ac_power / ac_sum
    ac_prob_safe = np.clip(ac_prob, eps, 1.0)
    entropy = float(-np.sum(ac_prob_safe * np.log(ac_prob_safe)) / np.log(max(2, ac_prob.shape[0])))

    freqs = np.fft.rfftfreq(w, d=1.0)[1:]
    centroid = float(np.sum(freqs * ac_prob)) * 2.0  # 归一化到 [0, 1]

    # 2) Hilbert 解析信号（仅取窗口末端时刻，严格避免向右看）
    analytic = hilbert(normed)
    amp_env = np.abs(analytic)
    env_now = float(amp_env[-1])
    phase = np.unwrap(np.angle(analytic))
    inst_freq = float(np.clip((phase[-1] - phase[-2]) / np.pi, -1.0, 1.0)) if w >= 2 else 0.0

    return spec, low_ratio, mid_ratio, high_ratio, entropy, centroid, env_now, inst_freq


def _window_wavelet_ratios(
    ret_seg: np.ndarray,
    wavelet_name: str,
    level: int,
    window: int,
    eps: float,
) -> tuple[float, float, float]:
    """在严格历史窗口内执行离散小波分解并返回近似/中频/高频能量占比。"""
    if ret_seg.shape[0] < window:
        padded = np.zeros(window, dtype=np.float64)
        padded[-ret_seg.shape[0] :] = ret_seg
    else:
        padded = ret_seg[-window:]

    max_lvl = pywt.dwt_max_level(padded.shape[0], pywt.Wavelet(wavelet_name).dec_len)
    use_lvl = max(1, min(level, max_lvl))
    coeffs = pywt.wavedec(padded, wavelet_name, mode="symmetric", level=use_lvl)
    energies = [float(np.sum(c * c)) for c in coeffs]
    total = sum(energies) + eps
    approx_ratio = energies[0] / total
    high_ratio = energies[-1] / total
    mid_ratio = max(0.0, 1.0 - approx_ratio - high_ratio)
    return approx_ratio, mid_ratio, high_ratio


class CausalSignalProcessor:
    """多时间尺度与因果频域/冲击波特征提取器。"""

    def __init__(self, config: CausalSignalConfig | None = None) -> None:
        self.config = config or CausalSignalConfig()
        self._hann = np.hanning(self.config.fft_window)

    @property
    def feature_names(self) -> tuple[str, ...]:
        return FEATURE_NAMES

    @property
    def num_features(self) -> int:
        return len(FEATURE_NAMES)

    def transform(
        self,
        close: np.ndarray,
        volume: np.ndarray | None = None,
    ) -> np.ndarray:
        """将因果历史价格与成交量序列转化为 (T, F) 的多尺度频域特征矩阵。

        严格保证：对任意 0 <= t < T，输出矩阵第 t 行仅依赖 close[:t+1] 与 volume[:t+1]。
        """
        close_arr = np.asarray(close, dtype=np.float64)
        if close_arr.ndim != 1:
            raise ValueError(f"close 必须为一维数组，当前维度: {close_arr.ndim}")
        n = close_arr.shape[0]
        if n == 0:
            return np.zeros((0, self.num_features), dtype=np.float32)

        vol_arr = (
            np.ones(n, dtype=np.float64)
            if volume is None
            else np.asarray(volume, dtype=np.float64)
        )
        if vol_arr.shape[0] != n:
            raise ValueError("volume 长度必须与 close 一致")

        cfg = self.config
        eps = cfg.eps
        safe_close = np.maximum(close_arr, eps)
        log_price = np.log(safe_close)
        log_ret = np.zeros(n, dtype=np.float64)
        log_ret[1:] = np.diff(log_price)

        log_vol = np.log1p(np.maximum(vol_arr, 0.0))

        # --- 短/中/长盘时域因果统计 ---
        short_mean, short_std = _causal_rolling_mean_std(log_ret, cfg.short_window, eps)
        short_z = (log_ret - short_mean) / short_std

        vol_mean, vol_std = _causal_rolling_mean_std(log_vol, cfg.medium_window, eps)
        vol_z = (log_vol - vol_mean) / vol_std

        _, med_std = _causal_rolling_mean_std(log_ret, cfg.medium_window, eps)
        _, long_std = _causal_rolling_mean_std(log_ret, cfg.long_window, eps)

        med_cum_ret = np.zeros(n, dtype=np.float64)
        long_cum_ret = np.zeros(n, dtype=np.float64)
        long_drawdown = np.zeros(n, dtype=np.float64)
        running_peak = safe_close[0]
        for t in range(n):
            m_start = max(0, t - cfg.medium_window)
            l_start = max(0, t - cfg.long_window)
            med_cum_ret[t] = log_price[t] - log_price[m_start]
            long_cum_ret[t] = log_price[t] - log_price[l_start]
            running_peak = max(running_peak, safe_close[t])
            long_drawdown[t] = (safe_close[t] - running_peak) / running_peak

        med_slope = _causal_rolling_slope(log_price, cfg.medium_window, eps)
        long_slope = _causal_rolling_slope(log_price, cfg.long_window, eps)
        med_er = _causal_efficiency_ratio(safe_close, cfg.medium_window, eps)
        vol_regime = med_std / (long_std + eps) - 1.0

        # --- 因果滑窗频域（STFT + 小波 + Hilbert 冲击波） ---
        out = np.zeros((n, self.num_features), dtype=np.float32)
        prev_spec: np.ndarray | None = None
        env_history = np.zeros(n, dtype=np.float64)
        flux_history = np.zeros(n, dtype=np.float64)

        for t in range(n):
            seg = log_ret[: t + 1]
            spec, low_r, mid_r, high_r, spec_ent, centroid, env_now, inst_freq = (
                _window_spectrum_and_shock(seg, self._hann, eps)
            )
            env_history[t] = env_now
            if prev_spec is not None:
                pos_diff = np.maximum(0.0, spec - prev_spec)
                flux_history[t] = float(np.sqrt(np.mean(pos_diff * pos_diff)))
            prev_spec = spec

            wav_a, wav_m, wav_h = _window_wavelet_ratios(
                seg, cfg.wavelet_name, cfg.wavelet_level, cfg.fft_window, eps
            )

            # 因果包络 Z-Score 与冲击波强度
            e_start = max(0, t - cfg.medium_window + 1)
            e_seg = env_history[e_start : t + 1]
            env_z = (env_now - float(np.mean(e_seg))) / (float(np.std(e_seg)) + eps)

            f_seg = flux_history[e_start : t + 1]
            flux_z = (flux_history[t] - float(np.mean(f_seg))) / (float(np.std(f_seg)) + eps)
            shock_intensity = float(
                np.tanh(
                    0.4 * max(0.0, flux_z)
                    + 0.35 * max(0.0, env_z)
                    + 0.25 * max(0.0, vol_z[t])
                )
            ) * float(np.sign(short_z[t]) if abs(short_z[t]) > 1e-6 else 1.0)

            out[t] = np.array(
                [
                    log_ret[t],
                    short_z[t],
                    short_std[t],
                    vol_z[t],
                    med_cum_ret[t],
                    med_slope[t],
                    med_er[t],
                    med_std[t],
                    long_cum_ret[t],
                    long_slope[t],
                    long_drawdown[t],
                    vol_regime[t],
                    low_r,
                    mid_r,
                    high_r,
                    spec_ent,
                    centroid,
                    wav_a,
                    wav_m,
                    wav_h,
                    env_z,
                    inst_freq,
                    flux_history[t],
                    shock_intensity,
                ],
                dtype=np.float32,
            )

        return np.nan_to_num(out, nan=0.0, posinf=5.0, neginf=-5.0)


def compute_causal_spectral_features(
    close: np.ndarray,
    volume: np.ndarray | None = None,
    config: CausalSignalConfig | None = None,
) -> np.ndarray:
    """便捷函数：计算严格因果的多尺度与频域冲击波特征。"""
    return CausalSignalProcessor(config=config).transform(close=close, volume=volume)

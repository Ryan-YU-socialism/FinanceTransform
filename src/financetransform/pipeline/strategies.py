"""内置 AI4MATH 形式化多尺度策略库与带微观结构的合成金融行情生成器。"""

from __future__ import annotations

import numpy as np

from financetransform.domain import PointInTimeBar

BUY_LOW_SELL_HIGH_DSL = """
-- 最简“高卖低买”形式化策略（基于因果去噪短中盘偏离度 + 死区降换手，适合验证系统绩效）
strategy BuyLowSellHigh {
  parameters {
    z_scale : float := 1.2 in [0.4, 3.0];
  }
  preconditions {
    require has_volume : volume > 0;
    require no_shock   : abs(shockwave) < 0.92;
  }
  -- 核心语义：使用因果短/中盘信号（直接受益于 Causal DiT 去噪），低买高卖
  alpha_expr := tanh((-0.65 * short_z - 0.35 * med_ret * 20.0) / z_scale);
  invariants {
    hard h_lev   : max_leverage <= 1.0;
    hard h_pos   : max_position <= 0.85;
    hard h_min   : min_position >= -0.85;
    hard h_short : allow_short == true;
    hard h_turn  : max_turnover <= 0.6;
    hard h_dd    : max_drawdown <= 0.20;
    hard h_shk   : shock_threshold <= 0.90;
    soft s_calm  : fft_entropy < 0.95;
    hint "buy low when detrended z-score drops, sell high when extended, with deadband";
  }
  sizing {
    target    := clip(alpha, -1.0, 1.0);
    scale     := 1.0;
    smoothing := 3;
    deadband  := 0.22;
  }
}
"""

SIMPLE_MOMENTUM_STRATEGY_DSL = """
-- 最简均线/短中趋势策略 Demo（适合快速验证端到端工作流）
strategy SimpleTrendDemo {
  parameters {
    win : int := 10 in [4, 30];
  }
  preconditions {
    require has_volume : volume > 0;
  }
  alpha_expr := tanh(short_ret + 0.5 * med_slope + 0.2 * ts_zscore(close, win));
  invariants {
    hard h_lev   : max_leverage <= 1.0;
    hard h_pos   : max_position <= 0.8;
    hard h_min   : min_position >= -0.8;
    hard h_short : allow_short == true;
    hard h_turn  : max_turnover <= 0.5;
    hard h_dd    : max_drawdown <= 0.25;
    hard h_shk   : shock_threshold <= 0.90;
    hint "minimal multi-horizon trend demo";
  }
  sizing {
    target := clip(alpha, -1.0, 1.0);
    scale  := 1.0;
  }
}
"""

SPECTRAL_TREND_STRATEGY_DSL = """
-- 多时间尺度趋势 + 傅里叶低频有序度 + Hilbert 冲击波熔断策略
strategy MultiScaleSpectralTrend {
  parameters {
    fast_win : int   := 8   in [4, 24];
    slow_win : int   := 24  in [12, 64];
    snr_ent  : float := 0.94 in [0.5, 0.99];
    shock_lim : float := 0.92 in [0.5, 0.99];
  }
  preconditions {
    require h_liquid : volume > 0;
    require h_calm   : abs(shockwave) < shock_lim;
    require h_order  : fft_entropy < snr_ent;
  }
  alpha_expr := tanh(
      0.45 * med_slope
    + 0.35 * long_slope
    + 0.20 * ts_zscore(close, fast_win)
  ) * if_else(fft_low >= fft_high, 1.0, 0.4)
    * if_else(med_slope * long_slope > 0, 1.0, 0.5);
  invariants {
    hard h_lev   : max_leverage <= 1.2;
    hard h_pos   : max_position <= 0.8;
    hard h_min   : min_position >= -0.8;
    hard h_short : allow_short == true;
    hard h_turn  : max_turnover <= 0.5;
    hard h_dd    : max_drawdown <= 0.25;
    hard h_shk   : shock_threshold <= 0.90;
    soft h_ent   : fft_entropy < 0.92;
    hint "combine short/medium/long trend with spectral SNR and shockwave guard";
  }
  sizing {
    target := clip(alpha, -1.0, 1.0);
    scale  := 1.0;
    smoothing := 3;
    deadband := 0.05;
  }
}
"""

SHOCKWAVE_REVERSION_STRATEGY_DSL = """
-- 冲击波均值回归 + 长盘体制过滤策略
strategy ShockwaveSpectralReversion {
  parameters {
    z_win     : int   := 12  in [4, 32];
    shock_lim : float := 0.90 in [0.5, 0.98];
  }
  preconditions {
    require h_vol : volume > 0;
  }
  alpha_expr := tanh(-0.6 * short_z - 0.4 * shockwave)
                * if_else(abs(long_slope) < 1.5, 1.0, 0.35);
  invariants {
    hard h_lev   : max_leverage <= 1.0;
    hard h_pos   : max_position <= 0.7;
    hard h_min   : min_position >= -0.7;
    hard h_short : allow_short == true;
    hard h_turn  : max_turnover <= 0.6;
    hard h_dd    : max_drawdown <= 0.20;
    hard h_shk   : shock_threshold <= shock_lim;
    soft h_wav   : wav_approx >= 0.15;
    hint "fade short-term shockwaves while respecting macro regime";
  }
  sizing {
    target := clip(alpha, -1.0, 1.0);
    scale  := 0.9;
  }
}
"""

EQUITY_LONG_TIMING_DSL = """
-- A股/港股/美股通用“只做多择时”AI4MATH 策略（严禁做空，T+1 日线级别顺势+频域防御）
strategy EquityLongTiming {
  parameters {
    fast_win : int   := 10   in [4, 24];
    snr_ent  : float := 0.95 in [0.6, 0.99];
  }
  preconditions {
    require h_liq  : volume > 0;
    require h_calm : abs(shockwave) < 0.92;
  }
  -- 核心语义：正趋势+低频有序度时高仓位持有，下跌/高混乱/大回撤时自动降仓至现金防御
  alpha_expr := clip(
      0.55 + 0.45 * tanh(0.45 * long_slope + 0.35 * med_slope + 0.20 * ts_zscore(close, fast_win))
      * if_else(fft_low >= fft_high, 1.0, 0.55)
      * if_else(fft_entropy < snr_ent, 1.0, 0.60),
      0.0, 1.0
  );
  invariants {
    hard h_lev   : max_leverage <= 1.0;
    hard h_pos   : max_position <= 0.95;
    hard h_min   : min_position >= 0.0;
    hard h_short : allow_short == false;
    hard h_turn  : max_turnover <= 0.5;
    hard h_dd    : max_drawdown <= 0.20;
    hard h_shk   : shock_threshold <= 0.90;
    soft s_trend : long_slope >= -0.5;
    hint "long-only equity regime timing across A-share, HK, and US markets";
  }
  sizing {
    target    := clip(alpha, 0.0, 1.0);
    scale     := 1.0;
    smoothing := 3;
    deadband  := 0.06;
  }
}
"""


def generate_regime_bars(
    num_bars: int = 360,
    *,
    instrument: str = "BTC/USDT",
    seed: int = 42,
    bar_interval_ns: int = 60_000_000_000,
    start_ns: int = 1_700_000_000_000_000_000,
) -> tuple[PointInTimeBar, ...]:
    """生成带多尺度周期、微观噪声与偶发冲击波的合成 PointInTimeBar 序列。

    包含慢周期趋势 + 中周期震荡 + 高频微观结构噪声 + 偶发流动性冲击波，
    用于离线可复现验证 DiT 去噪与虚拟环境 RL 闭环。
    """
    rng = np.random.default_rng(seed)
    t = np.arange(num_bars, dtype=np.float64)

    # 慢周期(长盘) + 中周期(中盘) 信号 + 微观噪声(短盘) + 偶发冲击波
    macro_drift = 0.00045 * np.sin(2.0 * np.pi * t / 120.0) + 0.00018
    swing_cycle = 0.0014 * np.cos(2.0 * np.pi * t / 28.0)
    noise = rng.normal(0.0, 0.0045, size=num_bars)

    shocks = np.zeros(num_bars, dtype=np.float64)
    shock_times = rng.choice(np.arange(30, num_bars - 10), size=max(3, num_bars // 80), replace=False)
    for idx in shock_times:
        shocks[idx] = rng.choice([-1.0, 1.0]) * rng.uniform(0.015, 0.028)

    log_ret = macro_drift + swing_cycle + noise + shocks
    closes = 30_000.0 * np.exp(np.cumsum(log_ret))
    opens = np.empty_like(closes)
    opens[0] = 30_000.0
    opens[1:] = closes[:-1] * np.exp(rng.normal(0.0, 0.0008, size=num_bars - 1))

    spreads = np.abs(rng.normal(0.0018, 0.0010, size=num_bars)) + np.abs(shocks) * 0.4
    highs = np.maximum(opens, closes) * (1.0 + spreads)
    lows = np.minimum(opens, closes) * np.maximum(0.5, 1.0 - spreads)
    volumes = 120.0 * (1.0 + 35.0 * np.abs(shocks) + rng.uniform(0.0, 0.8, size=num_bars))

    bars: list[PointInTimeBar] = []
    for i in range(num_bars):
        ts = start_ns + i * bar_interval_ns
        bars.append(
            PointInTimeBar(
                instrument=instrument,
                event_ns=ts,
                available_ns=ts,
                open=round(float(opens[i]), 2),
                high=round(float(highs[i]), 2),
                low=round(float(lows[i]), 2),
                close=round(float(closes[i]), 2),
                volume=round(float(volumes[i]), 4),
                revision=0,
                sequence=i,
                funding_rate=0.00002 * float(np.sin(i / 24.0)),
                spread_bps=3.5 if abs(shocks[i]) == 0.0 else 12.0,
            )
        )
    return tuple(bars)


def generate_mean_reversion_bars(
    num_bars: int = 600,
    *,
    instrument: str = "BTC/USDT",
    seed: int = 2026,
    bar_interval_ns: int = 60_000_000_000,
    start_ns: int = 1_700_000_000_000_000_000,
) -> tuple[PointInTimeBar, ...]:
    """生成带显著均值回归波段、微观报价噪声与偶发冲击波的行情，用于验证“高卖低买”策略绩效。"""
    rng = np.random.default_rng(seed)
    t = np.arange(num_bars, dtype=np.float64)

    # 基础均价在 30,000 附近围绕多周期正弦波摆动（短/中/长周期叠加），加上偶发流动性冲击波
    fair_log = (
        np.log(30_000.0)
        + 0.022 * np.sin(2.0 * np.pi * t / 18.0)
        + 0.015 * np.cos(2.0 * np.pi * t / 45.0)
        + 0.010 * np.sin(2.0 * np.pi * t / 120.0)
    )
    # 均值回归微观偏离（AR(1) 噪声 + 偶发冲击波后快速均值回归）
    dev = np.zeros(num_bars, dtype=np.float64)
    shocks = np.zeros(num_bars, dtype=np.float64)
    shock_times = rng.choice(np.arange(25, num_bars - 15), size=max(4, num_bars // 90), replace=False)
    for idx in shock_times:
        shocks[idx] = rng.choice([-1.0, 1.0]) * rng.uniform(0.014, 0.024)

    for i in range(1, num_bars):
        dev[i] = 0.55 * dev[i - 1] + rng.normal(0.0, 0.0045) + shocks[i]

    closes = np.exp(fair_log + dev)
    opens = np.empty_like(closes)
    opens[0] = closes[0]
    opens[1:] = closes[:-1] * np.exp(rng.normal(0.0, 0.0005, size=num_bars - 1))

    spreads = np.abs(rng.normal(0.0015, 0.0008, size=num_bars)) + np.abs(shocks) * 0.35
    highs = np.maximum(opens, closes) * (1.0 + spreads)
    lows = np.minimum(opens, closes) * np.maximum(0.5, 1.0 - spreads)
    volumes = 150.0 * (1.0 + 30.0 * np.abs(shocks) + rng.uniform(0.0, 0.6, size=num_bars))

    bars: list[PointInTimeBar] = []
    for i in range(num_bars):
        ts = start_ns + i * bar_interval_ns
        bars.append(
            PointInTimeBar(
                instrument=instrument,
                event_ns=ts,
                available_ns=ts,
                open=round(float(opens[i]), 2),
                high=round(float(highs[i]), 2),
                low=round(float(lows[i]), 2),
                close=round(float(closes[i]), 2),
                volume=round(float(volumes[i]), 4),
                revision=0,
                sequence=i,
                funding_rate=0.00001 * float(np.sin(i / 24.0)),
                spread_bps=2.5 if abs(shocks[i]) == 0.0 else 10.0,
            )
        )
    return tuple(bars)

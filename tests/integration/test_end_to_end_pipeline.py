"""端到端集成测试：覆盖最简策略、DiT去噪、RL训练、防跨切分泄露、护盾风控联合边界与Paper成交闭环。"""

from __future__ import annotations

import numpy as np
import pytest

from financetransform.causal import PointInTimeDataFeed
from financetransform.domain import OrderStatus, PortfolioSnapshot
from financetransform.execution import LocalPaperAdapter
from financetransform.pipeline import (
    SIMPLE_MOMENTUM_STRATEGY_DSL,
    SPECTRAL_TREND_STRATEGY_DSL,
    EndToEndPipeline,
    LivePaperRunner,
    PipelineConfig,
    generate_regime_bars,
)
from financetransform.portfolio import RiskLimits, RiskManager
from financetransform.strategy.shield import ShieldContext


def test_end_to_end_pipeline_dit_rl_and_paper_settlement_loop() -> None:
    bars = generate_regime_bars(num_bars=260, seed=123)
    dit_bars = bars[:110]
    rl_bars = bars[110:190]
    eval_bars = bars[190:]

    cfg = PipelineConfig(
        window_size=20,
        hidden_dim=64,
        num_heads=4,
        dit_layers=2,
        dit_steps=10,
        dit_infer_steps=3,
        dit_epochs=3,
        rl_episodes=2,
        num_loops=3,
        grad_last_k_loops=2,
        device="cpu",
    )
    pipeline = EndToEndPipeline(SIMPLE_MOMENTUM_STRATEGY_DSL, pipeline_config=cfg)
    assert pipeline.strategy.causality_proof.ok is True
    assert pipeline.strategy.invariant_report is not None
    assert pipeline.strategy.invariant_report.ok is True

    dit_losses = pipeline.train_causal_dit(dit_bars)
    assert len(dit_losses) == 3
    assert all(np.isfinite(loss) for loss in dit_losses)

    # H1: 禁止拿 DiT 训练集冒充 RL 或样本外评估集
    with pytest.raises(ValueError, match="时间重叠"):
        pipeline.train_virtual_rl(dit_bars)
    with pytest.raises(ValueError, match="早于或重叠"):
        pipeline.evaluate_walkforward(dit_bars)

    rl_stats = pipeline.train_virtual_rl(rl_bars)
    assert len(rl_stats) == 2
    assert all(np.isfinite(s["final_equity"]) for s in rl_stats)

    summary, env = pipeline.evaluate_walkforward(eval_bars)
    assert summary.steps > 10
    assert summary.records_count == summary.steps
    assert np.isfinite(summary.final_equity)
    assert np.isfinite(summary.prediction_mse)
    assert np.isfinite(summary.mean_snr_db)
    max_observed_dd = max(r.realized_return is not None for r in env.records)
    assert max_observed_dd is True
    assert summary.max_drawdown >= env.portfolio.drawdown - 1e-12

    # 验证所有预测封存记录均严格先于真实结果时间戳
    for rec in env.records:
        assert rec.realized_return is not None
        assert rec.outcome_ns is not None
        assert rec.decision_ns < rec.outcome_ns
        assert abs(rec.shielded_target_weight) <= pipeline.strategy.shield.limits.max_position + 1e-9

    # H3: 验证同构 Paper 运行器的完整下单 -> 成交 -> 账本更新闭环
    feed = PointInTimeDataFeed(eval_bars)
    view = feed.view(eval_bars[-2].instrument, eval_bars[-2].available_ns, window=cfg.window_size)
    runner = LivePaperRunner(pipeline, LocalPaperAdapter())
    decision = runner.decide_and_submit(view)
    assert abs(decision["shielded_weight"]) <= pipeline.strategy.shield.limits.max_position + 1e-9

    snap, events = runner.settle_on_bar(eval_bars[-1])
    assert len(runner.pending_orders) == 0
    if abs(decision["delta_qty"]) > 1e-12 and decision["risk_approved"]:
        assert any(ev.status in (OrderStatus.FILLED, OrderStatus.PARTIAL) for ev in events)
        assert abs(snap.positions.get(eval_bars[-1].instrument, 0.0)) > 0.0


def test_shield_and_risk_manager_never_widen_dynamic_safety_bounds() -> None:
    """H2 回归测试：当冲击波熔断缩窄安全区间并放宽换手时，RiskManager 绝不允许把仓位拉回安全区外。"""
    pipeline = EndToEndPipeline(SPECTRAL_TREND_STRATEGY_DSL, pipeline_config=PipelineConfig(device="cpu"))
    shield = pipeline.strategy.shield
    limits = shield.limits
    risk = RiskManager(
        RiskLimits(
            max_instrument_weight=limits.max_position,
            max_gross_leverage=limits.max_leverage,
            max_turnover=limits.max_turnover,
            reduce_drawdown=0.15,
            halt_drawdown=limits.max_drawdown,
        )
    )
    snap = PortfolioSnapshot(
        timestamp_ns=1_000,
        cash=0.0,
        equity=100_000.0,
        positions={"BTC/USDT": 1.0},
        avg_entry_prices={"BTC/USDT": 100_000.0},
        mark_prices={"BTC/USDT": 100_000.0},
        unrealized_pnl=0.0,
        realized_pnl=0.0,
        total_fees=0.0,
        total_funding=0.0,
        peak_equity=100_000.0,
        drawdown=0.0,
        gross_exposure=100_000.0,
        net_exposure=100_000.0,
        leverage=1.0,
    )
    ctx = ShieldContext(current_weight=1.0, drawdown=0.0, shockwave=1.0)
    shield_res = shield.project(0.70, ctx)
    safe_lo, safe_hi, _, _ = shield.safe_box(ctx)
    dec = risk.check(snap, "BTC/USDT", shield_res.weight, safe_bounds=(safe_lo, safe_hi))
    assert dec.adjusted_target_weight <= safe_hi + 1e-9
    assert shield.check(dec.adjusted_target_weight, ctx) is True


def test_end_to_end_future_mutation_invariance_with_trained_models() -> None:
    """M6 修复验证：先在独立前段切分上真实训练 DiT 与 RL，再检验评估期 <= cutoff_ns 未来扰动不变性。"""
    bars_a = list(generate_regime_bars(num_bars=220, seed=77))
    dit_bars = bars_a[:90]
    rl_bars = bars_a[90:155]
    eval_bars_a = bars_a[155:]
    eval_bars_b = list(eval_bars_a)

    cutoff_idx = 30
    cutoff_ns = eval_bars_a[cutoff_idx].available_ns
    for idx in range(cutoff_idx + 1, len(eval_bars_b)):
        b = eval_bars_b[idx]
        eval_bars_b[idx] = type(b)(
            instrument=b.instrument,
            event_ns=b.event_ns,
            available_ns=b.available_ns,
            open=b.open * 4.0,
            high=b.high * 4.5,
            low=b.low * 3.5,
            close=b.close * 4.0,
            volume=b.volume * 80.0,
            revision=b.revision,
            sequence=b.sequence,
            funding_rate=b.funding_rate,
            spread_bps=b.spread_bps,
        )

    cfg = PipelineConfig(
        window_size=20,
        hidden_dim=64,
        num_heads=4,
        dit_epochs=2,
        rl_episodes=2,
        device="cpu",
    )
    pipeline = EndToEndPipeline(SIMPLE_MOMENTUM_STRATEGY_DSL, pipeline_config=cfg)
    pipeline.train_causal_dit(dit_bars)
    pipeline.train_virtual_rl(rl_bars)

    _, env_a = pipeline.evaluate_walkforward(eval_bars_a)
    _, env_b = pipeline.evaluate_walkforward(eval_bars_b)

    recs_a = [r for r in env_a.records if r.decision_ns <= cutoff_ns]
    recs_b = [r for r in env_b.records if r.decision_ns <= cutoff_ns]
    assert len(recs_a) >= 10
    assert len(recs_a) == len(recs_b)
    for ra, rb in zip(recs_a, recs_b, strict=True):
        assert ra.observation_hash == rb.observation_hash
        assert np.isclose(ra.predicted_return, rb.predicted_return, rtol=1e-6, atol=1e-7)
        assert np.isclose(ra.shielded_target_weight, rb.shielded_target_weight, rtol=1e-6, atol=1e-7)


def test_amplitude_preserving_causal_dit_target_causality_and_energy() -> None:
    """验证保幅因果 DiT 目标严格因果且不压缩信号能量。"""
    from financetransform.pipeline.workflow import _build_amplitude_preserving_causal_target

    rng = np.random.default_rng(1234)
    t_len, n_feat = 32, 6
    t = np.linspace(0.0, 4.0 * np.pi, t_len)
    raw = np.zeros((t_len, n_feat), dtype=np.float32)
    raw[:, 0] = np.sin(t) + 0.25 * rng.standard_normal(t_len)
    raw[:, 1] = np.linspace(-1.0, 1.0, t_len) + 0.1 * rng.standard_normal(t_len)
    raw[:, 2] = 0.0  # 常量零通道
    raw[:, 3] = 2.5  # 非零常量通道
    raw[:, 4] = np.cos(0.5 * t)
    raw[20, 5] = 1.0  # 单点冲击

    target_a = _build_amplitude_preserving_causal_target(raw)
    assert target_a.shape == raw.shape
    assert np.all(np.isfinite(target_a))
    np.testing.assert_allclose(target_a[:, 2], 0.0, atol=1e-6)
    np.testing.assert_allclose(target_a[:, 3], 2.5, atol=1e-6)

    # 严格因果性：修改 cutoff 之后的数据，<= cutoff 的去噪目标逐元素一致
    cutoff = 15
    mutated = raw.copy()
    mutated[cutoff + 1 :] = raw[cutoff + 1 :] * -9.0 + 42.0
    target_b = _build_amplitude_preserving_causal_target(mutated)
    np.testing.assert_array_equal(target_a[: cutoff + 1], target_b[: cutoff + 1])

    # 保幅性：能量显著高于重度 alpha_ema=0.35 衰减目标
    ema = raw.copy()
    for i in range(1, t_len):
        ema[i] = 0.35 * raw[i] + 0.65 * ema[i - 1]
    assert float(np.std(target_a[4:, 0])) > float(np.std(ema[4:, 0]))
    assert float(np.std(target_a[4:, 0])) >= 0.8 * float(np.std(raw[4:, 0]))


def test_rl_episode_bars_segment_sampling_and_action_deadband() -> None:
    """验证长序列 RL 片段分层采样、默认奖励解耦与死区不突破护盾边界。"""
    bars = generate_regime_bars(num_bars=340, seed=321)
    dit_bars = bars[:80]
    rl_bars = bars[80:260]
    eval_bars = bars[260:]

    cfg = PipelineConfig(
        window_size=20,
        hidden_dim=48,
        num_heads=4,
        dit_layers=1,
        dit_steps=8,
        dit_infer_steps=2,
        dit_epochs=2,
        rl_episodes=4,
        rl_episode_bars=60,
        turnover_penalty=0.0012,
        action_deadband=0.04,
        num_loops=2,
        grad_last_k_loops=1,
        device="cpu",
        seed=99,
    )
    pipeline = EndToEndPipeline(SPECTRAL_TREND_STRATEGY_DSL, pipeline_config=cfg)
    env = pipeline._make_env(rl_bars)
    assert env._prediction_penalty == 0.0
    assert env._turnover_penalty == pytest.approx(0.0012)

    pipeline.train_causal_dit(dit_bars)
    rl_stats = pipeline.train_virtual_rl(rl_bars)
    assert len(rl_stats) == 4
    starts = {int(s["segment_start"]) for s in rl_stats}
    assert len(starts) >= 2
    for s in rl_stats:
        assert 1 <= s["steps"] <= 60 - cfg.window_size

    summary, _ = pipeline.evaluate_walkforward(eval_bars)
    assert summary.steps > 10
    assert np.isfinite(summary.final_equity)

    # 死区在安全区间内抑制微小抖动，但在安全区间收窄时绝不阻碍减仓
    normal_ctx = ShieldContext(current_weight=0.50, drawdown=0.0, shockwave=0.0)
    lo_n, hi_n, _, _ = pipeline.strategy.shield.safe_box(normal_ctx)
    assert pipeline._apply_action_deadband(0.52, 0.50, lo_n, hi_n, normal_ctx) == pytest.approx(0.50)
    assert pipeline._apply_action_deadband(0.60, 0.50, lo_n, hi_n, normal_ctx) == pytest.approx(0.60)

    shock_ctx = ShieldContext(current_weight=0.40, drawdown=0.0, shockwave=1.0)
    lo_s, hi_s, _, _ = pipeline.strategy.shield.safe_box(shock_ctx)
    # 模拟 prev_weight 略高于当前安全上限 hi_s（差值小于 deadband），必须服从安全上限
    prev_above = hi_s + 0.02
    assert pipeline._apply_action_deadband(hi_s, prev_above, lo_s, hi_s, shock_ctx) == pytest.approx(hi_s)


def test_market_loader_multipage_binance_and_5y_yahoo() -> None:
    """验证 Binance 4000+ 根 1h 分页与瞬态重试，以及 Yahoo 5y (~1250 日线) 加载。"""
    import json
    import urllib.parse

    from financetransform.data import fetch_binance_klines, fetch_yahoo_klines

    total_available = 5000
    hour_ms = 3_600_000
    base_ms = 1_700_000_000_000
    all_rows = [
        [
            base_ms + i * hour_ms,
            f"{30000.0 + i * 0.5:.2f}",
            f"{30050.0 + i * 0.5:.2f}",
            f"{29950.0 + i * 0.5:.2f}",
            f"{30010.0 + i * 0.5:.2f}",
            "120.0",
            base_ms + (i + 1) * hour_ms - 1,
        ]
        for i in range(total_available)
    ]

    calls = {"count": 0, "failed_once": False}

    def fake_binance_get(url: str, _timeout: float) -> bytes:
        calls["count"] += 1
        if calls["count"] == 2 and not calls["failed_once"]:
            calls["failed_once"] = True
            raise TimeoutError("simulated transient timeout")
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
        limit = int(qs["limit"][0])
        end_time = int(qs["endTime"][0]) if "endTime" in qs else None
        eligible = all_rows if end_time is None else [r for r in all_rows if r[0] <= end_time]
        return json.dumps(eligible[-limit:]).encode("utf-8")

    btc_bars = fetch_binance_klines(
        "BTCUSDT",
        interval="1h",
        total_bars=4320,
        now_ms=base_ms + (total_available + 1) * hour_ms,
        http_get=fake_binance_get,
    )
    assert len(btc_bars) == 4320
    assert calls["failed_once"] is True
    assert calls["count"] >= 6  # 至少 5 页 + 1 次重试
    assert btc_bars[0].sequence == 0 and btc_bars[-1].sequence == 4319
    assert all(btc_bars[i].available_ns < btc_bars[i + 1].available_ns for i in range(len(btc_bars) - 1))

    # Yahoo 5y (~1255 日线)
    day_s = 86_400
    n_days = 1255
    ts_list = [1_580_000_000 + i * day_s for i in range(n_days)]
    yahoo_payload = {
        "chart": {
            "result": [
                {
                    "timestamp": ts_list,
                    "indicators": {
                        "quote": [
                            {
                                "open": [400.0 + i * 0.1 for i in range(n_days)],
                                "high": [402.0 + i * 0.1 for i in range(n_days)],
                                "low": [398.0 + i * 0.1 for i in range(n_days)],
                                "close": [401.0 + i * 0.1 for i in range(n_days)],
                                "volume": [1_000_000.0] * n_days,
                            }
                        ]
                    },
                }
            ]
        }
    }
    seen_urls: list[str] = []

    def fake_yahoo_get(url: str, _timeout: float) -> bytes:
        seen_urls.append(url)
        return json.dumps(yahoo_payload).encode("utf-8")

    spy_bars = fetch_yahoo_klines(
        "SPY",
        range_="5y",
        interval="1d",
        now_ms=(ts_list[-1] + 2 * day_s) * 1000,
        http_get=fake_yahoo_get,
    )
    assert "range=5y" in seen_urls[0] and "interval=1d" in seen_urls[0]
    assert len(spy_bars) == n_days
    feed = PointInTimeDataFeed(spy_bars)
    assert len(feed.decision_times("SPY")) == n_days


def test_institutional_vol_targeting_and_confidence_gating() -> None:
    """验证全球量化常用因果波动率目标缩放、信噪比成本门控及机构级绩效指标输出。"""
    bars = generate_regime_bars(num_bars=260, seed=77)
    cfg = PipelineConfig(
        window_size=20,
        hidden_dim=48,
        num_heads=4,
        dit_layers=1,
        dit_steps=8,
        dit_infer_steps=2,
        dit_epochs=2,
        rl_episodes=2,
        target_volatility=0.006,
        min_confidence_ratio=0.15,
        num_loops=2,
        grad_last_k_loops=1,
        device="cpu",
    )
    pipeline = EndToEndPipeline(SPECTRAL_TREND_STRATEGY_DSL, pipeline_config=cfg)

    # 高波动下缩放缩小敞口，低波动下放大（受 1.25 上限约束）
    low_vol_hist = np.zeros((20, 7), dtype=np.float64)
    low_vol_hist[1:, 3] = 0.001
    high_vol_hist = np.zeros((20, 7), dtype=np.float64)
    high_vol_hist[1:, 3] = np.where(np.arange(19) % 2 == 0, 0.03, -0.03)
    w_low = pipeline._apply_institutional_overlay(0.5, 0.0, low_vol_hist, pred_ret=0.01, pred_unc=0.02)
    w_high = pipeline._apply_institutional_overlay(0.5, 0.0, high_vol_hist, pred_ret=0.01, pred_unc=0.02)
    assert abs(w_high) < abs(w_low)

    # 低置信度时拒绝放大/反向开仓（保持 prev_weight），高置信度时放行
    blocked = pipeline._apply_institutional_overlay(0.6, 0.2, low_vol_hist, pred_ret=0.001, pred_unc=0.02)
    assert blocked == pytest.approx(0.2)
    allowed = pipeline._apply_institutional_overlay(0.6, 0.2, low_vol_hist, pred_ret=0.01, pred_unc=0.02)
    assert allowed > 0.2

    pipeline.train_causal_dit(bars[:90])
    pipeline.train_virtual_rl(bars[90:180])
    summary, _ = pipeline.evaluate_walkforward(bars[180:])
    assert summary.total_fees >= 0.0
    assert np.isfinite(summary.gross_pnl)
    assert np.isfinite(summary.sortino_like)
    assert np.isfinite(summary.calmar_like)
    assert summary.profit_factor >= 0.0
    assert summary.total_turnover >= 0.0


def test_pruned_best_preset_end_to_end() -> None:
    """验证消融精简最优配置 PipelineConfig.pruned_best() 可完整执行训练与样本外评估。"""
    bars = generate_regime_bars(num_bars=180, seed=55)
    cfg = PipelineConfig.pruned_best(
        window_size=16,
        hidden_dim=48,
        supervised_epochs=2,
        device="cpu",
    )
    pipeline = EndToEndPipeline(SPECTRAL_TREND_STRATEGY_DSL, pipeline_config=cfg)
    assert pipeline.train_causal_dit(bars[:60]) == [0.0]
    assert pipeline.train_virtual_rl(bars[60:120]) == []
    summary, _ = pipeline.evaluate_walkforward(bars[120:])
    assert summary.steps > 10
    assert np.isfinite(summary.final_equity)
    assert np.isfinite(summary.prediction_mse)


def test_extensible_strategy_registry_file_and_python_plugins(tmp_path) -> None:
    """验证策略不写死：支持注册名、.dsl 文件、BasePythonStrategy、函数接入与未来泄露拦截。"""
    from financetransform.pipeline import (
        BasePythonStrategy,
        list_strategies,
        register_strategy,
    )
    from financetransform.strategy.verifier import CausalityError, HardLimits

    names = list_strategies()
    assert {"spectral_trend", "buy_low_sell_high", "volatility_breakout", "equity_long_timing"}.issubset(names)

    # 1) 按注册名加载（如新增的 volatility_breakout）
    bars = generate_regime_bars(num_bars=160, seed=71)
    cfg = PipelineConfig.pruned_best(window_size=16, hidden_dim=48, supervised_epochs=2, device="cpu")
    p_reg = EndToEndPipeline("volatility_breakout", pipeline_config=cfg)
    assert p_reg.strategy.spec.name == "VolatilityBreakout"

    # 2) 从自定义 .dsl 文件加载
    dsl_file = tmp_path / "custom_momentum.dsl"
    dsl_file.write_text(
        """
strategy CustomFileMomentum {
  parameters { win : int := 6 in [3, 20]; }
  preconditions { require has_liq : volume > 0; }
  alpha_expr := tanh(0.7 * med_slope + 0.3 * ts_zscore(close, win));
  invariants {
    hard h_lev : max_leverage <= 1.0;
    hard h_pos : max_position <= 0.75;
    hard h_min : min_position >= -0.75;
    hard h_short : allow_short == true;
    hard h_turn : max_turnover <= 0.5;
    hard h_dd : max_drawdown <= 0.25;
    hard h_shk : shock_threshold <= 0.9;
  }
  sizing { target := clip(alpha, -1.0, 1.0); scale := 1.0; }
}
""",
        encoding="utf-8",
    )
    p_file = EndToEndPipeline(dsl_file, pipeline_config=cfg)
    assert p_file.strategy.spec.name == "CustomFileMomentum"
    assert p_file.strategy.shield.limits.max_position == pytest.approx(0.75)

    # 3) 纯 Python 自定义策略类（含只做多 HardLimits 与注册中心接入）
    class CausalTrendPython(BasePythonStrategy):
        name = "CustomCausalTrendPy"
        limits = HardLimits(
            max_leverage=1.0,
            max_position=0.80,
            min_position=0.0,
            allow_short=False,
            max_turnover=0.5,
            max_drawdown=0.20,
            shock_threshold=0.90,
        )

        def compute_alpha(self, close, volume, *, open_=None, high=None, low=None, features=None):
            ret = np.zeros_like(close, dtype=np.float64)
            if len(close) > 1:
                ret[1:] = np.diff(np.log(np.maximum(close, 1e-8)))
            return 0.4 + 0.4 * np.tanh(ret * 25.0)

    register_strategy("custom_py_trend_test", CausalTrendPython(), overwrite=True)
    p_py = EndToEndPipeline("custom_py_trend_test", pipeline_config=cfg)
    assert p_py.strategy.causality_proof.ok is True
    assert p_py.looped_model.config.action_bounds == pytest.approx((0.0, 0.80))
    p_py.train_causal_dit(bars[:50])
    p_py.train_virtual_rl(bars[50:105])
    summary, _ = p_py.evaluate_walkforward(bars[105:])
    assert np.isfinite(summary.final_equity)

    # 4) 自动拦截包含未来函数的 Python 策略
    def leaky_python_strategy(close, volume, **_kw):
        return np.tanh((close - np.mean(close)) / (np.std(close) + 1e-8))  # 使用全序列均值 -> 泄露未来

    with pytest.raises(CausalityError):
        EndToEndPipeline(leaky_python_strategy, pipeline_config=cfg)



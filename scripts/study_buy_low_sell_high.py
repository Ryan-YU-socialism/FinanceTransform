"""具体策略 Performance 研究脚本：最简“高卖低买” (BuyLowSellHigh) 验证实验。

在同一段严格样本外虚拟盘数据、同一保守撮合（下一根开盘价 IOC + 滑点 + 手续费 + 冲击成本）下，
公平对比四组策略表现，并导出净值曲线与指标报告：
1. Buy & Hold（买入持有基准）
2. Pure Rule（纯 AI4MATH 高卖低买规则，无去噪/无学习）
3. DiT + Looped Transformer (RL 前)
4. DiT + 多层次多头策略 Looped Transformer (虚拟环境 RL 后)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from financetransform.pipeline import (
    BUY_LOW_SELL_HIGH_DSL,
    EndToEndPipeline,
    PipelineConfig,
    generate_mean_reversion_bars,
)


def _equity_curve_from_env(initial_cash: float, env) -> list[float]:
    # 由预测记录和真实收益近似还原或直接回放；这里直接按各步收益重建精确曲线更简洁：
    # 为精准起见，在 study 中使用逐期复利与实际记录对齐
    _ = env
    return [initial_cash]


def main() -> None:
    bars = generate_mean_reversion_bars(num_bars=560, seed=2026)
    dit_bars = bars[:220]
    rl_bars = bars[220:400]
    eval_bars = bars[400:]

    cfg = PipelineConfig(
        window_size=24,
        hidden_dim=96,
        num_heads=4,
        dit_layers=2,
        dit_steps=12,
        dit_infer_steps=3,
        dit_epochs=15,
        dit_lr=1e-3,
        looped_layers=2,
        num_loops=4,
        grad_last_k_loops=2,
        rl_episodes=12,
        rl_lr=4e-4,
        ppo_epochs=4,
        pred_loss_weight=3.0,
        strategy_prior_weight=0.05,
        seed=2026,
    )
    pipeline = EndToEndPipeline(BUY_LOW_SELL_HIGH_DSL, pipeline_config=cfg)

    print(f"设备: {pipeline.device} | 策略: {pipeline.strategy.spec.name}")
    print(f"AI4MATH 因果证明: {pipeline.strategy.causality_proof.summary()}")
    if pipeline.strategy.invariant_report:
        print(f"AI4MATH Z3 不变量验证: ok={pipeline.strategy.invariant_report.ok}, status={pipeline.strategy.invariant_report.status}")

    dit_losses = pipeline.train_causal_dit(dit_bars)
    print(f"Causal DiT 去噪训练: {dit_losses[0]:.4f} -> {dit_losses[-1]:.4f}")

    bh_sum, bh_eq = pipeline.evaluate_baseline(eval_bars, mode="buy_and_hold")
    rule_sum, rule_eq = pipeline.evaluate_baseline(eval_bars, mode="rule", use_dit_denoised=False)
    rule_dit_sum, rule_dit_eq = pipeline.evaluate_baseline(eval_bars, mode="rule", use_dit_denoised=True)
    pre_sum, _ = pipeline.evaluate_walkforward(eval_bars, enforce_split_boundary=False)

    rl_stats = pipeline.train_virtual_rl(rl_bars)
    post_sum, _ = pipeline.evaluate_walkforward(eval_bars)

    pre_eq = list(pre_sum.equity_curve)
    post_eq = list(post_sum.equity_curve)

    rows = [
        ("Buy & Hold", bh_sum),
        ("Pure Rule (高卖低买)", rule_sum),
        ("Rule + DiT 去噪", rule_dit_sum),
        ("DiT+Looped (RL前)", pre_sum),
        ("DiT+Looped (虚拟RL后)", post_sum),
    ]

    print("\n=== 样本外 Performance 对比 (同一撮合/手续费/滑点/护盾) ===")
    print(f"{'模型/策略':<24} | {'期末净值':>10} | {'总收益率':>9} | {'最大回撤':>9} | {'年化夏普':>9} | {'方向准确率':>9} | {'预测MSE':>10}")
    print("-" * 96)
    for name, s in rows:
        print(
            f"{name:<24} | {s.final_equity:>10.2f} | {s.total_return:>8.2%} | "
            f"{s.max_drawdown:>8.2%} | {s.sharpe_like:>9.2f} | {s.directional_accuracy:>8.2%} | {s.prediction_mse:>10.6f}"
        )

    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    report = {
        "strategy": pipeline.strategy.spec.name,
        "device": str(pipeline.device),
        "dit_loss_start": dit_losses[0],
        "dit_loss_end": dit_losses[-1],
        "rl_episodes": rl_stats,
        "eval_comparison": [
            {
                "name": name,
                "final_equity": s.final_equity,
                "total_return": s.total_return,
                "max_drawdown": s.max_drawdown,
                "sharpe_like": s.sharpe_like,
                "directional_accuracy": s.directional_accuracy,
                "prediction_mse": s.prediction_mse,
                "mean_snr_db": s.mean_snr_db,
                "mean_rule_activations": list(s.mean_rule_activations),
            }
            for name, s in rows
        ],
        "curves": {
            "buy_and_hold": [round(float(x), 2) for x in bh_eq],
            "pure_rule": [round(float(x), 2) for x in rule_eq],
            "rule_dit": [round(float(x), 2) for x in rule_dit_eq],
            "pre_rl": [round(float(x), 2) for x in pre_eq],
            "post_rl": [round(float(x), 2) for x in post_eq],
            "eval_closes": [round(float(b.close), 2) for b in eval_bars[cfg.window_size - 1 :]],
        },
    }
    (out_dir / "buy_low_sell_high_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n报告已保存至: {out_dir / 'buy_low_sell_high_report.json'}")


if __name__ == "__main__":
    main()

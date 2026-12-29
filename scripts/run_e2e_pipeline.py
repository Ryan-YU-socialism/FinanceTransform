"""一键运行端到端闭环演示（支持任意已注册策略名、.dsl 策略文件或自定义策略）：
给定 AI4MATH 形式化策略 / 自定义因果策略 -> 多尺度因果信号处理 (+ Causal DiT)
-> Quant Transformer 监督校准 / 虚拟盘 RL -> 严格样本外真实结果对比
-> Paper 完整成交与资金费闭环校验。
"""

from __future__ import annotations

import argparse
import json

from financetransform.causal import PointInTimeDataFeed
from financetransform.execution import LocalPaperAdapter
from financetransform.pipeline import (
    EndToEndPipeline,
    LivePaperRunner,
    PipelineConfig,
    generate_regime_bars,
    list_strategies,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="FinanceTransform 可扩展策略端到端演示")
    parser.add_argument(
        "--strategy",
        type=str,
        default="spectral_trend",
        help="策略注册名或 .dsl 文件路径（默认 spectral_trend）",
    )
    parser.add_argument("--list-strategies", action="store_true", help="列出所有内置已注册策略并退出")
    parser.add_argument("--pruned", action="store_true", help="使用 P2 UltraLite 精简配置")
    args = parser.parse_args()

    if args.list_strategies:
        print("可用内置策略:", ", ".join(list_strategies()))
        return

    bars = generate_regime_bars(num_bars=320, seed=42)
    # 严格按时间顺序切分，禁止后续阶段与前序阶段重叠
    dit_bars = bars[:140]
    rl_bars = bars[140:230]
    eval_bars = bars[230:]

    if args.pruned:
        cfg = PipelineConfig.pruned_best(window_size=24, supervised_epochs=6)
    else:
        cfg = PipelineConfig(
            window_size=24,
            dit_epochs=6,
            rl_episodes=3,
            num_loops=4,
            grad_last_k_loops=2,
        )
    pipeline = EndToEndPipeline(args.strategy, pipeline_config=cfg)

    print(f"[1/4] 设备: {pipeline.device}")
    print(
        f"      策略: {pipeline.strategy.spec.name} | "
        f"因果证明={pipeline.strategy.causality_proof.ok} (warmup={pipeline.strategy.causality_proof.warmup}) | "
        f"Z3一致性={pipeline.strategy.invariant_report.ok if pipeline.strategy.invariant_report else False}"
    )

    dit_losses = pipeline.train_causal_dit(dit_bars)
    print(f"[2/4] Causal DiT 去噪预训练完成: 初始Loss={dit_losses[0]:.5f} -> 末轮Loss={dit_losses[-1]:.5f}")

    pre_summary, _ = pipeline.evaluate_walkforward(eval_bars, enforce_split_boundary=False)
    rl_stats = pipeline.train_virtual_rl(rl_bars)
    post_summary, _ = pipeline.evaluate_walkforward(eval_bars)

    print(f"[3/4] 虚拟环境 RL 训练完成 ({len(rl_stats)} episodes): {json.dumps(rl_stats, ensure_ascii=False)}")
    print("[4/4] 样本外虚拟盘验证对比:")
    print(
        f"      RL前: final_equity={pre_summary.final_equity:.2f}, ret={pre_summary.total_return:.4%}, "
        f"max_dd={pre_summary.max_drawdown:.4%}, pred_mse={pre_summary.prediction_mse:.6f}, "
        f"dir_acc={pre_summary.directional_accuracy:.2%}, snr_db={pre_summary.mean_snr_db:.2f}"
    )
    print(
        f"      RL后: final_equity={post_summary.final_equity:.2f}, ret={post_summary.total_return:.4%}, "
        f"max_dd={post_summary.max_drawdown:.4%}, pred_mse={post_summary.prediction_mse:.6f}, "
        f"dir_acc={post_summary.directional_accuracy:.2%}, snr_db={post_summary.mean_snr_db:.2f}, "
        f"rule_act(hard/alpha/soft)={tuple(round(x, 3) for x in post_summary.mean_rule_activations)}"
    )

    # Paper 同构下单 + 下一根行情撮合与资金费结算闭环验证
    feed = PointInTimeDataFeed(eval_bars)
    decision_bar = eval_bars[-2]
    settle_bar = eval_bars[-1]
    view = feed.view(decision_bar.instrument, decision_bar.available_ns, window=cfg.window_size)
    runner = LivePaperRunner(pipeline, LocalPaperAdapter())
    live_res = runner.decide_and_submit(view)
    snap, events = runner.settle_on_bar(settle_bar)
    print(
        f"[Paper 闭环验证] pred_return={live_res['pred_return']:.6f}, "
        f"shielded_weight={live_res['shielded_weight']:.4f}, "
        f"fills={len(events)}, settled_equity={snap.equity:.2f}, positions={snap.positions}"
    )


if __name__ == "__main__":
    main()

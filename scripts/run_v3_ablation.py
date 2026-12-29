"""FinanceTransform V3 多市场验证与系统性模块消融实验脚本。

使用本地已缓存的真实长周期历史行情（严格 Purged Embargo=24 隔离切分）：
1. 加密资产 1h（4320 根）：BTC/USDT、ETH/USDT
2. 全球股市日线（5 年）：A股 510300.SH、港股 0700.HK、美股 SPY / QQQ

支持两大模式：
- `--mode benchmark`: 对比 V3 完整版与各基线（Buy&Hold / Pure Rule / V2 等）
- `--mode ablation`: 运行全套组件消融（逐项剔除/关闭一个组件），量化每项模块的边际贡献与可精简项。
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from financetransform.data import load_bars_json
from financetransform.domain import PointInTimeBar
from financetransform.pipeline import (
    BUY_LOW_SELL_HIGH_DSL,
    EQUITY_LONG_TIMING_DSL,
    SPECTRAL_TREND_STRATEGY_DSL,
    EndToEndPipeline,
    PipelineConfig,
)


def _load_scenarios(cache_dir: Path) -> list[dict]:
    btc_bars = load_bars_json(cache_dir / "binance_btcusdt_1h_4320.json")
    eth_bars = load_bars_json(cache_dir / "binance_ethusdt_1h_4320.json")
    a510300_bars = load_bars_json(cache_dir / "em_510300_1d.json")
    a159915_bars = load_bars_json(cache_dir / "em_159915_1d.json")
    hk0700_bars = load_bars_json(cache_dir / "yahoo_0700hk_1d_5y.json")
    hk2800_bars = load_bars_json(cache_dir / "yahoo_2800hk_1d_5y.json")
    spy_bars = load_bars_json(cache_dir / "yahoo_spy_1d_5y.json")
    qqq_bars = load_bars_json(cache_dir / "yahoo_qqq_1d_5y.json")

    embargo = 24
    scenarios: list[dict] = []

    def add_crypto(name: str, bars: tuple[PointInTimeBar, ...], dsl: str) -> None:
        dit_end = min(1200, len(bars) // 3)
        rl_end = min(3576, len(bars) - 720 - embargo)
        scenarios.append(
            {
                "name": name,
                "dsl": dsl,
                "bars": bars,
                "dit_end": dit_end,
                "rl_end": rl_end,
                "embargo": embargo,
                "target_vol": 0.008,
                "ann": None,
                "rl_ep_bars": 320,
                "rl_eps": 8,
            }
        )

    def add_equity(name: str, bars: tuple[PointInTimeBar, ...], target_vol: float) -> None:
        n = len(bars)
        dit_end = min(400, n // 3)
        eval_len = min(300, max(220, n // 4))
        rl_end = n - eval_len - embargo
        scenarios.append(
            {
                "name": name,
                "dsl": EQUITY_LONG_TIMING_DSL,
                "bars": bars,
                "dit_end": dit_end,
                "rl_end": rl_end,
                "embargo": embargo,
                "target_vol": target_vol,
                "ann": 252.0,
                "rl_ep_bars": 280,
                "rl_eps": 6,
            }
        )

    add_crypto("BTC_1h_Spectral", btc_bars, SPECTRAL_TREND_STRATEGY_DSL)
    add_crypto("BTC_1h_BuyLowSellHigh", btc_bars, BUY_LOW_SELL_HIGH_DSL)
    add_crypto("ETH_1h_Spectral", eth_bars, SPECTRAL_TREND_STRATEGY_DSL)
    add_equity("CN_510300_1d", a510300_bars, 0.011)
    add_equity("CN_159915_1d", a159915_bars, 0.015)
    add_equity("HK_2800_1d", hk2800_bars, 0.013)
    add_equity("HK_0700_1d", hk0700_bars, 0.018)
    add_equity("US_SPY_1d", spy_bars, 0.011)
    add_equity("US_QQQ_1d", qqq_bars, 0.014)
    return scenarios


def _build_cfg(sc: dict, *, fast: bool = False, **overrides: object) -> PipelineConfig:
    base = PipelineConfig(
        window_size=24,
        hidden_dim=96,
        num_heads=4,
        dit_layers=2,
        dit_steps=12,
        dit_infer_steps=3,
        dit_epochs=6 if fast else 10,
        dit_batch_size=32,
        dit_lr=1e-3,
        looped_layers=2,
        num_loops=4,
        grad_last_k_loops=2,
        supervised_epochs=8 if fast else 10,
        supervised_lr=8e-4,
        sharpe_loss_weight=0.25,
        direction_loss_weight=0.25,
        use_rl_finetune=True,
        rl_episodes=min(4, sc["rl_eps"]) if fast else sc["rl_eps"],
        rl_episode_bars=min(240, sc["rl_ep_bars"]) if fast else sc["rl_ep_bars"],
        rl_lr=2.5e-4,
        ppo_epochs=3,
        turnover_penalty=0.0015,
        action_deadband=0.05,
        execution_inertia=0.50,
        target_volatility=sc["target_vol"],
        min_confidence_ratio=0.03,
        pred_loss_weight=3.0,
        strategy_prior_weight=0.25,
        annualization_periods=sc["ann"],
        seed=2026,
    )
    return replace(base, **overrides)


def evaluate_variant(
    variant_name: str,
    scenarios: list[dict],
    overrides: dict[str, object],
    *,
    include_baselines: bool = False,
    fast: bool = False,
) -> dict:
    t0 = time.perf_counter()
    rows: list[dict] = []
    for sc in scenarios:
        bars = sc["bars"]
        emb = sc["embargo"]
        dit_bars = bars[: sc["dit_end"]]
        rl_bars = bars[sc["dit_end"] + emb : sc["rl_end"]]
        eval_bars = bars[sc["rl_end"] + emb :]

        cfg = _build_cfg(sc, fast=fast, **overrides)
        pipe = EndToEndPipeline(sc["dsl"], pipeline_config=cfg)
        pipe.train_causal_dit(dit_bars)
        pipe.train_virtual_rl(rl_bars)
        post_sum, _ = pipe.evaluate_walkforward(eval_bars)

        row = {
            "scenario": sc["name"],
            "return": post_sum.total_return,
            "sharpe": post_sum.sharpe_like,
            "calmar": post_sum.calmar_like,
            "max_dd": post_sum.max_drawdown,
            "turnover": post_sum.total_turnover,
            "fees": post_sum.total_fees,
            "dir_acc": post_sum.directional_accuracy,
            "pred_mse": post_sum.prediction_mse,
        }
        if include_baselines:
            bh_sum, _ = pipe.evaluate_baseline(eval_bars, mode="buy_and_hold")
            rule_sum, _ = pipe.evaluate_baseline(eval_bars, mode="rule", use_dit_denoised=False)
            row["bh_return"] = bh_sum.total_return
            row["bh_sharpe"] = bh_sum.sharpe_like
            row["bh_max_dd"] = bh_sum.max_drawdown
            row["rule_return"] = rule_sum.total_return
            row["rule_sharpe"] = rule_sum.sharpe_like
            row["excess_vs_bh"] = post_sum.total_return - bh_sum.total_return
        rows.append(row)

    elapsed = time.perf_counter() - t0
    agg = {
        "variant": variant_name,
        "elapsed_s": round(elapsed, 2),
        "mean_return": float(np.mean([r["return"] for r in rows])),
        "mean_sharpe": float(np.mean([r["sharpe"] for r in rows])),
        "mean_calmar": float(np.mean([r["calmar"] for r in rows])),
        "mean_max_dd": float(np.mean([r["max_dd"] for r in rows])),
        "mean_turnover": float(np.mean([r["turnover"] for r in rows])),
        "mean_dir_acc": float(np.mean([r["dir_acc"] for r in rows])),
        "win_count_positive_ret": int(sum(1 for r in rows if r["return"] > 0.0)),
        "scenarios": rows,
    }
    return agg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["benchmark", "ablation", "pruned"], default="ablation")
    parser.add_argument("--subset", choices=["ablation4", "core", "all"], default="core")
    parser.add_argument("--strategy", type=str, default="", help="可选：用任意注册策略名或 .dsl 文件路径覆盖默认策略")
    parser.add_argument("--fast", action="store_true", help="消融快速模式 (dit=6, sup=8, rl=4)")
    parser.add_argument("--variants", type=str, default="", help="逗号分隔的消融编号前缀过滤，如 00,01,02")
    parser.add_argument("--out", type=str, default="", help="自定义输出 JSON 路径")
    args = parser.parse_args()

    all_scenarios = _load_scenarios(Path("data/cache"))
    if args.strategy.strip():
        for sc in all_scenarios:
            sc["dsl"] = args.strategy.strip()
    if args.subset == "ablation4":
        keep = {"BTC_1h_Spectral", "CN_510300_1d", "HK_0700_1d", "US_SPY_1d"}
        scenarios = [s for s in all_scenarios if s["name"] in keep]
    elif args.subset == "core":
        keep = {"BTC_1h_Spectral", "ETH_1h_Spectral", "CN_510300_1d", "HK_0700_1d", "US_SPY_1d", "US_QQQ_1d"}
        scenarios = [s for s in all_scenarios if s["name"] in keep]
    else:
        scenarios = all_scenarios

    if args.mode == "pruned":
        pruned_specs: list[tuple[str, dict[str, object]]] = [
            (
                "P1_NoDiT_NoDiff_SupOnly",
                {"use_dit_denoiser": False, "use_diff_attention": False, "use_rl_finetune": False},
            ),
            (
                "P2_UltraLite_1Loop_NoStratXA_SupOnly",
                {
                    "use_dit_denoiser": False,
                    "use_diff_attention": False,
                    "use_rl_finetune": False,
                    "num_loops": 1,
                    "grad_last_k_loops": 1,
                    "use_strategy_cross_attn": False,
                },
            ),
            (
                "P3_NoDiT_NoDiff_WithRL",
                {"use_dit_denoiser": False, "use_diff_attention": False, "use_rl_finetune": True},
            ),
        ]
        pruned_res: list[dict] = []
        for pname, pov in pruned_specs:
            res = evaluate_variant(pname, scenarios, pov, include_baselines=(pname == "P1_NoDiT_NoDiff_SupOnly"))
            pruned_res.append(res)
            print(
                f"{pname:<38} | Ret={res['mean_return']:>+6.2%} | Sharpe={res['mean_sharpe']:>+5.2f} | "
                f"Calmar={res['mean_calmar']:>+5.2f} | DD={res['mean_max_dd']:>5.2%} | "
                f"Dir={res['mean_dir_acc']:>5.2%} | Turn={res['mean_turnover']:>5.2f} | Time={res['elapsed_s']}s",
                flush=True,
            )
            for r in res["scenarios"]:
                print(
                    f"    {r['scenario']:<20} | Ret={r['return']:>+6.2%} | Sharpe={r['sharpe']:>+5.2f} | "
                    f"DD={r['max_dd']:>5.2%} | Dir={r['dir_acc']:>5.2%} | Turn={r['turnover']:>5.2f}",
                    flush=True,
                )
        out_path = Path(args.out) if args.out else Path("artifacts/v3_pruned_comparison.json")
        out_path.write_text(json.dumps({"results": pruned_res}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n精简版对比已保存至: {out_path}")
        return

    if args.mode == "benchmark":
        v3_res = evaluate_variant("V3_Full", scenarios, {}, include_baselines=True)
        out = {"v3": v3_res}
        out_path = Path(args.out) if args.out else Path("artifacts/v3_core_benchmark.json")
        out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"\nV3 Full ({len(scenarios)} scenarios, {v3_res['elapsed_s']}s) | "
            f"Ret={v3_res['mean_return']:+.2%} | Sharpe={v3_res['mean_sharpe']:+.2f} | "
            f"Calmar={v3_res['mean_calmar']:+.2f} | MaxDD={v3_res['mean_max_dd']:.2%} | "
            f"DirAcc={v3_res['mean_dir_acc']:.2%} | Turn={v3_res['mean_turnover']:.2f} | Pos={v3_res['win_count_positive_ret']}/{len(scenarios)}"
        )
        for r in v3_res["scenarios"]:
            print(
                f"  {r['scenario']:<22} | Ret={r['return']:>+6.2%} (B&H {r['bh_return']:>+6.2%}, Rule {r['rule_return']:>+6.2%}) | "
                f"Sharpe={r['sharpe']:>+5.2f} | DD={r['max_dd']:>5.2%} | Dir={r['dir_acc']:>5.2%} | Turn={r['turnover']:>5.2f}"
            )
        return

    # 消融矩阵：逐项剔除核心组件，检验每个模块的真实贡献
    ablation_specs: list[tuple[str, dict[str, object]]] = [
        ("00_V3_Full", {}),
        ("01_No_CausalDiT", {"use_dit_denoiser": False}),
        ("02_No_FeatureGate_MASTER", {"use_feature_gate": False}),
        ("03_No_CIBranch_PatchTST", {"use_ci_branch": False}),
        ("04_No_MultiScaleDecomp_DLinear", {"use_multiscale_decomp": False}),
        ("05_No_InvertedVariate_iTrans", {"use_inverted_variate": False}),
        ("06_No_DiffAttention", {"use_diff_attention": False}),
        ("07_No_Looping_1Loop", {"num_loops": 1, "grad_last_k_loops": 1}),
        ("08_No_StrategyCrossAttn", {"use_strategy_cross_attn": False}),
        ("09_No_RL_SupervisedOnly", {"use_rl_finetune": False, "rl_episodes": 0}),
        ("10_No_SupervisedPretrain_RLOnly", {"supervised_epochs": 0}),
        ("11_No_VolTarget_NoConfGate", {"target_volatility": None, "min_confidence_ratio": 0.0}),
    ]

    prefixes = {p.strip() for p in args.variants.split(",") if p.strip()}
    if prefixes:
        ablation_specs = [(n, ov) for n, ov in ablation_specs if n.split("_", 1)[0] in prefixes]

    results: list[dict] = []
    for name, ov in ablation_specs:
        res = evaluate_variant(name, scenarios, ov, include_baselines=(name == "00_V3_Full"), fast=args.fast)
        results.append(res)
        print(
            f"{name:<32} | Ret={res['mean_return']:>+6.2%} | Sharpe={res['mean_sharpe']:>+5.2f} | "
            f"Calmar={res['mean_calmar']:>+5.2f} | DD={res['mean_max_dd']:>5.2%} | "
            f"Dir={res['mean_dir_acc']:>5.2%} | Turn={res['mean_turnover']:>5.2f} | Time={res['elapsed_s']}s",
            flush=True,
        )

    out_path = Path(args.out) if args.out else Path("artifacts/v3_ablation_report.json")
    out_path.write_text(json.dumps({"results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n消融报告已保存至: {out_path}")


if __name__ == "__main__":
    main()

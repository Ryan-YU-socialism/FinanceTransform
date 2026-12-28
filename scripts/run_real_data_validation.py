"""真实历史金融数据（全量新拉取 + 长周期 + 机构级绩效指标）端到端训练与样本外验证脚本。

参考全球量化对冲基金（Man AHL / Two Sigma / AQR / Marcos López de Prado）标准工程范式：
1. 强制从公开接口拉取最新截至当前已收盘的全新长周期真实行情（默认不使用旧缓存）：
   - Binance BTC/USDT 1h（4320 根 ≈ 6 个月）
   - Binance ETH/USDT 1h（4320 根 ≈ 6 个月，独立未调参币种盲测）
   - Yahoo Finance SPY 日线（5 年 ≈ 1255 个交易日）
2. Purged Embargo 隔离带：DiT 训练 / 虚拟 RL 训练 / 样本外测试之间预留 `embargo = window_size` 隔离期，
   确保任何滑窗/滤波算子无跨段重叠污染；
3. PatchTST (Causal RevIN + 因果 Patching + 通道独立) + MASTER (Market-Guided Feature Gate)
   + Causal Vol-Targeting + Cost-Aware Confidence Gating；
4. 在同一防偷看保守撮合（下一根开盘价 IOC + 5bps 手续费 + 2bps 滑点 + 冲击成本 + AI4MATH 护盾）下，
   输出包含超额收益、夏普、Sortino、Calmar、盈亏比、换手倍数、毛利与摩擦成本的机构级评估表。
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import json
from pathlib import Path

from financetransform.data import (
    fetch_binance_klines,
    fetch_yahoo_klines,
    load_bars_json,
    save_bars_json,
)
from financetransform.domain import PointInTimeBar
from financetransform.pipeline import (
    BUY_LOW_SELL_HIGH_DSL,
    SPECTRAL_TREND_STRATEGY_DSL,
    EndToEndPipeline,
    PipelineConfig,
)


def _ns_to_iso(ts_ns: int) -> str:
    return dt.datetime.fromtimestamp(ts_ns / 1e9, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _load_or_fetch_binance(
    cache_path: Path,
    *,
    symbol: str,
    interval: str = "1h",
    total_bars: int = 4320,
    refresh: bool = True,
) -> tuple[PointInTimeBar, ...]:
    if not refresh and cache_path.exists():
        bars = load_bars_json(cache_path)
        if len(bars) >= total_bars - 5:
            return bars
    bars = fetch_binance_klines(symbol=symbol, interval=interval, total_bars=total_bars, spread_bps=2.0)
    save_bars_json(cache_path, bars)
    return bars


def _load_or_fetch_yahoo(
    cache_path: Path,
    *,
    symbol: str = "SPY",
    range_: str = "5y",
    interval: str = "1d",
    min_bars: int = 1000,
    refresh: bool = True,
) -> tuple[PointInTimeBar, ...]:
    if not refresh and cache_path.exists():
        bars = load_bars_json(cache_path)
        if len(bars) >= min_bars:
            return bars
    bars = fetch_yahoo_klines(symbol=symbol, range_=range_, interval=interval, spread_bps=1.5)
    save_bars_json(cache_path, bars)
    return bars


def _run_scenario(
    title: str,
    dsl_text: str,
    bars: tuple[PointInTimeBar, ...],
    *,
    dit_end: int,
    rl_end: int,
    embargo: int,
    cfg: PipelineConfig,
) -> dict:
    dit_bars = bars[:dit_end]
    rl_bars = bars[dit_end + embargo : rl_end]
    eval_bars = bars[rl_end + embargo :]

    pipeline = EndToEndPipeline(dsl_text, pipeline_config=cfg)
    print(f"\n==================== {title} ====================")
    print(
        f"设备: {pipeline.device} | 品种: {bars[0].instrument} | 总K线: {len(bars)} | "
        f"策略: {pipeline.strategy.spec.name} | Embargo隔离: {embargo} bars"
    )
    print(
        f"时间区间: DiT[{_ns_to_iso(dit_bars[0].event_ns)} ~ {_ns_to_iso(dit_bars[-1].event_ns)}] ({len(dit_bars)}) | "
        f"RL[{_ns_to_iso(rl_bars[0].event_ns)} ~ {_ns_to_iso(rl_bars[-1].event_ns)}] ({len(rl_bars)}) | "
        f"Eval[{_ns_to_iso(eval_bars[0].event_ns)} ~ {_ns_to_iso(eval_bars[-1].event_ns)}] ({len(eval_bars)})"
    )
    print(
        f"样本外期初/期末收盘价: {eval_bars[0].close:.2f} -> {eval_bars[-1].close:.2f} "
        f"({(eval_bars[-1].close / eval_bars[0].close - 1.0):+.2%})"
    )

    dit_losses = pipeline.train_causal_dit(dit_bars)
    print(f"Causal DiT 去噪训练 Loss: {dit_losses[0]:.4f} -> {dit_losses[-1]:.4f}")

    bh_sum, bh_eq = pipeline.evaluate_baseline(eval_bars, mode="buy_and_hold")
    rule_sum, rule_eq = pipeline.evaluate_baseline(eval_bars, mode="rule", use_dit_denoised=False)
    rule_dit_sum, rule_dit_eq = pipeline.evaluate_baseline(eval_bars, mode="rule", use_dit_denoised=True)
    pre_sum, _ = pipeline.evaluate_walkforward(eval_bars, enforce_split_boundary=False)

    rl_stats = pipeline.train_virtual_rl(rl_bars)
    post_sum, _ = pipeline.evaluate_walkforward(eval_bars)

    rows = [
        ("Buy & Hold", bh_sum, bh_eq),
        ("Pure Rule", rule_sum, rule_eq),
        ("Rule + DiT 去噪", rule_dit_sum, rule_dit_eq),
        ("DiT+Looped (RL前)", pre_sum, list(pre_sum.equity_curve)),
        ("DiT+Looped (虚拟RL后)", post_sum, list(post_sum.equity_curve)),
    ]

    print(
        f"{'模型/策略':<22} | {'期末净值':>9} | {'收益率':>7} | {'回撤':>6} | "
        f"{'夏普':>6} | {'Calmar':>6} | {'盈亏比':>6} | {'换手':>6} | {'毛利':>9} | {'手续费':>7} | {'方向准':>6} | {'预测MSE':>9}"
    )
    print("-" * 126)
    for name, s, _ in rows:
        print(
            f"{name:<22} | {s.final_equity:>9.2f} | {s.total_return:>+6.2%} | {s.max_drawdown:>5.2%} | "
            f"{s.sharpe_like:>6.2f} | {s.calmar_like:>6.2f} | {s.profit_factor:>6.2f} | "
            f"{s.total_turnover:>6.2f} | {s.gross_pnl:>+9.2f} | {s.total_fees:>7.2f} | "
            f"{s.directional_accuracy:>5.2%} | {s.prediction_mse:>9.6f}"
        )
    print(
        f"RL后去噪SNR={post_sum.mean_snr_db:.2f} dB | 超额收益(vs B&H)={post_sum.total_return - bh_sum.total_return:+.2%} | "
        f"规则层次激活(hard/alpha/soft)={tuple(round(x, 3) for x in post_sum.mean_rule_activations)} | "
        f"护盾截断={post_sum.shield_clamp_count}"
    )

    return {
        "title": title,
        "instrument": bars[0].instrument,
        "strategy": pipeline.strategy.spec.name,
        "total_bars": len(bars),
        "embargo_bars": embargo,
        "split": {
            "dit_bars": len(dit_bars),
            "rl_bars": len(rl_bars),
            "eval_bars": len(eval_bars),
            "eval_start": _ns_to_iso(eval_bars[0].event_ns),
            "eval_end": _ns_to_iso(eval_bars[-1].event_ns),
            "eval_start_close": eval_bars[0].close,
            "eval_end_close": eval_bars[-1].close,
        },
        "dit_loss_start": dit_losses[0],
        "dit_loss_end": dit_losses[-1],
        "rl_episodes": rl_stats,
        "comparison": [
            {
                "name": name,
                "final_equity": s.final_equity,
                "total_return": s.total_return,
                "excess_return_vs_bh": s.total_return - bh_sum.total_return,
                "max_drawdown": s.max_drawdown,
                "sharpe_like": s.sharpe_like,
                "sortino_like": s.sortino_like,
                "calmar_like": s.calmar_like,
                "profit_factor": s.profit_factor,
                "total_turnover": s.total_turnover,
                "gross_pnl": s.gross_pnl,
                "total_fees": s.total_fees,
                "directional_accuracy": s.directional_accuracy,
                "prediction_mse": s.prediction_mse,
                "mean_snr_db": s.mean_snr_db,
                "shield_clamp_count": s.shield_clamp_count,
                "mean_rule_activations": list(s.mean_rule_activations),
                "equity_curve": [round(float(x), 2) for x in eq],
            }
            for name, s, eq in rows
        ],
    }


def _render_html(report: dict) -> str:
    data_json = json.dumps(report, ensure_ascii=False)
    title = html.escape("FinanceTransform 新拉取长周期真实历史数据样本外验证报告")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <title>{title}</title>
  <style>
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
      color: var(--foreground, #111827);
      font-size: 13px;
      line-height: 1.45;
    }}
    .panel {{
      background: var(--card, #ffffff);
      border: 1px solid var(--border, #e5e7eb);
      border-radius: var(--radius, 10px);
      padding: 16px;
      margin-bottom: 12px;
    }}
    .panel:last-child {{ margin-bottom: 0; }}
    .header {{ display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 10px; }}
    .title {{ font-size: 15px; font-weight: 600; }}
    .subtitle {{ font-size: 11px; color: var(--muted-foreground, #6b7280); font-family: var(--font-mono, monospace); }}
    .tabs {{ display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 10px; }}
    .tab-btn {{
      border: 1px solid var(--border, #d1d5db); background: transparent; color: var(--muted-foreground, #6b7280);
      padding: 4px 10px; border-radius: 6px; cursor: pointer; font-size: 12px;
    }}
    .tab-btn.active {{
      border-color: var(--primary, #2563eb);
      background: var(--primary, #2563eb);
      color: var(--primary-foreground, #ffffff);
    }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 12px; margin-bottom: 8px; }}
    .legend-item {{ display: inline-flex; align-items: center; gap: 5px; }}
    .dot {{ width: 9px; height: 9px; border-radius: 50%; }}
    svg {{ width: 100%; height: 240px; display: block; }}
    table {{ width: 100%; border-collapse: collapse; }}
    th, td {{ padding: 7px 6px; border-bottom: 1px solid var(--border, #e5e7eb); text-align: right; font-size: 12px; }}
    th:first-child, td:first-child {{ text-align: left; font-weight: 500; }}
    tr:last-child td {{ border-bottom: none; }}
    th {{ font-size: 11px; color: var(--muted-foreground, #6b7280); font-weight: 600; }}
    .pos {{ color: var(--success, #059669); font-weight: 600; }}
    .neg {{ color: var(--destructive, #dc2626); font-weight: 600; }}
  </style>
</head>
<body>
  <div class="panel">
    <div class="header">
      <div class="title">真实市场长周期样本外对照（PatchTST + MASTER + 机构风控叠加层）</div>
      <div class="subtitle" id="metaInfo"></div>
    </div>
    <div class="tabs" id="tabs"></div>
    <div class="legend" id="legend"></div>
    <svg id="chart" viewBox="0 0 700 240"></svg>
  </div>
  <div class="panel">
    <table>
      <thead>
        <tr>
          <th>模型 / 策略</th>
          <th>期末净值</th>
          <th>总收益率</th>
          <th>最大回撤</th>
          <th>年化夏普</th>
          <th>Calmar</th>
          <th>换手倍数</th>
          <th>毛利</th>
          <th>手续费</th>
          <th>方向准确率</th>
        </tr>
      </thead>
      <tbody id="tbody"></tbody>
    </table>
  </div>
  <script>
    const REPORT = {data_json};
    const COLORS = [
      "var(--muted-foreground, #9ca3af)",
      "var(--chart-5, #ef4444)",
      "var(--chart-4, #f59e0b)",
      "var(--chart-2, #60a5fa)",
      "var(--chart-1, #10b981)"
    ];
    const tabsEl = document.getElementById("tabs");
    const metaEl = document.getElementById("metaInfo");
    const legendEl = document.getElementById("legend");
    const svgEl = document.getElementById("chart");
    const tbodyEl = document.getElementById("tbody");

    function renderScenario(idx) {{
      const sc = REPORT.scenarios[idx];
      Array.from(tabsEl.children).forEach((b, i) => b.classList.toggle("active", i === idx));
      metaEl.textContent = `${{sc.instrument}} | ${{sc.strategy}} | Eval: ${{sc.split.eval_start}} ~ ${{sc.split.eval_end}} (${{sc.split.eval_bars}} bars, embargo=${{sc.embargo_bars}})`;
      legendEl.innerHTML = sc.comparison.map((c, i) =>
        `<span class="legend-item"><span class="dot" style="background:${{COLORS[i % COLORS.length]}}"></span>${{c.name}}</span>`
      ).join("");

      const allVals = sc.comparison.flatMap(c => c.equity_curve);
      const minV = Math.min(...allVals) * 0.997;
      const maxV = Math.max(...allVals) * 1.003;
      const span = Math.max(1e-6, maxV - minV);
      const W = 700, H = 240, L = 62, R = 12, T = 12, B = 22;
      const iw = W - L - R, ih = H - T - B;
      const maxLen = Math.max(...sc.comparison.map(c => c.equity_curve.length));

      let grid = "";
      for (let k = 0; k <= 4; k++) {{
        const v = minV + (span * k) / 4;
        const y = T + ih - (ih * k) / 4;
        grid += `<line x1="${{L}}" y1="${{y}}" x2="${{W-R}}" y2="${{y}}" stroke="var(--border, #e5e7eb)" stroke-dasharray="3 3" />`;
        grid += `<text x="${{L-8}}" y="${{y+4}}" text-anchor="end" fill="var(--muted-foreground, #6b7280)" font-size="11">${{v.toFixed(0)}}</text>`;
      }}
      let paths = "";
      sc.comparison.forEach((c, i) => {{
        const pts = c.equity_curve.map((v, t) => {{
          const x = L + (t / Math.max(1, maxLen - 1)) * iw;
          const y = T + ih - ((v - minV) / span) * ih;
          return `${{x.toFixed(1)}},${{y.toFixed(1)}}`;
        }}).join(" ");
        const width = i === sc.comparison.length - 1 ? 2.5 : 1.6;
        paths += `<polyline fill="none" stroke="${{COLORS[i % COLORS.length]}}" stroke-width="${{width}}" points="${{pts}}" />`;
      }});
      svgEl.innerHTML = grid + paths;

      tbodyEl.innerHTML = sc.comparison.map(c => {{
        const cls = c.total_return >= 0 ? "pos" : "neg";
        return `<tr>
          <td>${{c.name}}</td>
          <td>${{c.final_equity.toFixed(2)}}</td>
          <td class="${{cls}}">${{(c.total_return * 100).toFixed(2)}}%</td>
          <td>${{(c.max_drawdown * 100).toFixed(2)}}%</td>
          <td>${{c.sharpe_like.toFixed(2)}}</td>
          <td>${{c.calmar_like.toFixed(2)}}</td>
          <td>${{c.total_turnover.toFixed(2)}}</td>
          <td>${{c.gross_pnl.toFixed(1)}}</td>
          <td>${{c.total_fees.toFixed(1)}}</td>
          <td>${{(c.directional_accuracy * 100).toFixed(2)}}%</td>
        </tr>`;
      }}).join("");
    }}

    REPORT.scenarios.forEach((sc, i) => {{
      const btn = document.createElement("button");
      btn.className = "tab-btn";
      btn.textContent = sc.title;
      btn.onclick = () => renderScenario(i);
      tabsEl.appendChild(btn);
    }});
    renderScenario(0);
  </script>
</body>
</html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description="拉取最新真实长周期金融行情并执行样本外验证")
    parser.add_argument("--use-cache", action="store_true", help="允许复用本地缓存而非强制重新拉取最新数据")
    args = parser.parse_args()
    refresh = not args.use_cache

    cache_dir = Path("data/cache")
    print(f"正在拉取{'最新实时' if refresh else '缓存/实时'}长周期真实市场行情...")
    btc_bars = _load_or_fetch_binance(
        cache_dir / "binance_btcusdt_1h_4320.json",
        symbol="BTCUSDT",
        interval="1h",
        total_bars=4320,
        refresh=refresh,
    )
    eth_bars = _load_or_fetch_binance(
        cache_dir / "binance_ethusdt_1h_4320.json",
        symbol="ETHUSDT",
        interval="1h",
        total_bars=4320,
        refresh=refresh,
    )
    spy_bars = _load_or_fetch_yahoo(
        cache_dir / "yahoo_spy_1d_5y.json",
        symbol="SPY",
        range_="5y",
        interval="1d",
        min_bars=1000,
        refresh=refresh,
    )

    embargo = 24
    btc_dit_end = min(1200, len(btc_bars) // 3)
    btc_rl_end = min(3576, len(btc_bars) - 720 - embargo)
    eth_dit_end = min(1200, len(eth_bars) // 3)
    eth_rl_end = min(3576, len(eth_bars) - 720 - embargo)
    spy_dit_end = min(400, len(spy_bars) // 3)
    spy_rl_end = min(930, len(spy_bars) - 250 - embargo)

    crypto_cfg = PipelineConfig(
        window_size=24,
        hidden_dim=96,
        num_heads=4,
        dit_layers=2,
        dit_steps=12,
        dit_infer_steps=3,
        dit_epochs=12,
        dit_batch_size=32,
        dit_lr=1e-3,
        looped_layers=2,
        num_loops=4,
        grad_last_k_loops=2,
        rl_episodes=10,
        rl_episode_bars=320,
        rl_lr=4e-4,
        ppo_epochs=4,
        turnover_penalty=0.0025,
        action_deadband=0.08,
        execution_inertia=0.60,
        target_volatility=0.008,
        min_confidence_ratio=0.12,
        pred_loss_weight=3.0,
        strategy_prior_weight=0.35,
        seed=2026,
    )

    spy_cfg = PipelineConfig(
        window_size=24,
        hidden_dim=96,
        num_heads=4,
        dit_layers=2,
        dit_steps=12,
        dit_infer_steps=3,
        dit_epochs=12,
        dit_batch_size=32,
        dit_lr=1e-3,
        looped_layers=2,
        num_loops=4,
        grad_last_k_loops=2,
        rl_episodes=8,
        rl_episode_bars=280,
        rl_lr=4e-4,
        ppo_epochs=4,
        turnover_penalty=0.0025,
        action_deadband=0.08,
        execution_inertia=0.60,
        target_volatility=0.011,
        min_confidence_ratio=0.12,
        pred_loss_weight=3.0,
        strategy_prior_weight=0.35,
        seed=2026,
    )

    scenarios = [
        _run_scenario(
            "BTC/USDT 1h (6个月新数据) · 高卖低买 (BuyLowSellHigh)",
            BUY_LOW_SELL_HIGH_DSL,
            btc_bars,
            dit_end=btc_dit_end,
            rl_end=btc_rl_end,
            embargo=embargo,
            cfg=crypto_cfg,
        ),
        _run_scenario(
            "BTC/USDT 1h (6个月新数据) · 多尺度频域趋势 (MultiScaleSpectralTrend)",
            SPECTRAL_TREND_STRATEGY_DSL,
            btc_bars,
            dit_end=btc_dit_end,
            rl_end=btc_rl_end,
            embargo=embargo,
            cfg=crypto_cfg,
        ),
        _run_scenario(
            "ETH/USDT 1h (6个月全新币种) · 多尺度频域趋势 (MultiScaleSpectralTrend)",
            SPECTRAL_TREND_STRATEGY_DSL,
            eth_bars,
            dit_end=eth_dit_end,
            rl_end=eth_rl_end,
            embargo=embargo,
            cfg=crypto_cfg,
        ),
        _run_scenario(
            "SPY 日线 (5年新数据) · 多尺度频域趋势 (MultiScaleSpectralTrend)",
            SPECTRAL_TREND_STRATEGY_DSL,
            spy_bars,
            dit_end=spy_dit_end,
            rl_end=spy_rl_end,
            embargo=embargo,
            cfg=spy_cfg,
        ),
    ]

    out_dir = Path("artifacts")
    out_dir.mkdir(exist_ok=True)
    report = {"scenarios": scenarios}
    json_path = out_dir / "real_data_report.json"
    html_path = out_dir / "real_data_chart.html"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path.write_text(_render_html(report), encoding="utf-8")
    print(f"\n报告已保存至: {json_path} 与 {html_path}")


if __name__ == "__main__":
    main()

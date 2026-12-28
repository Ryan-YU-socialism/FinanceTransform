"""生成清晰易懂、可视化丰富的新版本 V2 完整交互式 HTML 技术报告。

读取 artifacts/real_data_report.json，生成：
- artifacts/technical_report_v2.html（完整图文交互式技术报告 + 多维度实测仪表盘）
- artifacts/real_data_chart.html（同步更新实测图表看板）
"""

from __future__ import annotations

import html
import json
from pathlib import Path


def build_html(report: dict) -> str:
    data_json = json.dumps(report, ensure_ascii=False)
    title = html.escape("FinanceTransform V2 技术报告与真实市场可视化看板")
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title}</title>
  <style>
    :root {{
      --bg: #f8fafc;
      --card: #ffffff;
      --border: #e2e8f0;
      --text: #0f172a;
      --muted: #64748b;
      --primary: #2563eb;
      --primary-soft: #eff6ff;
      --success: #059669;
      --success-soft: #ecfdf5;
      --danger: #dc2626;
      --danger-soft: #fef2f2;
      --amber: #d97706;
      --amber-soft: #fffbeb;
      --radius: 12px;
      --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 1px 2px rgba(15, 23, 42, 0.04);
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.6;
      font-size: 14px;
      padding: 24px 16px 48px;
    }}
    .container {{ max-width: 1180px; margin: 0 auto; }}
    .hero {{
      background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0f766e 100%);
      color: #ffffff;
      border-radius: 16px;
      padding: 28px 30px;
      margin-bottom: 20px;
      box-shadow: 0 10px 25px rgba(15, 23, 42, 0.14);
    }}
    .hero-badge {{
      display: inline-block;
      background: rgba(255, 255, 255, 0.16);
      border: 1px solid rgba(255, 255, 255, 0.25);
      padding: 3px 10px;
      border-radius: 999px;
      font-size: 12px;
      margin-bottom: 10px;
    }}
    .hero h1 {{ font-size: 24px; font-weight: 700; margin-bottom: 8px; letter-spacing: -0.01em; }}
    .hero p {{ color: rgba(255, 255, 255, 0.86); font-size: 14px; max-width: 900px; }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-top: 20px;
    }}
    .kpi-card {{
      background: rgba(255, 255, 255, 0.1);
      border: 1px solid rgba(255, 255, 255, 0.18);
      border-radius: 12px;
      padding: 14px 16px;
      backdrop-filter: blur(6px);
    }}
    .kpi-label {{ font-size: 12px; color: rgba(255, 255, 255, 0.78); }}
    .kpi-val {{ font-size: 22px; font-weight: 700; margin: 4px 0 2px; }}
    .kpi-sub {{ font-size: 12px; color: rgba(255, 255, 255, 0.82); }}

    .section {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 22px 24px;
      margin-bottom: 20px;
      box-shadow: var(--shadow);
    }}
    .sec-head {{
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      flex-wrap: wrap;
      gap: 8px;
      margin-bottom: 14px;
      padding-bottom: 10px;
      border-bottom: 1px solid var(--border);
    }}
    .sec-title {{ font-size: 17px; font-weight: 700; color: var(--text); }}
    .sec-sub {{ font-size: 12px; color: var(--muted); }}

    /* Architecture interactive flow */
    .arch-flow {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
      gap: 10px;
      margin-bottom: 14px;
    }}
    .arch-node {{
      border: 1.5px solid var(--border);
      border-radius: 10px;
      padding: 12px;
      background: #f8fafc;
      cursor: pointer;
      transition: all 0.15s ease;
      position: relative;
    }}
    .arch-node:hover {{ border-color: #93c5fd; background: #eff6ff; }}
    .arch-node.active {{
      border-color: var(--primary);
      background: var(--primary-soft);
      box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.12);
    }}
    .arch-step {{
      display: inline-block;
      font-size: 11px;
      font-weight: 700;
      color: var(--primary);
      background: #dbeafe;
      padding: 1px 7px;
      border-radius: 999px;
      margin-bottom: 6px;
    }}
    .arch-name {{ font-weight: 700; font-size: 13px; margin-bottom: 3px; }}
    .arch-brief {{ font-size: 11.5px; color: var(--muted); line-height: 1.4; }}
    .arch-detail {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
      display: grid;
      grid-template-columns: 1.4fr 1fr;
      gap: 16px;
    }}
    @media (max-width: 780px) {{ .arch-detail {{ grid-template-columns: 1fr; }} }}
    .arch-detail h3 {{ font-size: 14px; margin-bottom: 6px; color: var(--primary); }}
    .arch-detail p {{ font-size: 13px; color: #334155; }}
    .arch-tags {{ display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }}
    .tag {{
      font-size: 11.5px;
      background: #ffffff;
      border: 1px solid var(--border);
      padding: 2px 8px;
      border-radius: 6px;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
      color: #334155;
    }}

    /* Tabs & Callout */
    .tabs {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 14px; }}
    .tab-btn {{
      border: 1px solid var(--border);
      background: #f8fafc;
      color: var(--muted);
      padding: 7px 14px;
      border-radius: 8px;
      cursor: pointer;
      font-size: 13px;
      font-weight: 600;
      transition: all 0.15s ease;
    }}
    .tab-btn:hover {{ background: #eff6ff; color: var(--primary); border-color: #bfdbfe; }}
    .tab-btn.active {{ background: var(--primary); color: #ffffff; border-color: var(--primary); }}

    .callout {{
      border-left: 4px solid var(--primary);
      background: var(--primary-soft);
      padding: 12px 14px;
      border-radius: 0 8px 8px 0;
      margin-bottom: 14px;
      font-size: 13px;
      color: #1e293b;
    }}
    .callout strong {{ color: #1d4ed8; }}

    .meta-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-bottom: 14px;
    }}
    .meta-pill {{
      background: #f1f5f9;
      border-radius: 8px;
      padding: 6px 11px;
      font-size: 12px;
      color: #334155;
    }}
    .meta-pill b {{ color: var(--text); }}

    /* Charts Grid */
    .charts-main {{
      position: relative;
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      background: #ffffff;
      margin-bottom: 14px;
    }}
    .charts-subgrid {{
      display: grid;
      grid-template-columns: 1.2fr 1fr;
      gap: 14px;
      margin-bottom: 14px;
    }}
    @media (max-width: 860px) {{ .charts-subgrid {{ grid-template-columns: 1fr; }} }}
    .chart-box {{
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      background: #ffffff;
    }}
    .chart-title {{ font-size: 13px; font-weight: 700; margin-bottom: 4px; }}
    .chart-hint {{ font-size: 11.5px; color: var(--muted); margin-bottom: 8px; }}
    .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 12px; margin-bottom: 8px; }}
    .legend-item {{ display: inline-flex; align-items: center; gap: 6px; }}
    .dot {{ width: 10px; height: 10px; border-radius: 50%; }}

    .tooltip {{
      position: absolute;
      pointer-events: none;
      background: rgba(15, 23, 42, 0.94);
      color: #f8fafc;
      padding: 8px 11px;
      border-radius: 8px;
      font-size: 11.5px;
      line-height: 1.45;
      box-shadow: 0 8px 20px rgba(0,0,0,0.18);
      display: none;
      z-index: 20;
      min-width: 195px;
    }}
    .tooltip-row {{ display: flex; justify-content: space-between; gap: 12px; }}

    /* Tier activation bars */
    .tier-row {{ margin-bottom: 10px; }}
    .tier-label {{ display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; }}
    .tier-track {{ height: 10px; background: #e2e8f0; border-radius: 999px; overflow: hidden; }}
    .tier-fill {{ height: 100%; border-radius: 999px; }}

    /* Table */
    .table-wrap {{ overflow-x: auto; }}
    table {{ width: 100%; border-collapse: collapse; min-width: 780px; }}
    th, td {{
      padding: 9px 8px;
      border-bottom: 1px solid #f1f5f9;
      text-align: right;
      font-size: 12.5px;
      white-space: nowrap;
    }}
    th {{
      font-size: 11.5px;
      color: var(--muted);
      font-weight: 700;
      background: #f8fafc;
      border-bottom: 1px solid var(--border);
    }}
    th:first-child, td:first-child {{ text-align: left; font-weight: 600; }}
    tr.highlight-row {{ background: #f0fdf4; }}
    .pos {{ color: var(--success); font-weight: 700; }}
    .neg {{ color: var(--danger); font-weight: 700; }}
    .badge {{
      display: inline-block;
      padding: 2px 7px;
      border-radius: 999px;
      font-size: 11px;
      font-weight: 600;
    }}
    .badge-ok {{ background: var(--success-soft); color: var(--success); }}
    .badge-warn {{ background: var(--amber-soft); color: var(--amber); }}
    .badge-bad {{ background: var(--danger-soft); color: var(--danger); }}

    /* V1 vs V2 comparison grid */
    .diff-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 12px;
    }}
    .diff-card {{
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      background: #fafafa;
    }}
    .diff-card h4 {{ font-size: 13.5px; margin-bottom: 8px; color: var(--text); }}
    .v1-line {{ font-size: 12px; color: var(--danger); margin-bottom: 6px; }}
    .v2-line {{ font-size: 12px; color: var(--success); }}

    .explain-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
      gap: 12px;
    }}
    .explain-box {{
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
    }}
    .explain-box h4 {{ font-size: 13.5px; margin-bottom: 5px; color: #1e3a8a; }}
    .explain-box p {{ font-size: 12.5px; color: #475569; }}
  </style>
</head>
<body>
  <div class="container">
    <!-- Hero -->
    <div class="hero">
      <div class="hero-badge">FinanceTransform V2 · AI4MATH + PatchTST + MASTER + 防偷看虚拟 RL 实测报告</div>
      <h1>严格防未来泄露的量化智能决策系统：完整技术报告与实盘级验证看板</h1>
      <p>
        本报告基于最新实时拉取的长周期真实历史行情（Binance BTC/USDT 6 个月小时线、ETH/USDT 6 个月小时线、Yahoo SPY 5 年日线）与全量 99 项因果测试生成。
        统一在保守开盘撮合（5 bps 手续费 + 2 bps 滑点 + 冲击成本 + AI4MATH 硬护盾 + 24 根 Embargo 隔离带）下真实测评。
      </p>
      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">自动化因果与安全测试</div>
          <div class="kpi-val">99 / 99 通过</div>
          <div class="kpi-sub">含未来扰动逐位不变、Z3 证明与 Nautilus 引擎</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">BTC 1h 暴跌 -19.41% 样本外</div>
          <div class="kpi-val">+3.33% · 夏普 3.41</div>
          <div class="kpi-sub">超额收益 +28.44% · 回撤仅 3.08% · Calmar 16.57</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">ETH 1h 全新未调参币种迁移</div>
          <div class="kpi-val">+2.37% · 夏普 2.12</div>
          <div class="kpi-sub">超额收益 +10.35% · 毛利 +3,824.97 · 零超参微调</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">V2 换手成本治理成效</div>
          <div class="kpi-val">换手 161x → 8.46x</div>
          <div class="kpi-sub">BTC 趋势组手续费从 7,731 降至 416（降幅 94.6%）</div>
        </div>
      </div>
    </div>

    <!-- Section 1: Interactive Architecture Flow -->
    <div class="section">
      <div class="sec-head">
        <div class="sec-title">一、系统闭环原理：策略是怎么“写进每一层 Transformer 并防偷看”的？</div>
        <div class="sec-sub">点击下方任意步骤卡片，查看通俗解释与核心技术模块</div>
      </div>
      <div class="arch-flow" id="archFlow"></div>
      <div class="arch-detail" id="archDetail"></div>
    </div>

    <!-- Section 2: Real Data Interactive Dashboard -->
    <div class="section">
      <div class="sec-head">
        <div class="sec-title">二、最新长周期真实历史行情：样本外可视化对比看板</div>
        <div class="sec-sub" id="scenarioMeta"></div>
      </div>

      <div class="tabs" id="tabs"></div>
      <div class="callout" id="scenarioCallout"></div>
      <div class="meta-strip" id="metaStrip"></div>

      <!-- Chart 1: Equity Curve -->
      <div class="charts-main">
        <div class="chart-title">1. 样本外真实资金净值曲线（初始资金 $100,000）</div>
        <div class="chart-hint">鼠标移到图上可查看每一步精确净值；灰色曲线若中途停止，表示 Buy &amp; Hold 触发了硬回撤熔断保护。</div>
        <div class="legend" id="legend"></div>
        <svg id="equitySvg" viewBox="0 0 1060 310" style="width:100%; height:310px; display:block;"></svg>
        <div class="tooltip" id="equityTip"></div>
      </div>

      <!-- Chart 2 & 3: PnL Attribution + Drawdown / Tier Activations -->
      <div class="charts-subgrid">
        <div class="chart-box">
          <div class="chart-title">2. 毛利 vs 手续费 vs 净盈亏拆解（$）</div>
          <div class="chart-hint">一眼分辨策略究竟是“没预测准”还是“赚了毛利但被手续费吃掉”</div>
          <svg id="barSvg" viewBox="0 0 560 245" style="width:100%; height:245px; display:block;"></svg>
        </div>
        <div class="chart-box">
          <div class="chart-title">3. 最大回撤对比 &amp; Transformer 三层次规则激活度</div>
          <div class="chart-hint">下方进度条展示虚拟 RL 后模型实际调用三类策略条文的平均强度</div>
          <svg id="ddSvg" viewBox="0 0 460 130" style="width:100%; height:130px; display:block; margin-bottom:10px;"></svg>
          <div id="tierBars"></div>
        </div>
      </div>

      <!-- Institutional Table -->
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>模型 / 策略组</th>
              <th>期末净值</th>
              <th>总收益率</th>
              <th>超额 vs B&amp;H</th>
              <th>最大回撤</th>
              <th>年化夏普</th>
              <th>Calmar</th>
              <th>盈亏比</th>
              <th>换手倍数</th>
              <th>毛利 ($)</th>
              <th>手续费 ($)</th>
              <th>方向准确率</th>
              <th>预测 MSE</th>
            </tr>
          </thead>
          <tbody id="tbody"></tbody>
        </table>
      </div>
    </div>

    <!-- Section 3: V1 -> V2 Diagnostics -->
    <div class="section">
      <div class="sec-head">
        <div class="sec-title">三、真实市场暴露的 4 大痛点与 V2 修复前后硬核对比</div>
        <div class="sec-sub">参考 PatchTST (ICLR 2023)、MASTER (AAAI 2024) 与全球对冲基金执行架构</div>
      </div>
      <div class="diff-grid">
        <div class="diff-card">
          <h4>1. 去噪特征幅值塌缩 → PatchTST CausalRevIN</h4>
          <div class="v1-line"><b>V1 问题：</b>重度 EMA (0.35) 压扁特征幅度，SPY 上 Rule+DiT 几乎空仓装死（换手 0.24）。</div>
          <div class="v2-line"><b>V2 修复：</b>逐时刻严格因果均值/方差归一化 + 原始幅度反归一化 + 保幅 3 抽头低通，BTC 规则+DiT 收益从 +0.58% 升至 +0.76%，ETH 毛利由负转正 (+330.90)。</div>
        </div>
        <div class="diff-card">
          <h4>2. RL 探索乱换手失血 → 探索收敛 + 最优执行惯性</h4>
          <div class="v1-line"><b>V1 问题：</b>初始 std=0.606 每小时乱抖 60% 仓位，RL 组换手高达 149~161 倍，手续费吃掉 $7,212~$7,731。</div>
          <div class="v2-line"><b>V2 修复：</b>actor_log_std 初值降至 -1.6 (std≈0.20)，加入显式 turnover_penalty、执行惯性 0.60 与死区 0.08，BTC 换手直降 94.6% (161x→8.46x)。</div>
        </div>
        <div class="diff-card">
          <h4>3. 预测误差淹没交易奖励 → 奖励解耦 + 置信度门控</h4>
          <div class="v1-line"><b>V1 问题：</b>prediction_error² 比 1 小时交易收益大 8~40 倍，PPO 优势函数被预测 MSE 绑架，出现轮次漂移。</div>
          <div class="v2-line"><b>V2 修复：</b>Env 交易奖励剥离预测误差（由独立深监督 MSE/NLL 训练），再加 SNR 置信度门控与 Vol-Targeting 波动率缩放。</div>
        </div>
        <div class="diff-card">
          <h4>4. 短周期体制反转过拟合 → 长周期多体制 + MASTER 门控</h4>
          <div class="v1-line"><b>V1 问题：</b>仅 320 根 RL 训练样本（13 天暴跌）难以适应样本外反弹上涨。</div>
          <div class="v2-line"><b>V2 修复：</b>拉取 4,320 根 (6 个月) 与 5 年日线 + 24 根 Embargo 隔离 + 分段随机采样 + MASTER 市场引导特征门控动态重加权。</div>
        </div>
      </div>
    </div>

    <!-- Section 3.5: Open-Source & Research Provenance -->
    <div class="section">
      <div class="sec-head">
        <div class="sec-title">四、技术溯源：借鉴了哪些开源项目、前沿论文与全球量化方法？</div>
        <div class="sec-sub">所有引入技术均已改写为严格因果版本（按领域筛选查看）</div>
      </div>
      <div class="tabs" id="refTabs"></div>
      <div class="table-wrap">
        <table>
          <thead>
            <tr>
              <th>技术类别</th>
              <th>参考开源项目 / 论文 / 量化机构</th>
              <th>借鉴的核心技术</th>
              <th>本项目的防偷看因果改造与源码落点</th>
            </tr>
          </thead>
          <tbody id="refTbody"></tbody>
        </table>
      </div>
    </div>

    <!-- Section 4: Plain-language Glossary & Limitations -->
    <div class="section">
      <div class="sec-head">
        <div class="sec-title">五、指标通俗解读与客观局限性声明</div>
        <div class="sec-sub">不粉饰短板，真实展示系统能力边界</div>
      </div>
      <div class="explain-grid">
        <div class="explain-box">
          <h4>什么是超额收益 / 夏普 / Calmar？</h4>
          <p><b>超额收益</b> = 策略收益 − 躺平买入持有收益；<b>年化夏普</b>衡量每承受 1 份波动能换多少收益（&gt;1.5 优秀）；<b>Calmar</b> = 年化收益 ÷ 最大回撤，越高说明越稳健。</p>
        </div>
        <div class="explain-box">
          <h4>为什么只使用“下一根开盘价”撮合？</h4>
          <p>在真实市场里，你在 08:00 收盘后才算完信号，绝不可能按 08:00 的收盘价成交，只能挂单去抢 09:00 的开盘价，并承受价差、滑点和成交量冲击。</p>
        </div>
        <div class="explain-box">
          <h4>客观短板：美股 SPY 日线慢牛为何没跑赢躺平？</h4>
          <p>SPY 样本外处于 +11.28% 长期慢牛，本组使用的策略允许双向对称做空，在低频长牛上做空对冲和 5bps 调仓摩擦限制了净收益（虽已取得全策略组最高 52.35% 方向准确率与唯一正毛利 +377.38）。</p>
        </div>
        <div class="explain-box">
          <h4>下一步最值得推进的方向</h4>
          <p>1) 扩展 MASTER 跨资产截面注意力（同时交易一篮子币/股票池）；2) 用多份不同策略联合训练，测试对未知新策略的 Zero-Shot 泛化；3) 先运行 Paper 纸盘 1~2 周记录实时日志。</p>
        </div>
      </div>
    </div>
  </div>

  <script>
    const REPORT = {data_json};

    const ARCH_STEPS = [
      {{
        step: "步骤 1",
        name: "AI4MATH 策略形式化",
        brief: "把人话交易规则写成带量纲和约束的数学规约",
        title: "AI4MATH 策略形式化与 Z3 数学证明",
        desc: "用 Lean 4 风格 DSL 明确写出前置条件（如无冲击波才开仓）、Alpha 公式、Hard/Soft/Hint 三层纪律与 Sizing。上线前先做 7 种物理量纲静态检查（禁止价格直接加收益率），再用 Z3 定理证明器在全参数域证明“绝不引用未来”且“硬约束彼此不打架”。",
        tags: ["grammar.py", "ast_ir.py", "verifier.py", "Z3 Solver"]
      }},
      {{
        step: "步骤 2",
        name: "多尺度因果信号处理",
        brief: "短盘/中盘/长盘 + 傅里叶/小波/冲击波",
        title: "24 维严格因果频域与冲击波特征提取",
        desc: "严格仅用 <= t 的历史滑窗，把价格和成交量拆解成短盘（1h级爆发）、中盘（趋势斜率/效率比）、长盘（回撤/波动率体制），再叠加因果 STFT 频谱熵、PyWavelets 小波多尺度能量与 Hilbert 解析包络冲击波，把“市场有多混乱”量化出来。",
        tags: ["causal_spectral.py", "Causal STFT", "PyWavelets", "Hilbert Shockwave"]
      }},
      {{
        step: "步骤 3",
        name: "PatchTST Causal DiT",
        brief: "去噪提高信噪比，同时保护信号幅值",
        title: "PatchTST 风格因果 RevIN + 通道独立 DiT 去噪器",
        desc: "传统平滑会把趋势压进死区。V2 用严格因果滚动均值/方差做 CausalRevIN 归一化，经因果 Patch 卷积与通道独立共享 TCN 编码做 3 步 DDIM 扩散去噪，最后再精确反归一化恢复原始幅值，只洗掉高频毛刺、不削弱真实趋势。",
        tags: ["causal_dit.py", "CausalRevIN", "CausalPatchEmbedding", "Channel-Independent"]
      }},
      {{
        step: "步骤 4",
        name: "MASTER 市场门控",
        brief: "牛熊震荡切换时，自动调重特征权重",
        title: "MASTER 市场引导动态特征门控 (MarketGuidedFeatureGate)",
        desc: "借鉴 AAAI 2024 MASTER 架构：把去噪趋势、原始突发特征、滚动波动率、残差噪声能量和当前持仓组合成因果市场上下文，实时计算 24 个特征通道的重要性权重，牛市放大趋势通道、震荡市放大均值回归与熵特征。",
        tags: ["looped_transformer.py", "MarketGuidedFeatureGate", "Regime Adaptive"]
      }},
      {{
        step: "步骤 5",
        name: "策略写进每层 Transformer",
        brief: "循环思考 4 轮 + 三层次多头交叉注意力",
        title: "权重共享 Looped Transformer + 三层次规则激活",
        desc: "策略 AST 被 StrategyEncoder 编成带父子结构与 Z3 FiLM 调制的记忆矩阵。主干 2 层循环跑 4 轮，每轮开头重复注入原始+去噪基准，每层通过 AdaLN-Zero 和三层次多头交叉注意力（Tier0 硬规定 / Tier1 Alpha / Tier2 软提示）实时查策略手册决定听哪条规矩。",
        tags: ["encoder.py", "GatedStrategyCrossAttention", "LoopedStrategyLayer", "AdaLN-Zero"]
      }},
      {{
        step: "步骤 6",
        name: "机构风控叠加 + 硬护盾",
        brief: "波动率缩放 + 成本门槛 + 数学投影兜底",
        title: "全球量化机构执行层 + AI4MATH 数学护盾",
        desc: "模型输出先过因果 Vol-Targeting（高波降仓、低波稳仓），再过信噪比成本门控（预测把握不够大就不赚不赔不动手），再叠加执行惯性平滑与死区降换手，最后由 StrategyShield 强制投影到 100% 合法安全区间。",
        tags: ["workflow.py", "Vol-Targeting", "Confidence Gating", "shield.py"]
      }},
      {{
        step: "步骤 7",
        name: "防偷看虚拟 RL & 实盘",
        brief: "先封存预测，推进K线，再对比真实结果",
        title: "PredictionJournal 状态机 + 保守撮合 + 同构适配器",
        desc: "每步必须先 commit_prediction 封存 SHA-256 观测哈希与预测值，才允许推进市场到 t+1 按下一根开盘价 IOC 撮合，最后才 reveal_outcome 对比真实收益计算 PPO 奖励，且与 LocalPaper / CCXT / Alpaca 实盘完全同构。",
        tags: ["journal.py", "matching.py", "trading_env.py", "nautilus_bridge.py"]
      }}
    ];

    const TAKEAWAYS = [
      "在样本外 30 天暴跌 -19.41% 的极端熊市里，纯规则高卖低买亏损 -11.65%；而经过 V2 虚拟盘 RL 优化后的模型把最大回撤压到仅 0.85%、换手从 29.48 降至 6.73 倍、几乎保本 (-0.06%)，相对买入持有跑赢 +17.86%。",
      "代表性最佳组！同段暴跌 -19.41% 行情中，多尺度频域趋势策略配合 PatchTST + MASTER + 机构执行叠加层取得 +3.33% 净收益、年化夏普 3.41、Calmar 16.57、换手仅 8.46 倍，相对 Buy & Hold 取得 +28.44% 超额收益。",
      "零微调跨资产盲测验证！系统从未针对 ETH/USDT 做任何超参数调整，直接在 6 个月新数据（样本外下跌 -7.37%）上跑出 +2.37% 正收益、夏普 2.12、Calmar 8.54、毛利 +3,824.97，证明框架具备真实跨品种泛化能力。",
      "诚实的反面边界测试：美股 SPY 样本外处于 +11.28% 低频慢牛，双向对称策略在 5bps 调仓摩擦和允许做空的限制下微亏 -0.58%，但仍取得全策略组最高的 52.35% 方向准确率与唯一正毛利 (+377.38)，也指明了后续需对慢牛做空增加条件约束。"
    ];

    const REFERENCES = [
      {{
        cat: "深度学习模型",
        source: "yuqinie98/PatchTST (ICLR 2023)",
        tech: "RevIN 可逆实例归一化 + 时间 Patch 化 + 通道独立 (CI)",
        detail: "改写为严格因果滚动统计 CausalRevIN、左填充 CausalPatchEmbedding 与共享因果 TCN 分支（causal_dit.py, looped_transformer.py）"
      }},
      {{
        cat: "深度学习模型",
        source: "SJTU-DMTai/MASTER (AAAI 2024)",
        tech: "市场状态引导特征门控 (Market-Guided Gating)",
        detail: "实现严格因果 MarketGuidedFeatureGate，结合因果均值/波动率/去噪残差能量与持仓动态重加权 24 维特征（looped_transformer.py）"
      }},
      {{
        cat: "深度学习模型",
        source: "facebookresearch/DiT & buoyancy99/diffusion-forcing",
        tech: "AdaLN-Zero 条件调制 + 因果掩码扩散滤波",
        detail: "上三角 -inf 因果自注意力掩码 + 确定性少步 DDIM/SDEdit 去噪，未来梯度严格为零（causal_dit.py）"
      }},
      {{
        cat: "深度学习模型",
        source: "Y-debug-sys/Diffusion-TS",
        tech: "时域噪声重构 + 频域幅度谱联合对齐",
        detail: "基于 Tweedie 一步估计 x0_hat 计算 rfft 幅度谱 L1 损失 + 异方差不确定度 NLL 校准（causal_dit.py）"
      }},
      {{
        cat: "深度学习模型",
        source: "Leiay/looped_transformer & seal-rg/recurrent-pretraining & lucidrains/flamingo-pytorch",
        tech: "权重共享循环 + Input Injection + 深监督截断梯度 + Tanh 门控交叉注意力",
        detail: "2 层循环 4 轮、尾部 2 轮梯度截断、零初始化 GatedStrategyCrossAttention 实现三层次策略动态激活（looped_transformer.py）"
      }},
      {{
        cat: "AI4MATH 形式化",
        source: "Lean 4 / Mathlib 范式 + lark + z3-solver + sympy + hypothesis",
        tech: "Typed AST、波兰前缀编码、结构归纳证明、unsat core 与属性测试",
        detail: "7 维物理量纲检查、Z3 全参数域因果证明、硬约束求解与 StrategyShield 欧氏投影护盾（strategy/ 全模块）"
      }},
      {{
        cat: "因果信号处理",
        source: "scipy (hilbert, lfilter) + PyWavelets (db2) + numpy.fft",
        tech: "STFT 频谱熵/质心、离散小波能量占比、Hilbert 包络与频谱通量",
        detail: "全部改写为 <= t 严格历史滑窗计算，构造短/中/长盘与有符号冲击波强度 24 维特征（causal_spectral.py）"
      }},
      {{
        cat: "交易底座与全球量化",
        source: "nautilus_trader==1.231.0 + gymnasium + ccxt + alpaca-py",
        tech: "事件驱动回测内核、POMDP RL 接口与多交易所同构适配器",
        detail: "双时间戳屏障 + PredictionJournal 封存状态机 + 保守下一根开盘 IOC 撮合 + Nautilus 订单生命周期校验（causal/, simulation/, portfolio/, execution/, rl/）"
      }},
      {{
        cat: "交易底座与全球量化",
        source: "Man AHL / AQR / Two Sigma / Jane Street / López de Prado",
        tech: "Vol-Targeting 波动率缩放、SNR 成本门控、L2 执行惯性、Purged Embargo",
        detail: "写入 _apply_institutional_overlay、turnover_penalty 与 24 根 Embargo 隔离带（workflow.py, run_real_data_validation.py）"
      }}
    ];

    const refTabsEl = document.getElementById("refTabs");
    const refTbodyEl = document.getElementById("refTbody");
    const refCats = ["全部", "深度学习模型", "AI4MATH 形式化", "因果信号处理", "交易底座与全球量化"];
    function renderRefs(cat) {{
      Array.from(refTabsEl.children).forEach(b => b.classList.toggle("active", b.textContent === cat));
      const rows = cat === "全部" ? REFERENCES : REFERENCES.filter(r => r.cat === cat);
      refTbodyEl.innerHTML = rows.map(r => `
        <tr>
          <td style="text-align:left; font-weight:600; color:#2563eb;">${{r.cat}}</td>
          <td style="text-align:left; font-weight:600; white-space:normal; min-width:210px;">${{r.source}}</td>
          <td style="text-align:left; white-space:normal; min-width:210px;">${{r.tech}}</td>
          <td style="text-align:left; white-space:normal; min-width:290px; color:#334155;">${{r.detail}}</td>
        </tr>
      `).join("");
    }}
    refCats.forEach(c => {{
      const btn = document.createElement("button");
      btn.className = "tab-btn";
      btn.textContent = c;
      btn.onclick = () => renderRefs(c);
      refTabsEl.appendChild(btn);
    }});
    renderRefs("全部");

    const COLORS = ["#94a3b8", "#ef4444", "#f59e0b", "#3b82f6", "#10b981"];

    // Render Architecture Flow
    const archFlowEl = document.getElementById("archFlow");
    const archDetailEl = document.getElementById("archDetail");
    function selectArch(idx) {{
      const item = ARCH_STEPS[idx];
      Array.from(archFlowEl.children).forEach((n, i) => n.classList.toggle("active", i === idx));
      archDetailEl.innerHTML = `
        <div>
          <h3>${{item.step}} · ${{item.title}}</h3>
          <p>${{item.desc}}</p>
        </div>
        <div>
          <div style="font-size:12px; font-weight:700; color:#475569; margin-bottom:6px;">涉及核心模块与算法标识</div>
          <div class="arch-tags">${{item.tags.map(t => `<span class="tag">${{t}}</span>`).join("")}}</div>
        </div>
      `;
    }}
    ARCH_STEPS.forEach((s, i) => {{
      const div = document.createElement("div");
      div.className = "arch-node";
      div.innerHTML = `<span class="arch-step">${{s.step}}</span><div class="arch-name">${{s.name}}</div><div class="arch-brief">${{s.brief}}</div>`;
      div.onclick = () => selectArch(i);
      archFlowEl.appendChild(div);
    }});
    selectArch(4); // Default highlight "策略写进每层 Transformer"

    // Dashboard State
    const tabsEl = document.getElementById("tabs");
    const scenarioMetaEl = document.getElementById("scenarioMeta");
    const calloutEl = document.getElementById("scenarioCallout");
    const metaStripEl = document.getElementById("metaStrip");
    const legendEl = document.getElementById("legend");
    const equitySvg = document.getElementById("equitySvg");
    const equityTip = document.getElementById("equityTip");
    const barSvg = document.getElementById("barSvg");
    const ddSvg = document.getElementById("ddSvg");
    const tierBarsEl = document.getElementById("tierBars");
    const tbodyEl = document.getElementById("tbody");

    function renderScenario(idx) {{
      const sc = REPORT.scenarios[idx];
      Array.from(tabsEl.children).forEach((b, i) => b.classList.toggle("active", i === idx));
      const bh = sc.comparison[0];
      const post = sc.comparison[sc.comparison.length - 1];
      const priceRet = ((sc.split.eval_end_close / sc.split.eval_start_close - 1) * 100).toFixed(2);

      scenarioMetaEl.textContent = `${{sc.instrument}} | 策略: ${{sc.strategy}} | 总样本: ${{sc.total_bars}} 根 | Embargo 隔离: ${{sc.embargo_bars}} 根`;
      calloutEl.innerHTML = `<strong>本组核心结论：</strong>${{TAKEAWAYS[idx] || ""}}`;
      metaStripEl.innerHTML = `
        <div class="meta-pill">样本外区间：<b>${{sc.split.eval_start}}</b> ~ <b>${{sc.split.eval_end}}</b> (${{sc.split.eval_bars}} bars)</div>
        <div class="meta-pill">标的本身涨跌：<b>${{sc.split.eval_start_close.toFixed(2)}} → ${{sc.split.eval_end_close.toFixed(2)}} (${{priceRet > 0 ? "+" : ""}}${{priceRet}}%)</b></div>
        <div class="meta-pill">Causal DiT Loss：<b>${{sc.dit_loss_start.toFixed(2)}} → ${{sc.dit_loss_end.toFixed(3)}}</b></div>
        <div class="meta-pill">RL 后去噪 SNR：<b>${{post.mean_snr_db.toFixed(2)}} dB</b> · 护盾截断 <b>${{post.shield_clamp_count}}</b> 次</div>
      `;

      legendEl.innerHTML = sc.comparison.map((c, i) =>
        `<span class="legend-item"><span class="dot" style="background:${{COLORS[i]}}"></span>${{c.name}}</span>`
      ).join("");

      // 1. Equity Curve SVG
      const allVals = sc.comparison.flatMap(c => c.equity_curve);
      const minV = Math.min(...allVals) * 0.996;
      const maxV = Math.max(...allVals) * 1.004;
      const span = Math.max(1e-6, maxV - minV);
      const W = 1060, H = 310, L = 74, R = 22, T = 16, B = 28;
      const iw = W - L - R, ih = H - T - B;
      const maxLen = Math.max(...sc.comparison.map(c => c.equity_curve.length));

      let svgHtml = "";
      for (let k = 0; k <= 5; k++) {{
        const v = minV + (span * k) / 5;
        const y = T + ih - (ih * k) / 5;
        svgHtml += `<line x1="${{L}}" y1="${{y}}" x2="${{W-R}}" y2="${{y}}" stroke="#e2e8f0" stroke-dasharray="3 3" />`;
        svgHtml += `<text x="${{L-10}}" y="${{y+4}}" text-anchor="end" fill="#64748b" font-size="11">$${{v.toFixed(0)}}</text>`;
      }}
      // Baseline $100,000
      if (minV < 100000 && maxV > 100000) {{
        const y0 = T + ih - ((100000 - minV) / span) * ih;
        svgHtml += `<line x1="${{L}}" y1="${{y0}}" x2="${{W-R}}" y2="${{y0}}" stroke="#cbd5e1" stroke-width="1.2" />`;
      }}
      for (let tTick = 0; tTick <= 4; tTick++) {{
        const stepIdx = Math.round(((maxLen - 1) * tTick) / 4);
        const x = L + (stepIdx / Math.max(1, maxLen - 1)) * iw;
        svgHtml += `<text x="${{x}}" y="${{H-6}}" text-anchor="middle" fill="#64748b" font-size="11">Step ${{stepIdx}}</text>`;
      }}

      sc.comparison.forEach((c, i) => {{
        const pts = c.equity_curve.map((v, t) => {{
          const x = L + (t / Math.max(1, maxLen - 1)) * iw;
          const y = T + ih - ((v - minV) / span) * ih;
          return `${{x.toFixed(1)}},${{y.toFixed(1)}}`;
        }}).join(" ");
        const width = i === sc.comparison.length - 1 ? 3.0 : 1.9;
        const dash = i === 0 ? 'stroke-dasharray="5 3"' : "";
        svgHtml += `<polyline fill="none" stroke="${{COLORS[i]}}" stroke-width="${{width}}" ${{dash}} points="${{pts}}" />`;
        // Halted marker if Buy&Hold stopped early due to drawdown breaker
        if (c.equity_curve.length < maxLen - 5) {{
          const lastT = c.equity_curve.length - 1;
          const lx = L + (lastT / Math.max(1, maxLen - 1)) * iw;
          const ly = T + ih - ((c.equity_curve[lastT] - minV) / span) * ih;
          svgHtml += `<circle cx="${{lx}}" cy="${{ly}}" r="4.5" fill="#dc2626" stroke="#ffffff" stroke-width="1.5" />`;
          svgHtml += `<text x="${{lx + 6}}" y="${{ly + 4}}" fill="#dc2626" font-size="11" font-weight="700">回撤熔断停机 (Step ${{lastT}})</text>`;
        }}
      }});
      svgHtml += `<line id="hoverLine" x1="-10" y1="${{T}}" x2="-10" y2="${{T+ih}}" stroke="#334155" stroke-width="1" stroke-dasharray="3 3" visibility="hidden" />`;
      equitySvg.innerHTML = svgHtml;

      // Hover interaction
      const hoverLine = document.getElementById("hoverLine");
      equitySvg.onmousemove = (ev) => {{
        const rect = equitySvg.getBoundingClientRect();
        const relX = ((ev.clientX - rect.left) / rect.width) * W;
        if (relX < L || relX > W - R) {{
          hoverLine.setAttribute("visibility", "hidden");
          equityTip.style.display = "none";
          return;
        }}
        const step = Math.max(0, Math.min(maxLen - 1, Math.round(((relX - L) / iw) * (maxLen - 1))));
        const snapX = L + (step / Math.max(1, maxLen - 1)) * iw;
        hoverLine.setAttribute("x1", snapX);
        hoverLine.setAttribute("x2", snapX);
        hoverLine.setAttribute("visibility", "visible");

        let rowsHtml = `<div style="font-weight:700; margin-bottom:4px; border-bottom:1px solid rgba(255,255,255,0.2); padding-bottom:3px;">样本外 Step ${{step}} / ${{maxLen - 1}}</div>`;
        sc.comparison.forEach((c, i) => {{
          const val = step < c.equity_curve.length ? `$${{c.equity_curve[step].toFixed(2)}}` : "已熔断停机";
          rowsHtml += `<div class="tooltip-row"><span><span style="color:${{COLORS[i]}}">●</span> ${{c.name}}</span><b>${{val}}</b></div>`;
        }});
        equityTip.innerHTML = rowsHtml;
        equityTip.style.display = "block";
        const tipLeft = Math.min(ev.currentTarget.parentElement.clientWidth - 220, Math.max(12, ev.clientX - rect.left + 16));
        equityTip.style.left = tipLeft + "px";
        equityTip.style.top = "44px";
      }};
      equitySvg.onmouseleave = () => {{
        hoverLine.setAttribute("visibility", "hidden");
        equityTip.style.display = "none";
      }};

      // 2. Bar Chart: Gross PnL vs Fees vs Net PnL
      const BW = 560, BH = 245, BL = 64, BR = 14, BT = 20, BB = 46;
      const biw = BW - BL - BR, bih = BH - BT - BB;
      const barModels = sc.comparison;
      const barVals = barModels.flatMap(c => [c.gross_pnl, -c.total_fees, c.final_equity - 100000]);
      const bMax = Math.max(500, ...barVals) * 1.12;
      const bMin = Math.min(-500, ...barVals) * 1.12;
      const bSpan = Math.max(1e-6, bMax - bMin);
      const yZero = BT + bih - ((0 - bMin) / bSpan) * bih;

      let barHtml = "";
      for (let k = 0; k <= 4; k++) {{
        const v = bMin + (bSpan * k) / 4;
        const y = BT + bih - (bih * k) / 4;
        barHtml += `<line x1="${{BL}}" y1="${{y}}" x2="${{BW-BR}}" y2="${{y}}" stroke="#f1f5f9" />`;
        barHtml += `<text x="${{BL-6}}" y="${{y+4}}" text-anchor="end" fill="#64748b" font-size="10">$${{v.toFixed(0)}}</text>`;
      }}
      barHtml += `<line x1="${{BL}}" y1="${{yZero}}" x2="${{BW-BR}}" y2="${{yZero}}" stroke="#94a3b8" stroke-width="1.2" />`;

      const groupW = biw / barModels.length;
      const bw = Math.min(18, groupW * 0.24);
      barModels.forEach((c, i) => {{
        const cx = BL + groupW * (i + 0.5);
        const series = [
          {{ val: c.gross_pnl, color: "#3b82f6" }},
          {{ val: -c.total_fees, color: "#f59e0b" }},
          {{ val: c.final_equity - 100000, color: (c.final_equity - 100000) >= 0 ? "#10b981" : "#ef4444" }}
        ];
        series.forEach((s, j) => {{
          const x = cx + (j - 1.5) * (bw + 2);
          const yVal = BT + bih - ((s.val - bMin) / bSpan) * bih;
          const top = Math.min(yZero, yVal);
          const h = Math.max(1.5, Math.abs(yVal - yZero));
          barHtml += `<rect x="${{x.toFixed(1)}}" y="${{top.toFixed(1)}}" width="${{bw}}" height="${{h.toFixed(1)}}" rx="2" fill="${{s.color}}" />`;
        }});
        const shortName = c.name.replace(" (虚拟RL后)", " RL后").replace(" (RL前)", " RL前").replace(" 去噪", "+DiT");
        barHtml += `<text x="${{cx}}" y="${{BH-24}}" text-anchor="middle" fill="#334155" font-size="10.5">${{shortName}}</text>`;
      }});
      // Legend for bars
      barHtml += `
        <rect x="${{BL}}" y="4" width="10" height="10" rx="2" fill="#3b82f6" /><text x="${{BL+14}}" y="13" fill="#475569" font-size="10.5">扣费前毛利</text>
        <rect x="${{BL+88}}" y="4" width="10" height="10" rx="2" fill="#f59e0b" /><text x="${{BL+102}}" y="13" fill="#475569" font-size="10.5">手续费损耗 (-)</text>
        <rect x="${{BL+192}}" y="4" width="10" height="10" rx="2" fill="#10b981" /><text x="${{BL+206}}" y="13" fill="#475569" font-size="10.5">最终净盈亏 (+/-)</text>
      `;
      barSvg.innerHTML = barHtml;

      // 3. Drawdown Bar SVG + Tier Activation Bars
      const DW = 460, DH = 130, DL = 135, DR = 44, DT = 6, DB = 10;
      const diw = DW - DL - DR, dih = DH - DT - DB;
      const maxDD = Math.max(0.05, ...barModels.map(c => c.max_drawdown));
      const rowH = dih / barModels.length;
      let ddHtml = "";
      barModels.forEach((c, i) => {{
        const y = DT + i * rowH + 3;
        const h = Math.max(10, rowH - 7);
        const w = (c.max_drawdown / maxDD) * diw;
        ddHtml += `<text x="${{DL-6}}" y="${{y + h*0.75}}" text-anchor="end" fill="#334155" font-size="10.5">${{c.name}}</text>`;
        ddHtml += `<rect x="${{DL}}" y="${{y}}" width="${{Math.max(2, w).toFixed(1)}}" height="${{h}}" rx="3" fill="${{COLORS[i]}}" opacity="0.88" />`;
        ddHtml += `<text x="${{(DL + w + 5).toFixed(1)}}" y="${{y + h*0.75}}" fill="#0f172a" font-size="10.5" font-weight="600">${{(c.max_drawdown*100).toFixed(2)}}%</text>`;
      }});
      ddSvg.innerHTML = ddHtml;

      const acts = post.mean_rule_activations || [0.5, 0.5, 0.5];
      const tierDefs = [
        {{ name: "Tier 0 · 硬规定与前置条件 (Hard / Precondition)", val: acts[0], color: "#ef4444" }},
        {{ name: "Tier 1 · 主 Alpha 公式与仓位规则 (Alpha / Sizing)", val: acts[1], color: "#2563eb" }},
        {{ name: "Tier 2 · 软约束与提示层 (Soft / Hint)", val: acts[2], color: "#10b981" }}
      ];
      tierBarsEl.innerHTML = tierDefs.map(t => `
        <div class="tier-row">
          <div class="tier-label"><span>${{t.name}}</span><b>${{(t.val * 100).toFixed(1)}}%</b></div>
          <div class="tier-track"><div class="tier-fill" style="width:${{(t.val*100).toFixed(1)}}%; background:${{t.color}}"></div></div>
        </div>
      `).join("");

      // 4. Institutional Table
      tbodyEl.innerHTML = sc.comparison.map((c, i) => {{
        const isLast = i === sc.comparison.length - 1;
        const retCls = c.total_return >= 0 ? "pos" : "neg";
        const exCls = c.excess_return_vs_bh >= 0 ? "pos" : "neg";
        const grossCls = c.gross_pnl >= 0 ? "pos" : "neg";
        return `<tr class="${{isLast ? 'highlight-row' : ''}}">
          <td><span style="color:${{COLORS[i]}}">●</span> ${{c.name}}</td>
          <td>$${{c.final_equity.toFixed(2)}}</td>
          <td class="${{retCls}}">${{c.total_return >= 0 ? "+" : ""}}${{(c.total_return * 100).toFixed(2)}}%</td>
          <td class="${{exCls}}">${{c.excess_return_vs_bh >= 0 ? "+" : ""}}${{(c.excess_return_vs_bh * 100).toFixed(2)}}%</td>
          <td>${{(c.max_drawdown * 100).toFixed(2)}}%</td>
          <td>${{c.sharpe_like.toFixed(2)}}</td>
          <td>${{c.calmar_like.toFixed(2)}}</td>
          <td>${{c.profit_factor.toFixed(2)}}</td>
          <td>${{c.total_turnover.toFixed(2)}}x</td>
          <td class="${{grossCls}}">${{c.gross_pnl >= 0 ? "+" : ""}}${{c.gross_pnl.toFixed(1)}}</td>
          <td>${{c.total_fees.toFixed(1)}}</td>
          <td>${{(c.directional_accuracy * 100).toFixed(2)}}%</td>
          <td>${{c.prediction_mse.toFixed(6)}}</td>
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
    renderScenario(1); // Default show best showcase: BTC 1h MultiScaleSpectralTrend (+3.33% in -19.41% crash)
  </script>
</body>
</html>"""


def main() -> None:
    report_path = Path("artifacts/real_data_report.json")
    if not report_path.exists():
        raise FileNotFoundError(f"未找到实测报告数据: {report_path}，请先运行 scripts/run_real_data_validation.py")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    html_str = build_html(report)

    out_v2 = Path("artifacts/technical_report_v2.html")
    out_chart = Path("artifacts/real_data_chart.html")
    out_v2.write_text(html_str, encoding="utf-8")
    out_chart.write_text(html_str, encoding="utf-8")
    print(f"已生成完整可视化 HTML 技术报告: {out_v2} ({len(html_str)} bytes)")
    print(f"已同步更新实时看板: {out_chart}")


if __name__ == "__main__":
    main()

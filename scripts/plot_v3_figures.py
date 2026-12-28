"""Generate publication-ready academic figures for FinanceTransform V3."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT / "artifacts"
ASSETS_DIR = ROOT / "assets"

COLOR_POS = "#059669"       # Emerald/teal for positive Sharpe
COLOR_DEG = "#dc2626"       # Crimson for degraded variants (< baseline)
COLOR_BASE = "#475569"      # Slate for baseline 00_V3_Full
COLOR_MID = "#94a3b8"       # Muted slate for negative Sharpe above baseline

COLOR_V2 = "#64748b"        # Slate for V2 Legacy
COLOR_V3 = "#2563eb"        # Royal blue for V3 Full
COLOR_P1 = "#d97706"        # Amber for P1
COLOR_P2 = "#059669"        # Emerald for P2 UltraLite
COLOR_P3 = "#7c3aed"        # Violet for P3


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial"],
            "axes.facecolor": "#ffffff",
            "figure.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e2e8f0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.85,
            "xtick.color": "#334155",
            "ytick.color": "#334155",
            "text.color": "#0f172a",
            "axes.labelcolor": "#1e293b",
            "axes.titlecolor": "#0f172a",
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#cbd5e1",
            "legend.framealpha": 0.96,
        }
    )


def _load_json(name: str) -> dict:
    return json.loads((ARTIFACTS_DIR / name).read_text(encoding="utf-8"))


def _ablation_color(variant: str, sharpe: float, base_sharpe: float) -> str:
    if variant == "00_V3_Full":
        return COLOR_BASE
    if sharpe > 0.0:
        return COLOR_POS
    if sharpe < base_sharpe:
        return COLOR_DEG
    return COLOR_MID


def plot_ablation_benchmark() -> Path:
    data = _load_json("v3_ablation_report.json")["results"]
    base_row = next(r for r in data if r["variant"] == "00_V3_Full")
    base_sharpe = float(base_row["mean_sharpe"])

    # Sort descending by Mean Sharpe so top performers appear at the top of Panel A
    sorted_rows = sorted(data, key=lambda r: float(r["mean_sharpe"]), reverse=True)

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(16.8, 7.0),
        gridspec_kw={"width_ratios": [1.12, 1.05], "wspace": 0.26},
    )
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # Panel A: 12-Factor Ablation Mean Sharpe Ratio (Horizontal Bars)
    # ------------------------------------------------------------------
    variants = [r["variant"] for r in sorted_rows]
    sharpes = [float(r["mean_sharpe"]) for r in sorted_rows]
    colors = [_ablation_color(v, s, base_sharpe) for v, s in zip(variants, sharpes)]

    y_pos = np.arange(len(variants))[::-1]
    ax_a.barh(
        y_pos,
        sharpes,
        height=0.66,
        color=colors,
        edgecolor="#ffffff",
        linewidth=0.6,
        zorder=3,
    )

    ax_a.axvline(0.0, color="#0f172a", linewidth=1.0, linestyle="-", zorder=4)
    ax_a.axvline(
        base_sharpe,
        color=COLOR_BASE,
        linewidth=1.1,
        linestyle=":",
        zorder=4,
    )

    for y, s, v in zip(y_pos, sharpes, variants):
        offset = 0.045 if s >= 0 else -0.045
        ha = "left" if s >= 0 else "right"
        fw = "bold" if (s > 0 or v == "00_V3_Full") else "normal"
        txt_color = "#065f46" if s > 0 else ("#991b1b" if s < base_sharpe else "#1e293b")
        ax_a.text(
            s + offset,
            y,
            f"{s:+.2f}",
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight=fw,
            color=txt_color,
            zorder=5,
        )

    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(variants, fontsize=8.8)
    for tick_label in ax_a.get_yticklabels():
        if tick_label.get_text() == "00_V3_Full":
            tick_label.set_fontweight("bold")
            tick_label.set_color("#0f172a")

    ax_a.set_xlim(-2.65, 0.72)
    ax_a.set_xlabel("Mean Sharpe Ratio (4-Market Ablation Suite)", fontsize=10, fontweight="bold", labelpad=8)
    ax_a.set_title(
        "A. 12-Factor Ablation Mean Sharpe Ratio",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax_a.grid(axis="x", linestyle="--", alpha=0.75, zorder=0)
    ax_a.grid(axis="y", visible=False)

    # Upper-left area (x < -0.5, top rows) is completely empty whitespace
    legend_handles_a = [
        mpatches.Patch(color=COLOR_POS, label="Positive Sharpe (> 0)"),
        mpatches.Patch(color=COLOR_MID, label="Improved vs. Baseline (<= 0)"),
        mpatches.Patch(color=COLOR_BASE, label="Baseline (00_V3_Full: -1.20)"),
        mpatches.Patch(color=COLOR_DEG, label="Degraded vs. Baseline (< -1.20)"),
    ]
    ax_a.legend(
        handles=legend_handles_a,
        loc="upper left",
        fontsize=8.1,
        frameon=True,
        borderpad=0.55,
    )

    # ------------------------------------------------------------------
    # Panel B: Runtime (s) vs Mean Directional Accuracy (%)
    # ------------------------------------------------------------------
    runtimes = np.array([float(r["elapsed_s"]) for r in data])
    dir_accs = np.array([float(r["mean_dir_acc"]) * 100.0 for r in data])
    all_variants = [r["variant"] for r in data]
    all_sharpes = [float(r["mean_sharpe"]) for r in data]
    all_colors = [_ablation_color(v, s, base_sharpe) for v, s in zip(all_variants, all_sharpes)]

    key_variants = {
        "09_No_RL_SupervisedOnly",
        "01_No_CausalDiT",
        "06_No_DiffAttention",
        "10_No_SupervisedPretrain_RLOnly",
        "00_V3_Full",
    }

    for x, y, c, v in zip(runtimes, dir_accs, all_colors, all_variants):
        is_key = v in key_variants
        ax_b.scatter(
            x,
            y,
            s=155 if is_key else 90,
            color=c,
            edgecolors="#0f172a" if is_key else "#ffffff",
            linewidths=1.4 if is_key else 1.0,
            alpha=0.92,
            zorder=4 if is_key else 3,
        )

    ax_b.axhline(50.0, color="#64748b", linestyle="--", linewidth=1.0, zorder=2)
    ax_b.text(
        160.0,
        50.09,
        "Random Walk (50.0%)",
        fontsize=8.1,
        color="#64748b",
        ha="left",
        va="bottom",
        style="italic",
    )

    # Callout boxes carefully placed in unoccupied regions
    callouts: dict[str, tuple[tuple[float, float], str, str]] = {
        "09_No_RL_SupervisedOnly": ((222.0, 52.00), "center", "bottom"),
        "01_No_CausalDiT": ((265.0, 46.85), "center", "top"),
        "06_No_DiffAttention": ((428.0, 52.75), "center", "bottom"),
        "10_No_SupervisedPretrain_RLOnly": ((248.0, 49.05), "center", "top"),
        "00_V3_Full": ((430.0, 49.35), "center", "top"),
    }

    short_offsets: dict[str, tuple[float, float, str, str]] = {
        "02_No_FeatureGate_MASTER": (7.0, 0.14, "left", "bottom"),
        "03_No_CIBranch_PatchTST": (-7.0, 0.12, "right", "bottom"),
        "04_No_MultiScaleDecomp_DLinear": (-8.0, -0.05, "right", "center"),
        "05_No_InvertedVariate_iTrans": (-8.0, -0.08, "right", "top"),
        "07_No_Looping_1Loop": (0.0, 0.22, "center", "bottom"),
        "08_No_StrategyCrossAttn": (-8.0, 0.15, "right", "bottom"),
        "11_No_VolTarget_NoConfGate": (-8.0, 0.02, "right", "center"),
    }

    for r in data:
        v = r["variant"]
        x = float(r["elapsed_s"])
        y = float(r["mean_dir_acc"]) * 100.0
        s = float(r["mean_sharpe"])
        if v in callouts:
            xytext, ha, va = callouts[v]
            label_txt = f"{v}\n({x:.1f}s, {y:.2f}%, SR {s:+.2f})"
            ax_b.annotate(
                label_txt,
                xy=(x, y),
                xytext=xytext,
                ha=ha,
                va=va,
                fontsize=7.9,
                fontweight="bold",
                color="#0f172a",
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "#f8fafc",
                    "edgecolor": _ablation_color(v, s, base_sharpe),
                    "linewidth": 1.05,
                    "alpha": 0.96,
                },
                arrowprops={
                    "arrowstyle": "->",
                    "color": "#475569",
                    "linewidth": 0.95,
                    "shrinkA": 2,
                    "shrinkB": 6,
                    "connectionstyle": "arc3,rad=0.08",
                },
                zorder=6,
            )
        else:
            dx, dy, ha, va = short_offsets[v]
            code = v.split("_", 1)[0]
            ax_b.text(
                x + dx,
                y + dy,
                code,
                fontsize=8.1,
                fontweight="bold",
                color="#334155",
                ha=ha,
                va=va,
                zorder=5,
            )

    ax_b.set_xlim(152.0, 495.0)
    ax_b.set_ylim(46.0, 53.75)
    ax_b.set_xlabel("Wall-Clock Runtime (seconds)", fontsize=10, fontweight="bold", labelpad=8)
    ax_b.set_ylabel("Mean Directional Accuracy (%)", fontsize=10, fontweight="bold", labelpad=8)
    ax_b.set_title(
        "B. Efficiency vs. Directional Accuracy Across Ablations",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    fig.suptitle(
        "FinanceTransform V3: 12-Factor Module Ablation Analysis",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    out_path = ASSETS_DIR / "ablation_benchmark.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="#ffffff")
    plt.close(fig)
    return out_path


def plot_pruned_comparison() -> Path:
    v2_data = _load_json("v3_vs_v2_benchmark.json")["v2"]
    v3_core = _load_json("v3_core_benchmark.json")["v3"]
    pruned_list = _load_json("v3_pruned_comparison.json")["results"]
    pruned_map = {r["variant"]: r for r in pruned_list}

    p1 = pruned_map["P1_NoDiT_NoDiff_SupOnly"]
    p2 = pruned_map["P2_UltraLite_1Loop_NoStratXA_SupOnly"]
    p3 = pruned_map["P3_NoDiT_NoDiff_WithRL"]

    core_markets = [
        ("BTC_1h_Spectral", "BTC_1h"),
        ("ETH_1h_Spectral", "ETH_1h"),
        ("CN_510300_1d", "CN_510300"),
        ("HK_0700_1d", "HK_0700"),
        ("US_SPY_1d", "US_SPY"),
        ("US_QQQ_1d", "US_QQQ"),
    ]

    def extract_returns(variant_dict: dict) -> list[float]:
        by_sc = {s["scenario"]: float(s["return"]) * 100.0 for s in variant_dict["scenarios"]}
        return [by_sc[k] for k, _ in core_markets]

    v2_ret = extract_returns(v2_data)
    v3_ret = extract_returns(v3_core)
    p2_ret = extract_returns(p2)

    fig, (ax_a, ax_b) = plt.subplots(
        1,
        2,
        figsize=(16.8, 6.8),
        gridspec_kw={"width_ratios": [1.14, 1.04], "wspace": 0.24},
    )
    fig.patch.set_facecolor("#ffffff")

    # ------------------------------------------------------------------
    # Panel A: Per-Market Return (%) Grouped Bar Chart
    # ------------------------------------------------------------------
    x = np.arange(len(core_markets))
    width = 0.26

    bars_v2 = ax_a.bar(x - width, v2_ret, width=width, color=COLOR_V2, label="V2 Legacy", zorder=3)
    bars_v3 = ax_a.bar(x, v3_ret, width=width, color=COLOR_V3, label="V3 Full", zorder=3)
    bars_p2 = ax_a.bar(x + width, p2_ret, width=width, color=COLOR_P2, label="P2 UltraLite", zorder=3)

    ax_a.axhline(0.0, color="#0f172a", linewidth=1.0, zorder=4)

    for bars in (bars_v2, bars_v3, bars_p2):
        for bar in bars:
            val = bar.get_height()
            cx = bar.get_x() + bar.get_width() / 2.0
            if val >= 0:
                ax_a.text(
                    cx,
                    val + 0.45,
                    f"{val:+.2f}%",
                    ha="center",
                    va="bottom",
                    rotation=90,
                    fontsize=7.6,
                    color="#1e293b",
                    zorder=5,
                )
            else:
                ax_a.text(
                    cx,
                    val - 0.45,
                    f"{val:+.2f}%",
                    ha="center",
                    va="top",
                    rotation=90,
                    fontsize=7.6,
                    color="#1e293b",
                    zorder=5,
                )

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([lbl for _, lbl in core_markets], fontsize=9.5, fontweight="bold")
    ax_a.set_ylim(-27.2, 15.2)
    ax_a.set_ylabel("Out-of-Sample Return (%)", fontsize=10, fontweight="bold", labelpad=8)
    ax_a.set_title(
        "A. Per-Market Return Comparison (6 Core Markets)",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )
    ax_a.grid(axis="x", visible=False)
    ax_a.legend(loc="lower left", ncol=3, fontsize=8.8)

    # ------------------------------------------------------------------
    # Panel B: Efficiency vs Performance Frontier
    # ------------------------------------------------------------------
    frontier_models = [
        {
            "name": "V2 Legacy (9-mkt)",
            "data": v2_data,
            "color": COLOR_V2,
            "xytext": (785.0, -1.04),
            "ha": "center",
            "va": "bottom",
        },
        {
            "name": "V3 Full",
            "data": v3_core,
            "color": COLOR_V3,
            "xytext": (835.0, 0.56),
            "ha": "center",
            "va": "bottom",
        },
        {
            "name": "P1 (NoDiT/NoDiff/Sup)",
            "data": p1,
            "color": COLOR_P1,
            "xytext": (285.0, -0.84),
            "ha": "center",
            "va": "top",
        },
        {
            "name": "P2 UltraLite (8.2x speedup)",
            "data": p2,
            "color": COLOR_P2,
            "xytext": (245.0, 0.56),
            "ha": "center",
            "va": "bottom",
        },
        {
            "name": "P3 (NoDiT/NoDiff/RL)",
            "data": p3,
            "color": COLOR_P3,
            "xytext": (615.0, -0.44),
            "ha": "center",
            "va": "top",
        },
    ]

    def bubble_size(dir_acc_pct: float) -> float:
        return 120.0 + max(0.0, dir_acc_pct - 48.0) * 145.0

    ax_b.axhline(0.0, color="#64748b", linestyle="--", linewidth=1.0, zorder=2)

    for m in frontier_models:
        d = m["data"]
        rt = float(d["elapsed_s"])
        sr = float(d["mean_sharpe"])
        da = float(d["mean_dir_acc"]) * 100.0
        sz = bubble_size(da)

        is_p2 = m["name"].startswith("P2")
        ax_b.scatter(
            rt,
            sr,
            s=sz,
            color=m["color"],
            alpha=0.88,
            edgecolors="#0f172a" if is_p2 else "#ffffff",
            linewidths=2.0 if is_p2 else 1.2,
            zorder=5 if is_p2 else 4,
        )

        label_txt = f"{m['name']}\n{rt:.1f}s | SR {sr:+.2f} | Dir {da:.2f}%"
        ax_b.annotate(
            label_txt,
            xy=(rt, sr),
            xytext=m["xytext"],
            ha=m["ha"],
            va=m["va"],
            fontsize=8.0,
            fontweight="bold",
            color="#0f172a",
            bbox={
                "boxstyle": "round,pad=0.30",
                "facecolor": "#ecfdf5" if is_p2 else "#f8fafc",
                "edgecolor": m["color"],
                "linewidth": 1.3 if is_p2 else 0.95,
                "alpha": 0.96,
            },
            arrowprops={
                "arrowstyle": "->",
                "color": "#475569",
                "linewidth": 0.95,
                "shrinkA": 2,
                "shrinkB": 8,
            },
            zorder=6,
        )

    # Speedup arrow from V3 Full to P2 UltraLite
    v3_rt, v3_sr = float(v3_core["elapsed_s"]), float(v3_core["mean_sharpe"])
    p2_rt, p2_sr = float(p2["elapsed_s"]), float(p2["mean_sharpe"])
    speedup = v3_rt / p2_rt
    ax_b.annotate(
        "",
        xy=(p2_rt + 22.0, p2_sr + 0.01),
        xytext=(v3_rt - 25.0, v3_sr + 0.01),
        arrowprops={
            "arrowstyle": "->,head_width=0.35,head_length=0.5",
            "color": COLOR_P2,
            "linewidth": 1.8,
            "linestyle": "--",
        },
        zorder=3,
    )
    ax_b.text(
        (v3_rt + p2_rt) / 2.0,
        (v3_sr + p2_sr) / 2.0 + 0.045,
        f"{speedup:.1f}x faster ({v3_rt:.0f}s -> {p2_rt:.0f}s)",
        ha="center",
        va="bottom",
        fontsize=8.6,
        fontweight="bold",
        color="#047857",
        zorder=6,
    )

    for ref_da in [48.5, 49.5, 50.4]:
        ax_b.scatter(
            [],
            [],
            s=bubble_size(ref_da),
            color="#cbd5e1",
            edgecolors="#475569",
            linewidth=0.9,
            label=f"DirAcc {ref_da:.1f}%",
        )
    ax_b.legend(
        title="Bubble Size = Mean DirAcc",
        title_fontsize=8.0,
        fontsize=7.8,
        loc="lower left",
        labelspacing=1.3,
        handletextpad=1.0,
        borderpad=0.65,
    )

    ax_b.set_xlim(0.0, 1085.0)
    ax_b.set_ylim(-1.72, 0.92)
    ax_b.set_xlabel("Wall-Clock Runtime (seconds)", fontsize=10, fontweight="bold", labelpad=8)
    ax_b.set_ylabel("Mean Sharpe Ratio", fontsize=10, fontweight="bold", labelpad=8)
    ax_b.set_title(
        "B. Efficiency vs. Performance Frontier",
        fontsize=11.5,
        fontweight="bold",
        loc="left",
        pad=12,
    )

    fig.suptitle(
        "FinanceTransform V3: Full vs. Legacy V2 & UltraLite Pruned Architectures",
        fontsize=13.5,
        fontweight="bold",
        y=0.99,
    )

    out_path = ASSETS_DIR / "pruned_comparison.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.22, facecolor="#ffffff")
    plt.close(fig)
    return out_path


def main() -> None:
    _configure_style()
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    fig1 = plot_ablation_benchmark()
    fig2 = plot_pruned_comparison()
    for path in (fig1, fig2):
        size_kb = path.stat().st_size / 1024.0
        print(f"Saved: {path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()

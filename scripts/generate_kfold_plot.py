#!/usr/bin/env python3
"""Generate the 3-panel k=5 statistical comparison plot for v1 vs. v2 vs. v3 (CPU-only).

Reads:
  - results/kfold_stat_synthetic_summary.json
  - results/kfold_stat_hancock_summary.json
Writes:
  - results/plots/07_v1_v2_v3_kfold_comparison.png (300 dpi)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
OUT_PATH = RESULTS_DIR / "plots" / "07_v1_v2_v3_kfold_comparison.png"


def main() -> int:
    synth = json.loads((RESULTS_DIR / "kfold_stat_synthetic_summary.json").read_text(encoding="utf-8"))
    hanc = json.loads((RESULTS_DIR / "kfold_stat_hancock_summary.json").read_text(encoding="utf-8"))

    methods = ["v1", "v2", "v3"]
    labels = ["v1\n(4K fixed)", "v2\n(8K fixed)", "v3\n(Adaptive)"]
    s_map = {row["method"]: row for row in synth["summaries"]}
    h_map = {row["method"]: row for row in hanc["summaries"]}

    colors = ["#64748b", "#2563eb", "#0f766e"]
    x = np.arange(len(methods))

    plt.rcParams.update({"font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), constrained_layout=True)

    # Panel 1: Synthetic k=5 Accuracy & Macro-F1
    ax = axes[0]
    w = 0.36
    acc_means = [s_map[m]["acc_mean"] * 100 for m in methods]
    acc_stds = [s_map[m]["acc_fold_std"] * 100 for m in methods]
    f1_means = [s_map[m]["macro_f1_overall"] * 100 for m in methods]
    f1_stds = [s_map[m]["macro_f1_fold_std"] * 100 for m in methods]

    b1 = ax.bar(x - w / 2, acc_means, width=w, yerr=acc_stds, capsize=4, color="#0f766e", alpha=0.92, label="Accuracy (%)")
    b2 = ax.bar(x + w / 2, f1_means, width=w, yerr=f1_stds, capsize=4, color="#0284c7", alpha=0.88, label="Macro-F1 (%)")
    ax.set_title("Synthetic Test (k=5, n=20 docs)\nAccuracy & Macro-F1")
    ax.set_xticks(x, labels)
    ax.set_ylim(75, 104)
    ax.set_ylabel("Score (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    for bar, val in zip(b1, acc_means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")
    for bar, val in zip(b2, f1_means):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Panel 2: Synthetic Prompt Tokens & LLM Calls (Compute Savings)
    ax = axes[1]
    ptoks = [s_map[m]["prompt_tokens_mean"] for m in methods]
    ptok_stds = [s_map[m]["prompt_tokens_fold_std"] for m in methods]
    calls = [s_map[m]["calls_mean"] for m in methods]
    bars = ax.bar(x, ptoks, width=0.52, yerr=ptok_stds, capsize=4, color=colors, alpha=0.92)
    ax.set_title("Synthetic Compute (k=5, n=20 docs)\nAvg Prompt Tokens / Doc (↓ better)")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(ptoks) * 1.48)
    ax.set_ylabel("Prompt Tokens / Doc")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val, c_val in zip(bars, ptoks, calls):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 260, f"{val:,.0f}\n({c_val:.1f} calls)", ha="center", va="bottom", fontsize=8, fontweight="bold")
    # Annotate v3 vs v1 reduction
    v3_p = synth["tests"]["pairwise"]["v3_vs_v1"]["wilcoxon_prompt_tokens"]["p_value"]
    v3_pct = synth["tests"]["pairwise"]["v3_vs_v1"]["wilcoxon_prompt_tokens"]["pct_change"]
    ax.annotate(
        f"{v3_pct:.1f}% tokens\n(Wilcoxon p={v3_p:.5f})",
        xy=(2, ptoks[2] + 620),
        xytext=(1.15, max(ptoks) * 1.24),
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.6},
        fontsize=8.5,
        fontweight="bold",
        color="#0f766e",
        ha="center",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f0fdfa", "edgecolor": "#0f766e"},
    )

    # Panel 3: Zero-Shot HANCOCK Accuracy & Doc Fit
    ax = axes[2]
    h_acc = [h_map[m]["acc_mean"] * 100 for m in methods]
    h_std = [h_map[m]["acc_fold_std"] * 100 for m in methods]
    h_fit = [f"{h_map[m]['status_ok_docs']}/{h_map[m]['n_docs']}" for m in methods]
    h_bars = ax.bar(x, h_acc, width=0.52, yerr=h_std, capsize=4, color=colors, alpha=0.92)
    ax.set_title("HANCOCK Zero-Shot (k=5, n=15 notes)\nAccuracy (7 registry fields) & Fit")
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 32)
    ax.set_ylabel("Accuracy (%)")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val, fit_str in zip(h_bars, h_acc, h_fit):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 1.4, f"{val:.1f}%\n(fit {fit_str})", ha="center", va="bottom", fontsize=8, fontweight="bold")
    h_p = hanc["tests"]["pairwise"]["v3_vs_v1"]["mcnemar_exact_fields"]["p_value"]
    ratio = h_acc[2] / h_acc[0] if h_acc[0] > 0 else 0.0
    ax.annotate(
        f"{ratio:.2f}× vs v1\n(McNemar p={h_p:.5f},\n10↑ / 0↓)",
        xy=(2, h_acc[2] + 5.4),
        xytext=(0.75, 25.5),
        arrowprops={"arrowstyle": "->", "color": "#0f766e", "lw": 1.6},
        fontsize=8.2,
        fontweight="bold",
        color="#0f766e",
        ha="center",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#f0fdfa", "edgecolor": "#0f766e"},
    )

    fig.suptitle(
        "Head-to-Head k=5 Stratified Benchmark: v1 vs. v2 vs. v3 (qwen3.5:4b, temp=0.0, seed=42, think=False)",
        fontsize=13,
        fontweight="bold",
    )
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved plot: {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

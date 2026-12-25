#!/usr/bin/env python3
"""Generate Slice 2 comparison plots (matplotlib/seaborn) into results/plots/."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate Slice 2 evaluation comparison plots.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    plots_dir = args.results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    summary_df = pd.read_csv(args.results_dir / f"metrics_summary_{args.split}.csv")
    style_df = pd.read_csv(args.results_dir / f"metrics_by_style_{args.split}.csv")
    vendor_df = pd.read_csv(args.results_dir / f"metrics_by_vendor_{args.split}.csv")
    repair_df = pd.read_csv(args.results_dir / f"repair_impact_{args.split}.csv")

    cfg_order = ["baseline", "structured", "validated", "agentic"]

    # 1. Overall Accuracy & Bootstrap 95% CI by Model x Config
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(
        data=summary_df, x="model", y="overall_accuracy", hue="config", hue_order=cfg_order, ax=ax
    )
    ax.set_title(f"Overall Field Accuracy by Model & Configuration ({args.split} split)")
    ax.set_ylabel("Overall Exact/Normalized Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Configuration", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(plots_dir / "01_overall_accuracy_by_model_config.png", dpi=150)
    plt.close(fig)

    # 2. Evidence Coverage vs Unsupported Claim Rate
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.barplot(
        data=summary_df, x="model", y="evidence_coverage", hue="config", hue_order=cfg_order, ax=axes[0]
    )
    axes[0].set_title("Verified Evidence Coverage (↑ better)")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend_.remove()

    sns.barplot(
        data=summary_df, x="model", y="unsupported_claim_rate", hue="config", hue_order=cfg_order, ax=axes[1]
    )
    axes[1].set_title("Unsupported Claim Rate (↓ better)")
    axes[1].set_ylim(0, 1.05)
    axes[1].legend(title="Configuration", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(plots_dir / "02_reliability_evidence_vs_unsupported.png", dpi=150)
    plt.close(fig)

    # 3. Accuracy Breakdown by Report Style (Agentic vs Structured)
    fig, ax = plt.subplots(figsize=(10, 5))
    sub_style = style_df[style_df["config"].isin(["structured", "agentic"])].copy()
    sub_style["series"] = sub_style["model"] + " (" + sub_style["config"] + ")"
    sns.barplot(data=sub_style, x="subset", y="overall_accuracy", hue="series", ax=ax)
    ax.set_title("Accuracy by Report Style: Structured vs. Agentic")
    ax.set_xlabel("Report Style")
    ax.set_ylabel("Overall Field Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(title="Model (Config)", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(plots_dir / "03_accuracy_by_report_style.png", dpi=150)
    plt.close(fig)

    # 4. Cross-Vendor Format Robustness (Agentic)
    fig, ax = plt.subplots(figsize=(10, 5))
    sub_vendor = vendor_df[vendor_df["config"] == "agentic"]
    sns.barplot(data=sub_vendor, x="subset", y="overall_accuracy", hue="model", ax=ax)
    ax.set_title("Cross-Vendor Format Robustness (Agentic Pipeline)")
    ax.set_xlabel("Vendor Format")
    ax.set_ylabel("Overall Field Accuracy")
    ax.set_ylim(0, 1.05)
    ax.tick_params(axis="x", rotation=15)
    ax.legend(title="Model", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(plots_dir / "04_cross_vendor_format_robustness.png", dpi=150)
    plt.close(fig)

    # 5. Repair Impact (Fixed vs Regressed)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    rep_melt = repair_df.melt(
        id_vars=["model"],
        value_vars=["fields_fixed", "fields_regressed"],
        var_name="outcome",
        value_name="count",
    )
    sns.barplot(
        data=rep_melt,
        x="model",
        y="count",
        hue="outcome",
        palette={"fields_fixed": "#2a9d8f", "fields_regressed": "#e76f51"},
        ax=ax,
    )
    ax.set_title("Targeted Repair Impact: Fields Fixed vs. Regressions")
    ax.set_ylabel("Field Count")
    fig.tight_layout()
    fig.savefig(plots_dir / "05_repair_fixed_vs_regressed.png", dpi=150)
    plt.close(fig)

    # 6. Latency vs Accuracy Tradeoff (Seconds per Doc)
    fig, ax = plt.subplots(figsize=(8.5, 5))
    sns.scatterplot(
        data=summary_df,
        x="avg_seconds_per_doc",
        y="overall_accuracy",
        hue="model",
        style="config",
        style_order=cfg_order,
        s=140,
        ax=ax,
    )
    ax.set_title("Accuracy vs. Latency Tradeoff (Excl. Model Load Time)")
    ax.set_xlabel("Average Seconds per Document")
    ax.set_ylabel("Overall Field Accuracy")
    ax.set_ylim(0, 1.05)
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    fig.savefig(plots_dir / "06_accuracy_vs_latency.png", dpi=150)
    plt.close(fig)

    print(f"Saved 6 plots to {plots_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

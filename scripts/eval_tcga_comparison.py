#!/usr/bin/env python3
"""Unified apples-to-apples TCGA-242 comparison: ``pathology_ie`` vs. ``pathology_text``.

Strict fairness & privacy guarantees:
- Reads ``tcga242.zip`` and ``pathology_text`` saved predictions strictly read-only.
- NEVER copies raw TCGA patient text or evidence quotes into ``pathology_ie``.
- Evaluates every system on the **exact same stratified TCGA-242 final reports**,
  the **exact same 9-field intersection**, and the **exact same canonicalizer**.
- Interleaves live ``pathology_ie`` models per document to eliminate Apple Silicon
  thermal drift between models.
- Outputs aggregate JSON/CSV tables + a 2-panel Pareto & head-to-head comparison plot.

Usage:
    .venv/bin/python scripts/eval_tcga_comparison.py \
        --tcga-zip /path/to/tcga242.zip \
        --split-json /path/to/tcga242_split_v1.json \
        --pathology-text-preds-dir /path/to/pathology_text/results/v3/preds \
        --n 15 \
        --models qwen3.5:2b qwen3.5:4b
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathology_ie.comparison import (
    SHARED_TCGA_FIELDS,
    convert_pathology_ie_result,
    load_tcga242_cases,
    paired_comparison_stats,
    parse_pathology_text_prediction,
    score_shared_predictions,
    select_stratified_tcga_cases,
)
from pathology_ie.config import load_config
from pathology_ie.ingestion import ingest_text
from pathology_ie.v3 import V3OllamaClient, V3Options, run_v3_document
from pathology_ie.v4 import run_v4_hybrid_document

# Known measured Apple M1 latencies (s/doc) from pathology_text/results/v3/latency/latency.md
PATHOLOGY_TEXT_SYSTEMS: list[tuple[str, str, float]] = [
    ("pt_rules_v2_tool", "final_ext_rules_v2.jsonl", 0.01),
    ("pt_v3_seed42_greedy", "final_ext_v3_seed42_greedy.jsonl", 7.45),
    ("pt_v3_seed2026_greedy", "final_ext_v3_seed2026_greedy.jsonl", 7.45),
    ("pt_v3_seed42_vote5", "final_ext_v3_seed42_vote5.jsonl", 25.69),
]


def _load_pathology_text_preds(jsonl_path: Path, allowed_ids: set[str]) -> dict[str, dict[str, Any]]:
    preds: dict[str, dict[str, Any]] = {}
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rid = row.get("report_id")
            if rid not in allowed_ids:
                continue
            preds[rid] = parse_pathology_text_prediction(row.get("output"))
    return preds


def _generate_comparison_plot(
    summaries: list[dict[str, Any]],
    out_path: Path,
    n_docs: int,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4), dpi=160)

    # Panel A: Grouped bar chart of Overall Acc, Known Acc, Verified F1, Abstention Acc
    ax = axes[0]
    names = [s["system"] for s in summaries]
    x = np.arange(len(names))
    w = 0.20
    metrics = [
        ("overall_accuracy", "Overall Acc", "#0f766e"),
        ("known_value_accuracy", "Known-Field Acc", "#1d4ed8"),
        ("verified_f1", "Verified F1", "#7c3aed"),
        ("missing_abstention_accuracy", "Abstention Acc", "#d97706"),
    ]
    for i, (key, label, color) in enumerate(metrics):
        vals = [s[key] for s in summaries]
        ax.bar(x + (i - 1.5) * w, vals, width=w, label=label, color=color, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=24, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score (0–1)")
    ax.set_title(f"TCGA-242 Final (n={n_docs}, 9 Shared Fields): Head-to-Head")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="upper right", ncol=2)

    # Panel B: Pareto Frontier (Verified F1 vs. Latency s/doc, log scale x)
    ax2 = axes[1]
    label_offsets = {
        "pt_rules_v2_tool": (8, 8),
        "pt_v3_seed42_greedy": (-55, -28),
        "pt_v3_seed2026_greedy": (-65, 14),
        "pt_v3_seed42_vote5": (4, -30),
        "ie_v3_gemma3_1b": (8, 12),
        "ie_v3_qwen3.5_2b": (-95, 8),
        "ie_v3_qwen3.5_4b": (-105, 10),
        "ie_v4_hybrid_qwen3.5_4b": (-120, -28),
    }
    for s in summaries:
        lat = max(float(s["latency_s_per_doc"] or 0.01), 0.01)
        vf1 = float(s["verified_f1"])
        hal = float(s["hallucination_rate_on_absent"])
        is_ie = s["system"].startswith("ie_")
        color = "#0f766e" if is_ie else "#1d4ed8"
        marker = "D" if is_ie else "o"
        size = 110 if is_ie else 90
        ax2.scatter([lat], [vf1], s=size, c=color, marker=marker, edgecolors="#0f172a", linewidths=0.9, zorder=4)
        dx, dy = label_offsets.get(s["system"], (6, 6))
        ax2.annotate(
            f"{s['system']}\n(VF1={vf1:.2f}, Hal={hal:.2f})",
            xy=(lat, vf1),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=7.6,
            color="#0f172a",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7},
        )
    ax2.set_xscale("log")
    ax2.set_xlim(0.006, 300)
    ax2.set_xlabel("Latency per Document (s, log scale)")
    ax2.set_ylabel("Verified Extraction F1 (Value Match + Grounded Quote)")
    ax2.set_ylim(-0.02, 0.72)
    ax2.set_title("Pareto Frontier: Verified F1 vs. M1 Latency")
    ax2.grid(True, which="both", linestyle="--", alpha=0.3)

    fig.suptitle(
        "Apples-to-Apples Benchmark: pathology_ie (Zero-Shot Agentic) vs. pathology_text (Rules / MLX LoRA SFT)",
        fontsize=11.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description="Apples-to-apples TCGA-242 comparison.")
    parser.add_argument("--tcga-zip", type=str, default=os.environ.get("TCGA242_ZIP", ""))
    parser.add_argument("--split-json", type=str, default=os.environ.get("TCGA242_SPLIT_JSON", ""))
    parser.add_argument(
        "--pathology-text-preds-dir",
        type=str,
        default=os.environ.get("PATHOLOGY_TEXT_PREDS_DIR", ""),
    )
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "config_v3.yaml"))
    parser.add_argument("--split", type=str, default="final", choices=["dev", "final"])
    parser.add_argument("--n", type=int, default=15, help="Number of stratified TCGA-242 cases (0 = all).")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--models", nargs="+", default=["qwen3.5:2b", "qwen3.5:4b"])
    parser.add_argument("--include-v4-hybrid", action="store_true", help="Also run v4 hybrid on the last model.")
    parser.add_argument("--only-v4-hybrid", action="store_true", help="Run ONLY v4 hybrid (skip v3 loop).")
    parser.add_argument("--out-dir", type=str, default=str(ROOT / "results"))
    args = parser.parse_args()

    if not args.tcga_zip:
        raise SystemExit("Provide --tcga-zip or set TCGA242_ZIP")

    tcga_zip = Path(args.tcga_zip)
    split_json = Path(args.split_json) if args.split_json else None
    pt_preds_dir = Path(args.pathology_text_preds_dir) if args.pathology_text_preds_dir else None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_cases = load_tcga242_cases(tcga_zip, split_json_path=split_json, split=args.split)
    cases = all_cases if args.n <= 0 else select_stratified_tcga_cases(all_cases, args.n, seed=args.seed)
    selected_ids = {c["report_id"] for c in cases}
    print(f"[TCGA-242 {args.split}] Loaded {len(cases)}/{len(all_cases)} stratified cases (9 shared fields).")

    cfg = load_config(Path(args.config))
    v3_opts = V3Options.from_config(cfg)
    client = V3OllamaClient(cfg)

    # Interleaved live execution of pathology_ie models per document (eliminates M1 thermal drift)
    run_specs: list[tuple[str, str, str]] = []  # (sys_name, mode, model)
    if not args.only_v4_hybrid:
        for m in args.models:
            run_specs.append((f"ie_v3_{m.replace(':', '_')}", "v3", m))
    if args.include_v4_hybrid or args.only_v4_hybrid:
        m_v4 = args.models[-1]
        run_specs.append((f"ie_v4_hybrid_{m_v4.replace(':', '_')}", "v4_hybrid", m_v4))

    ie_preds_by_sys: dict[str, dict[str, dict[str, Any]]] = {sn: {} for sn, _, _ in run_specs}
    ie_latencies: dict[str, list[float]] = {sn: [] for sn, _, _ in run_specs}
    ie_calls: dict[str, list[int]] = {sn: [] for sn, _, _ in run_specs}
    ie_locked: dict[str, list[int]] = {sn: [] for sn, _, _ in run_specs}

    for idx, case in enumerate(cases, start=1):
        rid = case["report_id"]
        doc = ingest_text(case["text"], doc_id=rid)
        for sys_name, mode, model in run_specs:
            t0 = time.perf_counter()
            locked_n = 0
            try:
                if mode == "v4_hybrid":
                    v4_res = run_v4_hybrid_document(doc, model, cfg, client, options=v3_opts)
                    res = v4_res.to_dict()
                    locked_n = len(v4_res.deterministic_locked_fields)
                else:
                    v3_res = run_v3_document(doc, model, cfg, client, options=v3_opts)
                    res = v3_res.to_dict()
            except Exception as exc:  # noqa: BLE001
                res = {"status": "error", "error": str(exc), "fields": {}, "validation": {}, "total_llm_calls": 0}
            dt = time.perf_counter() - t0
            ie_preds_by_sys[sys_name][rid] = convert_pathology_ie_result(res)
            ie_latencies[sys_name].append(dt)
            ie_calls[sys_name].append(int(res.get("total_llm_calls", 0)))
            ie_locked[sys_name].append(locked_n)
            print(
                f"  [{idx:02d}/{len(cases)}] {rid} | {sys_name} | "
                f"status={res.get('status')} calls={res.get('total_llm_calls', 0)} locked={locked_n} {dt:.1f}s",
                flush=True,
            )

    summaries: list[dict[str, Any]] = []

    # Score pathology_text saved systems on the EXACT same selected_ids
    if pt_preds_dir and pt_preds_dir.exists():
        for sys_name, fname, measured_lat in PATHOLOGY_TEXT_SYSTEMS:
            fpath = pt_preds_dir / fname
            if not fpath.exists():
                continue
            preds = _load_pathology_text_preds(fpath, selected_ids)
            summaries.append(
                score_shared_predictions(
                    cases,
                    preds,
                    system_name=sys_name,
                    latency_s_per_doc=measured_lat,
                    seed=args.seed,
                )
            )

    # Score pathology_ie live runs on the EXACT same selected_ids
    for sys_name, _mode, _model in run_specs:
        mean_lat = sum(ie_latencies[sys_name]) / max(len(ie_latencies[sys_name]), 1)
        s = score_shared_predictions(
            cases,
            ie_preds_by_sys[sys_name],
            system_name=sys_name,
            latency_s_per_doc=mean_lat,
            seed=args.seed,
        )
        s["avg_llm_calls"] = round(sum(ie_calls[sys_name]) / max(len(ie_calls[sys_name]), 1), 2)
        s["avg_stage1_locked"] = round(sum(ie_locked[sys_name]) / max(len(ie_locked[sys_name]), 1), 2)
        summaries.append(s)

    # Paired statistical tests: each pathology_ie model vs. every pathology_text baseline
    paired_tests: list[dict[str, Any]] = []
    ie_summaries = [s for s in summaries if s["system"].startswith("ie_")]
    pt_summaries = [s for s in summaries if s["system"].startswith("pt_")]
    for a in ie_summaries:
        for b in pt_summaries:
            paired_tests.append(paired_comparison_stats(a, b, seed=args.seed))
    if len(ie_summaries) >= 2:
        paired_tests.append(paired_comparison_stats(ie_summaries[-1], ie_summaries[0], seed=args.seed))

    # Strip per_doc_records from saved JSON (keep aggregate-only; zero raw text/quotes)
    clean_summaries = [{k: v for k, v in s.items() if k != "per_doc_records"} for s in summaries]
    payload = {
        "benchmark": f"TCGA-242 {args.split} (apples-to-apples, 9 shared fields)",
        "n_docs": len(cases),
        "seed": args.seed,
        "shared_fields": list(SHARED_TCGA_FIELDS),
        "interleaved_models": args.models,
        "summaries": clean_summaries,
        "paired_tests": paired_tests,
    }

    json_out = out_dir / "tcga242_apples_to_apples.json"
    json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    csv_out = out_dir / "tcga242_apples_to_apples.csv"
    fieldnames = [
        "system",
        "n_docs",
        "overall_accuracy",
        "known_value_accuracy",
        "numeric_known_accuracy",
        "categorical_known_accuracy",
        "status_balanced_accuracy",
        "status_macro_f1",
        "verified_precision",
        "verified_recall",
        "verified_f1",
        "evidence_grounding_rate",
        "hallucination_rate_on_absent",
        "missing_abstention_accuracy",
        "negation_accuracy",
        "parse_valid_rate",
        "latency_s_per_doc",
    ]
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for s in clean_summaries:
            w.writerow({k: s.get(k) for k in fieldnames})

    plot_out = out_dir / "plots" / "08_pathology_ie_vs_pathology_text_tcga242.png"
    _generate_comparison_plot(clean_summaries, plot_out, n_docs=len(cases))

    print("\n=== APPLES-TO-APPLES TCGA-242 SUMMARY ===")
    for s in clean_summaries:
        print(
            f"  {s['system']:24s} | acc={s['overall_accuracy']:.3f} {s['overall_accuracy_ci95']} "
            f"| known={s['known_value_accuracy']:.3f} | vf1={s['verified_f1']:.3f} "
            f"| ground={s['evidence_grounding_rate']:.3f} | hal={s['hallucination_rate_on_absent']:.3f} "
            f"| lat={s['latency_s_per_doc']}s"
        )
    print(f"\nSaved: {json_out}\nSaved: {csv_out}\nSaved: {plot_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

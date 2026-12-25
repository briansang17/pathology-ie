#!/usr/bin/env python3
"""Complete the full 1-to-1 matrix across ALL 3 test datasets:
  1. TCGA-242 final (n=12, 9 shared fields): add ie_v4_hybrid on gemma3:1b & qwen3.5:2b
     so ALL 3 backbones (1B, 2B, 4B) have BOTH v3 and v4_hybrid vs. all 4 pathology_text baselines (10 systems).
  2. HANCOCK zero-shot (n=16: 8 stated + 8 silent, zero knowledge sharing): add ie_v3 & ie_v4_hybrid
     on gemma3:1b (iso-backbone!) and qwen3.5:2b -> 10 systems total 1-to-1 on HANCOCK.
  3. Held-out Synthetic (n=12, 3/style, 12 fields): run ie_v4_hybrid on qwen3.5:4b
     to complete v1 -> v2 -> v3 -> v4_hybrid on Synthetic as well.

Strictly read-only on external datasets; saves aggregate metrics only (zero patient text or quotes).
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

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from eval_hancock_apples_to_apples import (
    _load_hancock_grade_cases,
    _plot_hancock,
    _score_hancock_system,
    _select_balanced_hancock,
)
from eval_tcga_comparison import _generate_comparison_plot
from pathology_ie.comparison import (
    canonicalize_shared_value,
    convert_pathology_ie_result,
    load_tcga242_cases,
    score_shared_predictions,
    select_stratified_tcga_cases,
)
from pathology_ie.config import load_config
from pathology_ie.eval_metrics import (
    CATEGORICAL_FIELDS,
    bootstrap_ci,
    compute_categorical_metrics,
    fields_match,
    normalize_categorical_value,
)
from pathology_ie.ingestion import ingest_text
from pathology_ie.schema import FIELD_NAMES
from pathology_ie.v3 import V3OllamaClient, V3Options, run_v3_document
from pathology_ie.v4 import run_v4_hybrid_document


def _run_tcga_missing(
    cfg,
    opts: V3Options,
    client: V3OllamaClient,
    tcga_zip: Path,
    split_json: Path,
    models: list[str],
    results_dir: Path,
) -> None:
    master_p = results_dir / "tcga242_apples_to_apples.json"
    master = json.loads(master_p.read_text(encoding="utf-8"))
    all_cases = load_tcga242_cases(tcga_zip, split_json_path=split_json, split="final")
    cases = select_stratified_tcga_cases(all_cases, master["n_docs"], seed=master["seed"])

    print(f"\n=== [1/3] TCGA-242 final (n={len(cases)}) — v4_hybrid on {models} ===", flush=True)
    new_sums: list[dict[str, Any]] = []
    for model in models:
        sys_name = f"ie_v4_hybrid_{model.replace(':', '_')}"
        preds: dict[str, dict[str, Any]] = {}
        lats: list[float] = []
        calls: list[int] = []
        locked: list[int] = []
        for idx, case in enumerate(cases, start=1):
            rid = case["report_id"]
            doc = ingest_text(case["text"], doc_id=rid)
            t0 = time.perf_counter()
            try:
                v4_res = run_v4_hybrid_document(doc, model, cfg, client, options=opts)
                res = v4_res.to_dict()
                lk = len(v4_res.deterministic_locked_fields)
            except Exception as exc:  # noqa: BLE001
                res = {"status": "error", "error": str(exc), "fields": {}, "validation": {}, "total_llm_calls": 0}
                lk = 0
            dt = time.perf_counter() - t0
            preds[rid] = convert_pathology_ie_result(res)
            lats.append(dt)
            calls.append(int(res.get("total_llm_calls", 0)))
            locked.append(lk)
            print(f"  [{idx:02d}/{len(cases)}] {rid} | {sys_name} | status={res.get('status')} calls={calls[-1]} locked={lk} {dt:.1f}s", flush=True)

        client.unload_model(model)
        s = score_shared_predictions(
            cases,
            preds,
            system_name=sys_name,
            latency_s_per_doc=sum(lats) / max(len(lats), 1),
            seed=master["seed"],
        )
        s.pop("per_doc_records", None)
        s["avg_llm_calls"] = round(sum(calls) / max(len(calls), 1), 2)
        s["avg_stage1_locked"] = round(sum(locked) / max(len(locked), 1), 2)
        new_sums.append(s)
        print(f"  -> {sys_name}: acc={s['overall_accuracy']:.3f}, known={s['known_value_accuracy']:.3f}, vf1={s['verified_f1']:.3f}, parse={s['parse_valid_rate']:.3f}", flush=True)

    # Merge cleanly in canonical order
    by_name = {s["system"]: s for s in master["summaries"]}
    for s in new_sums:
        by_name[s["system"]] = s
    order = [
        "pt_rules_v2_tool",
        "pt_v3_seed42_greedy",
        "pt_v3_seed2026_greedy",
        "pt_v3_seed42_vote5",
        "ie_v3_gemma3_1b",
        "ie_v4_hybrid_gemma3_1b",
        "ie_v3_qwen3.5_2b",
        "ie_v4_hybrid_qwen3.5_2b",
        "ie_v3_qwen3.5_4b",
        "ie_v4_hybrid_qwen3.5_4b",
    ]
    master["summaries"] = [by_name[k] for k in order if k in by_name] + [
        v for k, v in by_name.items() if k not in order
    ]
    master_p.write_text(json.dumps(master, indent=2), encoding="utf-8")

    csv_out = results_dir / "tcga242_apples_to_apples.csv"
    fnames = [
        "system","n_docs","overall_accuracy","known_value_accuracy","numeric_known_accuracy",
        "categorical_known_accuracy","status_balanced_accuracy","status_macro_f1",
        "verified_precision","verified_recall","verified_f1","evidence_grounding_rate",
        "hallucination_rate_on_absent","missing_abstention_accuracy","negation_accuracy",
        "parse_valid_rate","latency_s_per_doc",
    ]
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fnames)
        w.writeheader()
        for s in master["summaries"]:
            w.writerow({k: s.get(k) for k in fnames})

    _generate_comparison_plot(
        master["summaries"],
        results_dir / "plots" / "08_pathology_ie_vs_pathology_text_tcga242.png",
        n_docs=master["n_docs"],
    )


def _run_hancock_missing(
    cfg,
    opts: V3Options,
    client: V3OllamaClient,
    hancock_dir: Path,
    models: list[str],
    results_dir: Path,
) -> None:
    master_p = results_dir / "hancock_apples_to_apples.json"
    master = json.loads(master_p.read_text(encoding="utf-8"))
    all_cases = _load_hancock_grade_cases(hancock_dir)
    cases = _select_balanced_hancock(all_cases, master["n_stated"], master["n_silent"], seed=master["seed"])

    print(f"\n=== [2/3] HANCOCK apples-to-apples (n={len(cases)}) — v3 & v4_hybrid on {models} ===", flush=True)
    new_sums: list[dict[str, Any]] = []
    for model in models:
        v3_preds: dict[str, str | None] = {}
        v4_preds: dict[str, str | None] = {}
        v3_lats, v4_lats, v3_calls, v4_calls, v4_locked = [], [], [], [], []
        for i, c in enumerate(cases, start=1):
            pid = c["patient_id"]
            doc = ingest_text(c["text"], doc_id=f"hancock_{pid}")

            t0 = time.perf_counter()
            r3 = run_v3_document(doc, model, cfg, client, options=opts)
            dt3 = time.perf_counter() - t0
            g3 = canonicalize_shared_value("histologic_grade", (r3.fields.get("histologic_grade") or {}).get("value"))
            v3_preds[pid] = g3 if g3 in {"G1", "G2", "G3"} else None
            v3_lats.append(dt3)
            v3_calls.append(r3.total_llm_calls)

            t1 = time.perf_counter()
            r4 = run_v4_hybrid_document(doc, model, cfg, client, options=opts)
            dt4 = time.perf_counter() - t1
            g4 = canonicalize_shared_value(
                "histologic_grade", (r4.v3_result.fields.get("histologic_grade") or {}).get("value")
            )
            v4_preds[pid] = g4 if g4 in {"G1", "G2", "G3"} else None
            v4_lats.append(dt4)
            v4_calls.append(r4.v3_result.total_llm_calls)
            v4_locked.append(len(r4.deterministic_locked_fields))

            tag = "STATED" if c["states_gold"] else "SILENT"
            print(
                f"  [{i:02d}/{len(cases)}] {model} {tag:6s} | v3={v3_preds[pid]} ({dt3:.1f}s) | v4={v4_preds[pid]} ({dt4:.1f}s, lk={v4_locked[-1]})",
                flush=True,
            )

        client.unload_model(model)
        safe = model.replace(":", "_")
        new_sums.append(
            _score_hancock_system(
                cases,
                v3_preds,
                system_name=f"ie_v3_{safe}",
                latency_s=sum(v3_lats) / max(len(v3_lats), 1),
                avg_calls=sum(v3_calls) / max(len(v3_calls), 1),
            )
        )
        new_sums.append(
            _score_hancock_system(
                cases,
                v4_preds,
                system_name=f"ie_v4_hybrid_{safe}",
                latency_s=sum(v4_lats) / max(len(v4_lats), 1),
                avg_calls=sum(v4_calls) / max(len(v4_calls), 1),
                avg_locked=sum(v4_locked) / max(len(v4_locked), 1),
            )
        )

    by_name = {s["system"]: s for s in master["summaries"]}
    for s in new_sums:
        by_name[s["system"]] = s
    order = [
        "pt_gemma_sft",
        "pt_v3_seed42",
        "pt_gemma_base",
        "pt_gemma_choice",
        "ie_v3_gemma3_1b",
        "ie_v4_hybrid_gemma3_1b",
        "ie_v3_qwen3.5_2b",
        "ie_v4_hybrid_qwen3.5_2b",
        "ie_v3_qwen3.5_4b",
        "ie_v4_hybrid_qwen3.5_4b",
    ]
    master["summaries"] = [by_name[k] for k in order if k in by_name] + [
        v for k, v in by_name.items() if k not in order
    ]
    master_p.write_text(json.dumps(master, indent=2), encoding="utf-8")

    csv_out = results_dir / "hancock_apples_to_apples.csv"
    fnames = [
        "system","n_docs","n_stated","n_silent","stated_grade_acc",
        "silent_abstention_acc","balanced_accuracy","overall_accuracy",
        "latency_s_per_doc","avg_llm_calls","avg_stage1_locked",
    ]
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fnames)
        w.writeheader()
        for s in master["summaries"]:
            w.writerow({k: s.get(k) for k in fnames})

    _plot_hancock(
        master["summaries"],
        results_dir / "plots" / "09_hancock_apples_to_apples.png",
        master["n_stated"],
        master["n_silent"],
    )


def _run_synthetic_v4(
    cfg,
    opts: V3Options,
    client: V3OllamaClient,
    model: str,
    per_style: int,
    results_dir: Path,
) -> None:
    all_records = json.loads((ROOT / "data" / "benchmark" / "reports_100.json").read_text(encoding="utf-8"))
    test_recs = [r for r in all_records if r["split"] == "test"]
    records: list[dict[str, Any]] = []
    for style in ("synoptic", "narrative", "incomplete", "adversarial"):
        records.extend([r for r in test_recs if r["style"] == style][:per_style])

    print(f"\n=== [3/3] Synthetic Held-Out (n={len(records)}) — v4_hybrid on {model} ===", flush=True)
    doc_accs, lats, calls, p_toks, e_toks, locked_counts = [], [], [], [], [], []
    tot_f = tot_ok = tot_nn = tot_ver = tot_un = tot_gt_nn = tot_fn = tot_unres = 0
    tier_counts = {"auto_accept": 0, "needs_review": 0, "unresolved_abstain": 0}
    cat_t = {f: [] for f in CATEGORICAL_FIELDS}
    cat_p = {f: [] for f in CATEGORICAL_FIELDS}

    for i, rec in enumerate(records, start=1):
        doc = ingest_text(rec["report_text"], doc_id=rec["doc_id"])
        t0 = time.perf_counter()
        v4_res = run_v4_hybrid_document(doc, model, cfg, client, options=opts)
        dt = time.perf_counter() - t0
        res = v4_res.v3_result
        tier_counts[res.doc_tier] = tier_counts.get(res.doc_tier, 0) + 1
        tot_unres += len(res.unresolved_fields)
        lats.append(dt)
        calls.append(res.total_llm_calls)
        p_toks.append(res.total_prompt_tokens)
        e_toks.append(res.total_eval_tokens)
        locked_counts.append(len(v4_res.deterministic_locked_fields))

        gt = rec["ground_truth"]
        d_ok = 0
        for f in FIELD_NAMES:
            pf = res.fields.get(f, {"value": None, "evidence": None})
            ok = fields_match(f, gt[f], pf)
            tot_f += 1
            if ok:
                tot_ok += 1
                d_ok += 1
            if pf.get("value") is not None:
                tot_nn += 1
                vr = res.validation_results.get(f)
                if vr and vr.verified:
                    tot_ver += 1
                else:
                    tot_un += 1
            if gt[f].get("value") is not None:
                tot_gt_nn += 1
                if pf.get("value") is None:
                    tot_fn += 1
            if f in CATEGORICAL_FIELDS:
                cat_t[f].append(normalize_categorical_value(gt[f].get("value")))
                cat_p[f].append(normalize_categorical_value(pf.get("value")))

        doc_accs.append(d_ok / len(FIELD_NAMES))
        print(
            f"  [{i:02d}/{len(records)}] {rec['doc_id']} | acc={d_ok}/12 calls={res.total_llm_calls} "
            f"locked={len(v4_res.deterministic_locked_fields)} tier={res.doc_tier} {dt:.1f}s",
            flush=True,
        )

    client.unload_model(model)
    acc_ci = bootstrap_ci(doc_accs)
    cat_bals, cat_f1s = [], []
    for f in CATEGORICAL_FIELDS:
        cm = compute_categorical_metrics(cat_t[f], cat_p[f])
        cat_bals.append(cm["balanced_accuracy"])
        cat_f1s.append(cm["macro_f1"])
    summary = {
        "version": "v4_hybrid",
        "model": model,
        "n_docs": len(records),
        "overall_accuracy": round(tot_ok / max(tot_f, 1), 4),
        "acc_ci95_low": round(acc_ci["ci_low"], 4),
        "acc_ci95_high": round(acc_ci["ci_high"], 4),
        "categorical_balanced_accuracy": round(float(np.mean(cat_bals)), 4),
        "categorical_macro_f1": round(float(np.mean(cat_f1s)), 4),
        "evidence_coverage": round(tot_ver / max(tot_nn, 1), 4),
        "unsupported_claim_rate": round(tot_un / max(tot_nn, 1), 4),
        "false_null_rate": round(tot_fn / max(tot_gt_nn, 1), 4),
        "unresolved_total": tot_unres,
        "doc_tiers": tier_counts,
        "avg_seconds_per_doc": round(float(np.mean(lats)), 2),
        "avg_llm_calls": round(float(np.mean(calls)), 2),
        "avg_prompt_tokens_per_doc": round(float(np.mean(p_toks)), 1),
        "avg_eval_tokens_per_doc": round(float(np.mean(e_toks)), 1),
        "avg_stage1_locked": round(float(np.mean(locked_counts)), 2),
    }
    out_p = results_dir / "v4_synthetic_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== V4 HYBRID SYNTHETIC SUMMARY (n=12) ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Complete full 1-to-1 cross-dataset matrix.")
    parser.add_argument("--tcga-zip", type=str, default=os.environ.get("TCGA242_ZIP", ""))
    parser.add_argument("--split-json", type=str, default=os.environ.get("TCGA242_SPLIT_JSON", ""))
    parser.add_argument("--hancock-dir", type=str, default=os.environ.get("HANCOCK_DATA_DIR", ""))
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "config_v3.yaml"))
    parser.add_argument("--results-dir", type=str, default=str(ROOT / "results"))
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    opts = V3Options.from_config(cfg)
    results_dir = Path(args.results_dir)
    client = V3OllamaClient(cfg)
    try:
        if args.tcga_zip and args.split_json:
            _run_tcga_missing(
                cfg, opts, client, Path(args.tcga_zip), Path(args.split_json),
                ["gemma3:1b", "qwen3.5:2b"], results_dir,
            )
        if args.hancock_dir:
            _run_hancock_missing(
                cfg, opts, client, Path(args.hancock_dir),
                ["gemma3:1b", "qwen3.5:2b"], results_dir,
            )
        _run_synthetic_v4(cfg, opts, client, "qwen3.5:4b", 3, results_dir)
    finally:
        client.close()
    print("\nALL 3 CROSS-DATASET SLICES COMPLETED CLEANLY.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

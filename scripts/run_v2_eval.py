#!/usr/bin/env python3
"""Evaluate v2 LangGraph pipeline on:
  1. The same 12 stratified held-out synthetic `test` reports (apples-to-apples vs v1).
  2. The same 12 stratified zero-shot HANCOCK reports (read-only, aggregate-only, no knowledge sharing).

Saves CSV/JSON summaries under `results/` without modifying any v1 results.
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

from eval_hancock import SCORED_HANCOCK_FIELDS, _map_hancock_gold, _match_field_ids, _select_stratified, _val_matches
from pathology_ie.config import load_config
from pathology_ie.eval_metrics import (
    CATEGORICAL_FIELDS,
    bootstrap_ci,
    compute_categorical_metrics,
    fields_match,
    normalize_categorical_value,
)
from pathology_ie.ingestion import ingest_text
from pathology_ie.logging_utils import configure_logging
from pathology_ie.ollama_client import LocalOllamaClient
from pathology_ie.schema import FIELD_NAMES
from pathology_ie.v2 import run_v2_document


def _eval_synthetic_v2(cfg, client: LocalOllamaClient, model_tag: str, per_style: int, results_dir: Path) -> dict[str, Any]:
    all_records = json.loads((ROOT / "data" / "benchmark" / "reports_100.json").read_text(encoding="utf-8"))
    test_recs = [r for r in all_records if r["split"] == "test"]
    records: list[dict[str, Any]] = []
    for style in ("synoptic", "narrative", "incomplete", "adversarial"):
        records.extend([r for r in test_recs if r["style"] == style][:per_style])

    print(f"\n=== [v2] Evaluating {model_tag} on {len(records)} synthetic 'test' reports ===")
    meta = client.get_runtime_metadata(model_tag)

    doc_accs, doc_ev, doc_un, doc_fn, lats, calls = [], [], [], [], [], []
    tot_f = tot_ok = tot_nn = tot_ver = tot_un = tot_gt_nn = tot_fn = tot_unres = tot_snap = tot_bp = 0
    tier_counts = {"auto_accept": 0, "needs_review": 0, "unresolved_abstain": 0}
    cat_t = {f: [] for f in CATEGORICAL_FIELDS}
    cat_p = {f: [] for f in CATEGORICAL_FIELDS}

    for i, rec in enumerate(records, start=1):
        doc = ingest_text(rec["report_text"], doc_id=rec["doc_id"])
        res = run_v2_document(
            doc,
            model_tag,
            cfg,
            client,
            snap_threshold=cfg.v2.snap_threshold,
            boilerplate_patterns=tuple(cfg.v2.boilerplate_patterns),
        )
        tier_counts[res.doc_tier] = tier_counts.get(res.doc_tier, 0) + 1
        tot_snap += len(res.snapped_fields)
        tot_bp += len(res.boilerplate_suppressed)
        tot_unres += len(res.unresolved_fields)
        lats.append(res.total_latency_ms / 1000.0)
        calls.append(res.total_llm_calls)

        gt = rec["ground_truth"]
        d_ok = d_nn = d_ver = d_un = d_gt_nn = d_fn = 0
        for f in FIELD_NAMES:
            pf = res.fields.get(f, {"value": None, "evidence": None})
            ok = fields_match(f, gt[f], pf)
            tot_f += 1
            if ok:
                tot_ok += 1
                d_ok += 1
            if f in CATEGORICAL_FIELDS:
                cat_t[f].append(normalize_categorical_value(gt[f].get("value")))
                cat_p[f].append(normalize_categorical_value(pf.get("value")))
            gt_nn = gt[f].get("value") is not None
            pr_nn = pf.get("value") is not None
            is_ver = bool(res.validation_results.get(f).verified) if f in res.validation_results else False
            if pr_nn:
                tot_nn += 1; d_nn += 1
                if is_ver:
                    tot_ver += 1; d_ver += 1
                if (not gt_nn) or (not is_ver):
                    tot_un += 1; d_un += 1
            if gt_nn:
                tot_gt_nn += 1; d_gt_nn += 1
                if not pr_nn:
                    tot_fn += 1; d_fn += 1
        doc_accs.append(d_ok / len(FIELD_NAMES))
        doc_ev.append(d_ver / d_nn if d_nn else 1.0)
        doc_un.append(d_un / d_nn if d_nn else 0.0)
        doc_fn.append(d_fn / d_gt_nn if d_gt_nn else 0.0)
        print(f"  [v2 synth] {i}/{len(records)} ({rec['doc_id']}) tier={res.doc_tier} calls={res.total_llm_calls}")

    bal_accs = [compute_categorical_metrics(cat_t[f], cat_p[f])["balanced_accuracy"] for f in CATEGORICAL_FIELDS]
    macro_f1s = [compute_categorical_metrics(cat_t[f], cat_p[f])["macro_f1"] for f in CATEGORICAL_FIELDS]
    _, acc_lo, acc_hi = bootstrap_ci(doc_accs)

    summary = {
        "version": "v2",
        "dataset": "synthetic_test",
        "model": model_tag,
        "ollama_version": meta.ollama_version,
        "model_digest": meta.model_digest,
        "n_docs": len(records),
        "overall_accuracy": round(tot_ok / max(tot_f, 1), 4),
        "acc_ci95_low": acc_lo,
        "acc_ci95_high": acc_hi,
        "mean_cat_balanced_accuracy": round(float(np.mean(bal_accs)), 4),
        "mean_cat_macro_f1": round(float(np.mean(macro_f1s)), 4),
        "evidence_coverage": round(tot_ver / max(tot_nn, 1), 4),
        "unsupported_claim_rate": round(tot_un / max(tot_nn, 1), 4),
        "false_null_rate": round(tot_fn / max(tot_gt_nn, 1), 4),
        "unresolved_fields_total": tot_unres,
        "snapped_fields_total": tot_snap,
        "boilerplate_suppressed_total": tot_bp,
        "doc_tiers": tier_counts,
        "avg_seconds_per_doc": round(float(np.mean(lats)), 2),
        "avg_llm_calls": round(float(np.mean(calls)), 2),
    }
    (results_dir / "v2_synthetic_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (results_dir / "v2_synthetic_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        flat = {k: v for k, v in summary.items() if k != "doc_tiers"}
        w = csv.DictWriter(fh, fieldnames=list(flat.keys()))
        w.writeheader()
        w.writerow(flat)
    return summary


def _eval_hancock_v2(cfg, client: LocalOllamaClient, model_tag: str, n_samples: int, seed: int, hancock_dir: Path, results_dir: Path) -> dict[str, Any]:
    struct_rows = json.loads((hancock_dir / "StructuredData" / "pathological_data.json").read_text(encoding="utf-8"))
    pairs = _match_field_ids(hancock_dir / "TextData" / "reports_english", struct_rows)
    sample = _select_stratified(pairs, min(n_samples, len(pairs)), seed=seed)
    meta = client.get_runtime_metadata(model_tag)

    print(f"\n=== [v2] Evaluating {model_tag} on {len(sample)} zero-shot HANCOCK reports (read-only, aggregate-only) ===")
    doc_accs, lats, calls = [], [], []
    tot_eval = tot_ok = tot_nn = tot_ver = tot_gt_nn = tot_fn = tot_unres = tot_snap = tot_bp = ok_docs = 0
    tier_counts = {"auto_accept": 0, "needs_review": 0, "unresolved_abstain": 0}

    for i, (fp, row) in enumerate(sample, start=1):
        anon_id = f"hancock_v2_{i:02d}"
        doc = ingest_text(fp.read_text(encoding="utf-8", errors="replace"), doc_id=anon_id)
        gold = _map_hancock_gold(row)
        res = run_v2_document(
            doc,
            model_tag,
            cfg,
            client,
            snap_threshold=cfg.v2.snap_threshold,
            boilerplate_patterns=tuple(cfg.v2.boilerplate_patterns),
        )
        if res.status == "ok":
            ok_docs += 1
        tier_counts[res.doc_tier] = tier_counts.get(res.doc_tier, 0) + 1
        tot_snap += len(res.snapped_fields)
        tot_bp += len(res.boilerplate_suppressed)
        lats.append(res.total_latency_ms / 1000.0)
        calls.append(res.total_llm_calls)

        d_ok = 0
        for f in SCORED_HANCOCK_FIELDS:
            pv = res.fields.get(f, {}).get("value")
            gv = gold[f]
            tot_eval += 1
            if _val_matches(f, gv, pv):
                tot_ok += 1; d_ok += 1
            if pv is not None:
                tot_nn += 1
                if f in res.validation_results and res.validation_results[f].verified:
                    tot_ver += 1
            if gv is not None:
                tot_gt_nn += 1
                if pv is None:
                    tot_fn += 1
            if f in res.unresolved_fields:
                tot_unres += 1
        doc_accs.append(d_ok / len(SCORED_HANCOCK_FIELDS))
        print(f"  [v2 hancock] {i}/{len(sample)} ({anon_id}) status={res.status} tier={res.doc_tier} calls={res.total_llm_calls}")

    _, acc_lo, acc_hi = bootstrap_ci(doc_accs)
    summary = {
        "version": "v2",
        "dataset": "HANCOCK_reports_english_zero_shot_aggregate_only",
        "model": model_tag,
        "ollama_version": meta.ollama_version,
        "model_digest": meta.model_digest,
        "n_docs": len(sample),
        "status_ok_docs": ok_docs,
        "overall_accuracy": round(tot_ok / max(tot_eval, 1), 4),
        "acc_ci95_low": acc_lo,
        "acc_ci95_high": acc_hi,
        "evidence_coverage": round(tot_ver / max(tot_nn, 1), 4) if tot_nn else 1.0,
        "false_null_rate": round(tot_fn / max(tot_gt_nn, 1), 4) if tot_gt_nn else 0.0,
        "unresolved_scored_fields": tot_unres,
        "snapped_fields_total": tot_snap,
        "boilerplate_suppressed_total": tot_bp,
        "doc_tiers": tier_counts,
        "avg_seconds_per_doc": round(float(np.mean(lats)), 2),
        "avg_llm_calls": round(float(np.mean(calls)), 2),
    }
    (results_dir / "v2_hancock_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (results_dir / "v2_hancock_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        flat = {k: v for k, v in summary.items() if k != "doc_tiers"}
        w = csv.DictWriter(fh, fieldnames=list(flat.keys()))
        w.writeheader()
        w.writerow(flat)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config_v2.yaml")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--per-style", type=int, default=3)
    parser.add_argument("--hancock-samples", type=int, default=12)
    parser.add_argument(
        "--hancock-dir",
        type=Path,
        default=Path(os.environ["HANCOCK_DATA_DIR"]) if os.environ.get("HANCOCK_DATA_DIR") else None,
        help="Optional path to local HANCOCK dataset root (or set HANCOCK_DATA_DIR).",
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_logging(cfg.logging.level, json_format=cfg.logging.json_format)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    client = LocalOllamaClient(cfg)
    try:
        t0 = time.perf_counter()
        client.chat(model_key_or_tag=args.model, messages=[{"role": "user", "content": "OK"}], expected_output_tokens=16)
        print(f"Loaded {args.model} in {time.perf_counter() - t0:.2f}s")
        s_sum = _eval_synthetic_v2(cfg, client, args.model, args.per_style, args.results_dir)
        h_sum = None
        if args.hancock_dir is not None:
            h_sum = _eval_hancock_v2(cfg, client, args.model, args.hancock_samples, 42, args.hancock_dir, args.results_dir)
        else:
            print("\n[v2] Skipping optional external HANCOCK evaluation (pass --hancock-dir or set HANCOCK_DATA_DIR to enable).")
        client.unload_model(args.model)
    finally:
        client.close()

    print("\n=== V2 FINAL SUMMARY ===")
    print("Synthetic Test:", json.dumps(s_sum, indent=2))
    if h_sum is not None:
        print("HANCOCK Zero-Shot:", json.dumps(h_sum, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

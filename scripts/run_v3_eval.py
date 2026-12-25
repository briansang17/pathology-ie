#!/usr/bin/env python3
"""Evaluate v3 LangGraph pipeline (Accuracy + Speed/Compute Optimized) on:
  1. The exact same 12 stratified held-out synthetic `test` reports for `qwen3.5:2b` and `qwen3.5:4b`.
  2. The exact same 12 stratified zero-shot HANCOCK reports for `qwen3.5:4b` (read-only, aggregate-only).

Also generates a unified `results/v1_v2_v3_comparison.csv` comparing accuracy, Macro-F1, reliability,
latency, LLM calls, and prompt/eval token compute across v1, v2, and v3!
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

from eval_hancock import (
    SCORED_HANCOCK_FIELDS,
    _map_hancock_gold,
    _match_field_ids,
    _select_stratified,
    _val_matches,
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
from pathology_ie.logging_utils import configure_logging
from pathology_ie.schema import FIELD_NAMES
from pathology_ie.v3 import V3OllamaClient, V3Options, run_v3_document, select_adaptive_num_ctx


def _eval_synthetic_v3(
    cfg,
    client: V3OllamaClient,
    model_tag: str,
    per_style: int,
    opts: V3Options,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    all_records = json.loads((ROOT / "data" / "benchmark" / "reports_100.json").read_text(encoding="utf-8"))
    test_recs = [r for r in all_records if r["split"] == "test"]
    records: list[dict[str, Any]] = []
    for style in ("synoptic", "narrative", "incomplete", "adversarial"):
        records.extend([r for r in test_recs if r["style"] == style][:per_style])

    print(f"\n=== [v3] Evaluating {model_tag} on {len(records)} synthetic 'test' reports ===")
    meta = client.get_runtime_metadata(model_tag)

    doc_accs, lats, calls, p_toks, e_toks = [], [], [], [], []
    tot_f = tot_ok = tot_nn = tot_ver = tot_un = tot_gt_nn = tot_fn = tot_unres = 0
    tot_snap = tot_canon = tot_ground = tot_supp = 0
    tier_counts = {"auto_accept": 0, "needs_review": 0, "unresolved_abstain": 0}
    ctx_counts: dict[str, int] = {}
    cat_t = {f: [] for f in CATEGORICAL_FIELDS}
    cat_p = {f: [] for f in CATEGORICAL_FIELDS}
    raw_docs: list[dict[str, Any]] = []

    for i, rec in enumerate(records, start=1):
        doc = ingest_text(rec["report_text"], doc_id=rec["doc_id"])
        res = run_v3_document(doc, model_tag, cfg, client, options=opts)
        tier_counts[res.doc_tier] = tier_counts.get(res.doc_tier, 0) + 1
        ctx_key = f"{res.num_ctx_used}{'_chunk' if res.chunked else ''}"
        ctx_counts[ctx_key] = ctx_counts.get(ctx_key, 0) + 1
        tot_snap += len(res.snapped_fields)
        tot_canon += len(res.canonicalized_grade_fields)
        tot_ground += len(res.grounded_evidence_fields)
        tot_supp += len(res.suppressed_missed_findings)
        tot_unres += len(res.unresolved_fields)
        lats.append(res.total_latency_ms / 1000.0)
        calls.append(res.total_llm_calls)
        p_toks.append(res.total_prompt_tokens)
        e_toks.append(res.total_eval_tokens)

        gt = rec["ground_truth"]
        d_ok = 0
        mismatches = []
        for f in FIELD_NAMES:
            pf = res.fields.get(f, {"value": None, "evidence": None})
            ok = fields_match(f, gt[f], pf)
            tot_f += 1
            if ok:
                tot_ok += 1
                d_ok += 1
            else:
                mismatches.append((f, gt[f].get("value"), pf.get("value")))
            if f in CATEGORICAL_FIELDS:
                cat_t[f].append(normalize_categorical_value(gt[f].get("value")))
                cat_p[f].append(normalize_categorical_value(pf.get("value")))
            gt_nn = gt[f].get("value") is not None
            pr_nn = pf.get("value") is not None
            is_ver = bool(res.validation_results.get(f).verified) if f in res.validation_results else False
            if pr_nn:
                tot_nn += 1
                if is_ver:
                    tot_ver += 1
                if (not gt_nn) or (not is_ver):
                    tot_un += 1
            if gt_nn:
                tot_gt_nn += 1
                if not pr_nn:
                    tot_fn += 1
        doc_accs.append(d_ok / len(FIELD_NAMES))
        raw_docs.append({"doc_id": rec["doc_id"], "style": rec["style"], "result": res.to_dict()})
        print(
            f"  [v3 synth {model_tag}] {i}/{len(records)} ({rec['doc_id']}) "
            f"acc={d_ok}/12 ctx={res.num_ctx_used} calls={res.total_llm_calls} "
            f"lat={res.total_latency_ms/1000:.1f}s ptok={res.total_prompt_tokens} "
            f"saves=({len(res.snapped_fields)}s/{len(res.canonicalized_grade_fields)}g/{len(res.grounded_evidence_fields)}e) "
            f"supp={len(res.suppressed_missed_findings)}"
        )
        if mismatches:
            print(f"     mismatches: {mismatches}")

    bal_accs = [compute_categorical_metrics(cat_t[f], cat_p[f])["balanced_accuracy"] for f in CATEGORICAL_FIELDS]
    macro_f1s = [compute_categorical_metrics(cat_t[f], cat_p[f])["macro_f1"] for f in CATEGORICAL_FIELDS]
    _, acc_lo, acc_hi = bootstrap_ci(doc_accs)
    tot_lat_s = sum(lats)
    tok_per_s = round(sum(e_toks) / max(tot_lat_s, 0.001), 2)

    summary = {
        "version": "v3",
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
        "canonicalized_grades_total": tot_canon,
        "grounded_evidence_total": tot_ground,
        "suppressed_missed_total": tot_supp,
        "doc_tiers": tier_counts,
        "ctx_counts": ctx_counts,
        "avg_seconds_per_doc": round(float(np.mean(lats)), 2),
        "avg_llm_calls": round(float(np.mean(calls)), 2),
        "avg_prompt_tokens_per_doc": round(float(np.mean(p_toks)), 1),
        "avg_eval_tokens_per_doc": round(float(np.mean(e_toks)), 1),
        "effective_eval_tok_per_sec": tok_per_s,
    }
    return summary, raw_docs


def _eval_hancock_v3(
    cfg,
    client: V3OllamaClient,
    model_tag: str,
    n_samples: int,
    seed: int,
    hancock_dir: Path,
    opts: V3Options,
) -> dict[str, Any]:
    struct_rows = json.loads((hancock_dir / "StructuredData" / "pathological_data.json").read_text(encoding="utf-8"))
    pairs = _match_field_ids(hancock_dir / "TextData" / "reports_english", struct_rows)
    sample = _select_stratified(pairs, min(n_samples, len(pairs)), seed=seed)
    meta = client.get_runtime_metadata(model_tag)

    # Bucket docs by adaptive num_ctx (4096 first, then 8192) to avoid KV-cache reloads on M1!
    prepared = []
    for idx, (fp, row) in enumerate(sample, start=1):
        anon_id = f"hancock_v3_{idx:02d}"
        doc = ingest_text(fp.read_text(encoding="utf-8", errors="replace"), doc_id=anon_id)
        sel_ctx, _ = select_adaptive_num_ctx(doc, cfg, opts)
        prepared.append((sel_ctx or 99999, anon_id, doc, _map_hancock_gold(row)))
    prepared.sort(key=lambda item: item[0])

    print(
        f"\n=== [v3] Evaluating {model_tag} on {len(prepared)} zero-shot HANCOCK reports "
        "(read-only, aggregate-only, adaptive ctx-bucketed) ==="
    )
    doc_accs, lats, calls, p_toks, e_toks = [], [], [], [], []
    tot_eval = tot_ok = tot_nn = tot_ver = tot_gt_nn = tot_fn = tot_unres = ok_docs = 0
    tot_snap = tot_canon = tot_ground = tot_supp = 0
    tier_counts = {"auto_accept": 0, "needs_review": 0, "unresolved_abstain": 0}
    ctx_counts: dict[str, int] = {}

    for i, (_, anon_id, doc, gold) in enumerate(prepared, start=1):
        res = run_v3_document(doc, model_tag, cfg, client, options=opts)
        if res.status == "ok":
            ok_docs += 1
        tier_counts[res.doc_tier] = tier_counts.get(res.doc_tier, 0) + 1
        ctx_key = f"{res.num_ctx_used}{'_chunk' if res.chunked else ''}"
        ctx_counts[ctx_key] = ctx_counts.get(ctx_key, 0) + 1
        tot_snap += len(res.snapped_fields)
        tot_canon += len(res.canonicalized_grade_fields)
        tot_ground += len(res.grounded_evidence_fields)
        tot_supp += len(res.suppressed_missed_findings)
        lats.append(res.total_latency_ms / 1000.0)
        calls.append(res.total_llm_calls)
        p_toks.append(res.total_prompt_tokens)
        e_toks.append(res.total_eval_tokens)

        d_ok = 0
        for f in SCORED_HANCOCK_FIELDS:
            pv = res.fields.get(f, {}).get("value")
            gv = gold[f]
            tot_eval += 1
            if _val_matches(f, gv, pv):
                tot_ok += 1
                d_ok += 1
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
        print(
            f"  [v3 hancock] {i}/{len(prepared)} ({anon_id}) status={res.status} "
            f"ctx={res.num_ctx_used} tier={res.doc_tier} calls={res.total_llm_calls} "
            f"lat={res.total_latency_ms/1000:.1f}s ptok={res.total_prompt_tokens}"
        )

    _, acc_lo, acc_hi = bootstrap_ci(doc_accs)
    return {
        "version": "v3",
        "dataset": "HANCOCK_reports_english_zero_shot_aggregate_only",
        "model": model_tag,
        "ollama_version": meta.ollama_version,
        "model_digest": meta.model_digest,
        "n_docs": len(prepared),
        "status_ok_docs": ok_docs,
        "overall_accuracy": round(tot_ok / max(tot_eval, 1), 4),
        "acc_ci95_low": acc_lo,
        "acc_ci95_high": acc_hi,
        "evidence_coverage": round(tot_ver / max(tot_nn, 1), 4) if tot_nn else 1.0,
        "false_null_rate": round(tot_fn / max(tot_gt_nn, 1), 4) if tot_gt_nn else 0.0,
        "unresolved_scored_fields": tot_unres,
        "snapped_fields_total": tot_snap,
        "canonicalized_grades_total": tot_canon,
        "grounded_evidence_total": tot_ground,
        "suppressed_missed_total": tot_supp,
        "doc_tiers": tier_counts,
        "ctx_counts": ctx_counts,
        "avg_seconds_per_doc": round(float(np.mean(lats)), 2),
        "avg_llm_calls": round(float(np.mean(calls)), 2),
        "avg_prompt_tokens_per_doc": round(float(np.mean(p_toks)), 1),
        "avg_eval_tokens_per_doc": round(float(np.mean(e_toks)), 1),
    }


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    flat_rows = [{k: (json.dumps(v) if isinstance(v, dict) else v) for k, v in r.items()} for r in rows]
    keys = list(flat_rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(flat_rows)


def _write_v1_v2_v3_comparison(
    results_dir: Path,
    synth_summaries: list[dict[str, Any]],
    hancock_summary: dict[str, Any] | None,
) -> None:
    """Write a unified `results/v1_v2_v3_comparison.csv` combining available v1, v2, and v3 summaries."""
    rows: list[dict[str, Any]] = []
    v1_csv = results_dir / "metrics_summary_test.csv"
    if v1_csv.exists():
        with v1_csv.open("r", encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("config") in {"structured", "agentic"}:
                    rows.append(
                        {
                            "version": "v1",
                            "dataset": "synthetic_test",
                            "model": r.get("model"),
                            "config": r.get("config"),
                            "n_docs": r.get("n_docs"),
                            "overall_accuracy": r.get("overall_accuracy"),
                            "mean_cat_macro_f1": r.get("mean_cat_macro_f1"),
                            "evidence_coverage": r.get("evidence_coverage"),
                            "unsupported_claim_rate": r.get("unsupported_claim_rate"),
                            "false_null_rate": r.get("false_null_rate"),
                            "avg_seconds_per_doc": r.get("avg_seconds_per_doc"),
                            "avg_llm_calls": r.get("avg_llm_calls_per_doc"),
                            "avg_prompt_tokens_per_doc": "",
                        }
                    )
    v2_synth = results_dir / "v2_synthetic_summary.json"
    if v2_synth.exists():
        d = json.loads(v2_synth.read_text(encoding="utf-8"))
        rows.append(
            {
                "version": "v2",
                "dataset": "synthetic_test",
                "model": d.get("model"),
                "config": "agentic_v2",
                "n_docs": d.get("n_docs"),
                "overall_accuracy": d.get("overall_accuracy"),
                "mean_cat_macro_f1": d.get("mean_cat_macro_f1"),
                "evidence_coverage": d.get("evidence_coverage"),
                "unsupported_claim_rate": d.get("unsupported_claim_rate"),
                "false_null_rate": d.get("false_null_rate"),
                "avg_seconds_per_doc": d.get("avg_seconds_per_doc"),
                "avg_llm_calls": d.get("avg_llm_calls"),
                "avg_prompt_tokens_per_doc": "",
            }
        )
    for d in synth_summaries:
        rows.append(
            {
                "version": "v3",
                "dataset": "synthetic_test",
                "model": d.get("model"),
                "config": "agentic_v3",
                "n_docs": d.get("n_docs"),
                "overall_accuracy": d.get("overall_accuracy"),
                "mean_cat_macro_f1": d.get("mean_cat_macro_f1"),
                "evidence_coverage": d.get("evidence_coverage"),
                "unsupported_claim_rate": d.get("unsupported_claim_rate"),
                "false_null_rate": d.get("false_null_rate"),
                "avg_seconds_per_doc": d.get("avg_seconds_per_doc"),
                "avg_llm_calls": d.get("avg_llm_calls"),
                "avg_prompt_tokens_per_doc": d.get("avg_prompt_tokens_per_doc"),
            }
        )
    v2_hanc = results_dir / "v2_hancock_summary.json"
    if v2_hanc.exists():
        d = json.loads(v2_hanc.read_text(encoding="utf-8"))
        rows.append(
            {
                "version": "v2",
                "dataset": "hancock_zero_shot",
                "model": d.get("model"),
                "config": "agentic_v2",
                "n_docs": d.get("n_docs"),
                "overall_accuracy": d.get("overall_accuracy"),
                "mean_cat_macro_f1": "",
                "evidence_coverage": d.get("evidence_coverage"),
                "unsupported_claim_rate": "",
                "false_null_rate": d.get("false_null_rate"),
                "avg_seconds_per_doc": d.get("avg_seconds_per_doc"),
                "avg_llm_calls": d.get("avg_llm_calls"),
                "avg_prompt_tokens_per_doc": "",
            }
        )
    if hancock_summary:
        d = hancock_summary
        rows.append(
            {
                "version": "v3",
                "dataset": "hancock_zero_shot",
                "model": d.get("model"),
                "config": "agentic_v3",
                "n_docs": d.get("n_docs"),
                "overall_accuracy": d.get("overall_accuracy"),
                "mean_cat_macro_f1": "",
                "evidence_coverage": d.get("evidence_coverage"),
                "unsupported_claim_rate": "",
                "false_null_rate": d.get("false_null_rate"),
                "avg_seconds_per_doc": d.get("avg_seconds_per_doc"),
                "avg_llm_calls": d.get("avg_llm_calls"),
                "avg_prompt_tokens_per_doc": d.get("avg_prompt_tokens_per_doc"),
            }
        )
    if rows:
        _write_csv(results_dir / "v1_v2_v3_comparison.csv", rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config_v3.yaml")
    parser.add_argument("--models", nargs="+", default=["qwen3.5:2b", "qwen3.5:4b"])
    parser.add_argument("--hancock-model", default="qwen3.5:4b")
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
    opts = V3Options.from_config(cfg)

    synth_summaries: list[dict[str, Any]] = []
    hancock_summary: dict[str, Any] = {}

    client = V3OllamaClient(cfg)
    try:
        for model_tag in args.models:
            t0 = time.perf_counter()
            client.chat_v3(
                model_key_or_tag=model_tag,
                messages=[{"role": "user", "content": "Reply with OK only."}],
                expected_output_tokens=64,
                num_ctx_override=4096,
                num_predict=64,
            )
            print(f"\nLoaded {model_tag} in {time.perf_counter() - t0:.2f}s")
            s_sum, raw_docs = _eval_synthetic_v3(cfg, client, model_tag, args.per_style, opts)
            synth_summaries.append(s_sum)
            safe_m = model_tag.replace(":", "_")
            (args.results_dir / "raw" / f"v3_predictions_{safe_m}_test.json").write_text(
                json.dumps({"summary": s_sum, "results": raw_docs}, indent=2),
                encoding="utf-8",
            )
            if model_tag == args.hancock_model:
                if args.hancock_dir is not None:
                    hancock_summary = _eval_hancock_v3(
                        cfg, client, model_tag, args.hancock_samples, 42, args.hancock_dir, opts
                    )
                else:
                    print("\n[v3] Skipping optional external HANCOCK evaluation (pass --hancock-dir or set HANCOCK_DATA_DIR to enable).")
            # Explicit unload before switching models or exiting
            client.unload_model(model_tag)
    finally:
        client.close()

    (args.results_dir / "v3_synthetic_summary.json").write_text(
        json.dumps(synth_summaries, indent=2), encoding="utf-8"
    )
    _write_csv(args.results_dir / "v3_synthetic_summary.csv", synth_summaries)

    if hancock_summary:
        (args.results_dir / "v3_hancock_summary.json").write_text(
            json.dumps(hancock_summary, indent=2), encoding="utf-8"
        )
        _write_csv(args.results_dir / "v3_hancock_summary.csv", [hancock_summary])

    _write_v1_v2_v3_comparison(args.results_dir, synth_summaries, hancock_summary or None)

    print("\n=== V3 FINAL SYNTHETIC SUMMARIES ===")
    print(json.dumps(synth_summaries, indent=2))
    if hancock_summary:
        print("\n=== V3 FINAL HANCOCK SUMMARY ===")
        print(json.dumps(hancock_summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

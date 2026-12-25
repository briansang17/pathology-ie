#!/usr/bin/env python3
"""Reproducible Slice 2 evaluation runner across models and all 4 configurations.

Wires directly into Slice 1 (`PathologyPipeline`, `LocalOllamaClient`, `ingest_text`,
`validate_all_fields`). Keeps ONE model loaded across all documents in a run, explicitly
unloads it before switching models, reuses Config 2's initial extraction for Configs 3
and 4, records Ollama version & model digest, measures model load time separately from
per-document inference latency, and saves CSV + JSON summaries with bootstrap 95% CIs.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathology_ie.config import load_config
from pathology_ie.eval_metrics import (
    CATEGORICAL_FIELDS,
    NUMERIC_FIELDS,
    STRING_FIELDS,
    bootstrap_ci,
    compute_categorical_metrics,
    compute_repair_impact,
    fields_match,
    normalize_categorical_value,
)
from pathology_ie.ingestion import ingest_text
from pathology_ie.logging_utils import configure_logging
from pathology_ie.ollama_client import LocalOllamaClient
from pathology_ie.pipeline import ALL_CONFIGS, ConfigName, PathologyPipeline
from pathology_ie.schema import FIELD_NAMES
from pathology_ie.verification import validate_all_fields


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _measure_model_load_seconds(client: LocalOllamaClient, model_tag: str) -> float:
    """Measure cold/warm load time separately from per-document inference latency."""
    t0 = time.perf_counter()
    try:
        client.chat(
            model_key_or_tag=model_tag,
            messages=[{"role": "user", "content": "OK"}],
            expected_output_tokens=16,
        )
    except Exception:
        pass
    return round(time.perf_counter() - t0, 3)


def _summarize_subset(
    subset_records: list[dict[str, Any]],
    preds_by_doc: dict[str, dict[str, Any]],
    cfg_name: str,
    model_tag: str,
    label_key: str = "all",
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute overall, categorical, string/numeric, reliability, and latency metrics."""
    n_docs = len(subset_records)
    doc_accs: list[float] = []
    doc_ev_cov: list[float] = []
    doc_unsupp: list[float] = []
    doc_false_null: list[float] = []
    doc_latencies: list[float] = []
    doc_calls: list[float] = []
    json_valid_count = 0

    total_fields = 0
    total_correct = 0
    total_non_null_pred = 0
    total_verified_pred = 0
    total_unsupported = 0
    total_gt_non_null = 0
    total_false_null = 0
    total_unresolved = 0

    cat_true: dict[str, list[str]] = {f: [] for f in CATEGORICAL_FIELDS}
    cat_pred: dict[str, list[str]] = {f: [] for f in CATEGORICAL_FIELDS}
    str_num_correct: dict[str, int] = {f: 0 for f in STRING_FIELDS + NUMERIC_FIELDS}

    for rec in subset_records:
        did = rec["doc_id"]
        gt = rec["ground_truth"]
        res = preds_by_doc[did]
        if res["parse_error"] is None and res["status"] == "ok":
            json_valid_count += 1
        doc_latencies.append(float(res["total_latency_ms"]) / 1000.0)
        doc_calls.append(float(res["total_llm_calls"]))
        total_unresolved += len(res.get("unresolved_fields") or [])

        val_res = res.get("validation_results") or {}
        d_correct = 0
        d_non_null = 0
        d_ver = 0
        d_unsupp = 0
        d_gt_nn = 0
        d_fnull = 0

        for f in FIELD_NAMES:
            gt_f = gt[f]
            pr_f = res["fields"].get(f, {"value": None, "evidence": None})
            ok = fields_match(f, gt_f, pr_f)
            total_fields += 1
            if ok:
                total_correct += 1
                d_correct += 1

            if f in CATEGORICAL_FIELDS:
                cat_true[f].append(normalize_categorical_value(gt_f.get("value")))
                cat_pred[f].append(normalize_categorical_value(pr_f.get("value")))
            elif ok:
                str_num_correct[f] += 1

            gt_is_nn = gt_f.get("value") is not None
            pr_is_nn = pr_f.get("value") is not None
            is_ver = bool(val_res.get(f, {}).get("verified", False))

            if pr_is_nn:
                total_non_null_pred += 1
                d_non_null += 1
                if is_ver:
                    total_verified_pred += 1
                    d_ver += 1
                if (not gt_is_nn) or (not is_ver):
                    total_unsupported += 1
                    d_unsupp += 1
            if gt_is_nn:
                total_gt_non_null += 1
                d_gt_nn += 1
                if not pr_is_nn:
                    total_false_null += 1
                    d_fnull += 1

        doc_accs.append(d_correct / len(FIELD_NAMES))
        doc_ev_cov.append(d_ver / d_non_null if d_non_null else 1.0)
        doc_unsupp.append(d_unsupp / d_non_null if d_non_null else 0.0)
        doc_false_null.append(d_fnull / d_gt_nn if d_gt_nn else 0.0)

    # Categorical metrics + per-class rows
    cat_metrics_all = {}
    per_class_rows: list[dict[str, Any]] = []
    bal_accs = []
    macro_f1s = []
    for f in CATEGORICAL_FIELDS:
        cm = compute_categorical_metrics(cat_true[f], cat_pred[f])
        cat_metrics_all[f] = cm
        bal_accs.append(cm["balanced_accuracy"])
        macro_f1s.append(cm["macro_f1"])
        for cls_lbl, vals in cm["per_class"].items():
            per_class_rows.append(
                {
                    "model": model_tag,
                    "config": cfg_name,
                    "subset": label_key,
                    "field": f,
                    "class": cls_lbl,
                    "precision": vals["precision"],
                    "recall": vals["recall"],
                    "f1": vals["f1"],
                    "support": vals["support"],
                }
            )

    acc_m, acc_lo, acc_hi = bootstrap_ci(doc_accs)
    ev_m, ev_lo, ev_hi = bootstrap_ci(doc_ev_cov)
    un_m, un_lo, un_hi = bootstrap_ci(doc_unsupp)
    fn_m, fn_lo, fn_hi = bootstrap_ci(doc_false_null)

    str_num_em = {f: round(str_num_correct[f] / max(n_docs, 1), 4) for f in STRING_FIELDS + NUMERIC_FIELDS}
    summary = {
        "model": model_tag,
        "config": cfg_name,
        "subset": label_key,
        "n_docs": n_docs,
        "overall_accuracy": round(total_correct / max(total_fields, 1), 4),
        "overall_accuracy_ci95_low": acc_lo,
        "overall_accuracy_ci95_high": acc_hi,
        "mean_cat_balanced_accuracy": round(float(np.mean(bal_accs)), 4),
        "mean_cat_macro_f1": round(float(np.mean(macro_f1s)), 4),
        "mean_str_num_exact_match": round(float(np.mean(list(str_num_em.values()))), 4),
        "json_validity": round(json_valid_count / max(n_docs, 1), 4),
        "evidence_coverage": round(total_verified_pred / max(total_non_null_pred, 1), 4),
        "evidence_coverage_ci95_low": ev_lo,
        "evidence_coverage_ci95_high": ev_hi,
        "unsupported_claim_rate": round(total_unsupported / max(total_non_null_pred, 1), 4),
        "unsupported_claim_rate_ci95_low": un_lo,
        "unsupported_claim_rate_ci95_high": un_hi,
        "false_null_rate": round(total_false_null / max(total_gt_non_null, 1), 4),
        "false_null_rate_ci95_low": fn_lo,
        "false_null_rate_ci95_high": fn_hi,
        "unresolved_fields_total": total_unresolved,
        "avg_seconds_per_doc": round(float(np.mean(doc_latencies)), 3) if doc_latencies else 0.0,
        "median_seconds_per_doc": round(float(np.median(doc_latencies)), 3) if doc_latencies else 0.0,
        "avg_llm_calls_per_doc": round(float(np.mean(doc_calls)), 2) if doc_calls else 0.0,
        "categorical_metrics": cat_metrics_all,
        "string_numeric_exact_match": str_num_em,
    }
    return summary, per_class_rows


def _ensure_validation_attached(
    res_dict: dict[str, Any], doc, cfg
) -> dict[str, Any]:
    """Attach deterministic validation_results to Baseline/Structured for fair evidence comparison."""
    if res_dict.get("validation_results") is not None:
        return res_dict
    # Re-validate using raw value/unit when available so cm/mm matches verbatim evidence
    val_input: dict[str, Any] = {}
    for f in FIELD_NAMES:
        entry = res_dict["fields"].get(f, {"value": None, "evidence": None})
        if f == "tumor_size" and isinstance(entry, dict) and entry.get("raw_value") is not None:
            val_input[f] = {
                "value": entry.get("raw_value"),
                "unit": entry.get("raw_unit"),
                "evidence": entry.get("evidence"),
            }
        else:
            val_input[f] = entry
    val_res = validate_all_fields(val_input, doc, cfg)
    copy = dict(res_dict)
    copy["validation_results"] = {k: v.to_dict() for k, v in val_res.items()}
    return copy


def main() -> int:
    parser = argparse.ArgumentParser(description="Run reproducible Slice 2 benchmark evaluation.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--dataset", type=Path, default=ROOT / "data" / "benchmark" / "reports_100.json")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="test")
    parser.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="List of model tags from configs/config.yaml to evaluate sequentially.",
    )
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of docs (smoke/debug).")
    parser.add_argument(
        "--per-style",
        type=int,
        default=None,
        help="Optional stratified cap: take N reports per style (guarantees balanced style breakdown).",
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    cfg = load_config(args.config)
    configure_logging(cfg.logging.level, json_format=cfg.logging.json_format)

    all_records = json.loads(args.dataset.read_text(encoding="utf-8"))
    if args.split != "all":
        records = [r for r in all_records if r["split"] == args.split]
    else:
        records = all_records
    if args.per_style:
        stratified: list[dict[str, Any]] = []
        for style in ("synoptic", "narrative", "incomplete", "adversarial"):
            stratified.extend([r for r in records if r["style"] == style][: args.per_style])
        records = stratified
    elif args.limit:
        records = records[: args.limit]

    args.results_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = args.results_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, Any]] = []
    style_rows: list[dict[str, Any]] = []
    vendor_rows: list[dict[str, Any]] = []
    per_class_all: list[dict[str, Any]] = []
    repair_rows: list[dict[str, Any]] = []
    full_json_summary: dict[str, Any] = {
        "split": args.split,
        "dataset": str(args.dataset),
        "n_docs": len(records),
        "models": {},
    }

    client = LocalOllamaClient(cfg)
    try:
        for model_tag in args.models:
            spec = cfg.models.get_model_spec(model_tag)
            safe_tag = spec.tag.replace(":", "_").replace("/", "_")
            print(f"\n=== Evaluating model: {spec.tag} on {len(records)} '{args.split}' reports ===")
            meta = client.get_runtime_metadata(spec.tag)
            load_sec = _measure_model_load_seconds(client, spec.tag)
            print(
                f"Loaded {spec.tag} (digest={meta.model_digest[:12]}..., "
                f"ollama={meta.ollama_version}, think_disabled={meta.think_disabled}, "
                f"load_time={load_sec}s)"
            )

            pipeline = PathologyPipeline(cfg, client)
            preds_by_cfg: dict[ConfigName, dict[str, dict[str, Any]]] = {c: {} for c in ALL_CONFIGS}
            raw_bundle_list: list[dict[str, Any]] = []

            for i, rec in enumerate(records, start=1):
                did = rec["doc_id"]
                doc = ingest_text(rec["report_text"], doc_id=did)
                bundle = pipeline.run_all_configurations(doc, spec.tag)

                # Verify Configs 2, 3, and 4 share the exact same initial extraction ID (when run succeeded)
                st_id = bundle["structured"].initial_extraction_id
                if st_id is not None:
                    if bundle["validated"].status == "ok":
                        assert bundle["validated"].initial_extraction_id == st_id
                    if bundle["agentic"].status == "ok":
                        assert bundle["agentic"].initial_extraction_id == st_id

                serialized_bundle: dict[str, Any] = {
                    "doc_id": did,
                    "style": rec["style"],
                    "split": rec["split"],
                    "vendor_format": rec.get("vendor_format", "standard_us"),
                }
                for cfg_name in ALL_CONFIGS:
                    d = bundle[cfg_name].to_dict()
                    d = _ensure_validation_attached(d, doc, cfg)
                    preds_by_cfg[cfg_name][did] = d
                    serialized_bundle[cfg_name] = d
                raw_bundle_list.append(serialized_bundle)

                if i % 5 == 0 or i == len(records):
                    print(f"  [{spec.tag}] Completed {i}/{len(records)} documents...")

            # Explicitly unload model before switching to the next model
            client.unload_model(spec.tag)

            # Save raw predictions for this model
            raw_out = {
                "runtime_metadata": meta.to_dict(),
                "model_load_seconds": load_sec,
                "split": args.split,
                "n_docs": len(records),
                "results": raw_bundle_list,
            }
            (raw_dir / f"predictions_{safe_tag}_{args.split}.json").write_text(
                json.dumps(raw_out, indent=2), encoding="utf-8"
            )

            # Compute metrics
            model_summary: dict[str, Any] = {
                "runtime_metadata": meta.to_dict(),
                "model_load_seconds": load_sec,
                "configs": {},
            }
            gt_by_doc = {r["doc_id"]: r["ground_truth"] for r in records}

            for cfg_name in ALL_CONFIGS:
                ov_sum, pcls = _summarize_subset(records, preds_by_cfg[cfg_name], cfg_name, spec.tag, "all")
                ov_sum["model_load_seconds"] = load_sec
                ov_sum["ollama_version"] = meta.ollama_version
                ov_sum["model_digest"] = meta.model_digest
                model_summary["configs"][cfg_name] = ov_sum
                per_class_all.extend(pcls)

                flat_row = {
                    k: v for k, v in ov_sum.items() if k not in {"categorical_metrics", "string_numeric_exact_match"}
                }
                summary_rows.append(flat_row)

                # Breakdown by style
                for style in ("synoptic", "narrative", "incomplete", "adversarial"):
                    sub = [r for r in records if r["style"] == style]
                    if sub:
                        s_sum, _ = _summarize_subset(sub, preds_by_cfg[cfg_name], cfg_name, spec.tag, style)
                        style_rows.append(
                            {k: v for k, v in s_sum.items() if k not in {"categorical_metrics", "string_numeric_exact_match"}}
                        )

                # Breakdown by vendor_format
                for vf in sorted({r.get("vendor_format", "standard_us") for r in records}):
                    sub = [r for r in records if r.get("vendor_format", "standard_us") == vf]
                    if sub:
                        v_sum, _ = _summarize_subset(sub, preds_by_cfg[cfg_name], cfg_name, spec.tag, vf)
                        vendor_rows.append(
                            {k: v for k, v in v_sum.items() if k not in {"categorical_metrics", "string_numeric_exact_match"}}
                        )

            # Repair impact (Agentic vs Validated/Structured initial extraction)
            rep = compute_repair_impact(
                gt_by_doc,
                {d: preds_by_cfg["validated"][d]["fields"] for d in gt_by_doc},
                {d: preds_by_cfg["agentic"][d]["fields"] for d in gt_by_doc},
            )
            model_summary["repair_impact"] = rep
            repair_rows.append(
                {
                    "model": spec.tag,
                    "n_docs": len(records),
                    "fields_fixed": rep["fields_fixed"],
                    "fields_regressed": rep["fields_regressed"],
                    "fields_unchanged": rep["fields_unchanged"],
                    "fields_unchanged_correct": rep["fields_unchanged_correct"],
                    "fields_unchanged_wrong": rep["fields_unchanged_wrong"],
                    "net_gain": rep["net_gain"],
                }
            )
            full_json_summary["models"][spec.tag] = model_summary
    finally:
        client.close()

    # Save CSV + JSON artifacts
    _write_csv(args.results_dir / f"metrics_summary_{args.split}.csv", summary_rows)
    _write_csv(args.results_dir / f"metrics_by_style_{args.split}.csv", style_rows)
    _write_csv(args.results_dir / f"metrics_by_vendor_{args.split}.csv", vendor_rows)
    _write_csv(args.results_dir / f"metrics_categorical_per_class_{args.split}.csv", per_class_all)
    _write_csv(args.results_dir / f"repair_impact_{args.split}.csv", repair_rows)
    (args.results_dir / f"metrics_summary_{args.split}.json").write_text(
        json.dumps(full_json_summary, indent=2), encoding="utf-8"
    )
    print(f"\nSaved all CSV and JSON evaluation results to {args.results_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

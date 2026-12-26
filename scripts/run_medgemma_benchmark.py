#!/usr/bin/env python3
"""Background apples-to-apples benchmark for medical SLMs (e.g. ``alibayram/medgemma:4b``).

Evaluates ``v3`` and ``v4_hybrid`` on the EXACT same 3 test datasets used in the master guide:
  1. Held-out Synthetic (n=12, 3/style, 12 fields)
  2. TCGA-242 final (n=12, 9 shared fields, optional via --tcga-zip & --split-json)
  3. HANCOCK zero-shot (n=16: 8 stated + 8 silent, optional via --hancock-dir, zero knowledge sharing)

Saves aggregate-only results to ``results/medgemma_benchmark_summary.json`` (never stores raw patient text).
"""

from __future__ import annotations

import argparse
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
    _score_hancock_system,
    _select_balanced_hancock,
)
from pathology_ie.comparison import (
    canonicalize_shared_value,
    convert_pathology_ie_result,
    load_tcga242_cases,
    score_shared_predictions,
    select_stratified_tcga_cases,
)
from pathology_ie.config import load_config
from pathology_ie.eval_metrics import bootstrap_ci, fields_match
from pathology_ie.ingestion import ingest_text
from pathology_ie.schema import FIELD_NAMES
from pathology_ie.v3 import V3OllamaClient, V3Options, run_v3_document
from pathology_ie.v4 import run_v4_hybrid_document


def _eval_synthetic(cfg, opts: V3Options, client: V3OllamaClient, model: str, modes: list[str], per_style: int = 3) -> dict[str, Any]:
    all_records = json.loads((ROOT / "data" / "benchmark" / "reports_100.json").read_text(encoding="utf-8"))
    test_recs = [r for r in all_records if r["split"] == "test"]
    records = [r for style in ("synoptic", "narrative", "incomplete", "adversarial") for r in [x for x in test_recs if x["style"] == style][:per_style]]

    out: dict[str, Any] = {}
    for mode in modes:
        print(f"\n=== [Synthetic n={len(records)}] {model} ({mode}) ===", flush=True)
        doc_accs, lats, calls, locked_list = [], [], [], []
        tot_f = tot_ok = tot_nn = tot_ver = tot_un = 0
        for i, rec in enumerate(records, start=1):
            doc = ingest_text(rec["report_text"], doc_id=rec["doc_id"])
            t0 = time.perf_counter()
            if mode == "v4_hybrid":
                v4_res = run_v4_hybrid_document(doc, model, cfg, client, options=opts)
                res = v4_res.v3_result
                lk = len(v4_res.deterministic_locked_fields)
            else:
                res = run_v3_document(doc, model, cfg, client, options=opts)
                lk = 0
            dt = time.perf_counter() - t0
            lats.append(dt)
            calls.append(res.total_llm_calls)
            locked_list.append(lk)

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
            doc_accs.append(d_ok / len(FIELD_NAMES))
            print(f"  [{i:02d}/{len(records)}] {rec['doc_id']} | acc={d_ok}/12 calls={res.total_llm_calls} locked={lk} {dt:.1f}s", flush=True)

        _, ci_low, ci_high = bootstrap_ci(doc_accs)
        out[mode] = {
            "model": model,
            "mode": mode,
            "n_docs": len(records),
            "overall_accuracy": round(tot_ok / max(tot_f, 1), 4),
            "acc_ci95": [round(ci_low, 4), round(ci_high, 4)],
            "evidence_coverage": round(tot_ver / max(tot_nn, 1), 4),
            "unsupported_claim_rate": round(tot_un / max(tot_nn, 1), 4),
            "avg_seconds_per_doc": round(float(np.mean(lats)), 2),
            "avg_llm_calls": round(float(np.mean(calls)), 2),
            "avg_stage1_locked": round(float(np.mean(locked_list)), 2),
        }
        print(f"  -> {mode}: {out[mode]}", flush=True)
    return out


def _eval_tcga(cfg, opts: V3Options, client: V3OllamaClient, model: str, tcga_zip: Path, split_json: Path, modes: list[str], n: int = 12) -> dict[str, Any]:
    all_cases = load_tcga242_cases(tcga_zip, split_json_path=split_json, split="final")
    cases = select_stratified_tcga_cases(all_cases, n, seed=42)
    out: dict[str, Any] = {}
    for mode in modes:
        print(f"\n=== [TCGA-242 final n={len(cases)}] {model} ({mode}) ===", flush=True)
        preds: dict[str, dict[str, Any]] = {}
        lats, calls, locked_list = [], [], []
        for i, c in enumerate(cases, start=1):
            rid = c["report_id"]
            doc = ingest_text(c["text"], doc_id=rid)
            t0 = time.perf_counter()
            lk = 0
            try:
                if mode == "v4_hybrid":
                    v4_res = run_v4_hybrid_document(doc, model, cfg, client, options=opts)
                    res = v4_res.to_dict()
                    lk = len(v4_res.deterministic_locked_fields)
                else:
                    res = run_v3_document(doc, model, cfg, client, options=opts).to_dict()
            except Exception as exc:  # noqa: BLE001
                res = {"status": "error", "error": str(exc), "fields": {}, "validation": {}, "total_llm_calls": 0}
            dt = time.perf_counter() - t0
            preds[rid] = convert_pathology_ie_result(res)
            lats.append(dt)
            calls.append(int(res.get("total_llm_calls", 0)))
            locked_list.append(lk)
            print(f"  [{i:02d}/{len(cases)}] {rid} | status={res.get('status')} calls={calls[-1]} locked={lk} {dt:.1f}s", flush=True)
        s = score_shared_predictions(cases, preds, system_name=f"ie_{mode}_{model}", latency_s_per_doc=float(np.mean(lats)), seed=42)
        s.pop("per_doc_records", None)
        s["avg_llm_calls"] = round(float(np.mean(calls)), 2)
        s["avg_stage1_locked"] = round(float(np.mean(locked_list)), 2)
        out[mode] = s
        print(f"  -> {mode}: acc={s['overall_accuracy']:.3f}, known={s['known_value_accuracy']:.3f}, vf1={s['verified_f1']:.3f}, parse={s['parse_valid_rate']:.3f}", flush=True)
    return out


def _eval_hancock(cfg, opts: V3Options, client: V3OllamaClient, model: str, hancock_dir: Path, modes: list[str]) -> dict[str, Any]:
    all_cases = _load_hancock_grade_cases(hancock_dir)
    cases = _select_balanced_hancock(all_cases, n_stated=8, n_silent=8, seed=42)
    print(f"\n=== [HANCOCK n={len(cases)}: 8 stated + 8 silent] {model} ({', '.join(modes)}) ===", flush=True)
    v3_preds, v4_preds = {}, {}
    v3_lats, v4_lats, v3_calls, v4_calls, v4_locked = [], [], [], [], []
    for i, c in enumerate(cases, start=1):
        pid = c["patient_id"]
        doc = ingest_text(c["text"], doc_id=f"hancock_{pid}")
        parts = []
        if "v3" in modes:
            t0 = time.perf_counter()
            r3 = run_v3_document(doc, model, cfg, client, options=opts)
            dt3 = time.perf_counter() - t0
            g3 = canonicalize_shared_value("histologic_grade", (r3.fields.get("histologic_grade") or {}).get("value"))
            v3_preds[pid] = g3 if g3 in {"G1", "G2", "G3"} else None
            v3_lats.append(dt3)
            v3_calls.append(r3.total_llm_calls)
            parts.append(f"v3={v3_preds[pid]} ({dt3:.1f}s)")
        if "v4_hybrid" in modes:
            t1 = time.perf_counter()
            r4 = run_v4_hybrid_document(doc, model, cfg, client, options=opts)
            dt4 = time.perf_counter() - t1
            g4 = canonicalize_shared_value("histologic_grade", (r4.v3_result.fields.get("histologic_grade") or {}).get("value"))
            v4_preds[pid] = g4 if g4 in {"G1", "G2", "G3"} else None
            v4_lats.append(dt4)
            v4_calls.append(r4.v3_result.total_llm_calls)
            v4_locked.append(len(r4.deterministic_locked_fields))
            parts.append(f"v4={v4_preds[pid]} ({dt4:.1f}s, lk={v4_locked[-1]})")
        tag = "STATED" if c["states_gold"] else "SILENT"
        print(f"  [{i:02d}/{len(cases)}] {tag:6s} | {' | '.join(parts)}", flush=True)

    out: dict[str, Any] = {}
    if "v3" in modes:
        out["v3"] = _score_hancock_system(cases, v3_preds, system_name=f"ie_v3_{model}", latency_s=float(np.mean(v3_lats)), avg_calls=float(np.mean(v3_calls)))
    if "v4_hybrid" in modes:
        out["v4_hybrid"] = _score_hancock_system(cases, v4_preds, system_name=f"ie_v4_hybrid_{model}", latency_s=float(np.mean(v4_lats)), avg_calls=float(np.mean(v4_calls)), avg_locked=float(np.mean(v4_locked)))
    return out


def _save_incremental(out_p: Path, summary: dict[str, Any]) -> None:
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"  [saved incremental JSON -> {out_p}]", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark MedGemma 4B across Synthetic, TCGA-242, and HANCOCK.")
    parser.add_argument("--model", type=str, default="alibayram/medgemma:4b")
    parser.add_argument("--config", type=str, default=str(ROOT / "configs" / "config_v3.yaml"))
    parser.add_argument("--modes", type=str, default="v4_hybrid", help="Comma-separated modes: v3,v4_hybrid")
    parser.add_argument("--datasets", type=str, default="synthetic,tcga242,hancock", help="Comma-separated datasets")
    parser.add_argument("--tcga-zip", type=str, default=os.environ.get("TCGA242_ZIP", ""))
    parser.add_argument("--split-json", type=str, default=os.environ.get("TCGA242_SPLIT_JSON", ""))
    parser.add_argument("--hancock-dir", type=str, default=os.environ.get("HANCOCK_DATA_DIR", ""))
    parser.add_argument("--out", type=str, default=str(ROOT / "results" / "medgemma_benchmark_summary.json"))
    args = parser.parse_args()

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    out_p = Path(args.out)

    summary: dict[str, Any] = {}
    if out_p.exists():
        try:
            summary = json.loads(out_p.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            summary = {}
    summary["model"] = args.model

    cfg = load_config(Path(args.config))
    opts = V3Options.from_config(cfg)
    client = V3OllamaClient(cfg)
    try:
        if "synthetic" in datasets:
            syn = _eval_synthetic(cfg, opts, client, args.model, modes)
            summary.setdefault("synthetic", {}).update(syn)
            _save_incremental(out_p, summary)
        if "tcga242" in datasets and args.tcga_zip and args.split_json:
            tcga = _eval_tcga(cfg, opts, client, args.model, Path(args.tcga_zip), Path(args.split_json), modes)
            summary.setdefault("tcga242", {}).update(tcga)
            _save_incremental(out_p, summary)
        if "hancock" in datasets and args.hancock_dir:
            hc = _eval_hancock(cfg, opts, client, args.model, Path(args.hancock_dir), modes)
            summary.setdefault("hancock", {}).update(hc)
            _save_incremental(out_p, summary)
    finally:
        client.unload_model(args.model)
        client.close()

    _save_incremental(out_p, summary)
    print(f"\nDONE! Saved aggregate results to {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

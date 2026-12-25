#!/usr/bin/env python3
"""Read-only, zero-shot external evaluation on HANCOCK (`reports_english`).

Strict data & fairness guarantees:
- Reads HANCOCK strictly read-only in place from `--hancock-dir`.
- NEVER copies raw patient/report text into `pathology_ie/`.
- Saves ONLY aggregate metrics and per-field match/status statistics (no report text, no evidence quotes).
- Runs the UNMODIFIED Slice 1 engine (`PathologyPipeline`, `LocalOllamaClient`, `config.yaml`)
  with zero HANCOCK tuning or knowledge sharing.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathology_ie.chunking import run_chunked_document
from pathology_ie.config import load_config
from pathology_ie.eval_metrics import bootstrap_ci, compute_categorical_metrics
from pathology_ie.ingestion import ingest_text
from pathology_ie.logging_utils import configure_logging
from pathology_ie.ollama_client import LocalOllamaClient
from pathology_ie.pipeline import ALL_CONFIGS, ConfigName, PathologyPipeline
from pathology_ie.schema import FIELD_NAMES
from pathology_ie.verification import validate_all_fields

SCORED_HANCOCK_FIELDS = (
    "histologic_grade",
    "margin_status",
    "lymphovascular_invasion",
    "perineural_invasion",
    "positive_lymph_nodes",
    "examined_lymph_nodes",
    "lymph_node_status",
)


def _map_hancock_gold(row: dict[str, Any]) -> dict[str, Any]:
    """Map one HANCOCK `pathological_data.json` record onto comparable Slice 1 fields."""
    # Grade: G1, G2, G3 (exclude anomalous 'hpv_association_p16' value -> None)
    raw_g = str(row.get("grading") or "").strip()
    grade = raw_g if raw_g in {"G1", "G2", "G3", "G4", "GX"} else None

    # Margin: R0 -> negative, R1/R2 -> positive, RX -> indeterminate
    raw_r = str(row.get("resection_status") or "").strip().upper()
    margin = {"R0": "negative", "R1": "positive", "R2": "positive", "RX": "indeterminate"}.get(raw_r)

    # LVI composite: yes on either lymphovascular_invasion_L or vascular_invasion_V -> present
    l_val = str(row.get("lymphovascular_invasion_L") or "").strip().lower()
    v_val = str(row.get("vascular_invasion_V") or "").strip().lower()
    if l_val == "yes" or v_val == "yes":
        lvi = "present"
    elif l_val == "no" or v_val == "no":
        lvi = "absent"
    else:
        lvi = None

    # PNI
    pn_val = str(row.get("perineural_invasion_Pn") or "").strip().lower()
    pni = {"yes": "present", "no": "absent"}.get(pn_val)

    # Lymph nodes
    def _to_int(v: Any) -> int | None:
        if v is None or str(v).strip() in {"", "None", "null", "nan"}:
            return None
        try:
            f = float(v)
            return int(round(f)) if f.is_integer() else None
        except (TypeError, ValueError):
            return None

    pos_ln = _to_int(row.get("number_of_positive_lymph_nodes"))
    exam_ln = _to_int(row.get("number_of_resected_lymph_nodes"))
    ln_status: str | None = None
    if pos_ln is not None:
        if pos_ln > 0:
            ln_status = "positive"
        elif pos_ln == 0 and (exam_ln is None or exam_ln > 0):
            ln_status = "negative"

    return {
        "histologic_grade": grade,
        "margin_status": margin,
        "lymphovascular_invasion": lvi,
        "perineural_invasion": pni,
        "positive_lymph_nodes": pos_ln,
        "examined_lymph_nodes": exam_ln,
        "lymph_node_status": ln_status,
        "pT_stage": row.get("pT_stage"),
        "pN_stage": row.get("pN_stage"),
        "primary_tumor_site": row.get("primary_tumor_site"),
        "histologic_type": row.get("histologic_type"),
    }


def _match_field_ids(reports_dir: Path, structured_rows: list[dict[str, Any]]) -> list[tuple[Path, dict[str, Any]]]:
    """Match HANCOCK `reports_english/*.txt` filenames to `patient_id` entries."""
    by_id: dict[str, dict[str, Any]] = {}
    for row in structured_rows:
        pid = str(row.get("patient_id") or "").strip()
        if pid:
            by_id[pid] = row
            by_id[pid.lstrip("0") or "0"] = row

    pairs: list[tuple[Path, dict[str, Any]]] = []
    for fp in sorted(reports_dir.glob("*.txt")):
        stem = fp.stem
        digits = re.sub(r"\D+", "", stem)
        row = by_id.get(stem) or by_id.get(digits) or by_id.get(digits.lstrip("0") or "0")
        if row is not None:
            pairs.append((fp, row))
    return pairs


def _select_stratified(pairs: list[tuple[Path, dict[str, Any]]], n: int, seed: int = 42) -> list[tuple[Path, dict[str, Any]]]:
    """Select n matched reports stratified across primary_tumor_site."""
    rng = random.Random(seed)
    by_site: dict[str, list[tuple[Path, dict[str, Any]]]] = {}
    for item in pairs:
        site = str(item[1].get("primary_tumor_site") or "unknown")
        by_site.setdefault(site, []).append(item)
    for items in by_site.values():
        rng.shuffle(items)

    selected: list[tuple[Path, dict[str, Any]]] = []
    sites = sorted(by_site.keys())
    idx = 0
    while len(selected) < n and any(by_site.values()):
        s = sites[idx % len(sites)]
        if by_site[s]:
            selected.append(by_site[s].pop(0))
        idx += 1
    return selected


def _val_matches(field: str, gt_val: Any, pred_val: Any) -> bool:
    if gt_val is None and pred_val is None:
        return True
    if gt_val is None or pred_val is None:
        return False
    if field in {"positive_lymph_nodes", "examined_lymph_nodes"}:
        try:
            return int(round(float(gt_val))) == int(round(float(pred_val)))
        except (TypeError, ValueError):
            return False
    return str(gt_val).strip().lower() == str(pred_val).strip().lower()


def main() -> int:
    parser = argparse.ArgumentParser(description="Zero-shot read-only HANCOCK evaluation.")
    parser.add_argument(
        "--hancock-dir",
        type=Path,
        default=Path(os.environ["HANCOCK_DATA_DIR"]) if os.environ.get("HANCOCK_DATA_DIR") else None,
        help="Path to local HANCOCK dataset root (or set HANCOCK_DATA_DIR).",
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--chunked", action="store_true", help="Enable Option 3 section chunking + precedence merge.")
    parser.add_argument("--tag", default="default", help="Output filename prefix tag (e.g. '8k', 'chunked_4k').")
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--n-samples", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    if args.hancock_dir is None:
        raise SystemExit(
            "Provide --hancock-dir or set HANCOCK_DATA_DIR to run the optional external HANCOCK evaluation."
        )

    cfg = load_config(args.config)
    configure_logging(cfg.logging.level, json_format=cfg.logging.json_format)

    reports_dir = args.hancock_dir / "TextData" / "reports_english"
    struct_path = args.hancock_dir / "StructuredData" / "pathological_data.json"
    structured_rows = json.loads(struct_path.read_text(encoding="utf-8"))
    pairs = _match_field_ids(reports_dir, structured_rows)
    if not pairs:
        print("ERROR: Could not match any HANCOCK reports to structured records.", file=sys.stderr)
        return 1

    sample = _select_stratified(pairs, min(args.n_samples, len(pairs)), seed=args.seed)
    print(f"Matched {len(pairs)} HANCOCK reports; evaluating stratified zero-shot sample n={len(sample)} on {args.model}")

    client = LocalOllamaClient(cfg)
    try:
        meta = client.get_runtime_metadata(args.model)
        t_load = time.perf_counter()
        client.chat(model_key_or_tag=args.model, messages=[{"role": "user", "content": "OK"}], expected_output_tokens=16)
        load_sec = round(time.perf_counter() - t_load, 3)
        print(f"Loaded {meta.model_tag} (digest={meta.model_digest[:12]}..., ollama={meta.ollama_version}, think_disabled={meta.think_disabled}, load_time={load_sec}s)")

        pipeline = PathologyPipeline(cfg, client)
        records_out: dict[ConfigName, list[dict[str, Any]]] = {c: [] for c in ALL_CONFIGS}

        for i, (fp, row) in enumerate(sample, start=1):
            raw_text = fp.read_text(encoding="utf-8", errors="replace")
            # Anonymized sequential ID in saved aggregate output
            anon_id = f"hancock_sample_{i:02d}"
            doc = ingest_text(raw_text, doc_id=anon_id)
            gold = _map_hancock_gold(row)

            if args.chunked:
                for cfg_name in ("structured", "agentic"):
                    d = run_chunked_document(doc, meta.model_tag, cfg, client, config_name=cfg_name)
                    val_map = d.get("validation_results") or {}
                    field_scores: dict[str, Any] = {}
                    for f in SCORED_HANCOCK_FIELDS:
                        pv = d["fields"].get(f, {}).get("value") if d["status"] == "ok" else None
                        gv = gold[f]
                        field_scores[f] = {
                            "gt": gv,
                            "pred": pv,
                            "match": (_val_matches(f, gv, pv) if d["status"] == "ok" else False),
                            "verified": bool(val_map.get(f, {}).get("verified", False)) if d["status"] == "ok" else False,
                            "unresolved": f in (d.get("unresolved_fields") or []),
                        }
                    records_out[cfg_name].append(
                        {
                            "anon_id": anon_id,
                            "status": d["status"],
                            "error": d.get("error"),
                            "parse_ok": (d.get("parse_error") is None and d["status"] == "ok"),
                            "latency_sec": round(float(d.get("total_latency_ms", 0.0)) / 1000.0, 3),
                            "llm_calls": int(d.get("total_llm_calls", 0)),
                            "unresolved_count": int(d.get("unresolved_count_raw", 0)),
                            "repair_calls": 0,
                            "chunk_count": int(d.get("chunk_count", 1)),
                            "fields": field_scores,
                        }
                    )
            else:
                bundle = pipeline.run_all_configurations(doc, meta.model_tag)
                for cfg_name in ALL_CONFIGS:
                    res = bundle[cfg_name]
                    if res.validation_results is not None:
                        val_map = {k: v.to_dict() for k, v in res.validation_results.items()}
                    else:
                        vr = validate_all_fields(res.fields, doc, cfg)
                        val_map = {k: v.to_dict() for k, v in vr.items()}

                    field_scores = {}
                    for f in SCORED_HANCOCK_FIELDS:
                        pv = res.fields.get(f, {}).get("value") if res.status == "ok" else None
                        gv = gold[f]
                        field_scores[f] = {
                            "gt": gv,
                            "pred": pv,
                            "match": (_val_matches(f, gv, pv) if res.status == "ok" else False),
                            "verified": bool(val_map.get(f, {}).get("verified", False)) if res.status == "ok" else False,
                            "unresolved": f in (res.unresolved_fields or []),
                        }

                    records_out[cfg_name].append(
                        {
                            "anon_id": anon_id,
                            "status": res.status,
                            "error": res.error,
                            "parse_ok": (res.parse_error is None and res.status == "ok"),
                            "latency_sec": round(res.total_latency_ms / 1000.0, 3),
                            "llm_calls": res.total_llm_calls,
                            "unresolved_count": len(res.unresolved_fields or []),
                            "repair_calls": len(res.repair_trace),
                            "chunk_count": 1,
                            "fields": field_scores,
                        }
                    )
            print(f"  Completed {i}/{len(sample)} ({anon_id})...")
        client.unload_model(meta.model_tag)
    finally:
        client.close()

    # Aggregate metrics (NO patient text, NO evidence quotes saved)
    summary_rows: list[dict[str, Any]] = []
    field_rows: list[dict[str, Any]] = []
    summary_json: dict[str, Any] = {
        "dataset": "HANCOCK (reports_english, read-only, zero-shot, no knowledge sharing)",
        "n_samples": len(sample),
        "runtime_metadata": meta.to_dict(),
        "model_load_seconds": load_sec,
        "configs": {},
    }

    active_configs = ("structured", "agentic") if args.chunked else ALL_CONFIGS
    for cfg_name in active_configs:
        recs = records_out[cfg_name]
        doc_accs = []
        tot_eval = 0
        tot_match = 0
        tot_nn_pred = 0
        tot_ver = 0
        tot_gt_nn = 0
        tot_fnull = 0
        tot_unres = 0
        lats = []
        calls = []
        parse_ok = 0

        for r in recs:
            if r["parse_ok"]:
                parse_ok += 1
            lats.append(r["latency_sec"])
            calls.append(r["llm_calls"])
            d_eval = 0
            d_ok = 0
            for f in SCORED_HANCOCK_FIELDS:
                fs = r["fields"][f]
                if fs["gt"] is None and fs["pred"] is None:
                    tot_eval += 1
                    tot_match += 1
                    d_eval += 1
                    d_ok += 1
                    continue
                tot_eval += 1
                d_eval += 1
                if fs["match"]:
                    tot_match += 1
                    d_ok += 1
                if fs["pred"] is not None:
                    tot_nn_pred += 1
                    if fs["verified"]:
                        tot_ver += 1
                if fs["gt"] is not None:
                    tot_gt_nn += 1
                    if fs["pred"] is None:
                        tot_fnull += 1
                if fs["unresolved"]:
                    tot_unres += 1
            doc_accs.append(d_ok / max(d_eval, 1))

        acc_m, acc_lo, acc_hi = bootstrap_ci(doc_accs)
        per_field: dict[str, Any] = {}
        for f in SCORED_HANCOCK_FIELDS:
            f_ok = sum(1 for r in recs if r["fields"][f]["match"])
            f_nn = sum(1 for r in recs if r["fields"][f]["pred"] is not None)
            f_ver = sum(1 for r in recs if r["fields"][f]["pred"] is not None and r["fields"][f]["verified"])
            f_unres = sum(1 for r in recs if r["fields"][f]["unresolved"])
            f_gt_nn = sum(1 for r in recs if r["fields"][f]["gt"] is not None)
            f_fnull = sum(1 for r in recs if r["fields"][f]["gt"] is not None and r["fields"][f]["pred"] is None)
            acc_f = round(f_ok / max(len(recs), 1), 4)
            per_field[f] = {
                "accuracy": acc_f,
                "evidence_coverage": round(f_ver / max(f_nn, 1), 4) if f_nn else 1.0,
                "false_null_rate": round(f_fnull / max(f_gt_nn, 1), 4) if f_gt_nn else 0.0,
                "unresolved": f_unres,
                "gt_non_null": f_gt_nn,
            }
            field_rows.append({"config": cfg_name, "field": f, **per_field[f]})

        row_sum = {
            "model": meta.model_tag,
            "config": cfg_name,
            "n_docs": len(recs),
            "overall_accuracy": round(tot_match / max(tot_eval, 1), 4),
            "acc_ci95_low": acc_lo,
            "acc_ci95_high": acc_hi,
            "json_validity": round(parse_ok / max(len(recs), 1), 4),
            "evidence_coverage": round(tot_ver / max(tot_nn_pred, 1), 4) if tot_nn_pred else 1.0,
            "false_null_rate": round(tot_fnull / max(tot_gt_nn, 1), 4) if tot_gt_nn else 0.0,
            "unresolved_scored_fields": tot_unres,
            "avg_seconds_per_doc": round(float(np.mean(lats)), 2),
            "avg_llm_calls": round(float(np.mean(calls)), 2),
            "status_ok_docs": sum(1 for r in recs if r["status"] == "ok"),
        }
        summary_rows.append(row_sum)
        summary_json["configs"][cfg_name] = {**row_sum, "per_field": per_field}

    # Repair impact on scored fields (Agentic vs Structured/Validated)
    compare_cfg = "structured" if args.chunked else "validated"
    fixed = regressed = unchanged = 0
    for rb, ra in zip(records_out[compare_cfg], records_out["agentic"]):
        for f in SCORED_HANCOCK_FIELDS:
            b_ok = rb["fields"][f]["match"]
            a_ok = ra["fields"][f]["match"]
            if not b_ok and a_ok:
                fixed += 1
            elif b_ok and not a_ok:
                regressed += 1
            else:
                unchanged += 1
    summary_json["repair_impact"] = {
        "fields_fixed": fixed,
        "fields_regressed": regressed,
        "fields_unchanged": unchanged,
        "net_gain": fixed - regressed,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"hancock_{args.tag}" if args.tag != "default" else "hancock"
    (args.output_dir / f"{prefix}_metrics.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")
    with (args.output_dir / f"{prefix}_summary.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    with (args.output_dir / f"{prefix}_per_field.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(field_rows[0].keys()))
        w.writeheader()
        w.writerows(field_rows)

    print("\n=== HANCOCK ZERO-SHOT SUMMARY ===")
    for r in summary_rows:
        print(
            f"{r['config']:10s} | acc={r['overall_accuracy']:.3f} [{r['acc_ci95_low']:.3f}, {r['acc_ci95_high']:.3f}] "
            f"| ev_cov={r['evidence_coverage']:.3f} | false_null={r['false_null_rate']:.3f} "
            f"| unres={r['unresolved_scored_fields']:2d} | s/doc={r['avg_seconds_per_doc']:.1f} | calls={r['avg_llm_calls']:.2f}"
        )
    print(f"Repair impact: fixed={fixed}, regressed={regressed}, unchanged={unchanged}, net={fixed - regressed}")
    print(f"Saved aggregate-only metrics to {args.output_dir}/hancock_*.{{json,csv}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Head-to-head k-fold statistical benchmark comparing v1 vs. v2 vs. v3 on local Ollama (`qwen3.5:4b`).

Datasets (both stratified into k=5 disjoint folds):
  1. Held-out Synthetic `test` reports: k=5 folds x 4 reports/fold (1 per style) = 20 reports (240 fields/method).
  2. Zero-shot HANCOCK reports (read-only, aggregate-only, zero text saved): k=5 folds x 3 reports/fold = 15 reports (105 fields/method).

Statistical tests computed:
  - Per-fold mean +/- std across k=5 folds
  - Paired bootstrap 95% CIs (B=10,000) for metrics and pairwise deltas (v3-v1, v3-v2, v2-v1)
  - Exact two-sided McNemar's test on paired field-level correctness (b gains vs c regressions)
  - Friedman omnibus test across all 3 methods (accuracy, latency, LLM calls, prompt tokens)
  - Paired Wilcoxon signed-rank test on latency, LLM calls, and prompt tokens
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import binomtest, friedmanchisquare, wilcoxon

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
from pathology_ie.config import AppConfig, load_config
from pathology_ie.eval_metrics import (
    CATEGORICAL_FIELDS,
    bootstrap_ci,
    compute_categorical_metrics,
    fields_match,
    normalize_categorical_value,
)
from pathology_ie.ingestion import ingest_text
from pathology_ie.logging_utils import configure_logging
from pathology_ie.ollama_client import LLMCallResult
from pathology_ie.pipeline import PathologyPipeline
from pathology_ie.schema import FIELD_NAMES
from pathology_ie.v2 import run_v2_document
from pathology_ie.v3 import V3OllamaClient, V3Options, run_v3_document, select_adaptive_num_ctx


class TelemetryOllamaClient(V3OllamaClient):
    """Wraps V3OllamaClient to record exact per-document token & latency calls identically across v1, v2, v3."""

    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self._doc_calls: list[LLMCallResult] = []

    def reset_doc_telemetry(self) -> None:
        self._doc_calls = []

    def pop_doc_telemetry(self) -> dict[str, Any]:
        calls = list(self._doc_calls)
        self._doc_calls = []
        return {
            "n_calls": len(calls),
            "latency_s": round(sum(c.latency_ms for c in calls) / 1000.0, 3),
            "prompt_tokens": sum(int(c.prompt_eval_count or c.estimated_prompt_tokens) for c in calls),
            "eval_tokens": sum(int(c.eval_count or 0) for c in calls),
        }

    def chat(
        self,
        *,
        model_key_or_tag: str,
        messages: Sequence[Mapping[str, str]],
        response_schema: dict[str, Any] | None = None,
        expected_output_tokens: int | None = None,
    ) -> LLMCallResult:
        res = super().chat(
            model_key_or_tag=model_key_or_tag,
            messages=messages,
            response_schema=response_schema,
            expected_output_tokens=expected_output_tokens,
        )
        self._doc_calls.append(res)
        return res

    def chat_v3(
        self,
        *,
        model_key_or_tag: str,
        messages: Sequence[Mapping[str, str]],
        response_schema: dict[str, Any] | None = None,
        expected_output_tokens: int | None = None,
        num_ctx_override: int | None = None,
        num_predict: int | None = None,
    ) -> LLMCallResult:
        res = super().chat_v3(
            model_key_or_tag=model_key_or_tag,
            messages=messages,
            response_schema=response_schema,
            expected_output_tokens=expected_output_tokens,
            num_ctx_override=num_ctx_override,
            num_predict=num_predict,
        )
        self._doc_calls.append(res)
        return res


def paired_bootstrap_delta_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    n_resamples: int = 10000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute paired mean delta `mean(a - b)` and 95% bootstrap CI."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    diff = arr_a - arr_b
    if diff.size == 0:
        return 0.0, 0.0, 0.0
    mean_d = float(np.mean(diff))
    if diff.size == 1:
        return round(mean_d, 4), round(mean_d, 4), round(mean_d, 4)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diff.size, size=(n_resamples, diff.size))
    means = diff[idx].mean(axis=1)
    lo = float(np.percentile(means, 2.5))
    hi = float(np.percentile(means, 97.5))
    return round(mean_d, 4), round(lo, 4), round(hi, 4)


def exact_mcnemar(corr_a: Sequence[int], corr_b: Sequence[int]) -> dict[str, Any]:
    """Exact two-sided McNemar test comparing method A vs baseline B on paired binary field outcomes."""
    a = np.asarray(corr_a, dtype=int)
    b = np.asarray(corr_b, dtype=int)
    gains = int(np.sum((a == 1) & (b == 0)))       # A right, B wrong
    regressions = int(np.sum((a == 0) & (b == 1))) # A wrong, B right
    n_disc = gains + regressions
    p_val = float(binomtest(gains, n_disc, 0.5).pvalue) if n_disc > 0 else 1.0
    return {
        "n_fields": int(a.size),
        "a_correct": int(np.sum(a)),
        "b_correct": int(np.sum(b)),
        "gains_a_over_b": gains,
        "regressions_a_under_b": regressions,
        "net_gain": gains - regressions,
        "p_value": round(p_val, 6),
    }


def safe_wilcoxon(a: Sequence[float], b: Sequence[float]) -> dict[str, Any]:
    """Paired two-sided Wilcoxon signed-rank test on document-level continuous metrics (e.g., latency/tokens)."""
    arr_a = np.asarray(a, dtype=float)
    arr_b = np.asarray(b, dtype=float)
    diff = arr_a - arr_b
    mean_a = float(np.mean(arr_a)) if arr_a.size else 0.0
    mean_b = float(np.mean(arr_b)) if arr_b.size else 0.0
    pct_change = round(((mean_a - mean_b) / mean_b) * 100.0, 2) if abs(mean_b) > 1e-9 else 0.0
    if np.allclose(diff, 0.0):
        return {
            "mean_a": round(mean_a, 3),
            "mean_b": round(mean_b, 3),
            "delta": round(mean_a - mean_b, 3),
            "pct_change": pct_change,
            "statistic": 0.0,
            "p_value": 1.0,
        }
    stat, p_val = wilcoxon(arr_a, arr_b, zero_method="wilcox", alternative="two-sided")
    return {
        "mean_a": round(mean_a, 3),
        "mean_b": round(mean_b, 3),
        "delta": round(mean_a - mean_b, 3),
        "pct_change": pct_change,
        "statistic": round(float(stat), 4),
        "p_value": round(float(p_val), 6),
    }


def safe_friedman(v1: Sequence[float], v2: Sequence[float], v3: Sequence[float]) -> dict[str, Any]:
    """Friedman omnibus test across the 3 paired methods (v1, v2, v3)."""
    a, b, c = np.asarray(v1, dtype=float), np.asarray(v2, dtype=float), np.asarray(v3, dtype=float)
    if a.size < 3 or (np.allclose(a, b) and np.allclose(b, c)):
        return {"chi2": 0.0, "p_value": 1.0}
    try:
        stat, p_val = friedmanchisquare(a, b, c)
        if np.isnan(stat) or np.isnan(p_val):
            return {"chi2": 0.0, "p_value": 1.0}
        return {"chi2": round(float(stat), 4), "p_value": round(float(p_val), 6)}
    except ValueError:
        return {"chi2": 0.0, "p_value": 1.0}


def build_synthetic_folds(k: int) -> list[dict[str, Any]]:
    """Build k disjoint stratified folds from held-out `test` split (1 report per style per fold = 4/fold)."""
    all_records = json.loads((ROOT / "data" / "benchmark" / "reports_100.json").read_text(encoding="utf-8"))
    test_recs = [r for r in all_records if r["split"] == "test"]
    by_style = {
        st: [r for r in test_recs if r["style"] == st]
        for st in ("synoptic", "narrative", "incomplete", "adversarial")
    }
    items: list[dict[str, Any]] = []
    for fold in range(k):
        for st in ("synoptic", "narrative", "incomplete", "adversarial"):
            rec = by_style[st][fold]
            items.append({"fold": fold + 1, "record": rec})
    return items


def build_hancock_folds(hancock_dir: Path, k: int, per_fold: int, seed: int = 42) -> list[dict[str, Any]]:
    """Build k disjoint stratified folds from read-only HANCOCK reports (aggregate-only, never save text)."""
    struct_rows = json.loads((hancock_dir / "StructuredData" / "pathological_data.json").read_text(encoding="utf-8"))
    pairs = _match_field_ids(hancock_dir / "TextData" / "reports_english", struct_rows)
    sample = _select_stratified(pairs, min(k * per_fold, len(pairs)), seed=seed)
    items: list[dict[str, Any]] = []
    for idx, (fp, row) in enumerate(sample):
        fold = (idx % k) + 1
        items.append(
            {
                "fold": fold,
                "anon_id": f"hancock_k{fold}_{idx + 1:02d}",
                "path": fp,
                "gold": _map_hancock_gold(row),
            }
        )
    return items


def _run_method_synthetic(
    method: str,
    items: list[dict[str, Any]],
    model_tag: str,
    cfg: AppConfig,
    opts_v3: V3Options,
) -> list[dict[str, Any]]:
    """Run one method (v1, v2, or v3) across all synthetic fold items with warm single-model caching."""
    client = TelemetryOllamaClient(cfg)
    rows: list[dict[str, Any]] = []
    try:
        # Warm load
        t0 = time.perf_counter()
        if method == "v3":
            client.chat_v3(
                model_key_or_tag=model_tag,
                messages=[{"role": "user", "content": "Reply with OK only."}],
                expected_output_tokens=64,
                num_ctx_override=4096,
                num_predict=64,
            )
        else:
            client.chat(
                model_key_or_tag=model_tag,
                messages=[{"role": "user", "content": "OK"}],
                expected_output_tokens=16,
            )
        print(f"\n[{method}] Warmed {model_tag} (ctx={cfg.ollama.inference.num_ctx}) in {time.perf_counter() - t0:.2f}s")

        pipe_v1 = PathologyPipeline(cfg, client) if method == "v1" else None
        for i, item in enumerate(items, start=1):
            rec = item["record"]
            doc = ingest_text(rec["report_text"], doc_id=rec["doc_id"])
            client.reset_doc_telemetry()

            if method == "v1":
                res = pipe_v1.run_agentic(doc, model_tag)  # type: ignore[union-attr]
                fields = res.fields
                val_res = res.validation_results or {}
                unresolved = res.unresolved_fields
                status = res.status
                extra_saves = {"snapped": 0, "canon_grade": 0, "grounded": 0, "suppressed": 0}
            elif method == "v2":
                res = run_v2_document(
                    doc,
                    model_tag,
                    cfg,
                    client,
                    snap_threshold=cfg.v2.snap_threshold,
                    boilerplate_patterns=tuple(cfg.v2.boilerplate_patterns),
                )
                fields = res.fields
                val_res = res.validation_results
                unresolved = res.unresolved_fields
                status = res.status
                extra_saves = {
                    "snapped": len(res.snapped_fields),
                    "canon_grade": 0,
                    "grounded": 0,
                    "suppressed": len(res.boilerplate_suppressed),
                }
            else:
                res = run_v3_document(doc, model_tag, cfg, client, options=opts_v3)
                fields = res.fields
                val_res = res.validation_results
                unresolved = res.unresolved_fields
                status = res.status
                extra_saves = {
                    "snapped": len(res.snapped_fields),
                    "canon_grade": len(res.canonicalized_grade_fields),
                    "grounded": len(res.grounded_evidence_fields),
                    "suppressed": len(res.suppressed_missed_findings),
                }

            tel = client.pop_doc_telemetry()
            gt = rec["ground_truth"]
            field_correct: list[int] = []
            cat_t: dict[str, str] = {}
            cat_p: dict[str, str] = {}
            nn = ver = unsupp = gt_nn = fn = 0
            for f in FIELD_NAMES:
                pf = fields.get(f, {"value": None, "evidence": None})
                ok = int(fields_match(f, gt[f], pf))
                field_correct.append(ok)
                if f in CATEGORICAL_FIELDS:
                    cat_t[f] = normalize_categorical_value(gt[f].get("value"))
                    cat_p[f] = normalize_categorical_value(pf.get("value"))
                is_gt_nn = gt[f].get("value") is not None
                is_pr_nn = pf.get("value") is not None
                is_ver = bool(val_res.get(f).verified) if f in val_res else False
                if is_pr_nn:
                    nn += 1
                    if is_ver:
                        ver += 1
                    if (not is_gt_nn) or (not is_ver):
                        unsupp += 1
                if is_gt_nn:
                    gt_nn += 1
                    if not is_pr_nn:
                        fn += 1

            acc = sum(field_correct) / len(FIELD_NAMES)
            rows.append(
                {
                    "method": method,
                    "fold": item["fold"],
                    "doc_id": rec["doc_id"],
                    "style": rec["style"],
                    "status": status,
                    "accuracy": acc,
                    "field_correct": field_correct,
                    "cat_true": cat_t,
                    "cat_pred": cat_p,
                    "non_null": nn,
                    "verified": ver,
                    "unsupported": unsupp,
                    "gt_non_null": gt_nn,
                    "false_null": fn,
                    "unresolved_count": len(unresolved),
                    **extra_saves,
                    **tel,
                }
            )
            print(
                f"  [{method} synth] {i:2d}/{len(items)} F{item['fold']} ({rec['doc_id']}) "
                f"acc={sum(field_correct):2d}/12 calls={tel['n_calls']} "
                f"lat={tel['latency_s']:.1f}s ptok={tel['prompt_tokens']}"
            )
    finally:
        client.close()
    return rows


def _run_method_hancock(
    method: str,
    items: list[dict[str, Any]],
    model_tag: str,
    cfg: AppConfig,
    opts_v3: V3Options,
) -> list[dict[str, Any]]:
    """Run one method (v1, v2, or v3) on read-only HANCOCK fold items (aggregate-only, zero text stored)."""
    client = TelemetryOllamaClient(cfg)
    # Prepare execution order: for v3, bucket by adaptive num_ctx (4K first, then 8K) to avoid KV reloads
    exec_pairs: list[tuple[int, int, dict[str, Any], Any]] = []
    for orig_idx, item in enumerate(items):
        doc = ingest_text(item["path"].read_text(encoding="utf-8", errors="replace"), doc_id=item["anon_id"])
        ctx_key = select_adaptive_num_ctx(doc, cfg, opts_v3)[0] or 99999 if method == "v3" else 0
        exec_pairs.append((ctx_key, orig_idx, item, doc))
    if method == "v3":
        exec_pairs.sort(key=lambda t: (t[0], t[1]))

    results_by_orig: dict[int, dict[str, Any]] = {}
    try:
        t0 = time.perf_counter()
        if method == "v3":
            client.chat_v3(
                model_key_or_tag=model_tag,
                messages=[{"role": "user", "content": "Reply with OK only."}],
                expected_output_tokens=64,
                num_ctx_override=4096,
                num_predict=64,
            )
        else:
            client.chat(
                model_key_or_tag=model_tag,
                messages=[{"role": "user", "content": "OK"}],
                expected_output_tokens=16,
            )
        print(f"\n[{method} hancock] Warmed {model_tag} (ctx={cfg.ollama.inference.num_ctx}) in {time.perf_counter() - t0:.2f}s")

        pipe_v1 = PathologyPipeline(cfg, client) if method == "v1" else None
        for step, (_, orig_idx, item, doc) in enumerate(exec_pairs, start=1):
            client.reset_doc_telemetry()
            if method == "v1":
                res = pipe_v1.run_agentic(doc, model_tag)  # type: ignore[union-attr]
                fields = res.fields
                val_res = res.validation_results or {}
                unresolved = res.unresolved_fields
                status = res.status
                ctx_used = cfg.ollama.inference.num_ctx
            elif method == "v2":
                res = run_v2_document(
                    doc,
                    model_tag,
                    cfg,
                    client,
                    snap_threshold=cfg.v2.snap_threshold,
                    boilerplate_patterns=tuple(cfg.v2.boilerplate_patterns),
                )
                fields = res.fields
                val_res = res.validation_results
                unresolved = res.unresolved_fields
                status = res.status
                ctx_used = cfg.ollama.inference.num_ctx
            else:
                res = run_v3_document(doc, model_tag, cfg, client, options=opts_v3)
                fields = res.fields
                val_res = res.validation_results
                unresolved = res.unresolved_fields
                status = res.status
                ctx_used = res.num_ctx_used

            tel = client.pop_doc_telemetry()
            gold = item["gold"]
            field_correct: list[int] = []
            nn = ver = gt_nn = fn = unres_scored = 0
            for f in SCORED_HANCOCK_FIELDS:
                pv = fields.get(f, {}).get("value") if status == "ok" else None
                gv = gold[f]
                field_correct.append(int(_val_matches(f, gv, pv)) if status == "ok" else 0)
                if pv is not None:
                    nn += 1
                    if f in val_res and val_res[f].verified:
                        ver += 1
                if gv is not None:
                    gt_nn += 1
                    if pv is None:
                        fn += 1
                if f in unresolved:
                    unres_scored += 1

            acc = sum(field_correct) / len(SCORED_HANCOCK_FIELDS)
            results_by_orig[orig_idx] = {
                "method": method,
                "fold": item["fold"],
                "doc_id": item["anon_id"],
                "status": status,
                "num_ctx_used": ctx_used,
                "accuracy": acc,
                "field_correct": field_correct,
                "non_null": nn,
                "verified": ver,
                "gt_non_null": gt_nn,
                "false_null": fn,
                "unresolved_count": unres_scored,
                **tel,
            }
            print(
                f"  [{method} hancock] {step:2d}/{len(exec_pairs)} F{item['fold']} ({item['anon_id']}) "
                f"status={status} ctx={ctx_used} acc={sum(field_correct)}/{len(SCORED_HANCOCK_FIELDS)} "
                f"calls={tel['n_calls']} lat={tel['latency_s']:.1f}s ptok={tel['prompt_tokens']}"
            )
    finally:
        client.close()
    # Return in canonical original item order so paired indices align 1-to-1 across v1, v2, v3!
    return [results_by_orig[i] for i in range(len(items))]


def _summarize_dataset(
    dataset_name: str,
    by_method: dict[str, list[dict[str, Any]]],
    k: int,
    has_categorical: bool,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Aggregate per-method k-fold stats, per-fold rows, and pairwise statistical significance tests."""
    method_summaries: list[dict[str, Any]] = []
    fold_rows: list[dict[str, Any]] = []

    for method in ("v1", "v2", "v3"):
        rows = by_method[method]
        f_accs, f_lats, f_calls, f_ptoks, f_etoks, f_f1s = [], [], [], [], [], []
        for f_idx in range(1, k + 1):
            fr = [r for r in rows if r["fold"] == f_idx]
            f_acc = float(np.mean([r["accuracy"] for r in fr]))
            f_lat = float(np.mean([r["latency_s"] for r in fr]))
            f_cl = float(np.mean([r["n_calls"] for r in fr]))
            f_pt = float(np.mean([r["prompt_tokens"] for r in fr]))
            f_et = float(np.mean([r["eval_tokens"] for r in fr]))
            f_ok = sum(1 for r in fr if r["status"] == "ok")
            f_nn = sum(r["non_null"] for r in fr)
            f_ver = sum(r["verified"] for r in fr)
            f_gtnn = sum(r["gt_non_null"] for r in fr)
            f_fn = sum(r["false_null"] for r in fr)
            f_macro_f1 = None
            if has_categorical:
                f1s = [
                    compute_categorical_metrics(
                        [r["cat_true"][cf] for r in fr],
                        [r["cat_pred"][cf] for r in fr],
                    )["macro_f1"]
                    for cf in CATEGORICAL_FIELDS
                ]
                f_macro_f1 = round(float(np.mean(f1s)), 4)
                f_f1s.append(f_macro_f1)
            f_accs.append(f_acc)
            f_lats.append(f_lat)
            f_calls.append(f_cl)
            f_ptoks.append(f_pt)
            f_etoks.append(f_et)
            fold_rows.append(
                {
                    "dataset": dataset_name,
                    "method": method,
                    "fold": f_idx,
                    "n_docs": len(fr),
                    "status_ok": f_ok,
                    "accuracy": round(f_acc, 4),
                    "macro_f1": f_macro_f1,
                    "evidence_coverage": round(f_ver / f_nn, 4) if f_nn else 1.0,
                    "false_null_rate": round(f_fn / f_gtnn, 4) if f_gtnn else 0.0,
                    "avg_latency_s": round(f_lat, 2),
                    "avg_calls": round(f_cl, 2),
                    "avg_prompt_tokens": round(f_pt, 1),
                    "avg_eval_tokens": round(f_et, 1),
                }
            )

        doc_accs = [r["accuracy"] for r in rows]
        _, acc_lo, acc_hi = bootstrap_ci(doc_accs, n_resamples=10000)
        tot_nn = sum(r["non_null"] for r in rows)
        tot_ver = sum(r["verified"] for r in rows)
        tot_unsupp = sum(r.get("unsupported", 0) for r in rows)
        tot_gtnn = sum(r["gt_non_null"] for r in rows)
        tot_fn = sum(r["false_null"] for r in rows)

        overall_macro_f1 = None
        if has_categorical:
            all_f1s = [
                compute_categorical_metrics(
                    [r["cat_true"][cf] for r in rows],
                    [r["cat_pred"][cf] for r in rows],
                )["macro_f1"]
                for cf in CATEGORICAL_FIELDS
            ]
            overall_macro_f1 = round(float(np.mean(all_f1s)), 4)

        method_summaries.append(
            {
                "dataset": dataset_name,
                "method": method,
                "k_folds": k,
                "n_docs": len(rows),
                "status_ok_docs": sum(1 for r in rows if r["status"] == "ok"),
                "acc_mean": round(float(np.mean(f_accs)), 4),
                "acc_fold_std": round(float(np.std(f_accs, ddof=1)), 4),
                "acc_ci95_low": acc_lo,
                "acc_ci95_high": acc_hi,
                "macro_f1_overall": overall_macro_f1,
                "macro_f1_fold_std": round(float(np.std(f_f1s, ddof=1)), 4) if f_f1s else None,
                "evidence_coverage": round(tot_ver / tot_nn, 4) if tot_nn else 1.0,
                "unsupported_claim_rate": round(tot_unsupp / tot_nn, 4) if (has_categorical and tot_nn) else None,
                "false_null_rate": round(tot_fn / tot_gtnn, 4) if tot_gtnn else 0.0,
                "unresolved_total": sum(r["unresolved_count"] for r in rows),
                "latency_s_mean": round(float(np.mean(f_lats)), 2),
                "latency_s_fold_std": round(float(np.std(f_lats, ddof=1)), 2),
                "calls_mean": round(float(np.mean(f_calls)), 2),
                "calls_fold_std": round(float(np.std(f_calls, ddof=1)), 2),
                "prompt_tokens_mean": round(float(np.mean(f_ptoks)), 1),
                "prompt_tokens_fold_std": round(float(np.std(f_ptoks, ddof=1)), 1),
                "eval_tokens_mean": round(float(np.mean(f_etoks)), 1),
                "eval_tokens_fold_std": round(float(np.std(f_etoks, ddof=1)), 1),
            }
        )

    # Pairwise & omnibus statistical tests
    def _flat_fields(m: str) -> list[int]:
        return [c for r in by_method[m] for c in r["field_correct"]]

    tests: dict[str, Any] = {
        "dataset": dataset_name,
        "friedman_omnibus": {
            "accuracy": safe_friedman(
                [r["accuracy"] for r in by_method["v1"]],
                [r["accuracy"] for r in by_method["v2"]],
                [r["accuracy"] for r in by_method["v3"]],
            ),
            "latency_s": safe_friedman(
                [r["latency_s"] for r in by_method["v1"]],
                [r["latency_s"] for r in by_method["v2"]],
                [r["latency_s"] for r in by_method["v3"]],
            ),
            "llm_calls": safe_friedman(
                [r["n_calls"] for r in by_method["v1"]],
                [r["n_calls"] for r in by_method["v2"]],
                [r["n_calls"] for r in by_method["v3"]],
            ),
            "prompt_tokens": safe_friedman(
                [r["prompt_tokens"] for r in by_method["v1"]],
                [r["prompt_tokens"] for r in by_method["v2"]],
                [r["prompt_tokens"] for r in by_method["v3"]],
            ),
        },
        "pairwise": {},
    }

    for a_name, b_name in (("v3", "v1"), ("v3", "v2"), ("v2", "v1")):
        key = f"{a_name}_vs_{b_name}"
        d_acc, d_lo, d_hi = paired_bootstrap_delta_ci(
            [r["accuracy"] for r in by_method[a_name]],
            [r["accuracy"] for r in by_method[b_name]],
        )
        tests["pairwise"][key] = {
            "accuracy_delta_bootstrap_95ci": {"delta": d_acc, "ci95_low": d_lo, "ci95_high": d_hi},
            "wilcoxon_doc_accuracy": safe_wilcoxon(
                [r["accuracy"] for r in by_method[a_name]],
                [r["accuracy"] for r in by_method[b_name]],
            ),
            "mcnemar_exact_fields_pooled_note": (
                "Field-level McNemar pools correlated fields within documents; "
                "use wilcoxon_doc_accuracy for document-level paired inference."
            ),
            "mcnemar_exact_fields": exact_mcnemar(_flat_fields(a_name), _flat_fields(b_name)),
            "wilcoxon_latency_s": safe_wilcoxon(
                [r["latency_s"] for r in by_method[a_name]],
                [r["latency_s"] for r in by_method[b_name]],
            ),
            "wilcoxon_llm_calls": safe_wilcoxon(
                [r["n_calls"] for r in by_method[a_name]],
                [r["n_calls"] for r in by_method[b_name]],
            ),
            "wilcoxon_prompt_tokens": safe_wilcoxon(
                [r["prompt_tokens"] for r in by_method[a_name]],
                [r["prompt_tokens"] for r in by_method[b_name]],
            ),
        }

    return method_summaries, fold_rows, tests


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3.5:4b")
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--hancock-per-fold", type=int, default=3)
    parser.add_argument(
        "--hancock-dir",
        type=Path,
        default=Path(os.environ["HANCOCK_DATA_DIR"]) if os.environ.get("HANCOCK_DATA_DIR") else None,
        help="Optional path to local HANCOCK dataset root (or set HANCOCK_DATA_DIR).",
    )
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    cfg_v1 = load_config(ROOT / "configs" / "config.yaml")
    cfg_v2 = load_config(ROOT / "configs" / "config_v2.yaml")
    cfg_v3 = load_config(ROOT / "configs" / "config_v3.yaml")
    configure_logging("WARNING", json_format=False)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    opts_v3 = V3Options.from_config(cfg_v3)

    # Record runtime metadata once
    meta_client = TelemetryOllamaClient(cfg_v3)
    meta = meta_client.get_runtime_metadata(args.model)
    meta_client.close()

    # 1. Synthetic held-out k=5 folds (20 docs total, 4 per fold = 1 per style)
    synth_items = build_synthetic_folds(args.k_folds)
    synth_by_method = {
        "v1": _run_method_synthetic("v1", synth_items, args.model, cfg_v1, opts_v3),
        "v2": _run_method_synthetic("v2", synth_items, args.model, cfg_v2, opts_v3),
        "v3": _run_method_synthetic("v3", synth_items, args.model, cfg_v3, opts_v3),
    }
    synth_sum, synth_folds, synth_tests = _summarize_dataset(
        "synthetic_test_k5", synth_by_method, args.k_folds, has_categorical=True
    )

    # Save intermediate synthetic results immediately
    (args.results_dir / "kfold_stat_synthetic_summary.json").write_text(
        json.dumps({"runtime_metadata": meta.to_dict(), "summaries": synth_sum, "tests": synth_tests}, indent=2),
        encoding="utf-8",
    )
    _write_csv(args.results_dir / "kfold_stat_synthetic_summary.csv", synth_sum)
    _write_csv(args.results_dir / "kfold_stat_synthetic_folds.csv", synth_folds)

    print("\n=== SYNTHETIC k=5 HEAD-TO-HEAD SUMMARY ===")
    print(json.dumps(synth_sum, indent=2))
    print("\n=== SYNTHETIC STATISTICAL TESTS ===")
    print(json.dumps(synth_tests, indent=2))

    # 2. Optional zero-shot HANCOCK k=5 folds (15 docs total, 3 per fold; read-only, aggregate-only!)
    if args.hancock_dir is None:
        unloader = TelemetryOllamaClient(cfg_v3)
        unloader.unload_model(args.model)
        unloader.close()
        print("\n[kfold] Skipping optional external HANCOCK evaluation (pass --hancock-dir or set HANCOCK_DATA_DIR to enable).")
        return 0

    hancock_items = build_hancock_folds(args.hancock_dir, args.k_folds, args.hancock_per_fold, seed=42)
    hancock_by_method = {
        "v1": _run_method_hancock("v1", hancock_items, args.model, cfg_v1, opts_v3),
        "v2": _run_method_hancock("v2", hancock_items, args.model, cfg_v2, opts_v3),
        "v3": _run_method_hancock("v3", hancock_items, args.model, cfg_v3, opts_v3),
    }
    # Explicitly unload model at end
    unloader = TelemetryOllamaClient(cfg_v3)
    unloader.unload_model(args.model)
    unloader.close()

    hanc_sum, hanc_folds, hanc_tests = _summarize_dataset(
        "hancock_zero_shot_k5_aggregate_only", hancock_by_method, args.k_folds, has_categorical=False
    )

    (args.results_dir / "kfold_stat_hancock_summary.json").write_text(
        json.dumps({"runtime_metadata": meta.to_dict(), "summaries": hanc_sum, "tests": hanc_tests}, indent=2),
        encoding="utf-8",
    )
    _write_csv(args.results_dir / "kfold_stat_hancock_summary.csv", hanc_sum)
    _write_csv(args.results_dir / "kfold_stat_hancock_folds.csv", hanc_folds)

    # Combined statistical summary JSON
    (args.results_dir / "kfold_stat_tests.json").write_text(
        json.dumps(
            {
                "runtime_metadata": meta.to_dict(),
                "synthetic": synth_tests,
                "hancock": hanc_tests,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print("\n=== HANCOCK k=5 ZERO-SHOT SUMMARY (AGGREGATE-ONLY) ===")
    print(json.dumps(hanc_sum, indent=2))
    print("\n=== HANCOCK STATISTICAL TESTS ===")
    print(json.dumps(hanc_tests, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

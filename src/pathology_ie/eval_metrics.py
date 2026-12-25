"""Evaluation metrics, documented synonym normalization, and bootstrap CIs for Slice 2."""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, precision_recall_fscore_support

from .schema import FIELD_NAMES, postprocess_tumor_size

CATEGORICAL_FIELDS: tuple[str, ...] = (
    "histologic_grade",
    "margin_status",
    "lymph_node_status",
    "lymphovascular_invasion",
    "perineural_invasion",
)

STRING_FIELDS: tuple[str, ...] = (
    "tumor_type",
    "tumor_site",
    "histologic_subtype",
    "pathologic_stage",
)

NUMERIC_FIELDS: tuple[str, ...] = (
    "tumor_size",
    "positive_lymph_nodes",
    "examined_lymph_nodes",
)

# Documented synonym / canonicalization map for normalized exact match on string fields.
# Applied symmetrically to BOTH ground truth and model predictions.
SYNONYM_MAP: dict[str, str] = {
    "tumour": "tumor",
    "lympho-vascular": "lymphovascular",
    "centimetres": "centimeters",
    "millimetres": "millimeters",
    "oesophagus": "esophagus",
    "oesophageal": "esophageal",
    "idc": "invasive ductal carcinoma",
    "infiltrating ductal carcinoma": "invasive ductal carcinoma",
    "ilc": "invasive lobular carcinoma",
    "infiltrating lobular carcinoma": "invasive lobular carcinoma",
    "nst": "no special type",
    "of no special type": "no special type",
    "no special type (nst)": "no special type",
    "invasive carcinoma no special type": "invasive ductal carcinoma",
    "invasive carcinoma of no special type": "invasive ductal carcinoma",
    "mucinous subtype": "mucinous",
    "acinar subtype": "acinar",
    "classic subtype": "classic",
    "papillary subtype": "papillary",
    "signet ring": "signet-ring",
    "signet ring cell": "signet-ring cell",
    "rcc": "renal cell carcinoma",
    "hcc": "hepatocellular carcinoma",
    "scc": "squamous cell carcinoma",
}


def normalize_string_value(value: Any, field_name: str = "") -> str | None:
    """Normalize string values using lowercase, punctuation stripping, and SYNONYM_MAP."""
    if value is None:
        return None
    s = str(value).strip().lower()
    if not s or s in {"null", "none", "n/a", "not reported", "not stated", "unknown"}:
        return None
    s = re.sub(r"\s+", " ", s)
    # Strip trailing punctuation (e.g. periods/colons copied verbatim)
    s = s.strip(" .,:;")
    if field_name == "pathologic_stage":
        # Strip leading AJCC/pathologic qualifiers and collapse spaces
        s = re.sub(r"^(?:ajcc\s+)?(?:pathologic(?:al)?\s+)?", "", s)
        s = re.sub(r"^stage\s*[:\-]?\s*", "stage ", s)
        # If "stage" prefixes a TNM token (e.g. "stage pT1c pN0"), drop redundant "stage"
        s = re.sub(r"^stage\s+(?=[yr]?[pc]?t[0-4x])", "", s)
        compact = re.sub(r"[\s,;:]+", "", s)
        # Canonicalize compact TNM tokens so "pt1an0" == "pt1apn0"
        if re.fullmatch(r"(?:[yr]?[pc]?[tnm][0-4x][a-d]?)+", compact):
            parts = re.findall(r"([yr]?[pc]?)([tnm])([0-4x][a-d]?)", compact)
            return "".join(f"{(pref or 'p')}{axis}{val}" for pref, axis, val in parts)
        return compact
    # Apply multi-word phrase synonyms first, then token synonyms
    for k, v in sorted(SYNONYM_MAP.items(), key=lambda kv: -len(kv[0])):
        s = re.sub(rf"\b{re.escape(k)}\b", v, s)
    if field_name == "histologic_subtype":
        s = re.sub(r"\bsubtype\b", "", s)
    s = re.sub(r"[,;()]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or None


def normalize_categorical_value(value: Any) -> str:
    """Return canonical categorical label with explicit 'null' class."""
    if value is None:
        return "null"
    s = str(value).strip().lower()
    if not s or s in {"null", "none", "n/a", "not reported", "not stated", "unknown"}:
        return "null"
    return str(value).strip()


def normalize_numeric_mm(field_dict: dict[str, Any], field_name: str) -> float | int | None:
    """Normalize tumor_size to mm float; lymph node counts to int."""
    if not isinstance(field_dict, dict):
        return None
    val = field_dict.get("value")
    if val is None:
        return None
    if field_name == "tumor_size":
        pp = postprocess_tumor_size(field_dict)
        if pp["value"] is None or pp["unit"] != "mm":
            return None
        return float(pp["value"])
    try:
        fv = float(val)
        return int(round(fv)) if fv.is_integer() else None
    except (TypeError, ValueError):
        return None


def fields_match(
    field_name: str,
    gt_entry: dict[str, Any],
    pred_entry: dict[str, Any],
    *,
    size_tolerance_mm: float = 0.5,
) -> bool:
    """Determine exact (normalized) match between ground truth and prediction for one field."""
    if field_name in CATEGORICAL_FIELDS:
        return normalize_categorical_value(gt_entry.get("value")) == normalize_categorical_value(
            pred_entry.get("value")
        )
    if field_name in STRING_FIELDS:
        return normalize_string_value(gt_entry.get("value"), field_name) == normalize_string_value(
            pred_entry.get("value"), field_name
        )
    # Numeric fields
    gt_n = normalize_numeric_mm(gt_entry, field_name)
    pr_n = normalize_numeric_mm(pred_entry, field_name)
    if gt_n is None and pr_n is None:
        return True
    if gt_n is None or pr_n is None:
        return False
    if field_name == "tumor_size":
        return abs(float(gt_n) - float(pr_n)) <= size_tolerance_mm
    return int(gt_n) == int(pr_n)


def bootstrap_ci(
    values: Sequence[float],
    *,
    n_resamples: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) via percentile bootstrap over document-level scores."""
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(arr))
    if arr.size == 1:
        return mean, mean, mean
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    means = arr[idx].mean(axis=1)
    low = float(np.percentile(means, 100.0 * (alpha / 2.0)))
    high = float(np.percentile(means, 100.0 * (1.0 - alpha / 2.0)))
    return round(mean, 4), round(low, 4), round(high, 4)


def compute_categorical_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> dict[str, Any]:
    """Compute balanced accuracy, macro-F1, and per-class precision/recall/F1 + counts."""
    labels = sorted(set(y_true) | set(y_pred))
    if not y_true:
        return {
            "balanced_accuracy": 0.0,
            "macro_f1": 0.0,
            "class_counts": {},
            "per_class": {},
        }
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class: dict[str, dict[str, Any]] = {}
    counts: dict[str, int] = {}
    for lbl, p, r, f_val, s in zip(labels, prec, rec, f1, sup):
        per_class[lbl] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "f1": round(float(f_val), 4),
            "support": int(s),
        }
        counts[lbl] = int(s)
    return {
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "class_counts": counts,
        "per_class": per_class,
    }


def compute_repair_impact(
    ground_truth_by_doc: dict[str, dict[str, Any]],
    before_fields_by_doc: dict[str, dict[str, Any]],
    after_fields_by_doc: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Measure fields fixed, unchanged, and regressed (correct -> wrong) by Agentic repair."""
    fixed = 0
    unchanged_correct = 0
    unchanged_wrong = 0
    regressed = 0
    details: list[dict[str, Any]] = []

    for doc_id, gt in ground_truth_by_doc.items():
        b_fields = before_fields_by_doc.get(doc_id, {})
        a_fields = after_fields_by_doc.get(doc_id, {})
        for f in FIELD_NAMES:
            b_ok = fields_match(f, gt[f], b_fields.get(f, {}))
            a_ok = fields_match(f, gt[f], a_fields.get(f, {}))
            if not b_ok and a_ok:
                fixed += 1
                details.append({"doc_id": doc_id, "field": f, "outcome": "fixed"})
            elif b_ok and not a_ok:
                regressed += 1
                details.append(
                    {
                        "doc_id": doc_id,
                        "field": f,
                        "outcome": "regressed",
                        "gt": gt[f].get("value"),
                        "before": b_fields.get(f, {}).get("value"),
                        "after": a_fields.get(f, {}).get("value"),
                    }
                )
            elif b_ok and a_ok:
                unchanged_correct += 1
            else:
                unchanged_wrong += 1

    return {
        "fields_fixed": fixed,
        "fields_regressed": regressed,
        "fields_unchanged": unchanged_correct + unchanged_wrong,
        "fields_unchanged_correct": unchanged_correct,
        "fields_unchanged_wrong": unchanged_wrong,
        "net_gain": fixed - regressed,
        "details": details,
    }

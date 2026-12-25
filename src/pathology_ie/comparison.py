"""Unified apples-to-apples comparison engine for ``pathology_ie`` vs. ``pathology_text``.

Design guarantees:
- Strictly read-only on external archives (``tcga242.zip``) and external prediction
  JSONLs. Never copies raw report text or evidence quotes into saved artifacts.
- Scores every system on the **exact same documents**, the **exact same 9-field
  intersection**, and the **exact same canonicalizer** so neither system receives
  an advantage from looser label matching or cleaner text.
- Computes both document-cluster bootstrap 95% CIs and paired document-level
  Wilcoxon signed-rank + pooled McNemar significance tests.
"""

from __future__ import annotations

import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

from pathology_ie.eval_metrics import normalize_string_value

# 9-field intersection between pathology_ie (12 fields) and TCGA-242 / pathology_text (10 fields).
# Excludes `laterality` (pathology_text-only) and `tumor_site` / `histologic_subtype` / `lymph_node_status`
# (pathology_ie-only; though LN counts are directly scored via positive/examined).
SHARED_TCGA_FIELDS: tuple[str, ...] = (
    "tumor_type",
    "histologic_grade",
    "tumor_size",
    "margin_status",
    "lymphovascular_invasion",
    "perineural_invasion",
    "positive_lymph_nodes",
    "examined_lymph_nodes",
    "pathologic_stage",
)

NUMERIC_SHARED_FIELDS: tuple[str, ...] = (
    "tumor_size",
    "positive_lymph_nodes",
    "examined_lymph_nodes",
)

CATEGORICAL_SHARED_FIELDS: tuple[str, ...] = (
    "tumor_type",
    "histologic_grade",
    "margin_status",
    "lymphovascular_invasion",
    "perineural_invasion",
    "pathologic_stage",
)

# Mapping from pathology_text / TCGA-242 field names -> pathology_ie canonical field names.
TCGA_TO_IE_FIELD: dict[str, str] = {
    "histology": "tumor_type",
    "histologic_grade": "histologic_grade",
    "tumor_size": "tumor_size",
    "margins": "margin_status",
    "lymphovascular_invasion": "lymphovascular_invasion",
    "perineural_invasion": "perineural_invasion",
    "lymph_nodes_positive": "positive_lymph_nodes",
    "lymph_nodes_examined": "examined_lymph_nodes",
    "pathologic_stage": "pathologic_stage",
}

STATUS_CLASSES: tuple[str, ...] = ("present", "absent", "unknown")

_COMPACT_LINE_RE = re.compile(
    r'^\s*(?P<field>[a-z_]+)\s*:\s*(?P<status>[a-z_]+)'
    r'(?:\s*=\s*(?P<value>[^|"]*?))?\s*'
    r'(?:\|\s*"(?P<quote>[^"]*)"?)?\s*$'
)
_FILENAME_LINE_RE = re.compile(r"patient_filename:\s*(\S+)", re.I)
_TEXT_MARKER_RE = re.compile(r"(?i)\btext:\s*")
_SIZE_UNIT_RE = re.compile(r"(-?\d+(?:\.\d+)?)\s*(mm|cm)\b", re.I)
_GRADE_NUM_RE = re.compile(r"\b(?:grade\s*|g)?([1-4])\b", re.I)

_HISTOLOGY_SYNONYMS: dict[str, str] = {
    "invasive ductal carcinoma": "invasive ductal carcinoma",
    "infiltrating ductal carcinoma": "invasive ductal carcinoma",
    "ductal carcinoma": "invasive ductal carcinoma",
    "idc": "invasive ductal carcinoma",
    "invasive lobular carcinoma": "invasive lobular carcinoma",
    "infiltrating lobular carcinoma": "invasive lobular carcinoma",
    "ilc": "invasive lobular carcinoma",
    "invasive mammary carcinoma": "invasive ductal carcinoma",
    "adenocarcinoma": "adenocarcinoma",
    "squamous cell carcinoma": "squamous cell carcinoma",
    "clear cell renal cell carcinoma": "clear cell renal cell carcinoma",
    "renal cell carcinoma": "renal cell carcinoma",
    "papillary thyroid carcinoma": "papillary thyroid carcinoma",
    "urothelial carcinoma": "urothelial carcinoma",
    "glioblastoma": "glioblastoma",
    "melanoma": "melanoma",
}


def _strip_benchmark_prefix(raw_text: str) -> tuple[str, str | None]:
    """Strip optional ``patient_filename:`` / ``text:`` wrapper from TCGA-242 report text."""
    fn_match = _FILENAME_LINE_RE.search(raw_text)
    source_filename = fn_match.group(1) if fn_match else None
    marker = _TEXT_MARKER_RE.search(raw_text)
    body = raw_text[marker.end() :] if marker else raw_text
    normalized = " ".join(body.split())
    return normalized, source_filename


def _patient_id_from_filename(name: str) -> str:
    m = re.search(r"(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", name, re.I)
    return m.group(1).upper() if m else Path(name).stem


def _sum_tcga_nodes(nodes: Any) -> tuple[str, int | None, int | None]:
    if not isinstance(nodes, list) or not nodes:
        return "unknown", None, None
    involved = 0
    examined = 0
    for node in nodes:
        if not isinstance(node, dict):
            return "unknown", None, None
        if node.get("involved") is None or node.get("examined") is None:
            return "unknown", None, None
        involved += int(node["involved"])
        examined += int(node["examined"])
    pos_status = "absent" if involved == 0 else "present"
    return pos_status, involved, examined


def map_tcga242_gold_to_shared(payload: dict[str, Any]) -> dict[str, dict[str, Any]] | None:
    """Map one TCGA-242 Digital Registrar JSON file onto the 9 shared canonical fields.

    Tumor size is kept in **millimeters** (TCGA-242's native gold unit and
    ``pathology_ie``'s native normalized unit).
    """
    data = payload.get("cancer_data")
    if not isinstance(data, dict):
        return None

    out: dict[str, dict[str, Any]] = {}

    hist = data.get("histology")
    out["tumor_type"] = (
        {"status": "present", "value": str(hist).strip()}
        if hist and str(hist).strip()
        else {"status": "unknown", "value": None}
    )

    grade = data.get("grade")
    if isinstance(grade, (int, float)) and not isinstance(grade, bool):
        out["histologic_grade"] = {"status": "present", "value": f"G{int(grade)}"}
    else:
        out["histologic_grade"] = {"status": "unknown", "value": None}

    tsize = data.get("tumor_size")
    if tsize is None:
        out["tumor_size"] = {"status": "unknown", "value": None}
    else:
        # TCGA-242 stores tumor_size in millimeters.
        out["tumor_size"] = {"status": "present", "value": round(float(tsize), 2)}

    margins = data.get("margins")
    if isinstance(margins, list) and margins:
        flags = [m.get("margin_involved") for m in margins if isinstance(m, dict)]
        if any(f is True for f in flags):
            out["margin_status"] = {"status": "present", "value": "positive"}
        elif flags and all(f is False for f in flags):
            out["margin_status"] = {"status": "absent", "value": "negative"}
        else:
            out["margin_status"] = {"status": "unknown", "value": None}
    else:
        out["margin_status"] = {"status": "unknown", "value": None}

    for key in ("lymphovascular_invasion", "perineural_invasion"):
        val = data.get(key)
        if val is True:
            out[key] = {"status": "present", "value": "present"}
        elif val is False:
            out[key] = {"status": "absent", "value": "absent"}
        else:
            out[key] = {"status": "unknown", "value": None}

    pos_status, involved, examined = _sum_tcga_nodes(data.get("regional_lymph_node"))
    if pos_status == "unknown":
        out["positive_lymph_nodes"] = {"status": "unknown", "value": None}
        out["examined_lymph_nodes"] = {"status": "unknown", "value": None}
    else:
        out["positive_lymph_nodes"] = {"status": pos_status, "value": involved}
        out["examined_lymph_nodes"] = {"status": "present", "value": examined}

    stage = data.get("pathologic_stage_group") or data.get("stage_group") or data.get("overall_stage")
    out["pathologic_stage"] = (
        {"status": "present", "value": str(stage).strip().upper()}
        if stage and str(stage).strip()
        else {"status": "unknown", "value": None}
    )

    return out


def load_tcga242_cases(
    tcga_zip_path: Path,
    *,
    split_json_path: Path | None = None,
    split: str = "final",
) -> list[dict[str, Any]]:
    """Load TCGA-242 reports + gold annotations read-only from ``tcga242.zip``."""
    if not tcga_zip_path.exists():
        raise FileNotFoundError(f"TCGA-242 archive not found: {tcga_zip_path}")

    allowed_ids: set[str] | None = None
    if split_json_path is not None:
        split_obj = json.loads(split_json_path.read_text(encoding="utf-8"))
        key = f"{split}_report_ids"
        if key not in split_obj:
            raise ValueError(f"Split key '{key}' not found in {split_json_path}")
        allowed_ids = set(split_obj[key])

    reports_by_name: dict[str, tuple[str, str]] = {}
    gold_by_name: dict[str, dict[str, Any]] = {}

    with zipfile.ZipFile(tcga_zip_path) as zf:
        for name in zf.namelist():
            if name.startswith("tcga/reports/") and name.endswith(".txt"):
                raw = zf.read(name).decode("utf-8", errors="replace")
                body, src_fn = _strip_benchmark_prefix(raw)
                fname = Path(name).name
                pid = _patient_id_from_filename(src_fn or fname)
                reports_by_name[fname] = (body, pid)
            elif "/annotations/gold/" in name and name.endswith(".json"):
                payload = json.loads(zf.read(name))
                fname = (payload.get("_meta") or {}).get("filename")
                if fname:
                    gold_by_name[fname] = payload

    cases: list[dict[str, Any]] = []
    for fname in sorted(gold_by_name.keys()):
        if allowed_ids is not None and fname not in allowed_ids:
            continue
        if fname not in reports_by_name:
            continue
        gold = map_tcga242_gold_to_shared(gold_by_name[fname])
        if gold is None:
            continue
        text, pid = reports_by_name[fname]
        cases.append(
            {
                "report_id": fname,
                "patient_id": pid,
                "text": text,
                "gold": gold,
            }
        )
    return cases


def select_stratified_tcga_cases(
    cases: list[dict[str, Any]],
    n: int,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select ``n`` deterministic stratified cases balancing histology & grade coverage."""
    if n >= len(cases):
        return list(cases)
    rng = random.Random(seed)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cases:
        hist = canonicalize_shared_value("tumor_type", c["gold"]["tumor_type"]["value"]) or "other"
        buckets[hist].append(c)
    for items in buckets.values():
        rng.shuffle(items)

    selected: list[dict[str, Any]] = []
    keys = sorted(buckets.keys())
    idx = 0
    while len(selected) < n and any(buckets.values()):
        k = keys[idx % len(keys)]
        if buckets[k]:
            selected.append(buckets[k].pop(0))
        idx += 1
    return selected


def _parse_size_to_mm(val: Any, unit: str | None = None) -> float | None:
    """Parse a tumor size value into millimeters."""
    if val is None:
        return None
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        f = float(val)
        if unit and unit.strip().lower() == "cm":
            return round(f * 10.0, 2)
        return round(f, 2)
    s = str(val).strip()
    if not s:
        return None
    m = _SIZE_UNIT_RE.search(s)
    if m:
        num = float(m.group(1))
        u = m.group(2).lower()
        return round(num * 10.0, 2) if u == "cm" else round(num, 2)
    try:
        num = float(s)
        if unit and unit.strip().lower() == "cm":
            return round(num * 10.0, 2)
        return round(num, 2)
    except ValueError:
        return None


def _norm_status(status: Any) -> str:
    s = str(status or "unknown").strip().lower()
    if s in {"present", "explicit", "positive", "involved"}:
        return "present"
    if s in {"absent", "negative", "uninvolved"}:
        return "absent"
    return "unknown"


def canonicalize_shared_value(field: str, val: Any, *, unit: str | None = None) -> Any:
    """Neutral canonicalizer applied identically to both systems and to gold."""
    if val is None:
        return None
    if field == "tumor_size":
        return _parse_size_to_mm(val, unit=unit)
    if field in ("positive_lymph_nodes", "examined_lymph_nodes"):
        try:
            return int(round(float(str(val).strip())))
        except (ValueError, TypeError):
            return None

    s = " ".join(str(val).strip().lower().split())
    if not s or s in {"null", "none", "unknown", "not reported", "not stated", "n/a", "na"}:
        return None

    if field == "histologic_grade":
        if "well" in s or "low" in s:
            return "G1"
        if "moderately" in s or "intermediate" in s:
            return "G2"
        if "poorly" in s or "high" in s or "undifferentiated" in s:
            return "G3"
        m = _GRADE_NUM_RE.search(s)
        if m:
            return f"G{m.group(1)}"
        roman_map = {"iv": "G4", "iii": "G3", "ii": "G2", "i": "G1"}
        for tok, g in roman_map.items():
            if re.search(rf"\b(?:grade\s*)?{tok}\b", s):
                return g
        return s.upper()

    if field == "margin_status":
        if s in {"positive", "involved", "present", "r1", "r2"}:
            return "positive"
        if s in {"negative", "uninvolved", "absent", "free", "clear", "r0"}:
            return "negative"
        if s in {"close"}:
            return "close"
        if s in {"indeterminate", "rx", "cannot be assessed"}:
            return "indeterminate"
        return s

    if field in ("lymphovascular_invasion", "perineural_invasion"):
        if s in {"present", "positive", "identified", "yes", "l1", "v1", "pn1"}:
            return "present"
        if s in {"absent", "negative", "not identified", "no", "l0", "v0", "pn0"}:
            return "absent"
        if s in {"indeterminate", "cannot be determined"}:
            return "indeterminate"
        return s

    if field == "pathologic_stage":
        norm = normalize_string_value(s, field_name="pathologic_stage")
        return norm.upper() if norm else None

    if field == "tumor_type":
        for k, canon in _HISTOLOGY_SYNONYMS.items():
            if k in s:
                return canon
        return s

    return s


def shared_values_match(field: str, gold_val: Any, pred_val: Any, *, size_tol_mm: float = 1.5) -> bool:
    """Compare a gold and predicted value using the neutral canonicalizer."""
    cg = canonicalize_shared_value(field, gold_val)
    cp = canonicalize_shared_value(field, pred_val)
    if cg is None and cp is None:
        return True
    if cg is None or cp is None:
        return False
    if field == "tumor_size":
        return abs(float(cg) - float(cp)) <= size_tol_mm
    if field in ("positive_lymph_nodes", "examined_lymph_nodes"):
        return int(cg) == int(cp)
    if field == "tumor_type":
        # Allow exact canonical match or clean token containment (e.g. "ductal carcinoma" vs "invasive ductal carcinoma")
        return cg == cp or (len(cg) >= 6 and (cg in cp or cp in cg))
    if field == "pathologic_stage":
        # Match either exact normalized stage or an explicit Roman stage-group token (e.g., IIA in "pT2 pN1 (Stage IIA)")
        if cg == cp:
            return True
        if len(cg) >= 2 and (re.search(rf"(?:\b|STAGE){re.escape(cg)}\b", cp) or re.search(rf"(?:\b|STAGE){re.escape(cp)}\b", cg)):
            return True
        return False
    return cg == cp


def _infer_status_from_ie(field: str, val: Any) -> str:
    """Map a ``pathology_ie`` field value onto the 3-class status taxonomy."""
    c = canonicalize_shared_value(field, val)
    if c is None or c == "indeterminate":
        return "unknown"
    if field == "margin_status":
        return "absent" if c == "negative" else "present"
    if field in ("lymphovascular_invasion", "perineural_invasion"):
        return "absent" if c == "absent" else "present"
    if field == "positive_lymph_nodes":
        return "absent" if int(c) == 0 else "present"
    return "present"


def convert_pathology_ie_result(ie_result: dict[str, Any]) -> dict[str, Any]:
    """Convert a ``pathology_ie`` pipeline/v3 output dict into the 9-field shared format."""
    fields_raw = ie_result.get("fields") or {}
    val_raw = ie_result.get("validation") or {}
    converted: dict[str, dict[str, Any]] = {}

    for f in SHARED_TCGA_FIELDS:
        entry = fields_raw.get(f) or {}
        val = entry.get("value")
        unit = entry.get("unit") if f == "tumor_size" else None
        ev = entry.get("evidence")
        # pathology_ie stores tumor_size normalized in mm in value (or unit="cm" before normalization)
        if f == "tumor_size" and val is not None and unit == "cm":
            # schema.py normalizes value to mm while keeping unit="mm"; guard if raw cm passed
            val = _parse_size_to_mm(val, unit="cm")
        canon_val = canonicalize_shared_value(f, val)
        status = _infer_status_from_ie(f, canon_val)
        vinfo = val_raw.get(f) or {}
        converted[f] = {
            "status": status,
            "value": canon_val,
            "evidence": ev,
            "verified": bool(vinfo.get("verified", False)),
        }

    parse_valid = ie_result.get("status") == "ok"
    return {"parse_valid": parse_valid, "fields": converted}


def parse_pathology_text_prediction(raw_output: Any) -> dict[str, Any]:
    """Parse a ``pathology_text`` prediction (compact line format OR JSON) into the 9-field format."""
    if raw_output is None:
        return {"parse_valid": False, "fields": _empty_shared_fields()}

    parsed_obj: dict[str, dict[str, Any]] | None = None

    if isinstance(raw_output, dict):
        parsed_obj = raw_output
    else:
        text = str(raw_output).strip()
        if not text:
            return {"parse_valid": False, "fields": _empty_shared_fields()}
        # 1. Try JSON first
        if text.startswith("{"):
            try:
                obj = json.loads(text)
                if isinstance(obj, dict):
                    parsed_obj = obj
            except json.JSONDecodeError:
                parsed_obj = None
        # 2. Fallback to compact line format ("field: status=value | \"quote\"")
        if parsed_obj is None:
            compact_fields: dict[str, dict[str, Any]] = {}
            for line in text.splitlines():
                m = _COMPACT_LINE_RE.match(line)
                if not m:
                    continue
                fname = m.group("field").strip()
                status = m.group("status").strip().lower()
                val = m.group("value").strip() if m.group("value") else None
                quote = m.group("quote").strip() if m.group("quote") else None
                compact_fields[fname] = {"status": status, "value": val, "evidence": quote}
            if compact_fields:
                parsed_obj = compact_fields

    if not parsed_obj:
        return {"parse_valid": False, "fields": _empty_shared_fields()}

    converted: dict[str, dict[str, Any]] = {}
    for tcga_f, ie_f in TCGA_TO_IE_FIELD.items():
        entry = parsed_obj.get(tcga_f)
        if not isinstance(entry, dict):
            converted[ie_f] = {"status": "unknown", "value": None, "evidence": None, "verified": False}
            continue
        raw_status = _norm_status(entry.get("status"))
        raw_val = entry.get("value")
        raw_unit = entry.get("unit")
        ev = entry.get("evidence") or entry.get("quote")

        # In pathology_text, `margins: absent` has value=None; map absent -> negative/absent/0
        if raw_status == "absent" and raw_val is None:
            if ie_f == "margin_status":
                raw_val = "negative"
            elif ie_f in ("lymphovascular_invasion", "perineural_invasion"):
                raw_val = "absent"
            elif ie_f == "positive_lymph_nodes":
                raw_val = 0
        elif raw_status == "present" and raw_val is None:
            if ie_f == "margin_status":
                raw_val = "positive"
            elif ie_f in ("lymphovascular_invasion", "perineural_invasion"):
                raw_val = "present"

        # pathology_text stores bare numeric tumor_size in cm unless unit is explicitly "mm"
        unit_hint = raw_unit
        if ie_f == "tumor_size" and unit_hint is None and isinstance(raw_val, (int, float)):
            unit_hint = "cm"

        canon_val = None if raw_status == "unknown" else canonicalize_shared_value(ie_f, raw_val, unit=unit_hint)
        converted[ie_f] = {
            "status": raw_status,
            "value": canon_val,
            "evidence": str(ev).strip() if ev else None,
            "verified": False,
        }

    return {"parse_valid": True, "fields": converted}


def _empty_shared_fields() -> dict[str, dict[str, Any]]:
    return {f: {"status": "unknown", "value": None, "evidence": None, "verified": False} for f in SHARED_TCGA_FIELDS}


def _quote_grounded_in_text(text: str, evidence: str | None) -> bool:
    if not evidence or not str(evidence).strip():
        return False
    norm_text = " ".join(text.lower().split())
    norm_ev = " ".join(str(evidence).lower().split())
    return len(norm_ev) >= 3 and norm_ev in norm_text


def _status_prf(cm: dict[str, Counter[str]]) -> dict[str, float]:
    recalls: list[float] = []
    f1s: list[float] = []
    for cls in STATUS_CLASSES:
        tp = cm[cls][cls]
        fp = sum(cm[g][cls] for g in STATUS_CLASSES if g != cls)
        fn = sum(cm[cls][p] for p in STATUS_CLASSES if p != cls)
        support = tp + fn
        if support == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / support
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        recalls.append(rec)
        f1s.append(f1)
    return {
        "status_balanced_accuracy": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "status_macro_f1": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
    }


def score_shared_predictions(
    cases: list[dict[str, Any]],
    preds_by_report_id: dict[str, dict[str, Any]],
    *,
    system_name: str,
    latency_s_per_doc: float | None = None,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Score one system on ``cases`` across all 9 shared fields.

    Returns aggregate metrics only (zero raw text or evidence quotes).
    """
    status_cm: dict[str, Counter[str]] = {g: Counter() for g in STATUS_CLASSES}
    per_field: dict[str, dict[str, int]] = {
        f: {
            "total": 0,
            "match": 0,
            "gold_known": 0,
            "known_match": 0,
            "pred_non_null": 0,
            "grounded": 0,
            "verified_tp": 0,
            "absent_gold": 0,
            "false_positive_on_absent": 0,
            "negation_gold": 0,
            "negation_correct": 0,
        }
        for f in SHARED_TCGA_FIELDS
    }

    per_doc_records: list[dict[str, Any]] = []
    parse_valid_docs = 0

    for case in cases:
        rid = case["report_id"]
        pid = case["patient_id"]
        text = case["text"]
        gold = case["gold"]
        pred_pack = preds_by_report_id.get(rid) or {"parse_valid": False, "fields": _empty_shared_fields()}
        if pred_pack.get("parse_valid"):
            parse_valid_docs += 1
        pfields = pred_pack.get("fields") or _empty_shared_fields()

        doc_matches = 0
        doc_known_total = 0
        doc_known_match = 0
        doc_field_correct: dict[str, int] = {}

        for f in SHARED_TCGA_FIELDS:
            g_entry = gold[f]
            p_entry = pfields.get(f) or {"status": "unknown", "value": None, "evidence": None}
            g_status = _norm_status(g_entry["status"])
            p_status = _norm_status(p_entry["status"])
            status_cm[g_status][p_status] += 1

            g_val = g_entry["value"]
            p_val = p_entry["value"]
            is_match = shared_values_match(f, g_val, p_val)
            grounded = _quote_grounded_in_text(text, p_entry.get("evidence"))

            pf = per_field[f]
            pf["total"] += 1
            if is_match:
                pf["match"] += 1
                doc_matches += 1
            doc_field_correct[f] = 1 if is_match else 0

            if g_status != "unknown":
                pf["gold_known"] += 1
                doc_known_total += 1
                if is_match:
                    pf["known_match"] += 1
                    doc_known_match += 1
            else:
                pf["absent_gold"] += 1
                if p_status != "unknown" or p_val is not None:
                    pf["false_positive_on_absent"] += 1

            if g_status == "absent":
                pf["negation_gold"] += 1
                if p_status == "absent" or is_match:
                    pf["negation_correct"] += 1

            if p_status != "unknown" or p_val is not None:
                pf["pred_non_null"] += 1
                if grounded:
                    pf["grounded"] += 1
                    if g_status != "unknown" and is_match:
                        pf["verified_tp"] += 1

        per_doc_records.append(
            {
                "report_id": rid,
                "patient_id": pid,
                "accuracy": doc_matches / len(SHARED_TCGA_FIELDS),
                "known_accuracy": (doc_known_match / doc_known_total) if doc_known_total else 1.0,
                "field_correct": doc_field_correct,
            }
        )

    total_fields = sum(pf["total"] for pf in per_field.values())
    total_match = sum(pf["match"] for pf in per_field.values())
    total_known = sum(pf["gold_known"] for pf in per_field.values())
    total_known_match = sum(pf["known_match"] for pf in per_field.values())
    total_pred_nn = sum(pf["pred_non_null"] for pf in per_field.values())
    total_grounded = sum(pf["grounded"] for pf in per_field.values())
    total_verified_tp = sum(pf["verified_tp"] for pf in per_field.values())
    total_absent_gold = sum(pf["absent_gold"] for pf in per_field.values())
    total_fp_absent = sum(pf["false_positive_on_absent"] for pf in per_field.values())
    total_neg_gold = sum(pf["negation_gold"] for pf in per_field.values())
    total_neg_ok = sum(pf["negation_correct"] for pf in per_field.values())

    num_known = sum(per_field[f]["gold_known"] for f in NUMERIC_SHARED_FIELDS)
    num_match = sum(per_field[f]["known_match"] for f in NUMERIC_SHARED_FIELDS)
    cat_known = sum(per_field[f]["gold_known"] for f in CATEGORICAL_SHARED_FIELDS)
    cat_match = sum(per_field[f]["known_match"] for f in CATEGORICAL_SHARED_FIELDS)

    verified_p = total_verified_tp / total_pred_nn if total_pred_nn else 0.0
    verified_r = total_verified_tp / total_known if total_known else 0.0
    verified_f1 = (2 * verified_p * verified_r / (verified_p + verified_r)) if (verified_p + verified_r) > 0 else 0.0

    # Document-cluster bootstrap 95% CI for overall accuracy
    rng = random.Random(seed)
    by_patient: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in per_doc_records:
        by_patient[rec["patient_id"]].append(rec)
    pids = sorted(by_patient.keys())
    boot_accs: list[float] = []
    if pids:
        for _ in range(n_boot):
            sampled = []
            for pid in rng.choices(pids, k=len(pids)):
                sampled.extend(by_patient[pid])
            boot_accs.append(sum(r["accuracy"] for r in sampled) / len(sampled))
        boot_accs.sort()
        ci_low = round(boot_accs[int(0.025 * len(boot_accs))], 4)
        ci_high = round(boot_accs[int(0.975 * len(boot_accs))], 4)
    else:
        ci_low, ci_high = 0.0, 0.0

    status_metrics = _status_prf(status_cm)

    return {
        "system": system_name,
        "n_docs": len(cases),
        "n_fields_scored": total_fields,
        "overall_accuracy": round(total_match / max(total_fields, 1), 4),
        "overall_accuracy_ci95": [ci_low, ci_high],
        "known_value_accuracy": round(total_known_match / max(total_known, 1), 4),
        "numeric_known_accuracy": round(num_match / max(num_known, 1), 4),
        "categorical_known_accuracy": round(cat_match / max(cat_known, 1), 4),
        "status_balanced_accuracy": status_metrics["status_balanced_accuracy"],
        "status_macro_f1": status_metrics["status_macro_f1"],
        "verified_precision": round(verified_p, 4),
        "verified_recall": round(verified_r, 4),
        "verified_f1": round(verified_f1, 4),
        "evidence_grounding_rate": round(total_grounded / max(total_pred_nn, 1), 4),
        "hallucination_rate_on_absent": round(total_fp_absent / max(total_absent_gold, 1), 4),
        "missing_abstention_accuracy": round(1.0 - (total_fp_absent / max(total_absent_gold, 1)), 4),
        "negation_accuracy": round(total_neg_ok / max(total_neg_gold, 1), 4),
        "parse_valid_rate": round(parse_valid_docs / max(len(cases), 1), 4),
        "latency_s_per_doc": round(latency_s_per_doc, 2) if latency_s_per_doc is not None else None,
        "per_field": {
            f: {
                "overall_acc": round(pf["match"] / max(pf["total"], 1), 4),
                "known_acc": round(pf["known_match"] / max(pf["gold_known"], 1), 4) if pf["gold_known"] else None,
                "gold_known": pf["gold_known"],
                "grounding_rate": round(pf["grounded"] / max(pf["pred_non_null"], 1), 4) if pf["pred_non_null"] else None,
            }
            for f, pf in per_field.items()
        },
        "per_doc_records": per_doc_records,
    }


def paired_comparison_stats(
    score_a: dict[str, Any],
    score_b: dict[str, Any],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired statistical tests (A minus B) on the exact same documents."""
    recs_a = {r["report_id"]: r for r in score_a["per_doc_records"]}
    recs_b = {r["report_id"]: r for r in score_b["per_doc_records"]}
    shared_ids = sorted(set(recs_a.keys()) & set(recs_b.keys()))

    doc_accs_a = np.array([recs_a[rid]["accuracy"] for rid in shared_ids], dtype=float)
    doc_accs_b = np.array([recs_b[rid]["accuracy"] for rid in shared_ids], dtype=float)
    diffs = doc_accs_a - doc_accs_b

    # Document-level paired Wilcoxon signed-rank
    if np.allclose(diffs, 0.0):
        w_stat, w_p = 0.0, 1.0
    else:
        w_res = wilcoxon(doc_accs_a, doc_accs_b, zero_method="wilcox")
        w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)

    # Pooled field-level McNemar exact binomial test
    a_only = 0
    b_only = 0
    for rid in shared_ids:
        fa = recs_a[rid]["field_correct"]
        fb = recs_b[rid]["field_correct"]
        for f in SHARED_TCGA_FIELDS:
            ca, cb = fa[f], fb[f]
            if ca == 1 and cb == 0:
                a_only += 1
            elif ca == 0 and cb == 1:
                b_only += 1
    discordant = a_only + b_only
    mcnemar_p = float(binomtest(min(a_only, b_only), discordant, 0.5).pvalue) if discordant > 0 else 1.0

    # Document-level bootstrap 95% CI for accuracy delta (A - B)
    rng = random.Random(seed)
    boot_deltas = []
    n = len(shared_ids)
    if n > 0:
        for _ in range(n_boot):
            idxs = [rng.randrange(n) for _ in range(n)]
            boot_deltas.append(float(np.mean(diffs[idxs])))
        boot_deltas.sort()
        d_low = round(boot_deltas[int(0.025 * len(boot_deltas))], 4)
        d_high = round(boot_deltas[int(0.975 * len(boot_deltas))], 4)
    else:
        d_low, d_high = 0.0, 0.0

    return {
        "system_a": score_a["system"],
        "system_b": score_b["system"],
        "n_docs": n,
        "acc_delta_a_minus_b": round(float(np.mean(diffs)) if n else 0.0, 4),
        "acc_delta_ci95": [d_low, d_high],
        "wilcoxon_doc_stat": round(w_stat, 4),
        "wilcoxon_doc_p": round(w_p, 6),
        "mcnemar_a_only": a_only,
        "mcnemar_b_only": b_only,
        "mcnemar_p": round(mcnemar_p, 6),
    }

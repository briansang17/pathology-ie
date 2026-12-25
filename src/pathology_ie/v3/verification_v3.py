"""v3 Verification: builds on v2 (`snap-to-exact-span`, `R/L/V/Pn`) and adds:
1. Close-margin contradiction guard (`margin_status='negative'` rejected if evidence explicitly calls margin 'close').
2. Universal AJCC nodal codes (`pN0`->negative, `pN1-3`->positive; `pNX` still rejected as negative).
3. Compact TNM stage token equivalence (`pT1aN0` matches `pT1a pN0`, while still strictly rejecting invented tokens like `MX`).
4. Deterministic grade canonicalization (`G3` + exact `"high-grade"` -> `"high"`; `G1` + `"low-grade"` -> `"low"`).
5. Deterministic missing-evidence grounder (recovers exact verified verbatim span when LLM returns valid value with `evidence=null`, e.g., coupled sibling spans or unambiguous keyword sentence).

Does NOT modify v1 (`verification.py`) or v2 (`v2/verification_v2.py`).
"""

from __future__ import annotations

import re
from typing import Any

from ..config import AppConfig
from ..ingestion import IngestedDocument
from ..review import split_report_passages
from ..schema import FIELD_NAMES
from ..v2.verification_v2 import _check_tnm_shorthand_polarity, verify_field_v2
from ..verification import (
    CLOSE_MARGIN_RE,
    UNASSESSED_NODES_RE,
    FieldValidationResult,
    ValidationIssue,
    verify_field,
)

# Auditable non-blocking info codes (trigger needs_review tier, NOT repair loops)
INFO_ISSUE_CODES: frozenset[str] = frozenset(
    {"snapped_from_fuzzy", "canonicalized_grade", "grounded_from_report"}
)

# Negated close margin ("not close")
NOT_CLOSE_RE = re.compile(r"\bnot\s+close\b", re.I)

# Universal AJCC nodal codes for lymph_node_status polarity
PN0_CODE_RE = re.compile(r"\b[yr]?pN0(?:\([^)]*\))?\b")
PN_POS_CODE_RE = re.compile(r"\b[yr]?pN[1-3][a-c]?\b")
PNX_CODE_RE = re.compile(r"\b[yr]?p?NX\b", re.I)

# Grade canonicalization cues
HIGH_GRADE_ONLY_RE = re.compile(r"\bhigh[\s-]*grade\b", re.I)
LOW_GRADE_ONLY_RE = re.compile(r"\blow[\s-]*grade\b", re.I)
EXPLICIT_G_NUM_RE = re.compile(
    r"\b(?:G[1-4]|grade\s*[1-4I]|nottingham|bloom|fuhrman|figo|well|moderately|poorly)\b",
    re.I,
)

# TNM stage token splitter (splits "pT1aN0" -> ["t1a", "n0"] and "pT1a pN0" -> ["t1a", "n0"])
TNM_ATOM_RE = re.compile(r"(?:[yr]?p)?(t[0-4x][a-d]?|n[0-3x][a-c]?|m[01x][a-c]?)", re.I)
STAGE_ROMAN_RE = re.compile(r"\bstage\s*(0|i{1,3}[a-c]?|iv[a-c]?)\b", re.I)

# Upgrade 2: Multi-station & English word-number lymph node verification
_WORD_TO_INT: dict[str, int] = {
    "zero": 0, "no": 0, "none": 0,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
    "thirty": 30, "forty": 40, "fifty": 50,
}
_MULTI_STATION_RATIO_RE = re.compile(r"\b(\d{1,3})\s*(?:/|of)\s*(\d{1,3})\b", re.I)
_WORD_OF_NUM_RE = re.compile(
    r"\b(" + "|".join(_WORD_TO_INT.keys()) + r")\s+(?:of\s+)?(\d{1,3}|" + "|".join(_WORD_TO_INT.keys()) + r")\s+"
    r"(?:(?:regional|axillary|pelvic|sentinel|cervical|pericolic|mesenteric|paratracheal|hilar)\s+)*lymph\s+nodes?\b",
    re.I,
)
_NEG_NODES_OF_N_RE = re.compile(
    r"\b(?:no\s+(?:metastatic|tumor|carcinoma|evidence)|negative\s+for\s+metastat\w+|benign)\b.{0,50}?\b(\d{1,3}|"
    + "|".join(_WORD_TO_INT.keys())
    + r")\s+(?:(?:regional|axillary|pelvic|sentinel|cervical)\s+)*lymph\s+nodes?\b",
    re.I,
)

# Upgrade 3: Gross specimen dimension vs. tumor size guard
_SPECIMEN_ONLY_RE = re.compile(
    r"\b(?:specimen|mastectomy|lumpectomy|lobectomy|pneumonectomy|colectomy|nephrectomy|"
    r"hysterectomy|prostatectomy|resection|excision|biopsy|segment|uterus|kidney|colon|lung|"
    r"breast|thyroid|ovary|tissue\s+fragment)\b",
    re.I,
)
_TUMOR_SIZE_CUE_RE = re.compile(
    r"\b(?:tumor|tumour|mass|lesion|nodule|carcinoma|neoplasm|invasive|in\s+situ|focus|foci|"
    r"cancer|melanoma|sarcoma|glioma|greatest\s+dimension|size\s+of\s+tumor|tumor\s+size)\b",
    re.I,
)

# Upgrade 4: Extended surgical-pathology negative phrasing & unassessed/template stage guard
_SURGICAL_NEG_RE = re.compile(
    r"\b(?:free\s+of|uninvolved|does\s+not\s+involve|without\s+involvement|"
    r"no\s+(?:evidence\s+of|tumor\s+at|carcinoma\s+at|residual)|not\s+identified|negative\s+for)\b",
    re.I,
)
_SURGICAL_POS_RE = re.compile(
    r"\b(?:involved\s+by|positive\s+for|present\s+at|carcinoma\s+at\s+(?:the\s+)?(?:inked|resection|surgical)|"
    r"R[12]|L1|V1|Pn1)\b",
    re.I,
)
_UNASSESSED_STAGE_RE = re.compile(
    r"\b(?:not\s+applicable|cannot\s+be\s+(?:assessed|determined)|pTX\s*pNX|stage\s*:\s*$)\b",
    re.I,
)


def _word_or_int(tok: str) -> int | None:
    t = tok.strip().lower()
    if t.isdigit():
        return int(t)
    return _WORD_TO_INT.get(t)


def _check_multistation_or_word_nodes(field_name: str, value: Any, evidence: str) -> bool:
    """Verify lymph node counts from multi-station sums (0/2 + 1/12 -> 1, 14) or word numbers."""
    if not isinstance(value, int) or not evidence:
        return False
    # 1. Multi-station ratio sums (e.g. "0/2 sentinel; 1/12 axillary" -> pos=1, exam=14)
    ratios = [(int(m.group(1)), int(m.group(2))) for m in _MULTI_STATION_RATIO_RE.finditer(evidence)]
    if len(ratios) >= 2:
        if field_name == "positive_lymph_nodes" and value == sum(a for a, _ in ratios):
            return True
        if field_name == "examined_lymph_nodes" and value == sum(b for _, b in ratios):
            return True
    # 2. English word-number ratios ("zero of fourteen lymph nodes")
    for m in _WORD_OF_NUM_RE.finditer(evidence):
        a = _word_or_int(m.group(1))
        b = _word_or_int(m.group(2))
        if a is not None and b is not None and a <= b:
            if field_name == "positive_lymph_nodes" and value == a:
                return True
            if field_name == "examined_lymph_nodes" and value == b:
                return True
    # 3. Negative narrative ("no metastatic carcinoma in fourteen lymph nodes")
    for m in _NEG_NODES_OF_N_RE.finditer(evidence):
        b = _word_or_int(m.group(1))
        if b is not None and b > 0:
            if field_name == "positive_lymph_nodes" and value == 0:
                return True
            if field_name == "examined_lymph_nodes" and value == b:
                return True
    return False


def _is_specimen_only_size_evidence(evidence: str) -> bool:
    """Return True if tumor_size evidence describes gross specimen size with no tumor/lesion cue."""
    if not evidence:
        return False
    return bool(_SPECIMEN_ONLY_RE.search(evidence)) and not bool(_TUMOR_SIZE_CUE_RE.search(evidence))


def _check_nodal_tnm_polarity(value: str | None, evidence: str) -> bool:
    """Return True if evidence contains unambiguous AJCC pN0/pN1-3 or explicit A/B nodal ratio."""
    if not value or not evidence:
        return False
    if UNASSESSED_NODES_RE.search(evidence) or PNX_CODE_RE.search(evidence):
        return False
    ratios = [(int(m.group(1)), int(m.group(2))) for m in _MULTI_STATION_RATIO_RE.finditer(evidence)]
    valid_ratios = [(a, b) for a, b in ratios if b > 0 and a <= b]
    if valid_ratios:
        pos_sum = sum(a for a, _ in valid_ratios)
        if value == "positive" and pos_sum > 0:
            return True
        if value == "negative" and pos_sum == 0:
            return True
    if value == "negative":
        return bool(PN0_CODE_RE.search(evidence)) and not bool(PN_POS_CODE_RE.search(evidence))
    if value == "positive":
        return bool(PN_POS_CODE_RE.search(evidence))
    return False


def _check_compact_tnm_stage_match(value: str | None, evidence: str) -> bool:
    """Allow compact TNM spacing differences (e.g. `pT1aN0` vs `pT1a pN0`) while rejecting invented tokens."""
    if not value or not evidence:
        return False
    val_low = value.lower()
    ev_low = evidence.lower()
    val_atoms = [m.group(1).lower() for m in TNM_ATOM_RE.finditer(val_low)]
    ev_atoms = {m.group(1).lower() for m in TNM_ATOM_RE.finditer(ev_low)}
    val_romans = [m.group(1).lower() for m in STAGE_ROMAN_RE.finditer(val_low)]
    ev_romans = {m.group(1).lower() for m in STAGE_ROMAN_RE.finditer(ev_low)}

    if not val_atoms and not val_romans:
        return False
    # Reject purely clinical cT/cN without pathologic prefix in evidence
    if re.search(r"\bc[tnm][0-4]", ev_low) and not re.search(r"\b(?:[yr]?p[tnm]|pathologic)", ev_low):
        return False
    if any(a not in ev_atoms for a in val_atoms):
        return False
    if any(r not in ev_romans for r in val_romans):
        return False
    return True


def _apply_v3_single_checks(
    field_name: str,
    raw_entry: Any,
    doc: IngestedDocument,
    config: AppConfig,
    *,
    snap_threshold: float = 94.0,
    enable_grade_canonicalization: bool = True,
) -> FieldValidationResult:
    """Run v2 verification + v3 close-margin, pN0/pN1, compact TNM, and grade canonicalization."""
    res = verify_field_v2(field_name, raw_entry, doc, config, snap_threshold=snap_threshold)

    # 1. Close-margin contradiction guard: "close but uninvolved" MUST be "close", NOT "negative"
    if (
        field_name == "margin_status"
        and res.value == "negative"
        and res.evidence
        and CLOSE_MARGIN_RE.search(res.evidence)
        and not NOT_CLOSE_RE.search(res.evidence)
    ):
        res.verified = False
        res.issues = [
            ValidationIssue(
                field="margin_status",
                code="close_margin_labeled_negative",
                message=(
                    "Evidence explicitly calls the margin 'close'; per annotation rules, "
                    "margin_status must be 'close' (even if also described as uninvolved)."
                ),
                source="support",
            )
        ]
        return res

    # 2. Universal AJCC pN0 / pN1-3 polarity support for lymph_node_status
    if (
        field_name == "lymph_node_status"
        and res.match_status == "exact"
        and not res.verified
        and res.issues
        and all(i.code == "negation_mismatch" for i in res.issues)
        and _check_nodal_tnm_polarity(res.value, res.evidence or "")
    ):
        res.issues = []
        res.verified = True
        return res

    # 3. Compact TNM stage equivalence ("pT1aN0" matches "pT1a pN0", strictly rejects invented tokens)
    if (
        field_name == "pathologic_stage"
        and res.match_status == "exact"
        and not res.verified
        and res.issues
        and all(i.code == "stage_mismatch" for i in res.issues)
        and _check_compact_tnm_stage_match(res.value, res.evidence or "")
    ):
        res.issues = []
        res.verified = True
        return res

    # 3b. Unassessed / template-only stage guard (prevents absent-gold hallucinations)
    if (
        field_name == "pathologic_stage"
        and res.value is not None
        and res.evidence
        and _UNASSESSED_STAGE_RE.search(res.evidence)
    ):
        res.verified = False
        res.issues = [
            ValidationIssue(
                field="pathologic_stage",
                code="stage_unassessed_or_template",
                message="Evidence indicates pathologic stage is unassessed/not applicable; return null.",
                source="support",
            )
        ]
        return res

    # 3c. Gross specimen-dimension guard for tumor_size
    if (
        field_name == "tumor_size"
        and res.value is not None
        and res.evidence
        and _is_specimen_only_size_evidence(res.evidence)
    ):
        res.verified = False
        res.issues = [
            ValidationIssue(
                field="tumor_size",
                code="specimen_size_not_tumor_size",
                message=(
                    "Evidence appears to describe gross specimen dimensions rather than the tumor/mass/lesion size; "
                    "extract the tumor dimension or return null if unstated."
                ),
                source="support",
            )
        ]
        return res

    # 3d. Multi-station sums & English word-number verification for lymph node counts
    if (
        field_name in {"positive_lymph_nodes", "examined_lymph_nodes"}
        and res.match_status == "exact"
        and not res.verified
        and res.issues
        and all(
            i.code in {"number_unit_mismatch", "count_mismatch", "node_ratio_mismatch", "value_not_in_evidence"}
            for i in res.issues
        )
        and _check_multistation_or_word_nodes(field_name, res.value, res.evidence or "")
    ):
        res.issues = []
        res.verified = True
        return res

    # 3e. Extended surgical-pathology negative phrasing for margins/LVI/PNI
    if (
        field_name in {"margin_status", "lymphovascular_invasion", "perineural_invasion"}
        and res.match_status == "exact"
        and not res.verified
        and res.value in {"negative", "absent"}
        and res.evidence
        and res.issues
        and all(i.code == "negation_mismatch" for i in res.issues)
        and _SURGICAL_NEG_RE.search(res.evidence)
        and not _SURGICAL_POS_RE.search(res.evidence)
    ):
        res.issues = []
        res.verified = True
        return res

    # 4. Deterministic grade canonicalization ("G3" + exact "high-grade" -> "high"; "G1" + "low-grade" -> "low")
    if (
        enable_grade_canonicalization
        and field_name == "histologic_grade"
        and res.match_status == "exact"
        and not res.verified
        and res.evidence
        and any(i.code == "grade_mismatch" for i in res.issues)
        and not EXPLICIT_G_NUM_RE.search(res.evidence)
    ):
        target_grade: str | None = None
        if res.value in {"G3", "G4"} and HIGH_GRADE_ONLY_RE.search(res.evidence) and not LOW_GRADE_ONLY_RE.search(res.evidence):
            target_grade = "high"
        elif res.value in {"G1"} and LOW_GRADE_ONLY_RE.search(res.evidence) and not HIGH_GRADE_ONLY_RE.search(res.evidence):
            target_grade = "low"
        if target_grade is not None:
            recheck = verify_field(
                "histologic_grade",
                {"value": target_grade, "evidence": res.evidence},
                doc,
                config,
            )
            if recheck.verified:
                recheck.issues = [
                    ValidationIssue(
                        field="histologic_grade",
                        code="canonicalized_grade",
                        message=(
                            f"Deterministically canonicalized histologic_grade '{res.value}' -> '{target_grade}' "
                            "to match verbatim evidence."
                        ),
                        source="support",
                    )
                ]
                recheck.verified = True
                return recheck

    return res


def _try_ground_missing_evidence(
    field_name: str,
    raw_entry: Any,
    doc: IngestedDocument,
    config: AppConfig,
    candidate_spans: list[str],
    *,
    snap_threshold: float,
    enable_grade_canonicalization: bool,
) -> FieldValidationResult | None:
    """Attempt deterministic exact-span grounding when LLM extracted a valid value with evidence=null."""
    if not isinstance(raw_entry, dict) or raw_entry.get("value") is None:
        return None
    for span in candidate_spans:
        span_clean = span.strip()
        if len(span_clean) < config.verification.min_evidence_chars:
            continue
        trial = dict(raw_entry)
        trial["evidence"] = span_clean
        recheck = _apply_v3_single_checks(
            field_name,
            trial,
            doc,
            config,
            snap_threshold=snap_threshold,
            enable_grade_canonicalization=enable_grade_canonicalization,
        )
        hard_issues = [i for i in recheck.issues if i.code not in INFO_ISSUE_CODES]
        if recheck.verified and not hard_issues and recheck.match_status == "exact":
            recheck.issues = list(recheck.issues) + [
                ValidationIssue(
                    field=field_name,
                    code="grounded_from_report",
                    message=(
                        f"Missing evidence for {field_name}={recheck.value!r} deterministically grounded "
                        "to an exact verified verbatim report passage."
                    ),
                    source="evidence",
                )
            ]
            recheck.verified = True
            return recheck
    return None


def validate_all_fields_v3(
    current_fields: dict[str, Any],
    doc: IngestedDocument,
    config: AppConfig,
    *,
    snap_threshold: float = 94.0,
    enable_grade_canonicalization: bool = True,
    enable_missing_evidence_grounding: bool = True,
) -> dict[str, FieldValidationResult]:
    """Run v3 validation across all 12 fields, including deterministic missing-evidence grounding."""
    results: dict[str, FieldValidationResult] = {
        name: _apply_v3_single_checks(
            name,
            current_fields.get(name, {"value": None, "evidence": None}),
            doc,
            config,
            snap_threshold=snap_threshold,
            enable_grade_canonicalization=enable_grade_canonicalization,
        )
        for name in FIELD_NAMES
    }

    if not enable_missing_evidence_grounding:
        return results

    # Pass 2: Deterministic missing-evidence grounding (0 LLM calls)
    # Only for fields where the model extracted a non-null value that ONLY failed `missing_evidence`.
    # Priority: (a) verified coupled sibling spans for lymph nodes, (b) keyword-matched report passages
    # ordered with Addendum/Amendment passages first so overrides take precedence.
    ln_group = ("lymph_node_status", "positive_lymph_nodes", "examined_lymph_nodes")
    passages = split_report_passages(doc.normalized_text)
    addendum_sections = {"ADDENDUM", "AMENDED", "CORRECTION"}
    addendum_cue_re = re.compile(
        r"\b(?:addendum|amend(?:ed|ment)|correction|corrigendum|supplemental|revised)\b",
        re.I,
    )
    addendum_passages = [
        p.text
        for p in passages
        if (p.section in addendum_sections) or bool(addendum_cue_re.search(p.text))
    ]
    addendum_set = set(addendum_passages)

    # Restrict grounding to structured/verifiable fields (categoricals + numerics + stage) so we never
    # loosely match arbitrary free-text strings.
    groundable_fields = {
        "tumor_size",
        "histologic_grade",
        "margin_status",
        "lymph_node_status",
        "positive_lymph_nodes",
        "examined_lymph_nodes",
        "lymphovascular_invasion",
        "perineural_invasion",
        "pathologic_stage",
    }

    for name in FIELD_NAMES:
        if name not in groundable_fields:
            continue
        res = results[name]
        if res.value is None or not res.issues:
            continue
        if not all(i.code == "missing_evidence" for i in res.issues):
            continue

        kw_compiled = [re.compile(pat, re.I) for pat in config.field_keywords.get(name, [])]
        kw_passages = [p.text for p in passages if any(rx.search(p.text) for rx in kw_compiled)]
        addendum_kw_passages = [p for p in addendum_passages if p in kw_passages]

        candidates: list[str] = []
        if addendum_kw_passages:
            # Addendum/amendment overrides earlier sections: never ground a superseded Final Diagnosis value!
            if name in ln_group:
                for sib in ln_group:
                    if (
                        sib != name
                        and results[sib].verified
                        and results[sib].evidence
                        and results[sib].evidence in addendum_set
                    ):
                        candidates.append(results[sib].evidence)
            pool = candidates + addendum_kw_passages
        else:
            if name in ln_group:
                for sib in ln_group:
                    if sib != name and results[sib].verified and results[sib].evidence:
                        candidates.append(results[sib].evidence)
            pool = candidates + kw_passages

        seen: set[str] = set()
        ordered: list[str] = []
        for span in pool:
            if span not in seen:
                seen.add(span)
                ordered.append(span)

        grounded = _try_ground_missing_evidence(
            name,
            current_fields.get(name),
            doc,
            config,
            ordered,
            snap_threshold=snap_threshold,
            enable_grade_canonicalization=enable_grade_canonicalization,
        )
        if grounded is not None:
            results[name] = grounded

    return results

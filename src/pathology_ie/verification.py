"""Deterministic evidence verification: exact vs. fuzzy matching and value-evidence support checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import ValidationError
from rapidfuzz import fuzz

from .config import AppConfig
from .ingestion import IngestedDocument, normalize_text
from .schema import FIELD_MODELS, FIELD_NAMES

MatchStatus = Literal["not_reported", "exact", "fuzzy", "unmatched", "invalid_schema"]

WORD_NUMBERS: dict[str, int] = {
    "zero": 0,
    "no": 0,
    "none": 0,
    "one": 1,
    "single": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
    "twenty": 20,
    "twenty-one": 21,
    "twenty-two": 22,
    "twenty-three": 23,
    "twenty-four": 24,
    "twenty-five": 25,
    "twenty-six": 26,
    "twenty-seven": 27,
    "twenty-eight": 28,
    "twenty-nine": 29,
    "thirty": 30,
}

# Negation & polarity patterns (adapted & hardened from pathology_text/src/verification/verifier.py)
NEGATED_POSITIVE_RE = re.compile(
    r"\b(?:"
    r"(?:not|no)\s+(?:be\s+)?(?:[\w-]+\s+){0,4}?(?:present|identified|seen|detected|noted|positive|involved|metastatic|metastasis|metastases|invasion)|"
    r"(?:negative|free|clear)\s+(?:for|of)\s+(?:[\w-]+\s+){0,5}?(?:present|identified|positive|involved|tumor|tumour|carcinoma|malignancy|metastatic|metastasis|metastases|invasion|lvi|pni)|"
    r"without\s+(?:[\w-]+\s+){0,4}?(?:evidence\s+of\s+)?(?:present|identified|positive|involved|tumor|tumour|carcinoma|metastatic|metastasis|metastases|invasion|lvi|pni)|"
    r"(?:0|zero)\s*(?:/|of|out\s+of)\s*\d+(?:\s+[\w-]+){0,8}?(?:positive|involved|metastatic|metastasis|metastases|carcinoma|tumor)"
    r")\b",
    re.I,
)

NEG_EVIDENCE_RE = re.compile(
    r"\b(?:negative|absent|not\s+identified|not\s+seen|not\s+present|not\s+detected|"
    r"not\s+involved|uninvolved|free\s+of|clear\s+of|clear\b(?!\s+cell\b)|no\s+(?:evidence\s+of|tumor|tumour|"
    r"carcinoma|malignancy|metasta\w*|lympho?[\s-]?vascular|angiolymphatic|vascular|lymphatic|"
    r"venous|perineural|neural|lvi|pni|margin\s+involvement|residual)|"
    r"without\s+(?:evidence\s+of|tumor|tumour|carcinoma|metasta\w*|invasion|involvement|lvi|pni)|"
    r"none(?:\s+identified|\s+seen)?|benign)\b",
    re.I,
)

POS_EVIDENCE_RE = re.compile(
    r"\b(?:present|identified|seen|detected|noted|positive|involved|involvement|"
    r"metastatic|metastasis|metastases|macrometastasis|micrometastasis|"
    r"extends?\s+to|reaches?|carcinoma\s+at|tumor\s+at|tumour\s+at|at\s+(?:the\s+)?ink(?:ed)?)\b",
    re.I,
)

INDET_EVIDENCE_RE = re.compile(
    r"\b(?:indeterminate|equivocal|suspicious|uncertain|ambiguous|possible|"
    r"cannot\s+be\s+(?:assessed|determined|evaluated|excluded)|not\s+assessable|"
    r"isolated\s+tumor\s+cells|pN0\(i\+\)|pNX)\b",
    re.I,
)

UNASSESSED_NODES_RE = re.compile(
    r"\b(?:no\s+(?:regional\s+)?lymph\s+nodes?\s+(?:submitted|received|sampled|found|identified|recovered)|"
    r"lymph\s+nodes?\s*[:\-]?\s*(?:not\s+(?:submitted|sampled|applicable|evaluated)|none\s+submitted|pNX)|"
    r"\bpNX\b)\b",
    re.I,
)

CLOSE_MARGIN_RE = re.compile(r"\bclose\b", re.I)

DIM_TUPLE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:x|×)\s*(\d+(?:\.\d+)?)(?:\s*(?:x|×)\s*(\d+(?:\.\d+)?))?\s*(cm|mm)\b",
    re.I,
)
SCALAR_SIZE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(cm|mm)\b", re.I)

NODE_RATIO_RE = re.compile(
    r"\b(\d+|zero|one|two|three|four|five|six|seven|eight|nine|ten)\s*"
    r"(?:/|of|out\s+of)\s*"
    r"(\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|"
    r"thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty)\b",
    re.I,
)

GLEASON_PATTERN_RE = re.compile(
    r"\bgleason(?:\s+score|\s+pattern|\s+sum)?\s*[:\-]?\s*(\d)\s*\+\s*(\d)(?:\s*=\s*(\d+))?",
    re.I,
)
GLEASON_SUM_RE = re.compile(r"\bgleason(?:\s+score|\s+sum)?\s*[:\-]?\s*(\d{1,2})\b", re.I)
GRADE_GROUP_RE = re.compile(r"\b(?:isup\s+)?grade\s+group\s*[:\-]?\s*([1-5]|i{1,3}|iv|v)\b", re.I)

ROMAN_TO_INT = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5}

CLINICAL_SYNONYMS: dict[str, set[str]] = {
    "idc": {"invasive", "infiltrating", "ductal", "carcinoma", "nst", "no", "special", "type"},
    "ilc": {"invasive", "infiltrating", "lobular", "carcinoma"},
    "dcis": {"ductal", "carcinoma", "in", "situ"},
    "nst": {"no", "special", "type", "ductal"},
    "scc": {"squamous", "cell", "carcinoma"},
    "rcc": {"renal", "cell", "carcinoma"},
    "hcc": {"hepatocellular", "carcinoma"},
    "nsclc": {"non-small", "cell", "lung", "carcinoma"},
}

STOPWORDS = frozenset(
    {
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or",
        "by", "is", "are", "was", "were", "type", "site", "tumor", "tumour", "primary",
    }
)


@dataclass(frozen=True)
class ValidationIssue:
    """Single deterministic validation or review issue."""

    field: str
    code: str
    message: str
    source: Literal["schema", "evidence", "support", "cross_field", "missed_finding"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "code": self.code,
            "message": self.message,
            "source": self.source,
        }


@dataclass
class FieldValidationResult:
    """Complete verification state for one extracted field."""

    field: str
    value: Any = None
    unit: str | None = None
    evidence: str | None = None
    match_status: MatchStatus = "not_reported"
    verified: bool = False
    match_score: float | None = None
    norm_span: tuple[int, int] | None = None
    raw_span: tuple[int, int] | None = None
    fuzzy_norm_span: tuple[int, int] | None = None
    issues: list[ValidationIssue] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "value": self.value,
            "unit": self.unit,
            "evidence": self.evidence,
            "match_status": self.match_status,
            "verified": self.verified,
            "match_score": self.match_score,
            "norm_span": list(self.norm_span) if self.norm_span else None,
            "raw_span": list(self.raw_span) if self.raw_span else None,
            "fuzzy_norm_span": list(self.fuzzy_norm_span) if self.fuzzy_norm_span else None,
            "issues": [i.to_dict() for i in self.issues],
        }


# Field-topic relevance patterns so evidence for one field cannot verify another field
_TOPIC_CUE_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "margin_status": (
        re.compile(r"\bmargins?\b|\binked\b|\b(?:resection|surgical|excision)\s+(?:margins?|edges?|status)\b", re.I),
        re.compile(r"\bR[012X]\b"),
    ),
    "lymphovascular_invasion": (
        re.compile(
            r"\blympho?[\s-]?vascular\b|\blymph[\s-]*vascular\b|\bangiolymphatic\b|"
            r"\b(?:vascular|lymphatic|venous)\s+(?:invasion|emboli)\b|\b(?:LVI|LVSI|EMVI)\b",
            re.I,
        ),
        re.compile(r"\b[LV][01X]\b"),
    ),
    "perineural_invasion": (
        re.compile(r"\bperineural\b|\bneural\s+invasion\b|\bPNI\b", re.I),
        re.compile(r"\bPn[01X]\b"),
    ),
    "lymph_node_status": (
        re.compile(r"\bnodes?\b|\bnodal\b|\b[yr]?p?N[0-3X][a-c]?\b", re.I),
        NODE_RATIO_RE,
    ),
    "positive_lymph_nodes": (
        re.compile(r"\bnodes?\b|\bnodal\b|\b[yr]?p?N[0-3X][a-c]?\b", re.I),
        NODE_RATIO_RE,
    ),
    "examined_lymph_nodes": (
        re.compile(r"\bnodes?\b|\bnodal\b|\b[yr]?p?N[0-3X][a-c]?\b", re.I),
        NODE_RATIO_RE,
    ),
}


def _check_topic_relevance(field_name: str, evidence: str) -> list[ValidationIssue]:
    """Ensure evidence for polarity/count fields actually mentions that field's clinical topic."""
    patterns = _TOPIC_CUE_PATTERNS.get(field_name)
    if not patterns:
        return []
    if any(rx.search(evidence) for rx in patterns):
        return []
    return [
        ValidationIssue(
            field=field_name,
            code="evidence_topic_mismatch",
            message=(
                f"Evidence span does not reference the clinical topic for '{field_name}'."
            ),
            source="support",
        )
    ]


def _is_word_boundary_aligned(doc_lower: str, start: int, end: int) -> bool:
    """Return True if alphanumeric edges of doc_lower[start:end] sit on word boundaries."""
    if start > 0 and doc_lower[start].isalnum() and doc_lower[start - 1].isalnum():
        return False
    if end < len(doc_lower) and doc_lower[end - 1].isalnum() and doc_lower[end].isalnum():
        return False
    return True


def _find_best_exact_span(doc_lower: str, ev_lower: str) -> int:
    """Return the last word-boundary-aligned exact match index, preferring Final Diagnosis/Addenda.

    For short spans (<= 4 chars), strictly requires word-boundary alignment so tokens like
    'no' or 'G2' never match inside unrelated words.
    """
    all_matches: list[int] = []
    start = 0
    ev_len = len(ev_lower)
    while True:
        idx = doc_lower.find(ev_lower, start)
        if idx < 0:
            break
        all_matches.append(idx)
        start = idx + 1

    if not all_matches:
        return -1

    aligned = [idx for idx in all_matches if _is_word_boundary_aligned(doc_lower, idx, idx + ev_len)]
    if aligned:
        return aligned[-1]
    if ev_len <= 4:
        return -1
    return all_matches[-1]


def _strip_negated_positives(text: str) -> str:
    """Remove negated positive clauses before testing for unnegated positive evidence."""
    return NEGATED_POSITIVE_RE.sub(" ", text)


def _has_zero_ratio(text: str) -> bool:
    for m in NODE_RATIO_RE.finditer(text):
        num_tok = m.group(1).lower()
        num = WORD_NUMBERS.get(num_tok, int(num_tok) if num_tok.isdigit() else -1)
        if num == 0:
            return True
    return False


def _has_nonzero_ratio(text: str) -> bool:
    for m in NODE_RATIO_RE.finditer(text):
        num_tok = m.group(1).lower()
        num = WORD_NUMBERS.get(num_tok, int(num_tok) if num_tok.isdigit() else -1)
        if num > 0:
            return True
    return False


def _check_polarity_support(field_name: str, value: str, evidence: str) -> list[ValidationIssue]:
    """Verify negation / polarity consistency between extracted value and evidence span."""
    issues: list[ValidationIssue] = []
    ev_low = evidence.lower()
    stripped = _strip_negated_positives(ev_low)

    has_indet = bool(INDET_EVIDENCE_RE.search(ev_low))
    has_zero_ratio = field_name == "lymph_node_status" and _has_zero_ratio(ev_low)
    has_nonzero_ratio = field_name == "lymph_node_status" and _has_nonzero_ratio(ev_low)
    has_neg = bool(NEG_EVIDENCE_RE.search(ev_low)) or has_zero_ratio
    has_pos = (
        False
        if (has_zero_ratio and not has_nonzero_ratio)
        else (bool(POS_EVIDENCE_RE.search(stripped)) or has_nonzero_ratio)
    )

    if field_name == "margin_status":
        has_close = bool(CLOSE_MARGIN_RE.search(ev_low))
        if value == "close":
            if not has_close:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="close_margin_not_explicit",
                        message=(
                            "margin_status='close' requires the report evidence to explicitly "
                            "call the margin 'close'."
                        ),
                        source="support",
                    )
                )
            elif has_pos and not has_neg:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="Evidence indicates an involved/positive margin rather than close.",
                        source="support",
                    )
                )
        elif value == "negative":
            if has_pos and not has_neg:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="margin_status='negative' contradicts positive/involved evidence.",
                        source="support",
                    )
                )
            elif not has_neg:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="Evidence for margin_status='negative' lacks explicit negative/uninvolved wording.",
                        source="support",
                    )
                )
        elif value == "positive":
            if has_neg and not has_pos:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="margin_status='positive' contradicts negative/uninvolved evidence.",
                        source="support",
                    )
                )
            elif not has_pos:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="Evidence for margin_status='positive' lacks explicit positive/involved wording.",
                        source="support",
                    )
                )
        elif value == "indeterminate":
            if not has_indet and not (has_pos and has_neg):
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="Evidence for margin_status='indeterminate' lacks equivocal/unassessable wording.",
                        source="support",
                    )
                )
        return issues

    if field_name == "lymph_node_status":
        if value == "negative":
            if UNASSESSED_NODES_RE.search(ev_low):
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="unassessed_not_negative",
                        message=(
                            "Evidence indicates lymph nodes were not submitted/assessed (pNX), "
                            "which must not be labeled 'negative'."
                        ),
                        source="support",
                    )
                )
            elif has_pos and not has_neg:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="lymph_node_status='negative' contradicts positive nodal metastasis evidence.",
                        source="support",
                    )
                )
            elif not has_neg:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="Evidence for lymph_node_status='negative' lacks negative/0-positive nodal wording.",
                        source="support",
                    )
                )
        elif value == "positive":
            if has_neg and not has_pos:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="lymph_node_status='positive' contradicts negative nodal evidence.",
                        source="support",
                    )
                )
            elif not has_pos:
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="Evidence for lymph_node_status='positive' lacks explicit positive/metastatic wording.",
                        source="support",
                    )
                )
        elif value == "indeterminate":
            if not has_indet and not (has_pos and has_neg):
                issues.append(
                    ValidationIssue(
                        field=field_name,
                        code="negation_mismatch",
                        message="Evidence for lymph_node_status='indeterminate' lacks equivocal/indeterminate wording.",
                        source="support",
                    )
                )
        return issues

    # lymphovascular_invasion & perineural_invasion
    if value == "present":
        if has_indet and not has_pos:
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code="negation_mismatch",
                    message=f"{field_name}='present' contradicts equivocal/indeterminate evidence.",
                    source="support",
                )
            )
        elif has_neg and not has_pos:
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code="negation_mismatch",
                    message=f"{field_name}='present' contradicts absent/not-identified evidence.",
                    source="support",
                )
            )
        elif not has_pos:
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code="negation_mismatch",
                    message=f"Evidence for {field_name}='present' lacks explicit positive/identified wording.",
                    source="support",
                )
            )
    elif value == "absent":
        if has_pos and not has_neg:
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code="negation_mismatch",
                    message=f"{field_name}='absent' contradicts positive/present evidence.",
                    source="support",
                )
            )
        elif not has_neg:
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code="negation_mismatch",
                    message=f"Evidence for {field_name}='absent' lacks explicit absent/not-identified/none wording.",
                    source="support",
                )
            )
    elif value == "indeterminate":
        if not has_indet and not (has_pos and has_neg):
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code="negation_mismatch",
                    message=f"Evidence for {field_name}='indeterminate' lacks equivocal/suspicious wording.",
                    source="support",
                )
            )
    return issues


def _check_tumor_size_support(
    value: float, unit: str | None, evidence: str, tolerance_mm: float
) -> list[ValidationIssue]:
    """Verify numeric value and unit agreement for tumor_size against evidence."""
    if unit not in {"mm", "cm"}:
        return [
            ValidationIssue(
                field="tumor_size",
                code="number_unit_mismatch",
                message="tumor_size requires unit 'mm' or 'cm' matching the evidence.",
                source="support",
            )
        ]

    target_mm = float(value) * 10.0 if unit == "cm" else float(value)

    # Collect largest dimension from every A x B [x C] (cm|mm) tuple, and standalone scalars outside tuples
    tuple_max_mms: list[float] = []
    tuple_all_mms: list[float] = []
    tuple_spans: list[tuple[int, int]] = []
    for m in DIM_TUPLE_RE.finditer(evidence):
        tuple_spans.append(m.span())
        dims = [float(m.group(1)), float(m.group(2))]
        if m.group(3):
            dims.append(float(m.group(3)))
        mult = 10.0 if m.group(4).lower() == "cm" else 1.0
        dims_mm = [d * mult for d in dims]
        tuple_max_mms.append(max(dims_mm))
        tuple_all_mms.extend(dims_mm)

    scalar_mms: list[float] = []
    for m in SCALAR_SIZE_RE.finditer(evidence):
        if any(s <= m.start() and m.end() <= e for s, e in tuple_spans):
            continue
        mult = 10.0 if m.group(2).lower() == "cm" else 1.0
        scalar_mms.append(float(m.group(1)) * mult)

    valid_candidates = tuple_max_mms + scalar_mms
    if not valid_candidates:
        return [
            ValidationIssue(
                field="tumor_size",
                code="number_unit_mismatch",
                message="Evidence for tumor_size must include an explicit numeric measurement with unit (mm or cm).",
                source="support",
            )
        ]

    if any(abs(cand - target_mm) <= tolerance_mm for cand in valid_candidates):
        return []

    if any(abs(cand - target_mm) <= tolerance_mm for cand in tuple_all_mms):
        return [
            ValidationIssue(
                field="tumor_size",
                code="not_largest_dimension",
                message=(
                    "Extracted tumor_size is not the largest dimension of the multi-dimensional "
                    "measurement in the evidence span."
                ),
                source="support",
            )
        ]

    return [
        ValidationIssue(
            field="tumor_size",
            code="number_unit_mismatch",
            message=(
                f"Extracted tumor_size ({value} {unit} = {target_mm:g} mm) does not match "
                "the numeric measurement and unit in the evidence span."
            ),
            source="support",
        )
    ]


def _parse_int_token(token: str) -> int | None:
    low = token.strip().lower()
    if low.isdigit():
        return int(low)
    return WORD_NUMBERS.get(low)


def _check_node_count_support(field_name: str, value: int, evidence: str) -> list[ValidationIssue]:
    """Verify lymph node integer count (including positional A/B or A of B ratios)."""
    ev_low = evidence.lower()
    ratios: list[tuple[int, int]] = []
    for m in NODE_RATIO_RE.finditer(ev_low):
        pos_v = _parse_int_token(m.group(1))
        exam_v = _parse_int_token(m.group(2))
        if pos_v is not None and exam_v is not None:
            ratios.append((pos_v, exam_v))

    if ratios:
        if field_name == "positive_lymph_nodes":
            if any(pos_v == value for pos_v, _ in ratios):
                return []
            return [
                ValidationIssue(
                    field=field_name,
                    code="number_unit_mismatch",
                    message=(
                        f"positive_lymph_nodes={value} does not match the positive (numerator) "
                        "count in the evidence ratio."
                    ),
                    source="support",
                )
            ]
        if field_name == "examined_lymph_nodes":
            if any(exam_v == value for _, exam_v in ratios):
                return []
            return [
                ValidationIssue(
                    field=field_name,
                    code="number_unit_mismatch",
                    message=(
                        f"examined_lymph_nodes={value} does not match the examined (denominator) "
                        "count in the evidence ratio."
                    ),
                    source="support",
                )
            ]

    digit_ints = [int(x) for x in re.findall(r"\b\d+\b", ev_low)]
    word_ints = [
        WORD_NUMBERS[w]
        for w in re.findall(r"\b[a-z]+(?:-[a-z]+)?\b", ev_low)
        if w in WORD_NUMBERS and w not in {"no", "none"}
    ]
    all_ints = digit_ints + word_ints

    if field_name == "positive_lymph_nodes" and value == 0:
        if 0 in all_ints:
            return []
        if NEG_EVIDENCE_RE.search(ev_low) and not POS_EVIDENCE_RE.search(_strip_negated_positives(ev_low)):
            return []
        return [
            ValidationIssue(
                field=field_name,
                code="number_unit_mismatch",
                message="Evidence for positive_lymph_nodes=0 lacks explicit zero or negative nodal wording.",
                source="support",
            )
        ]

    if value in all_ints:
        return []

    return [
        ValidationIssue(
            field=field_name,
            code="number_unit_mismatch",
            message=f"{field_name}={value} does not appear in the evidence span.",
            source="support",
        )
    ]


def _gleason_to_grade_group(primary: int, secondary: int, total: int | None = None) -> int | None:
    s = total if total is not None else primary + secondary
    if s <= 6:
        return 1
    if s == 7:
        if primary == 3 and secondary == 4:
            return 2
        if primary == 4 and secondary == 3:
            return 3
        return None
    if s == 8:
        return 4
    if s in {9, 10}:
        return 5
    return None


def _check_grade_support(value: str, evidence: str) -> list[ValidationIssue]:
    """Verify histologic_grade enum agrees with Nottingham/Gleason/WHO/differentiation evidence."""
    ev_low = evidence.lower()

    if value.startswith("grade_group_"):
        expected_gg = int(value.rsplit("_", 1)[1])
        # Check explicit Grade Group N
        gg_matches: list[int] = []
        for m in GRADE_GROUP_RE.finditer(ev_low):
            tok = m.group(1).lower()
            gg_matches.append(int(tok) if tok.isdigit() else ROMAN_TO_INT[tok])
        # Check Gleason A+B=C
        for m in GLEASON_PATTERN_RE.finditer(ev_low):
            p, s = int(m.group(1)), int(m.group(2))
            tot = int(m.group(3)) if m.group(3) else None
            gg = _gleason_to_grade_group(p, s, tot)
            if gg is not None:
                gg_matches.append(gg)
        # Check Gleason sum without A+B (only unambiguous sums <=6, 8, 9, 10)
        if not gg_matches:
            for m in GLEASON_SUM_RE.finditer(ev_low):
                tot = int(m.group(1))
                if tot <= 6:
                    gg_matches.append(1)
                elif tot == 8:
                    gg_matches.append(4)
                elif tot in {9, 10}:
                    gg_matches.append(5)
        if expected_gg in gg_matches:
            return []
        return [
            ValidationIssue(
                field="histologic_grade",
                code="grade_mismatch",
                message=(
                    f"histologic_grade='{value}' is not supported by the Gleason score or "
                    "ISUP Grade Group in the evidence span."
                ),
                source="support",
            )
        ]

    if value in {"G1", "G2", "G3", "G4"}:
        num = value[1]
        rom = {1: "i", 2: "ii", 3: "iii", 4: "iv"}[int(num)]
        diff_patterns = {
            "1": r"\bwell[\s-]+differentiated\b",
            "2": r"\bmoderately[\s-]+differentiated\b|\bintermediate[\s-]+grade\b",
            "3": r"\bpoorly[\s-]+differentiated\b",
            "4": r"\bundifferentiated\b|\banaplastic\b",
        }
        explicit_num_re = re.compile(
            rf"(?:\bg{num}\b|\b(?:nottingham|fuhrman|who|isup|figo|nuclear|histologic(?:al)?)?"
            rf"\s*grade\s*(?:of\s+)?[:\-]?\s*(?:g)?(?:{num}|{rom})\b|"
            rf"\b(?:{num}|{rom})\s*/\s*(?:3|4|iii|iv)\b)",
            re.I,
        )
        if explicit_num_re.search(ev_low) or re.search(diff_patterns[num], ev_low):
            return []
        return [
            ValidationIssue(
                field="histologic_grade",
                code="grade_mismatch",
                message=f"histologic_grade='{value}' does not match the grade stated in the evidence span.",
                source="support",
            )
        ]

    if value == "GX":
        if re.search(r"\bgx\b|cannot\s+be\s+(?:assessed|determined)|ungradable", ev_low):
            return []
        return [
            ValidationIssue(
                field="histologic_grade",
                code="grade_mismatch",
                message="histologic_grade='GX' requires explicit GX or cannot-be-assessed evidence.",
                source="support",
            )
        ]

    if value == "low":
        if re.search(r"\blow[\s-]+grade\b", ev_low) and not re.search(
            r"\bhigh[\s-]+grade\b", ev_low
        ):
            return []
        return [
            ValidationIssue(
                field="histologic_grade",
                code="grade_mismatch",
                message="histologic_grade='low' does not match the evidence span.",
                source="support",
            )
        ]

    if value == "high":
        if re.search(r"\bhigh[\s-]+grade\b", ev_low) and not re.search(
            r"\blow[\s-]+grade\b", ev_low
        ):
            return []
        return [
            ValidationIssue(
                field="histologic_grade",
                code="grade_mismatch",
                message="histologic_grade='high' does not match the evidence span.",
                source="support",
            )
        ]

    if value == "indeterminate":
        if INDET_EVIDENCE_RE.search(ev_low):
            return []
        return [
            ValidationIssue(
                field="histologic_grade",
                code="grade_mismatch",
                message="histologic_grade='indeterminate' requires equivocal/indeterminate wording in evidence.",
                source="support",
            )
        ]

    return []


def _check_stage_support(value: str, evidence: str) -> list[ValidationIssue]:
    """Verify pathologic_stage tokens appear explicitly in evidence and are not purely clinical."""
    ev_compact = re.sub(r"[\s,;:\(\)]+", "", evidence.lower())
    val_tokens = [t for t in re.findall(r"[a-z0-9]+", value.lower()) if t not in {"stage", "ajcc", "pathologic", "pathological"}]

    # Reject purely clinical stage (cT/cN/cM) when no pathologic marker or AJCC pathologic stage appears
    if re.search(r"\bc[tnm][0-4x]", value, re.I) and not re.search(r"\b[yr]?p[tnm]", value, re.I):
        return [
            ValidationIssue(
                field="pathologic_stage",
                code="clinical_not_pathologic_stage",
                message="Clinical stage (cT/cN/cM) must not be reported as pathologic_stage.",
                source="support",
            )
        ]

    if not val_tokens:
        return [
            ValidationIssue(
                field="pathologic_stage",
                code="stage_mismatch",
                message="pathologic_stage value contains no recognizable stage tokens.",
                source="support",
            )
        ]

    missing = [tok for tok in val_tokens if tok not in ev_compact]
    if missing:
        return [
            ValidationIssue(
                field="pathologic_stage",
                code="stage_mismatch",
                message=(
                    f"pathologic_stage token(s) {missing} do not appear explicitly in the evidence span "
                    "(never infer stage)."
                ),
                source="support",
            )
        ]
    return []


def _check_string_overlap(field_name: str, value: str, evidence: str) -> list[ValidationIssue]:
    """Verify extracted free-text value shares content tokens (or clinical synonyms) with evidence."""
    val_tokens = [
        t for t in re.findall(r"[a-z0-9]+", value.lower()) if len(t) >= 2 and t not in STOPWORDS
    ]
    if not val_tokens:
        return []
    ev_tokens = set(re.findall(r"[a-z0-9]+", evidence.lower()))
    expanded_ev = set(ev_tokens)
    for abbr, syns in CLINICAL_SYNONYMS.items():
        if abbr in ev_tokens:
            expanded_ev.update(syns)
        if syns.intersection(ev_tokens):
            expanded_ev.add(abbr)

    matched = sum(
        1
        for tok in val_tokens
        if tok in expanded_ev or any(tok in ev_t or ev_t in tok for ev_t in expanded_ev if len(ev_t) >= 4)
    )
    if matched == 0:
        return [
            ValidationIssue(
                field=field_name,
                code="value_evidence_mismatch",
                message=f"Extracted {field_name} value is not supported by the cited evidence span.",
                source="support",
            )
        ]
    return []


def verify_field(
    field_name: str,
    raw_entry: Any,
    doc: IngestedDocument,
    config: AppConfig,
) -> FieldValidationResult:
    """Validate schema/types/enums AND evidence span + value-support rules for a single field."""
    model_cls = FIELD_MODELS[field_name]

    # Step 1: Schema, coercion, type & enum validation via Pydantic v2
    if not isinstance(raw_entry, dict):
        return FieldValidationResult(
            field=field_name,
            match_status="invalid_schema",
            verified=False,
            issues=[
                ValidationIssue(
                    field=field_name,
                    code="invalid_field_structure",
                    message=f"{field_name} must be a JSON object with 'value' and 'evidence'.",
                    source="schema",
                )
            ],
        )

    try:
        parsed = model_cls.model_validate(raw_entry)
    except ValidationError as exc:
        err_msgs = "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or field_name}: {e['msg']}"
            for e in exc.errors()
        )
        return FieldValidationResult(
            field=field_name,
            value=raw_entry.get("value"),
            unit=raw_entry.get("unit") if field_name == "tumor_size" else None,
            evidence=raw_entry.get("evidence") if isinstance(raw_entry.get("evidence"), str) else None,
            match_status="invalid_schema",
            verified=False,
            issues=[
                ValidationIssue(
                    field=field_name,
                    code="schema_validation_error",
                    message=f"Schema/type/enum validation failed for {field_name}: {err_msgs}",
                    source="schema",
                )
            ],
        )

    value = getattr(parsed, "value", None)
    unit = getattr(parsed, "unit", None) if field_name == "tumor_size" else None
    evidence = getattr(parsed, "evidence", None)

    # Not reported (null) -> valid unless Review flags a missed finding or cross-field rule
    if value is None:
        return FieldValidationResult(
            field=field_name,
            value=None,
            unit=None,
            evidence=None,
            match_status="not_reported",
            verified=False,
            issues=[],
        )

    # Non-null value REQUIRES exact supporting evidence
    issues: list[ValidationIssue] = []
    norm_ev = normalize_text(evidence or "")
    if not norm_ev or len(norm_ev) < config.verification.min_evidence_chars:
        return FieldValidationResult(
            field=field_name,
            value=value,
            unit=unit,
            evidence=evidence,
            match_status="unmatched",
            verified=False,
            match_score=0.0,
            issues=[
                ValidationIssue(
                    field=field_name,
                    code="missing_evidence",
                    message=f"Non-null field {field_name} must include a verbatim supporting evidence span from the report.",
                    source="evidence",
                )
            ],
        )

    # Step 2: Span match on normalized text (exact case-insensitive vs fuzzy >= 90 vs unmatched)
    doc_lower = doc.normalized_text.lower()
    ev_lower = norm_ev.lower()

    match_status: MatchStatus
    match_score: float
    norm_span: tuple[int, int] | None = None
    raw_span: tuple[int, int] | None = None
    fuzzy_norm_span: tuple[int, int] | None = None

    exact_idx = _find_best_exact_span(doc_lower, ev_lower)
    if exact_idx >= 0:
        match_status = "exact"
        match_score = 100.0
        norm_span = (exact_idx, exact_idx + len(ev_lower))
        raw_span = doc.map_norm_span_to_raw(norm_span[0], norm_span[1])
    else:
        if len(ev_lower) <= len(doc_lower):
            alignment = fuzz.partial_ratio_alignment(ev_lower, doc_lower)
            match_score = round(float(alignment.score), 2)
            fuzzy_norm_span = (alignment.dest_start, alignment.dest_end)
        else:
            match_score = round(float(fuzz.ratio(ev_lower, doc_lower)), 2)

        if match_score >= config.verification.fuzzy_threshold:
            match_status = "fuzzy"
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code="fuzzy_evidence_match",
                    message=(
                        f"Evidence for {field_name} only fuzzy-matched the report "
                        f"(score={match_score:.1f} >= {config.verification.fuzzy_threshold:.0f}) "
                        "and is NOT verified. Evidence must be an exact verbatim substring."
                    ),
                    source="evidence",
                )
            )
        else:
            match_status = "unmatched"
            issues.append(
                ValidationIssue(
                    field=field_name,
                    code="evidence_not_found",
                    message=(
                        f"Evidence for {field_name} was not found in the report "
                        f"(best fuzzy score={match_score:.1f}). Never invent or paraphrase evidence."
                    ),
                    source="evidence",
                )
            )

    # Step 3: Value-Evidence support consistency checks
    support_issues: list[ValidationIssue] = []
    if field_name in _TOPIC_CUE_PATTERNS:
        support_issues.extend(_check_topic_relevance(field_name, norm_ev))
    if field_name == "tumor_size":
        support_issues.extend(
            _check_tumor_size_support(
                float(value), unit, norm_ev, config.verification.size_tolerance_mm
            )
        )
    elif field_name in {"positive_lymph_nodes", "examined_lymph_nodes"}:
        support_issues.extend(_check_node_count_support(field_name, int(value), norm_ev))
    elif field_name in {
        "margin_status",
        "lymph_node_status",
        "lymphovascular_invasion",
        "perineural_invasion",
    }:
        support_issues.extend(_check_polarity_support(field_name, str(value), norm_ev))
    elif field_name == "histologic_grade":
        support_issues.extend(_check_grade_support(str(value), norm_ev))
    elif field_name == "pathologic_stage":
        support_issues.extend(_check_stage_support(str(value), norm_ev))
    elif field_name in {"tumor_type", "tumor_site", "histologic_subtype"}:
        support_issues.extend(_check_string_overlap(field_name, str(value), norm_ev))

    issues.extend(support_issues)
    verified = match_status == "exact" and len(issues) == 0

    return FieldValidationResult(
        field=field_name,
        value=value,
        unit=unit,
        evidence=norm_ev if match_status == "exact" else evidence,
        match_status=match_status,
        verified=verified,
        match_score=match_score,
        norm_span=norm_span,
        raw_span=raw_span,
        fuzzy_norm_span=fuzzy_norm_span,
        issues=issues,
    )


def validate_all_fields(
    current_fields: dict[str, Any],
    doc: IngestedDocument,
    config: AppConfig,
) -> dict[str, FieldValidationResult]:
    """Run deterministic Node B validation across all 12 fields."""
    results: dict[str, FieldValidationResult] = {}
    for name in FIELD_NAMES:
        raw_entry = current_fields.get(name, {"value": None, "evidence": None})
        results[name] = verify_field(name, raw_entry, doc, config)
    return results

"""v3 Review: builds on v2 boilerplate suppression and adds 3 high-precision missed-finding guards:
1. Subtype-in-tumor_type guard: suppresses `histologic_subtype` missed-finding when matched subtype keywords
   are already substrings of the verified `tumor_type.value` AND no explicit subtype cue appears.
   (Eliminates 100% of qwen3.5:4b and qwen3.5:9b agentic regressions!)
2. Unassessed-nodes guard: suppresses nodal missed-finding when ALL nodal passages indicate nodes were
   not submitted / not sampled / pNX.
3. Unreported / clinical-only stage guard: suppresses `pathologic_stage` missed-finding when ALL stage
   passages explicitly state stage is not reported/stated OR only mention clinical stage (cT/cN).

Does NOT modify v1 (`review.py`) or v2 (`v2/review_v2.py`).
"""

from __future__ import annotations

import re
from typing import Sequence

from ..config import AppConfig
from ..ingestion import IngestedDocument
from ..review import check_cross_field_rules, split_report_passages
from ..schema import FIELD_NAMES
from ..v2.review_v2 import DEFAULT_BOILERPLATE_PATTERNS
from ..verification import UNASSESSED_NODES_RE, FieldValidationResult, ValidationIssue

EXPLICIT_SUBTYPE_CUE_RE = re.compile(
    r"\b(?:subtype|variant|no\s+special\s+type|NST|architecture|histologic\s+pattern)\b",
    re.I,
)

UNASSESSED_STAGE_RE = re.compile(
    r"\b(?:no\s+(?:overall\s+)?(?:ajcc\s+)?(?:pathologic(?:al)?\s+)?stage\s+(?:is\s+)?(?:stated|reported|assigned|provided)|"
    r"stage\s*(?:[:\-]|\s+is)?\s*(?:not\s+(?:stated|reported|assigned|applicable|determined)|unknown|pending|n/?a))\b",
    re.I,
)
CLINICAL_ONLY_STAGE_RE = re.compile(r"\bc[TNM][0-4xX][a-d]?\b")
PATHOLOGIC_STAGE_TOKEN_RE = re.compile(
    r"\b(?:[yr]?p[TNM][0-4xX][a-d]?|pathologic(?:al)?\s+stage\s*(?:[:\-]|\s+is)?\s*(?:0|I{1,3}[A-C]?|IV[A-C]?|pT))\b",
    re.I,
)

LN_FIELDS = frozenset({"lymph_node_status", "positive_lymph_nodes", "examined_lymph_nodes"})


def _is_unassessed_nodal_passage(text: str) -> bool:
    """Return True if a nodal passage only states that lymph nodes were not submitted/sampled (pNX)."""
    if UNASSESSED_NODES_RE.search(text):
        # Ensure it doesn't ALSO contain a numeric nodal ratio like "0/12" or "2 of 14"
        if not re.search(r"\b\d+\s*(?:/|of)\s*\d+\b", text):
            return True
    if re.search(r"\b(?:no|none)\s+(?:regional\s+|pelvic\s+|axillary\s+|cervical\s+|sentinel\s+)?lymph\s+nodes?\s+(?:submitted|received|sampled|identified|dissected|present)\b", text, re.I):
        return True
    return False


def _is_unreported_or_clinical_stage_passage(text: str) -> bool:
    """Return True if a stage passage only says stage is not reported OR only gives clinical cT/cN."""
    if UNASSESSED_STAGE_RE.search(text):
        return True
    if CLINICAL_ONLY_STAGE_RE.search(text) and not PATHOLOGIC_STAGE_TOKEN_RE.search(text):
        return True
    return False


def check_missed_findings_v3(
    validation_results: dict[str, FieldValidationResult],
    doc: IngestedDocument,
    config: AppConfig,
    *,
    skip_fields: set[str] | None = None,
    boilerplate_patterns: Sequence[str] = DEFAULT_BOILERPLATE_PATTERNS,
) -> tuple[dict[str, list[ValidationIssue]], dict[str, str]]:
    """Flag null fields with keyword hits, applying v3 high-precision suppression guards.

    Returns `(issues_by_field, suppressed_reasons_by_field)`.
    """
    skipped = skip_fields or set()
    bp_compiled = [re.compile(p, re.I) for p in boilerplate_patterns]
    passages = split_report_passages(doc.normalized_text)

    tumor_type_val = str(validation_results["tumor_type"].value or "").strip().lower()
    issues: dict[str, list[ValidationIssue]] = {f: [] for f in FIELD_NAMES}
    suppressed: dict[str, str] = {}

    for name in FIELD_NAMES:
        if name in skipped:
            continue
        res = validation_results[name]
        if res.match_status != "not_reported" or res.value is not None:
            continue

        kw_compiled = [re.compile(pat, re.I) for pat in config.field_keywords.get(name, [])]
        matching_passages = [
            p.text for p in passages if any(rx.search(p.text) for rx in kw_compiled)
        ]
        if not matching_passages:
            continue

        # Guard 1: Boilerplate / recommendation suppression (from v2)
        non_boilerplate = [
            txt for txt in matching_passages if not any(bp.search(txt) for bp in bp_compiled)
        ]
        if not non_boilerplate:
            suppressed[name] = "boilerplate_only"
            continue

        # Guard 2: Subtype-in-tumor_type guard (eliminates subtype hallucinations when already in tumor_type)
        if name == "histologic_subtype" and tumor_type_val:
            has_explicit_cue = any(EXPLICIT_SUBTYPE_CUE_RE.search(txt) for txt in non_boilerplate)
            if not has_explicit_cue:
                matched_tokens: list[str] = []
                for txt in non_boilerplate:
                    for rx in kw_compiled:
                        for m in rx.finditer(txt):
                            matched_tokens.append(m.group(0).strip().lower())
                if matched_tokens and all(tok in tumor_type_val for tok in matched_tokens):
                    suppressed[name] = "subtype_already_in_tumor_type"
                    continue

        # Guard 3: Unassessed lymph-node suppression (no nodes submitted / not sampled / pNX)
        if name in LN_FIELDS and all(_is_unassessed_nodal_passage(txt) for txt in non_boilerplate):
            suppressed[name] = "unassessed_lymph_nodes"
            continue

        # Guard 4: Unreported or clinical-only stage suppression
        if name == "pathologic_stage" and all(
            _is_unreported_or_clinical_stage_passage(txt) for txt in non_boilerplate
        ):
            suppressed[name] = "unreported_or_clinical_stage"
            continue

        hits: list[str] = []
        seen: set[str] = set()
        for txt in non_boilerplate:
            for rx in kw_compiled:
                m = rx.search(txt)
                if m:
                    snip = m.group(0).strip()
                    if snip.lower() not in seen:
                        seen.add(snip.lower())
                        hits.append(snip)
        preview = ", ".join(repr(h) for h in hits[:5])
        issues[name].append(
            ValidationIssue(
                field=name,
                code="missed_finding_keyword",
                message=(
                    f"Missed-finding check: {name} is null, but keyword(s) {preview} appear in "
                    f"a diagnostic sentence. Verify whether {name} is explicitly reported "
                    "(null remains valid if not explicitly stated)."
                ),
                source="missed_finding",
            )
        )

    return issues, suppressed


def extract_keyword_passages_with_addenda(
    doc: IngestedDocument,
    fields: Sequence[str],
    config: AppConfig,
) -> tuple[str, list[str], str]:
    """Return keyword-matched passages PLUS any Addendum/Amendment passages so overrides are never missed."""
    passages = split_report_passages(doc.normalized_text)
    compiled = [
        re.compile(pat, re.I)
        for f in fields
        for pat in config.field_keywords.get(f, [])
    ]
    addendum_re = re.compile(
        r"\b(?:addendum|amend(?:ed|ment)|correction|corrigendum|supplemental|revised\s+(?:report|diagnosis|pathologic))\b",
        re.I,
    )
    addendum_sections = {"ADDENDUM", "AMENDED", "CORRECTION"}

    selected: list[str] = []
    seen: set[int] = set()
    for i, p in enumerate(passages):
        is_kw = any(rx.search(p.text) for rx in compiled)
        is_inline_add = bool(addendum_re.search(p.text))
        is_add = (p.section in addendum_sections) or is_inline_add
        if is_kw or is_add:
            # Include immediate following passage after an inline Addendum cue so its body is preserved
            indices = [i, i + 1] if (is_inline_add and i + 1 < len(passages)) else [i]
            for idx in indices:
                if idx not in seen:
                    seen.add(idx)
                    selected.append(passages[idx].text)

    if selected:
        return "\n".join(selected), selected, "keyword_passages_with_addenda"
    return doc.normalized_text, [], "full_report_fallback"


def run_review_v3(
    validation_results: dict[str, FieldValidationResult],
    doc: IngestedDocument,
    config: AppConfig,
    *,
    skip_missed_fields: set[str] | None = None,
    boilerplate_patterns: Sequence[str] = DEFAULT_BOILERPLATE_PATTERNS,
) -> tuple[dict[str, list[ValidationIssue]], dict[str, str]]:
    """Run v3 cross-field rules + high-precision suppressed missed-finding checks."""
    cross = check_cross_field_rules(validation_results, config)
    missed, suppressed = check_missed_findings_v3(
        validation_results,
        doc,
        config,
        skip_fields=skip_missed_fields,
        boilerplate_patterns=boilerplate_patterns,
    )
    combined = {name: cross[name] + missed[name] for name in FIELD_NAMES}
    return combined, suppressed

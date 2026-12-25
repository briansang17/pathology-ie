"""Deterministic Review node logic (Python only, no LLM) and Attempt 2 passage extraction."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Sequence

from .config import AppConfig
from .ingestion import IngestedDocument
from .schema import FIELD_NAMES
from .verification import FieldValidationResult, ValidationIssue

# Lossless section headers adapted from pathology_text/src/data/extract_v2.py
SECTION_HEADER_RE = re.compile(
    r"(?im)^[ \t]*(?P<header>"
    r"addendum(?:\s+(?:report|diagnosis|note|\d+))?|"
    r"amended(?:\s+(?:report|diagnosis))?|"
    r"revised(?:\s+(?:report|diagnosis))?|"
    r"supplemental(?:\s+(?:report|diagnosis|note))?|"
    r"corrigendum|"
    r"correction(?:\s+note)?|"
    r"synoptic(?:\s+(?:report|summary|comment))?|"
    r"pathologic(?:al)?\s+stag(?:ing|e)|"
    r"final(?:\s+pathologic)?\s+diagnosis|"
    r"microscopic(?:\s+(?:description|diagnosis|examination))?|"
    r"gross(?:\s+(?:description|examination))?|"
    r"frozen\s+section(?:\s+diagnosis)?|"
    r"specimens?\s*(?:submitted|received)?|"
    r"clinical\s+(?:diagnosis(?:\s*(?:&|and)\s*history)?|history|information)|"
    r"comment|"
    r"diagnosis"
    r")[ \t]*:?[ \t]*$"
)

INLINE_SECTION_PREFIX_RE = re.compile(
    r"(?i)^(?P<header>"
    r"addendum(?:\s+(?:report|diagnosis|note|\d+))?|"
    r"amended(?:\s+(?:report|diagnosis))?|"
    r"revised(?:\s+(?:report|diagnosis))?|"
    r"supplemental(?:\s+(?:report|diagnosis|note))?|"
    r"corrigendum|"
    r"correction(?:\s+note)?|"
    r"synoptic(?:\s+(?:report|summary|comment))?|"
    r"final(?:\s+pathologic)?\s+diagnosis|"
    r"microscopic(?:\s+(?:description|diagnosis|examination))?|"
    r"gross(?:\s+(?:description|examination))?|"
    r"pathologic(?:al)?\s+stag(?:ing|e)|"
    r"clinical\s+(?:history|information)|"
    r"diagnosis"
    r")\s*:\s*"
)

HIGH_AUTHORITY_SECTIONS = frozenset(
    {"ADDENDUM", "AMENDED", "CORRECTION", "SYNOPTIC", "FINAL DIAGNOSIS", "PATHOLOGIC STAGE", "DIAGNOSIS"}
)


@dataclass(frozen=True)
class ReportPassage:
    """One section-labeled line/sentence passage from the normalized report."""

    section: str
    text: str
    line_index: int


def _canonical_section(raw_header: str) -> str:
    low = re.sub(r"[^a-z0-9]+", " ", raw_header.lower()).strip()
    if low.startswith("addendum") or low.startswith("supplemental"):
        return "ADDENDUM"
    if low.startswith("amended") or low.startswith("revised"):
        return "AMENDED"
    if low.startswith("correction") or low.startswith("corrigendum"):
        return "CORRECTION"
    if low.startswith("synoptic"):
        return "SYNOPTIC"
    if low.startswith("final"):
        return "FINAL DIAGNOSIS"
    if low.startswith("pathologic"):
        return "PATHOLOGIC STAGE"
    if low.startswith("microscopic"):
        return "MICROSCOPIC"
    if low.startswith("gross"):
        return "GROSS DESCRIPTION"
    if low.startswith("frozen"):
        return "FROZEN SECTION"
    if low.startswith("specimen"):
        return "SPECIMEN"
    if low.startswith("clinical"):
        return "CLINICAL HISTORY"
    if low.startswith("comment"):
        return "COMMENT"
    if low == "diagnosis":
        return "DIAGNOSIS"
    return raw_header.strip().upper() or "REPORT"


def split_report_passages(normalized_text: str) -> list[ReportPassage]:
    """Split normalized report into section-labeled sentences/lines preserving order."""
    passages: list[ReportPassage] = []
    current_section = "REPORT"
    idx = 0
    for raw_line in normalized_text.split("\n"):
        line = raw_line.strip()
        if not line:
            continue
        standalone = SECTION_HEADER_RE.match(line)
        if standalone:
            current_section = _canonical_section(standalone.group("header"))
            continue
        inline = INLINE_SECTION_PREFIX_RE.match(line)
        if inline:
            current_section = _canonical_section(inline.group("header"))
        # Split long narrative paragraphs into sentences while keeping decimal numbers intact
        pieces = re.split(r"(?<=[.;])\s+(?=[A-Z0-9])", line)
        for piece in pieces:
            cleaned = piece.strip()
            if cleaned:
                passages.append(ReportPassage(section=current_section, text=cleaned, line_index=idx))
                idx += 1
    return passages


def check_cross_field_rules(
    validation_results: dict[str, FieldValidationResult],
    config: AppConfig,
) -> dict[str, list[ValidationIssue]]:
    """Run deterministic Python cross-field consistency rules (Node C)."""
    issues: dict[str, list[ValidationIssue]] = {f: [] for f in FIELD_NAMES}
    coupled_ln = list(
        config.agent.coupled_field_groups.get(
            "lymph_nodes",
            ["lymph_node_status", "positive_lymph_nodes", "examined_lymph_nodes"],
        )
    )

    ln_status_res = validation_results["lymph_node_status"]
    pos_res = validation_results["positive_lymph_nodes"]
    exam_res = validation_results["examined_lymph_nodes"]

    # Use parsed values only when field did not fail schema validation
    status = ln_status_res.value if ln_status_res.match_status != "invalid_schema" else None
    pos = pos_res.value if pos_res.match_status != "invalid_schema" else None
    exam = exam_res.value if exam_res.match_status != "invalid_schema" else None

    def _flag_group(code: str, message: str) -> None:
        for f in coupled_ln:
            issues[f].append(
                ValidationIssue(field=f, code=code, message=message, source="cross_field")
            )

    # Rule 1: positive_lymph_nodes <= examined_lymph_nodes
    if isinstance(pos, int) and isinstance(exam, int) and pos > exam:
        _flag_group(
            "positive_exceeds_examined",
            f"Cross-field rule violated: positive_lymph_nodes ({pos}) must be <= examined_lymph_nodes ({exam}).",
        )

    # Rule 2: positive_lymph_nodes > 0 requires lymph_node_status == "positive"
    if isinstance(pos, int) and pos > 0 and status != "positive":
        _flag_group(
            "positive_nodes_require_positive_status",
            (
                "Cross-field rule violated: positive_lymph_nodes > 0 requires "
                "lymph_node_status == 'positive'."
            ),
        )

    # Rule 3: positive_lymph_nodes == 0 with examined_lymph_nodes > 0 requires lymph_node_status == "negative"
    if isinstance(pos, int) and pos == 0 and isinstance(exam, int) and exam > 0 and status != "negative":
        _flag_group(
            "zero_positive_examined_requires_negative_status",
            (
                "Cross-field rule violated: positive_lymph_nodes == 0 with examined_lymph_nodes > 0 "
                "requires lymph_node_status == 'negative'."
            ),
        )

    # Complement rule: lymph_node_status == "positive" conflicts with positive_lymph_nodes == 0
    if status == "positive" and isinstance(pos, int) and pos == 0:
        _flag_group(
            "positive_status_conflicts_with_zero_positive",
            (
                "Cross-field rule violated: lymph_node_status == 'positive' conflicts with "
                "positive_lymph_nodes == 0."
            ),
        )

    return issues


def find_keyword_matches(
    field_name: str, normalized_text: str, config: AppConfig
) -> list[str]:
    """Return unique matched keyword/abbreviation snippets for a field from config."""
    patterns = config.field_keywords.get(field_name, [])
    hits: list[str] = []
    seen: set[str] = set()
    for pat in patterns:
        m = re.search(pat, normalized_text, re.I)
        if m:
            snippet = m.group(0).strip()
            key = snippet.lower()
            if key not in seen:
                seen.add(key)
                hits.append(snippet)
    return hits


def check_missed_findings(
    validation_results: dict[str, FieldValidationResult],
    doc: IngestedDocument,
    config: AppConfig,
    *,
    skip_fields: set[str] | None = None,
) -> dict[str, list[ValidationIssue]]:
    """Flag null fields whose configured keywords/abbreviations appear in the report."""
    skipped = skip_fields or set()
    issues: dict[str, list[ValidationIssue]] = {f: [] for f in FIELD_NAMES}
    for name in FIELD_NAMES:
        if name in skipped:
            continue
        res = validation_results[name]
        if res.match_status != "not_reported" or res.value is not None:
            continue
        hits = find_keyword_matches(name, doc.normalized_text, config)
        if hits:
            preview = ", ".join(repr(h) for h in hits[:5])
            issues[name].append(
                ValidationIssue(
                    field=name,
                    code="missed_finding_keyword",
                    message=(
                        f"Missed-finding check: {name} is null, but keyword(s) {preview} "
                        f"appear in the report. Verify whether {name} is explicitly reported "
                        "(null remains valid if not explicitly stated)."
                    ),
                    source="missed_finding",
                )
            )
    return issues


def run_review(
    validation_results: dict[str, FieldValidationResult],
    doc: IngestedDocument,
    config: AppConfig,
    *,
    skip_missed_fields: set[str] | None = None,
) -> dict[str, list[ValidationIssue]]:
    """Run all deterministic Node C checks (cross-field rules + missed-finding keywords)."""
    cross = check_cross_field_rules(validation_results, config)
    missed = check_missed_findings(
        validation_results, doc, config, skip_fields=skip_missed_fields
    )
    combined: dict[str, list[ValidationIssue]] = {}
    for name in FIELD_NAMES:
        combined[name] = cross[name] + missed[name]
    return combined


def extract_keyword_passages(
    doc: IngestedDocument,
    fields: Sequence[str],
    config: AppConfig,
) -> tuple[str, list[str], str]:
    """Extract ONLY report passages matching configured keywords for Attempt 2 repair.

    Returns `(formatted_context, raw_passage_texts, strategy_name)`.
    Falls back to high-authority sections if zero keywords match so Attempt 2 always
    provides a focused subset distinct from Attempt 1's full report.
    """
    compiled: list[re.Pattern[str]] = []
    for f in fields:
        for pat in config.field_keywords.get(f, []):
            compiled.append(re.compile(pat, re.I))

    passages = split_report_passages(doc.normalized_text)
    matched: list[ReportPassage] = [
        p for p in passages if any(rx.search(p.text) for rx in compiled)
    ]
    strategy = "keyword_passages"

    if not matched:
        # Fallback: select high-authority diagnostic sections only
        matched = [p for p in passages if p.section in HIGH_AUTHORITY_SECTIONS]
        strategy = "section_fallback"
    if not matched:
        # Last resort if report has no headers or keyword matches: keep first & last 2 passages
        matched = passages[:2] + passages[-2:] if len(passages) > 4 else passages
        strategy = "excerpt_fallback"

    # Format cleanly grouped by section while preserving exact verbatim text of each passage
    lines: list[str] = []
    current_sec: str | None = None
    for p in matched:
        if p.section != current_sec:
            lines.append(f"[{p.section}]")
            current_sec = p.section
        lines.append(p.text)

    formatted = "\n".join(lines)
    raw_list = [p.text for p in matched]
    return formatted, raw_list, strategy

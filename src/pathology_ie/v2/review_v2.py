"""v2 Review: adds boilerplate / recommendation suppression for missed-finding keyword checks."""

from __future__ import annotations

import re
from typing import Sequence

from ..config import AppConfig
from ..ingestion import IngestedDocument
from ..review import check_cross_field_rules, split_report_passages
from ..schema import FIELD_NAMES
from ..verification import FieldValidationResult, ValidationIssue

DEFAULT_BOILERPLATE_PATTERNS: tuple[str, ...] = (
    r"\brecommended\s+for\b",
    r"\bcomplete\s+excision\s+recommended\b",
    r"\badditional\s+excision\s+recommended\b",
    r"\bpending\b",
    r"\belectronically\s+signed\b",
    r"\belectronically\s+authenticated\b",
    r"\bnot\s+stated\s+on\s+this\s+limited\b",
    r"\bfor\s+complete\s+(?:margin|staging|lymph\s+node)\b",
)


def check_missed_findings_v2(
    validation_results: dict[str, FieldValidationResult],
    doc: IngestedDocument,
    config: AppConfig,
    *,
    skip_fields: set[str] | None = None,
    boilerplate_patterns: Sequence[str] = DEFAULT_BOILERPLATE_PATTERNS,
) -> tuple[dict[str, list[ValidationIssue]], list[str]]:
    """Flag null fields with keyword hits, suppressing hits that appear ONLY in boilerplate sentences.

    Returns `(issues_by_field, suppressed_field_names)`.
    """
    skipped = skip_fields or set()
    bp_compiled = [re.compile(p, re.I) for p in boilerplate_patterns]
    passages = split_report_passages(doc.normalized_text)

    issues: dict[str, list[ValidationIssue]] = {f: [] for f in FIELD_NAMES}
    suppressed: list[str] = []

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

        non_boilerplate = [
            txt for txt in matching_passages if not any(bp.search(txt) for bp in bp_compiled)
        ]
        if not non_boilerplate:
            suppressed.append(name)
            continue

        # Collect short preview of matched tokens from non-boilerplate sentences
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


def run_review_v2(
    validation_results: dict[str, FieldValidationResult],
    doc: IngestedDocument,
    config: AppConfig,
    *,
    skip_missed_fields: set[str] | None = None,
    boilerplate_patterns: Sequence[str] = DEFAULT_BOILERPLATE_PATTERNS,
) -> tuple[dict[str, list[ValidationIssue]], list[str]]:
    """Run v2 cross-field rules + boilerplate-aware missed-finding keyword check."""
    cross = check_cross_field_rules(validation_results, config)
    missed, suppressed = check_missed_findings_v2(
        validation_results,
        doc,
        config,
        skip_fields=skip_missed_fields,
        boilerplate_patterns=boilerplate_patterns,
    )
    combined = {name: cross[name] + missed[name] for name in FIELD_NAMES}
    return combined, suppressed

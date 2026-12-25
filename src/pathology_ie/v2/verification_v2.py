"""v2 Verification: adds deterministic snap-to-exact-span and universal R/L/V/Pn notation checks.

Does NOT modify v1 (`verification.py`). Reuses v1 helpers wherever possible.
"""

from __future__ import annotations

import re
from typing import Any

from rapidfuzz import fuzz

from ..config import AppConfig
from ..ingestion import IngestedDocument
from ..schema import FIELD_NAMES
from ..verification import FieldValidationResult, ValidationIssue, verify_field

# Universal AJCC/UICC R/L/V/Pn shorthand patterns
R0_RE = re.compile(r"\bR0\b")
R12_RE = re.compile(r"\bR[12]\b")
RX_RE = re.compile(r"\bRX\b")

L0_V0_RE = re.compile(r"\b(?:L0|V0)\b")
L1_V1_RE = re.compile(r"\b(?:L1|V1)\b")
LX_VX_RE = re.compile(r"\b(?:LX|VX)\b")

PN0_RE = re.compile(r"\bPn0\b")
PN1_RE = re.compile(r"\bPn1\b")
PNX_RE = re.compile(r"\bPnX\b")


def _check_tnm_shorthand_polarity(field_name: str, value: str | None, evidence: str) -> bool:
    """Return True if evidence contains unambiguous AJCC/UICC R/L/V/Pn matching `value`."""
    if not value or not evidence:
        return False
    if field_name == "margin_status":
        if value == "negative" and R0_RE.search(evidence) and not R12_RE.search(evidence):
            return True
        if value == "positive" and R12_RE.search(evidence):
            return True
        if value == "indeterminate" and RX_RE.search(evidence):
            return True
    elif field_name == "lymphovascular_invasion":
        if value == "present" and L1_V1_RE.search(evidence):
            return True
        if value == "absent" and L0_V0_RE.search(evidence) and not L1_V1_RE.search(evidence):
            return True
        if value == "indeterminate" and LX_VX_RE.search(evidence) and not L1_V1_RE.search(evidence):
            return True
    elif field_name == "perineural_invasion":
        if value == "present" and PN1_RE.search(evidence):
            return True
        if value == "absent" and PN0_RE.search(evidence) and not PN1_RE.search(evidence):
            return True
        if value == "indeterminate" and PNX_RE.search(evidence):
            return True
    return False


def verify_field_v2(
    field_name: str,
    raw_entry: Any,
    doc: IngestedDocument,
    config: AppConfig,
    *,
    snap_threshold: float = 94.0,
) -> FieldValidationResult:
    """Validate one field with v2 enhancements:
    1. Universal AJCC/UICC R/L/V/Pn shorthand polarity recognition.
    2. Deterministic snap-to-exact-span when rapidfuzz >= snap_threshold (auditable flag,
       re-verified for all polarity/number/unit/grade/stage consistency checks).
    """
    res = verify_field(field_name, raw_entry, doc, config)

    # 1. If exact span exists and only failed negation_mismatch because of standard R/L/V/Pn token
    if res.match_status == "exact" and not res.verified and res.issues:
        ev = res.evidence or ""
        if all(i.code == "negation_mismatch" for i in res.issues) and _check_tnm_shorthand_polarity(
            field_name, res.value, ev
        ):
            res.issues = []
            res.verified = True
            return res

    # 2. Deterministic snap-to-exact-span for near-exact fuzzy spans (e.g. minor OCR/punctuation drift)
    if (
        res.match_status == "fuzzy"
        and res.value is not None
        and res.evidence
        and res.fuzzy_norm_span is not None
        and res.match_score is not None
        and res.match_score >= snap_threshold
    ):
        s, e = res.fuzzy_norm_span
        if 0 <= s < e <= len(doc.normalized_text):
            snapped_ev = doc.normalized_text[s:e].strip()
            if snapped_ev:
                snapped_entry = dict(raw_entry) if isinstance(raw_entry, dict) else {"value": res.value}
                snapped_entry["evidence"] = snapped_ev
                recheck = verify_field(field_name, snapped_entry, doc, config)
                # Also allow R/L/V/Pn shorthand on snapped span
                if (
                    recheck.match_status == "exact"
                    and not recheck.verified
                    and recheck.issues
                    and all(i.code == "negation_mismatch" for i in recheck.issues)
                    and _check_tnm_shorthand_polarity(field_name, recheck.value, snapped_ev)
                ):
                    recheck.issues = []
                    recheck.verified = True

                if recheck.verified:
                    # Accepted as snapped (auditable via issue code? No hard failure, flagged via match_status='fuzzy' note)
                    recheck.issues = [
                        ValidationIssue(
                            field=field_name,
                            code="snapped_from_fuzzy",
                            message=(
                                f"Evidence snapped deterministically from fuzzy match "
                                f"(score={res.match_score:.1f}) to exact substring and re-verified."
                            ),
                            source="evidence",
                        )
                    ]
                    recheck.verified = True
                    return recheck

    return res


def validate_all_fields_v2(
    current_fields: dict[str, Any],
    doc: IngestedDocument,
    config: AppConfig,
    *,
    snap_threshold: float = 94.0,
) -> dict[str, FieldValidationResult]:
    """Run v2 validation across all 12 fields."""
    return {
        name: verify_field_v2(
            name,
            current_fields.get(name, {"value": None, "evidence": None}),
            doc,
            config,
            snap_threshold=snap_threshold,
        )
        for name in FIELD_NAMES
    }

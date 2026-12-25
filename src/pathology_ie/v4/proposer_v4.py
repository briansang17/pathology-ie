"""v4 Stage-1 Deterministic Proposer (<10 ms CPU, 100% General Clinical Rules).

Computer Vision analogy:
  Stage-1 classical/lightweight detector emitting high-precision candidate boxes
  with exact verbatim pixel/character coordinates, gated by v3's strict verifier.
  Only proposals that pass exact substring + polarity + topic-relevance + cross-field
  verification with ZERO hard issues are locked; anything ambiguous or conflicting
  falls through cleanly to the Stage-2 selective LLM!

Strictly isolated from v1/v2/v3 and contains ZERO dataset-specific hacks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from ..config import AppConfig
from ..ingestion import IngestedDocument
from ..review import check_cross_field_rules, split_report_passages
from ..schema import FIELD_NAMES, empty_field_dict
from ..v3.verification_v3 import INFO_ISSUE_CODES, validate_all_fields_v3

# Authoritative section priority (higher = more authoritative)
_ADDENDUM_SEC_RE = re.compile(r"\b(?:ADDENDUM|AMENDMENT|CORRIGENDUM|SUPPLEMENTAL)\b", re.I)
_FINAL_DX_SEC_RE = re.compile(r"\b(?:FINAL\s+DIAGNOSIS|DIAGNOSIS|SYNOPTIC|PATHOLOGIC\s+STAGING|MICROSCOPIC)\b", re.I)
_LOW_AUTH_SEC_RE = re.compile(r"\b(?:CLINICAL\s+HISTORY|GROSS\s+DESCRIPTION|SPECIMEN\s+RECEIVED|FROZEN\s+SECTION)\b", re.I)

# --- 1. Histologic Grade patterns ---
_GRADE_EXPLICIT_G_RE = re.compile(r"(?<![A-Za-z0-9])G([1-4])(?![A-Za-z0-9])")
_GRADE_NUM_RE = re.compile(
    r"\b(?:nottingham|bloom[\s-]*richardson|fuhrman|who|figo|histologic|nuclear|tumor|tumour)?\s*"
    r"(?:combined\s+)?(?:histologic\s+)?grade\s*(?:is\s*|of\s*|[:=\-])?\s*(?:(1|2|3|4)|(IV|III|II|I))\b(?:\s*/\s*[34])?",
    re.I,
)
_GRADE_DIFF_RE = re.compile(
    r"\b(well|moderately|poorly)[\s-]+differentiated\b",
    re.I,
)
_GRADE_HL_RE = re.compile(r"\b(low|high)[\s-]+grade\b", re.I)
_GLEASON_RE = re.compile(r"\bgleason\s*(?:score|grade|sum)?\s*[:=]?\s*(\d)\s*\+\s*(\d)\b", re.I)

# --- 2. Margin Status patterns ---
_MARGIN_TOPIC_RE = re.compile(r"\b(?:margins?|inked|resection\s+(?:edge|border|line)s?)\b|\bR[012X]\b", re.I)
_MARGIN_CLOSE_RE = re.compile(r"\bclose\b", re.I)
_MARGIN_NOT_CLOSE_RE = re.compile(r"\bnot\s+close\b", re.I)
_MARGIN_R_RE = re.compile(r"\b(R0|R1|R2|RX)\b")
_MARGIN_NEG_RE = re.compile(
    r"\b(?:negative|uninvolved|free\s+of|clear\s+of|clear\b(?!\s+cell\b)|"
    r"does\s+not\s+involve|without\s+involvement|no\s+(?:tumor|carcinoma|evidence\s+of\s+(?:tumor|carcinoma))\s+at)\b",
    re.I,
)
_MARGIN_POS_RE = re.compile(
    r"\b(?:positive\s+for|involved\s+by|present\s+at\s+(?:the\s+)?(?:inked|resection|surgical)|"
    r"(?:margins?|edge)\s+(?:is|are)\s+(?:positive|involved)|positive\s+(?:deep|radial|surgical|resection|inked)?\s*margins?)\b",
    re.I,
)

# --- 3. LVI & PNI patterns ---
_LVI_TOPIC_RE = re.compile(
    r"\b(?:lympho?[\s-]?vascular|lymph[\s-]*vascular|angiolymphatic|vascular\s+invasion|LVI|LVSI|EMVI)\b|\b[LV][01]\b",
    re.I,
)
_LVI_CODE_POS_RE = re.compile(r"\b[LV]1\b")
_LVI_CODE_NEG_RE = re.compile(r"\b[LV]0\b")
_PNI_TOPIC_RE = re.compile(r"(?i:\b(?:perineural|neural\s+invasion|PNI)\b)|\bPn[01]\b")
_PNI_CODE_POS_RE = re.compile(r"\bPn1\b")
_PNI_CODE_NEG_RE = re.compile(r"\bPn0\b")
_INV_NEG_RE = re.compile(
    r"\b(?:not\s+identified|absent|negative|none|no\s+(?:evidence\s+of|lympho?[\s-]?vascular|perineural|vascular)|uninvolved)\b",
    re.I,
)
_INV_POS_RE = re.compile(
    r"\b(?:present|identified|positive|seen|noted|detected|definite)\b",
    re.I,
)
_INV_INDET_RE = re.compile(r"\b(?:suspicious|equivocal|indeterminate|cannot\s+be\s+(?:determined|assessed)|focal\s+suspicion)\b", re.I)

# --- 4. Lymph Node patterns (single-station, multi-station sum, word-numbers, pN0/pN1-3) ---
_LN_TOPIC_RE = re.compile(r"\b(?:lymph\s+nodes?|nodal|nodes?)\b|\b[yr]?pN[0-3X][a-c]?\b", re.I)
_LN_RATIO_RE = re.compile(r"\b(\d{1,3})\s*(?:/|of)\s*(\d{1,3})\b", re.I)
_LN_UNASSESSED_RE = re.compile(
    r"\b(?:(?:lymph\s+)?nodes?\s+(?:not\s+(?:sampled|submitted|identified|assessed|examined|present))|"
    r"no\s+lymph\s+nodes?\s+(?:submitted|identified|found|sampled)|[yr]?p?NX)\b",
    re.I,
)
_LN_PN0_RE = re.compile(r"\b[yr]?pN0(?:\([^)]*\))?\b")
_LN_PN_POS_RE = re.compile(r"\b[yr]?pN[1-3][a-c]?\b")
_WORD_NUM: dict[str, int] = {
    "zero": 0, "no": 0, "none": 0,
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20,
}
_LN_WORD_RATIO_RE = re.compile(
    r"\b(" + "|".join(_WORD_NUM.keys()) + r")\s+of\s+(\d{1,3}|" + "|".join(_WORD_NUM.keys()) + r")\s+"
    r"(?:(?:regional|axillary|pelvic|sentinel|cervical|pericolic|mesenteric|hilar)\s+)*lymph\s+nodes?\b",
    re.I,
)
_LN_NEG_N_RE = re.compile(
    r"\b(?:no\s+(?:metastatic|tumor|carcinoma|evidence)|negative\s+for\s+metastat\w+|benign)\b.{0,45}?\b(\d{1,3}|"
    + "|".join(_WORD_NUM.keys())
    + r")\s+(?:(?:regional|axillary|pelvic|sentinel|cervical)\s+)*lymph\s+nodes?\b",
    re.I,
)
_BOILERPLATE_RE = re.compile(
    r"\b(?:recommend(?:ed|ation)?|suggest(?:ed|ion)?|clinical\s+correlation|pending|defer(?:red)?|"
    r"will\s+be\s+(?:reported|issued)|history\s+of|prior\s+biopsy)\b",
    re.I,
)


@dataclass
class ProposalResult:
    """Verified deterministic proposals emitted by Stage-1."""

    locked_fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    rejected_candidates: dict[str, str] = field(default_factory=dict)
    candidate_count: int = 0


def _passage_authority(section: str | None) -> int:
    s = section or ""
    if _ADDENDUM_SEC_RE.search(s):
        return 3
    if _FINAL_DX_SEC_RE.search(s):
        return 2
    if _LOW_AUTH_SEC_RE.search(s):
        return 0
    return 1


def _authoritative_passages(doc: IngestedDocument) -> list[tuple[int, str]]:
    """Return `(authority_rank, verbatim_passage_text)` sorted highest authority first."""
    passages = split_report_passages(doc.normalized_text)
    ranked = [(_passage_authority(p.section), p.text.strip()) for p in passages if p.text.strip()]
    # Keep addendum first, then final dx, then unsectioned, then low-authority
    ranked.sort(key=lambda x: x[0], reverse=True)
    return ranked


def _propose_grade(ranked: list[tuple[int, str]]) -> dict[str, Any] | None:
    """Propose histologic_grade ONLY if unambiguous within the highest-authority matching tier."""
    by_tier: dict[int, list[tuple[str, str]]] = {}
    for auth, text in ranked:
        if _BOILERPLATE_RE.search(text):
            continue
        found_val: str | None = None
        m_gl = _GLEASON_RE.search(text)
        if m_gl:
            a, b = int(m_gl.group(1)), int(m_gl.group(2))
            tot = a + b
            if tot <= 6:
                found_val = "grade_group_1"
            elif a == 3 and b == 4:
                found_val = "grade_group_2"
            elif a == 4 and b == 3:
                found_val = "grade_group_3"
            elif tot == 8:
                found_val = "grade_group_4"
            elif tot >= 9:
                found_val = "grade_group_5"
        if found_val is None:
            m_g = _GRADE_EXPLICIT_G_RE.search(text)
            if m_g:
                found_val = f"G{m_g.group(1)}"
        if found_val is None:
            m_n = _GRADE_NUM_RE.search(text)
            if m_n:
                if m_n.group(1):
                    found_val = f"G{m_n.group(1)}"
                elif m_n.group(2):
                    rm = {"I": "G1", "II": "G2", "III": "G3", "IV": "G4"}[m_n.group(2).upper()]
                    found_val = rm
        if found_val is None:
            m_d = _GRADE_DIFF_RE.search(text)
            if m_d:
                found_val = {"well": "G1", "moderately": "G2", "poorly": "G3"}[m_d.group(1).lower()]
        if found_val is None:
            m_hl = _GRADE_HL_RE.search(text)
            if m_hl:
                found_val = m_hl.group(1).lower()
        if found_val is not None:
            by_tier.setdefault(auth, []).append((found_val, text))

    if not by_tier:
        return None
    top_tier = max(by_tier.keys())
    hits = by_tier[top_tier]
    distinct_vals = {v for v, _ in hits}
    if len(distinct_vals) != 1:
        # Conflicting grades in same authority tier -> defer to Stage-2 LLM!
        return None
    val, ev = hits[-1]
    return {"value": val, "evidence": ev}


def _propose_margin(ranked: list[tuple[int, str]]) -> dict[str, Any] | None:
    by_tier: dict[int, list[tuple[str, str]]] = {}
    for auth, text in ranked:
        if auth == 0 or _BOILERPLATE_RE.search(text):
            continue
        if not _MARGIN_TOPIC_RE.search(text):
            continue
        m_r = _MARGIN_R_RE.search(text)
        if m_r:
            val = {"R0": "negative", "R1": "positive", "R2": "positive", "RX": "indeterminate"}[m_r.group(1)]
            by_tier.setdefault(auth, []).append((val, text))
            continue
        if _MARGIN_CLOSE_RE.search(text) and not _MARGIN_NOT_CLOSE_RE.search(text):
            by_tier.setdefault(auth, []).append(("close", text))
            continue
        has_pos = bool(_MARGIN_POS_RE.search(text))
        has_neg = bool(_MARGIN_NEG_RE.search(text))
        if has_pos and not has_neg:
            by_tier.setdefault(auth, []).append(("positive", text))
        elif has_neg and not has_pos:
            by_tier.setdefault(auth, []).append(("negative", text))

    if not by_tier:
        return None
    hits = by_tier[max(by_tier.keys())]
    distinct = {v for v, _ in hits}
    if len(distinct) != 1:
        # Worst-case positive beats negative if both appear cleanly in Final Dx, else defer
        if distinct == {"positive", "negative"}:
            for v, ev in reversed(hits):
                if v == "positive":
                    return {"value": v, "evidence": ev}
        return None
    val, ev = hits[-1]
    return {"value": val, "evidence": ev}


def _propose_invasion(
    ranked: list[tuple[int, str]],
    topic_re: re.Pattern[str],
    code_pos_re: re.Pattern[str],
    code_neg_re: re.Pattern[str],
) -> dict[str, Any] | None:
    by_tier: dict[int, list[tuple[str, str]]] = {}
    for auth, text in ranked:
        if auth == 0 or _BOILERPLATE_RE.search(text):
            continue
        if not topic_re.search(text):
            continue
        if _INV_INDET_RE.search(text):
            continue  # Let Stage-2 LLM handle indeterminate/suspicious phrasing
        if code_pos_re.search(text) and not code_neg_re.search(text):
            by_tier.setdefault(auth, []).append(("present", text))
            continue
        if code_neg_re.search(text) and not code_pos_re.search(text):
            by_tier.setdefault(auth, []).append(("absent", text))
            continue
        has_neg = bool(_INV_NEG_RE.search(text))
        stripped_for_pos = re.sub(r"\bnot\s+identified\b|\bno\s+evidence\s+of\b", "", text, flags=re.I)
        has_pos = bool(_INV_POS_RE.search(stripped_for_pos))
        if has_neg and not has_pos:
            by_tier.setdefault(auth, []).append(("absent", text))
        elif has_pos and not has_neg:
            by_tier.setdefault(auth, []).append(("present", text))

    if not by_tier:
        return None
    hits = by_tier[max(by_tier.keys())]
    distinct = {v for v, _ in hits}
    if len(distinct) != 1:
        return None
    val, ev = hits[-1]
    return {"value": val, "evidence": ev}


def _word_or_int(tok: str) -> int | None:
    t = tok.strip().lower()
    return int(t) if t.isdigit() else _WORD_NUM.get(t)


def _propose_lymph_nodes(ranked: list[tuple[int, str]], full_norm_text: str = "") -> dict[str, dict[str, Any]]:
    """Propose coupled lymph-node fields atomically (single ratio, multi-station sum, word-numbers, or pN0/pN1-3)."""
    by_tier: dict[int, list[tuple[int, int, str]]] = {}
    pn_by_tier: dict[int, list[tuple[str, str]]] = {}

    for auth, text in ranked:
        if auth == 0 or _BOILERPLATE_RE.search(text):
            continue
        if not _LN_TOPIC_RE.search(text) or _LN_UNASSESSED_RE.search(text):
            continue

        # 1. Explicit numeric ratios (A/B or A of B) in a lymph-node passage
        ratios = [(int(m.group(1)), int(m.group(2))) for m in _LN_RATIO_RE.finditer(text)]
        valid_ratios = [(a, b) for a, b in ratios if b > 0 and a <= b]
        if valid_ratios:
            a_sum = sum(a for a, _ in valid_ratios)
            b_sum = sum(b for _, b in valid_ratios)
            by_tier.setdefault(auth, []).append((a_sum, b_sum, text))
            continue

        # 2. English word-number ratio ("zero of fourteen lymph nodes")
        m_w = _LN_WORD_RATIO_RE.search(text)
        if m_w:
            a, b = _word_or_int(m_w.group(1)), _word_or_int(m_w.group(2))
            if a is not None and b is not None and b > 0 and a <= b:
                by_tier.setdefault(auth, []).append((a, b, text))
                continue

        # 3. Explicit negative narrative ("no metastatic carcinoma in 14 lymph nodes")
        m_neg = _LN_NEG_N_RE.search(text)
        if m_neg:
            b = _word_or_int(m_neg.group(1))
            if b is not None and b > 0:
                by_tier.setdefault(auth, []).append((0, b, text))
                continue

        # 4. AJCC pN0 / pN1-3 status-only fallback
        if _LN_PN0_RE.search(text) and not _LN_PN_POS_RE.search(text):
            pn_by_tier.setdefault(auth, []).append(("negative", text))
        elif _LN_PN_POS_RE.search(text) and not _LN_PN0_RE.search(text):
            pn_by_tier.setdefault(auth, []).append(("positive", text))

    if by_tier:
        top_hits = by_tier[max(by_tier.keys())]
        if len(top_hits) == 1:
            pos, exam, ev = top_hits[0]
            status = "positive" if pos > 0 else "negative"
            return {
                "positive_lymph_nodes": {"value": pos, "evidence": ev},
                "examined_lymph_nodes": {"value": exam, "evidence": ev},
                "lymph_node_status": {"value": status, "evidence": ev},
            }
        if len(top_hits) >= 2 and full_norm_text:
            # Multi-station sum across adjacent passages if their combined verbatim slice is <= 260 chars
            spans = []
            for _, _, ev_txt in top_hits:
                idx = full_norm_text.find(ev_txt)
                if idx >= 0:
                    spans.append((idx, idx + len(ev_txt)))
            if len(spans) == len(top_hits):
                start = min(s for s, _ in spans)
                end = max(e for _, e in spans)
                if end - start <= 260:
                    combined_ev = full_norm_text[start:end].strip()
                    pos = sum(p for p, _, _ in top_hits)
                    exam = sum(e for _, e, _ in top_hits)
                    status = "positive" if pos > 0 else "negative"
                    return {
                        "positive_lymph_nodes": {"value": pos, "evidence": combined_ev},
                        "examined_lymph_nodes": {"value": exam, "evidence": combined_ev},
                        "lymph_node_status": {"value": status, "evidence": combined_ev},
                    }

    if pn_by_tier:
        top_pn = pn_by_tier[max(pn_by_tier.keys())]
        distinct = {v for v, _ in top_pn}
        if len(distinct) == 1:
            val, ev = top_pn[-1]
            return {"lymph_node_status": {"value": val, "evidence": ev}}

    return {}


def propose_deterministic_fields_v4(
    doc: IngestedDocument,
    config: AppConfig,
) -> ProposalResult:
    """Run Stage-1 deterministic proposer and gate EVERY proposal through v3's strict verifier."""
    ranked = _authoritative_passages(doc)
    raw_candidates: dict[str, dict[str, Any]] = {}

    grade = _propose_grade(ranked)
    if grade is not None:
        raw_candidates["histologic_grade"] = grade

    margin = _propose_margin(ranked)
    if margin is not None:
        raw_candidates["margin_status"] = margin

    lvi = _propose_invasion(ranked, _LVI_TOPIC_RE, _LVI_CODE_POS_RE, _LVI_CODE_NEG_RE)
    if lvi is not None:
        raw_candidates["lymphovascular_invasion"] = lvi

    pni = _propose_invasion(ranked, _PNI_TOPIC_RE, _PNI_CODE_POS_RE, _PNI_CODE_NEG_RE)
    if pni is not None:
        raw_candidates["perineural_invasion"] = pni

    ln_props = _propose_lymph_nodes(ranked, doc.normalized_text)
    raw_candidates.update(ln_props)

    if not raw_candidates:
        return ProposalResult(locked_fields={}, rejected_candidates={}, candidate_count=0)

    # Mandatory Gate: verify all candidates through v3's deterministic verifier + cross-field LN rules
    trial_full = {f: raw_candidates.get(f, empty_field_dict(f)) for f in FIELD_NAMES}
    val_results = validate_all_fields_v3(trial_full, doc, config)
    cross_issues = check_cross_field_rules(val_results, config)
    cross_fields = {f for f, issues in cross_issues.items() if issues}

    locked: dict[str, dict[str, Any]] = {}
    rejected: dict[str, str] = {}

    for f, cand in raw_candidates.items():
        vr = val_results[f]
        hard_issues = [i for i in vr.issues if i.code not in INFO_ISSUE_CODES]
        if vr.verified and vr.match_status == "exact" and not hard_issues and f not in cross_fields:
            locked[f] = {"value": vr.value, "evidence": vr.evidence}
        else:
            reasons = [i.code for i in hard_issues]
            if f in cross_fields:
                reasons.append("cross_field_conflict")
            if not vr.verified and not reasons:
                reasons.append(f"unverified:{vr.match_status}")
            rejected[f] = ",".join(reasons)

    # Keep coupled lymph-node group atomic: if any proposed LN count failed verification, unlock all 3
    ln_group = ("lymph_node_status", "positive_lymph_nodes", "examined_lymph_nodes")
    if any(f in rejected for f in ln_group):
        for f in ln_group:
            if f in locked:
                locked.pop(f, None)
                rejected[f] = "coupled_ln_unlocked"

    return ProposalResult(
        locked_fields=locked,
        rejected_candidates=rejected,
        candidate_count=len(raw_candidates),
    )

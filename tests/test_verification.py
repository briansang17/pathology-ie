"""Unit tests for exact vs fuzzy (>=90) evidence matching and negation/number/unit consistency."""

from __future__ import annotations

import pytest

from pathology_ie.config import load_config
from pathology_ie.ingestion import ingest_text
from pathology_ie.verification import verify_field


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_exact_case_insensitive_match_is_verified_with_raw_span(cfg) -> None:
    raw = "FINAL DIAGNOSIS:\r\nMargins:   UNINVOLVED  by invasive carcinoma.\r\n"
    doc = ingest_text(raw, doc_id="ev_exact")

    res = verify_field(
        "margin_status",
        {"value": "negative", "evidence": "margins: uninvolved by invasive carcinoma."},
        doc,
        cfg,
    )
    assert res.match_status == "exact"
    assert res.verified is True
    assert res.match_score == 100.0
    assert res.raw_span is not None
    raw_start, raw_end = res.raw_span
    assert doc.raw_text[raw_start:raw_end] == "Margins:   UNINVOLVED  by invasive carcinoma."


def test_fuzzy_match_above_90_is_flagged_and_not_verified(cfg) -> None:
    raw = "FINAL DIAGNOSIS:\nLymphovascular invasion: not identified in multiple examined tissue sections."
    doc = ingest_text(raw, doc_id="ev_fuzzy")

    # One-character typo -> rapidfuzz partial_ratio >= 90, NOT exact
    res = verify_field(
        "lymphovascular_invasion",
        {
            "value": "absent",
            "evidence": "Lymphovascular invasion: not identifed in multiple examined tissue sections.",
        },
        doc,
        cfg,
    )
    assert res.match_status == "fuzzy"
    assert res.match_score is not None and res.match_score >= 90.0
    assert res.verified is False
    assert any(iss.code == "fuzzy_evidence_match" for iss in res.issues)


def test_unmatched_hallucinated_evidence_flagged(cfg) -> None:
    doc = ingest_text("FINAL DIAGNOSIS:\nClear cell renal cell carcinoma.", doc_id="ev_unmatched")
    res = verify_field(
        "perineural_invasion",
        {"value": "absent", "evidence": "Perineural invasion is completely absent in all blocks."},
        doc,
        cfg,
    )
    assert res.match_status == "unmatched"
    assert res.verified is False
    assert any(iss.code == "evidence_not_found" for iss in res.issues)


def test_negation_consistency_involved_vs_uninvolved_and_close_margin(cfg) -> None:
    doc = ingest_text(
        "Surgical margins: uninvolved by invasive carcinoma; closest distance is 1 mm from posterior margin.\n"
        "Deep margin is close (1.5 mm) but uninvolved.\n"
        "Anterior margin: involved by carcinoma.\n"
        "Lymphovascular invasion: not identified.\n"
        "Perineural invasion: present.\n"
        "Regional lymph nodes: 0 of 14 positive for metastatic carcinoma.\n"
        "No lymph nodes submitted (pNX).\n",
        doc_id="neg_test",
    )

    # "uninvolved" must NOT validate "positive"
    r_bad_pos = verify_field(
        "margin_status",
        {"value": "positive", "evidence": "Surgical margins: uninvolved by invasive carcinoma"},
        doc,
        cfg,
    )
    assert r_bad_pos.verified is False
    assert any(i.code == "negation_mismatch" for i in r_bad_pos.issues)

    # "involved" must NOT validate "negative"
    r_bad_neg = verify_field(
        "margin_status",
        {"value": "negative", "evidence": "Anterior margin: involved by carcinoma."},
        doc,
        cfg,
    )
    assert r_bad_neg.verified is False
    assert any(i.code == "negation_mismatch" for i in r_bad_neg.issues)

    # Close margin requires explicit word "close" ("closest distance" is NOT "close")
    r_bad_close = verify_field(
        "margin_status",
        {
            "value": "close",
            "evidence": "Surgical margins: uninvolved by invasive carcinoma; closest distance is 1 mm from posterior margin.",
        },
        doc,
        cfg,
    )
    assert r_bad_close.verified is False
    assert any(i.code == "close_margin_not_explicit" for i in r_bad_close.issues)

    r_good_close = verify_field(
        "margin_status",
        {"value": "close", "evidence": "Deep margin is close (1.5 mm) but uninvolved."},
        doc,
        cfg,
    )
    assert r_good_close.verified is True

    # "not identified" must NOT validate "present"
    r_lvi_bad = verify_field(
        "lymphovascular_invasion",
        {"value": "present", "evidence": "Lymphovascular invasion: not identified."},
        doc,
        cfg,
    )
    assert r_lvi_bad.verified is False
    assert any(i.code == "negation_mismatch" for i in r_lvi_bad.issues)

    r_lvi_ok = verify_field(
        "lymphovascular_invasion",
        {"value": "absent", "evidence": "Lymphovascular invasion: not identified."},
        doc,
        cfg,
    )
    assert r_lvi_ok.verified is True

    # "0 of 14 positive" must validate negative and reject positive
    r_ln_neg = verify_field(
        "lymph_node_status",
        {"value": "negative", "evidence": "Regional lymph nodes: 0 of 14 positive for metastatic carcinoma."},
        doc,
        cfg,
    )
    assert r_ln_neg.verified is True

    r_ln_pos_bad = verify_field(
        "lymph_node_status",
        {"value": "positive", "evidence": "Regional lymph nodes: 0 of 14 positive for metastatic carcinoma."},
        doc,
        cfg,
    )
    assert r_ln_pos_bad.verified is False

    # Unassessed nodes (pNX) must NOT validate negative
    r_pnx = verify_field(
        "lymph_node_status",
        {"value": "negative", "evidence": "No lymph nodes submitted (pNX)."},
        doc,
        cfg,
    )
    assert r_pnx.verified is False
    assert any(i.code == "unassessed_not_negative" for i in r_pnx.issues)


def test_number_unit_grade_and_node_ratio_consistency(cfg) -> None:
    doc = ingest_text(
        "Tumor size: 3.2 x 2.1 x 1.5 cm invasive tumor.\n"
        "Lymph nodes: 2/18 axillary lymph nodes positive.\n"
        "Histologic grade: Gleason score 3+4=7.\n"
        "Nottingham histologic grade 2.\n"
        "Clinical stage: cT1b.\n"
        "Pathologic stage: pT2N1a.\n",
        doc_id="num_test",
    )

    # Matching largest dimension + unit passes
    assert verify_field(
        "tumor_size",
        {"value": 3.2, "unit": "cm", "evidence": "Tumor size: 3.2 x 2.1 x 1.5 cm invasive tumor."},
        doc,
        cfg,
    ).verified is True

    # Wrong unit (mm instead of cm) fails
    bad_unit = verify_field(
        "tumor_size",
        {"value": 3.2, "unit": "mm", "evidence": "Tumor size: 3.2 x 2.1 x 1.5 cm invasive tumor."},
        doc,
        cfg,
    )
    assert bad_unit.verified is False
    assert any(i.code == "number_unit_mismatch" for i in bad_unit.issues)

    # Non-largest dimension fails
    bad_dim = verify_field(
        "tumor_size",
        {"value": 1.5, "unit": "cm", "evidence": "Tumor size: 3.2 x 2.1 x 1.5 cm invasive tumor."},
        doc,
        cfg,
    )
    assert bad_dim.verified is False
    assert any(i.code == "not_largest_dimension" for i in bad_dim.issues)

    # Lymph node ratio positional enforcement (2/18 -> positive=2, examined=18)
    assert verify_field(
        "positive_lymph_nodes",
        {"value": 2, "evidence": "Lymph nodes: 2/18 axillary lymph nodes positive."},
        doc,
        cfg,
    ).verified is True
    assert verify_field(
        "examined_lymph_nodes",
        {"value": 18, "evidence": "Lymph nodes: 2/18 axillary lymph nodes positive."},
        doc,
        cfg,
    ).verified is True
    assert verify_field(
        "positive_lymph_nodes",
        {"value": 18, "evidence": "Lymph nodes: 2/18 axillary lymph nodes positive."},
        doc,
        cfg,
    ).verified is False

    # Gleason 3+4=7 -> grade_group_2 (NOT grade_group_3)
    assert verify_field(
        "histologic_grade",
        {"value": "grade_group_2", "evidence": "Histologic grade: Gleason score 3+4=7."},
        doc,
        cfg,
    ).verified is True
    assert verify_field(
        "histologic_grade",
        {"value": "grade_group_3", "evidence": "Histologic grade: Gleason score 3+4=7."},
        doc,
        cfg,
    ).verified is False

    # Nottingham grade 2 -> G2 (NOT G3)
    assert verify_field(
        "histologic_grade",
        {"value": "G2", "evidence": "Nottingham histologic grade 2."},
        doc,
        cfg,
    ).verified is True
    assert verify_field(
        "histologic_grade",
        {"value": "G3", "evidence": "Nottingham histologic grade 2."},
        doc,
        cfg,
    ).verified is False

    # Clinical cT1b rejected; explicit pT2N1a accepted
    assert verify_field(
        "pathologic_stage",
        {"value": "cT1b", "evidence": "Clinical stage: cT1b."},
        doc,
        cfg,
    ).verified is False
    assert verify_field(
        "pathologic_stage",
        {"value": "pT2N1a", "evidence": "Pathologic stage: pT2N1a."},
        doc,
        cfg,
    ).verified is True


def test_clear_cell_and_cross_topic_evidence_rejected(cfg) -> None:
    doc = ingest_text(
        "FINAL DIAGNOSIS:\n"
        "Clear cell renal cell carcinoma.\n"
        "Nottingham histologic grade 2.\n"
        "Lymphovascular invasion: Not identified.\n"
        "The proximal and duodenal resection edges are uninvolved by malignant cells.\n"
        "Well differentiated adenocarcinoma.\n",
        doc_id="topic_guard",
    )

    # Bare "clear" in "Clear cell renal cell carcinoma" must NOT verify negative findings
    assert verify_field(
        "margin_status",
        {"value": "negative", "evidence": "Clear cell renal cell carcinoma."},
        doc,
        cfg,
    ).verified is False
    assert verify_field(
        "lymphovascular_invasion",
        {"value": "absent", "evidence": "Clear cell renal cell carcinoma."},
        doc,
        cfg,
    ).verified is False
    assert verify_field(
        "positive_lymph_nodes",
        {"value": 0, "evidence": "Clear cell renal cell carcinoma."},
        doc,
        cfg,
    ).verified is False

    # Cross-topic evidence must fail with evidence_topic_mismatch
    r_xt = verify_field(
        "margin_status",
        {"value": "negative", "evidence": "Lymphovascular invasion: Not identified."},
        doc,
        cfg,
    )
    assert r_xt.verified is False
    assert any(i.code == "evidence_topic_mismatch" for i in r_xt.issues)

    r_node = verify_field(
        "examined_lymph_nodes",
        {"value": 2, "evidence": "Nottingham histologic grade 2."},
        doc,
        cfg,
    )
    assert r_node.verified is False
    assert any(i.code == "evidence_topic_mismatch" for i in r_node.issues)

    # Plural "resection edges" is valid margin evidence
    assert verify_field(
        "margin_status",
        {
            "value": "negative",
            "evidence": "The proximal and duodenal resection edges are uninvolved by malignant cells.",
        },
        doc,
        cfg,
    ).verified is True

    # Per ANNOTATION_GUIDE.md: "well differentiated" maps to G1, NOT "low"
    assert verify_field(
        "histologic_grade",
        {"value": "low", "evidence": "Well differentiated adenocarcinoma."},
        doc,
        cfg,
    ).verified is False


def test_exact_match_prefers_last_word_boundary_occurrence(cfg) -> None:
    doc = ingest_text(
        "FROZEN SECTION: Margins negative.\n"
        "FINAL DIAGNOSIS: Margins negative.\n",
        doc_id="last_occ",
    )
    res = verify_field(
        "margin_status",
        {"value": "negative", "evidence": "Margins negative."},
        doc,
        cfg,
    )
    assert res.verified is True
    assert res.raw_span is not None
    # Should highlight the second (FINAL DIAGNOSIS) occurrence, not FROZEN SECTION
    assert res.raw_span[0] > doc.raw_text.index("FINAL DIAGNOSIS")

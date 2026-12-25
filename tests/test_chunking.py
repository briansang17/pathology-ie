"""Unit tests for Option 3 section-based chunking and deterministic precedence merge."""

from __future__ import annotations

from pathology_ie.chunking import (
    DocumentChunk,
    chunk_document_by_sections,
    merge_chunk_results,
    needs_chunking,
)
from pathology_ie.config import load_config
from pathology_ie.ingestion import ingest_text
from pathology_ie.ollama_client import RuntimeMetadata
from pathology_ie.pipeline import PipelineResult
from pathology_ie.schema import FIELD_NAMES, empty_field_dict


def _make_result(doc_id: str, overrides: dict) -> PipelineResult:
    fields = {f: empty_field_dict(f) for f in FIELD_NAMES}
    fields.update(overrides)
    return PipelineResult(
        doc_id=doc_id,
        configuration="agentic",
        status="ok",
        runtime_metadata=RuntimeMetadata("0.30.7", "qwen3.5:4b", "sha256:test", 0.0, 42, 4096, True, "1.0.0"),
        fields=fields,
    )


def test_chunking_triggers_only_when_exceeding_num_ctx() -> None:
    cfg = load_config()
    short_doc = ingest_text("FINAL DIAGNOSIS:\nInvasive ductal carcinoma.\n", doc_id="short")
    assert needs_chunking(short_doc, cfg) is False

    long_body = (
        "CLINICAL HISTORY:\n" + ("Routine surgical follow-up note. " * 250) + "\n\n"
        "GROSS DESCRIPTION:\n" + ("Tissue fragment examined in formalin. " * 250) + "\n\n"
        "FINAL DIAGNOSIS:\nLymphovascular invasion: Absent.\n\n"
        "ADDENDUM:\nLymphovascular invasion: Present.\n"
    )
    long_doc = ingest_text(long_body, doc_id="long")
    assert needs_chunking(long_doc, cfg) is True
    chunks = chunk_document_by_sections(long_doc, cfg)
    assert len(chunks) >= 2
    assert chunks[-1].max_authority == 4  # ADDENDUM authority


def test_merge_prefers_addendum_and_worst_case_polarity() -> None:
    cfg = load_config()
    raw = (
        "FINAL DIAGNOSIS:\n"
        "Lymphovascular invasion: Absent.\n"
        "Surgical margins: negative.\n\n"
        "ADDENDUM:\n"
        "Lymphovascular invasion: Present.\n"
        "Surgical margins: positive.\n"
    )
    doc = ingest_text(raw, doc_id="merge_test")
    c0 = DocumentChunk(0, 2, ("FINAL DIAGNOSIS",), 3, "FINAL DIAGNOSIS:\nLymphovascular invasion: Absent.\nSurgical margins: negative.")
    c1 = DocumentChunk(1, 2, ("ADDENDUM",), 4, "ADDENDUM:\nLymphovascular invasion: Present.\nSurgical margins: positive.")

    r0 = _make_result(
        "merge_test_c0",
        {
            "lymphovascular_invasion": {"value": "absent", "evidence": "Lymphovascular invasion: Absent."},
            "margin_status": {"value": "negative", "evidence": "Surgical margins: negative."},
        },
    )
    r1 = _make_result(
        "merge_test_c1",
        {
            "lymphovascular_invasion": {"value": "present", "evidence": "Lymphovascular invasion: Present."},
            "margin_status": {"value": "positive", "evidence": "Surgical margins: positive."},
        },
    )
    merged, val = merge_chunk_results(doc, [c0, c1], [r0, r1], cfg)
    assert merged["lymphovascular_invasion"]["value"] == "present"
    assert merged["margin_status"]["value"] == "positive"
    assert val["lymphovascular_invasion"]["verified"] is True
    assert val["margin_status"]["verified"] is True


def test_chunk_text_has_no_synthetic_section_prefix_and_merges_ln_atomically() -> None:
    cfg = load_config()
    long_body = (
        "FINAL DIAGNOSIS:\n"
        + ("Detailed surgical pathology finding sentence. " * 250)
        + "\nLymph nodes: 1/12 axillary lymph nodes positive.\n\n"
        "ADDENDUM:\n"
        "Lymph nodes: 2/10 axillary lymph nodes positive.\n"
    )
    long_doc = ingest_text(long_body, doc_id="verbatim_chunks")
    chunks = chunk_document_by_sections(long_doc, cfg)
    assert len(chunks) >= 2
    assert not any(c.text.startswith("[") for c in chunks)
    # Chunk 0's first sentence exists verbatim in original normalized text
    first_line = chunks[0].text.splitlines()[0]
    assert first_line in long_doc.normalized_text

    # Atomic LN merge: even if chunk 0 had higher examined=12 and chunk 1 had positive=2, examined=10,
    # coupled LN fields MUST all come from chunk 1 (ADDENDUM), never mixing positive=2 & examined=12!
    c0 = DocumentChunk(0, 2, ("FINAL DIAGNOSIS",), 3, "Lymph nodes: 1/12 axillary lymph nodes positive.")
    c1 = DocumentChunk(1, 2, ("ADDENDUM",), 4, "Lymph nodes: 2/10 axillary lymph nodes positive.")
    r0 = _make_result(
        "ln_c0",
        {
            "lymph_node_status": {"value": "positive", "evidence": "1/12 axillary lymph nodes positive."},
            "positive_lymph_nodes": {"value": 1, "evidence": "1/12 axillary lymph nodes positive."},
            "examined_lymph_nodes": {"value": 12, "evidence": "1/12 axillary lymph nodes positive."},
        },
    )
    r1 = _make_result(
        "ln_c1",
        {
            "lymph_node_status": {"value": "positive", "evidence": "2/10 axillary lymph nodes positive."},
            "positive_lymph_nodes": {"value": 2, "evidence": "2/10 axillary lymph nodes positive."},
            "examined_lymph_nodes": {"value": 10, "evidence": "2/10 axillary lymph nodes positive."},
        },
    )
    merged, val = merge_chunk_results(long_doc, [c0, c1], [r0, r1], cfg)
    assert merged["positive_lymph_nodes"]["value"] == 2
    assert merged["examined_lymph_nodes"]["value"] == 10
    assert val["positive_lymph_nodes"]["verified"] is True
    assert val["examined_lymph_nodes"]["verified"] is True

"""Unit tests for TXT/JSON ingestion, unique IDs, whitespace normalization, and raw offset mapping."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pathology_ie.ingestion import (
    IngestionError,
    ingest_file,
    ingest_path,
    ingest_text,
    normalize_text,
    normalize_with_offsets,
)


def test_normalize_with_offsets_preserves_exact_raw_slices() -> None:
    raw = (
        "  \r\n  FINAL   DIAGNOSIS:\t\t\r\n"
        "Tumor\u00a0\u00a0size:   2.4   cm  \r\n\r\n\r\n\r\n"
        "  Margins:\tUninvolved  by   carcinoma.  \r\n  "
    )
    doc = ingest_text(raw, doc_id="offset_test")

    assert doc.raw_text == raw
    assert "\r" not in doc.normalized_text
    assert "\t" not in doc.normalized_text
    assert "\u00a0" not in doc.normalized_text
    assert "\n\n\n" not in doc.normalized_text
    assert len(doc.norm_to_raw) == len(doc.normalized_text)

    # Check exact round-trip mapping for single-line & multi-line spans
    target1 = "Tumor size: 2.4 cm"
    start1 = doc.normalized_text.index(target1)
    raw_slice1 = doc.slice_raw_for_norm_span(start1, start1 + len(target1))
    assert raw_slice1 == "Tumor\u00a0\u00a0size:   2.4   cm"
    assert normalize_text(raw_slice1) == target1

    target2 = "Tumor size: 2.4 cm\n\nMargins: Uninvolved by carcinoma."
    start2 = doc.normalized_text.index(target2)
    raw_slice2 = doc.slice_raw_for_norm_span(start2, start2 + len(target2))
    assert raw_slice2 == "Tumor\u00a0\u00a0size:   2.4   cm  \r\n\r\n\r\n\r\n  Margins:\tUninvolved  by   carcinoma."
    assert normalize_text(raw_slice2) == target2


def test_offset_monotonicity_for_every_character() -> None:
    raw = "A   B\r\n\r\n\r\nC\tD\u00a0E"
    norm, offsets = normalize_with_offsets(raw)
    assert len(norm) == len(offsets)
    for idx, (s, e) in enumerate(offsets):
        assert 0 <= s < e <= len(raw)
        if idx > 0:
            assert s >= offsets[idx - 1][1]


def test_ingest_txt_and_json_assigns_unique_ids(tmp_path: Path) -> None:
    txt_file = tmp_path / "case_a.txt"
    txt_file.write_text("FINAL DIAGNOSIS:\nInvasive ductal carcinoma.\n", encoding="utf-8")

    json_single = tmp_path / "case_b.json"
    json_single.write_text(
        json.dumps({"doc_id": "custom_b", "report_text": "Margins: negative."}),
        encoding="utf-8",
    )

    json_list = tmp_path / "case_batch.json"
    json_list.write_text(
        json.dumps(
            [
                {"id": "custom_b", "text": "Duplicate ID test report 1."},
                {"text": "Auto ID report 2."},
            ]
        ),
        encoding="utf-8",
    )

    docs = ingest_path(tmp_path)
    assert len(docs) == 4
    doc_ids = [d.doc_id for d in docs]
    assert len(set(doc_ids)) == 4, f"Expected 4 unique doc IDs, got {doc_ids}"
    assert "case_a" in doc_ids
    assert "custom_b" in doc_ids


def test_ingest_errors_on_empty_or_unsupported(tmp_path: Path) -> None:
    bad = tmp_path / "notes.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(IngestionError):
        ingest_file(bad)

    with pytest.raises(IngestionError):
        ingest_text("   \r\n\t ")

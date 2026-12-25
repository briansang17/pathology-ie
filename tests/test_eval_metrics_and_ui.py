"""Unit tests for eval_metrics.py and Streamlit app.py helper functions."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from pathology_ie.eval_metrics import (
    bootstrap_ci,
    compute_categorical_metrics,
    compute_repair_impact,
    fields_match,
    normalize_string_value,
)
from pathology_ie.ingestion import IngestionError, MAX_FILE_BYTES, ingest_text
from pathology_ie.ollama_client import RuntimeMetadata
from pathology_ie.pipeline import PipelineResult
from pathology_ie.schema import FIELD_NAMES, empty_field_dict
from pathology_ie.verification import FieldValidationResult

ROOT = Path(__file__).resolve().parents[1]


def _load_app_module():
    spec = importlib.util.spec_from_file_location("pathology_ie_app", ROOT / "app.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_eval_metrics_stage_compact_and_prefix_equivalence() -> None:
    assert normalize_string_value("pT1a pN0", "pathologic_stage") == "pt1apn0"
    assert normalize_string_value("pT1aN0", "pathologic_stage") == "pt1apn0"
    assert normalize_string_value("Stage pT1a pN0", "pathologic_stage") == "pt1apn0"
    assert normalize_string_value("Stage IIA", "pathologic_stage") == "stageiia"
    assert fields_match("pathologic_stage", {"value": "pT1a pN0"}, {"value": "pT1aN0"})
    assert fields_match("pathologic_stage", {"value": "pT1c pN0"}, {"value": "Stage pT1c pN0"})


def test_eval_metrics_categorical_bootstrap_and_repair_impact() -> None:
    mean, lo, hi = bootstrap_ci([0.8, 0.9, 1.0, 0.7], n_resamples=200, seed=42)
    assert lo <= mean <= hi

    cm = compute_categorical_metrics(["negative", "positive", "negative"], ["negative", "positive", "positive"])
    assert 0.0 <= cm["macro_f1"] <= 1.0
    assert cm["class_counts"]["negative"] == 2

    gt = {"d1": {f: empty_field_dict(f) for f in FIELD_NAMES}}
    gt["d1"]["margin_status"] = {"value": "negative", "evidence": "Margins negative."}
    gt["d1"]["tumor_size"] = {"value": 20.0, "unit": "mm", "evidence": "2.0 cm"}

    before = {"d1": {f: empty_field_dict(f) for f in FIELD_NAMES}}
    before["d1"]["margin_status"] = {"value": "positive", "evidence": "Margins negative."}
    before["d1"]["tumor_size"] = {"value": 20.0, "unit": "mm", "evidence": "2.0 cm"}

    after = {"d1": {f: empty_field_dict(f) for f in FIELD_NAMES}}
    after["d1"]["margin_status"] = {"value": "negative", "evidence": "Margins negative."}
    after["d1"]["tumor_size"] = {"value": 10.0, "unit": "mm", "evidence": "2.0 cm"}

    rep = compute_repair_impact(gt, before, after)
    assert rep["fields_fixed"] == 1
    assert rep["fields_regressed"] == 1
    assert rep["net_gain"] == 0


def test_app_helpers_upload_doc_id_size_cap_highlights_and_waterfall() -> None:
    app = _load_app_module()

    class _FakeUpload:
        def __init__(self, name: str, content: bytes) -> None:
            self.name = name
            self._content = content

        def getvalue(self) -> bytes:
            return self._content

    docs = app._load_uploaded_docs(_FakeUpload("my_report_42.txt", b"Diagnosis: Carcinoma."))
    assert len(docs) == 1
    assert docs[0].doc_id == "my_report_42"

    with pytest.raises(IngestionError, match="MAX_FILE_BYTES"):
        app._load_uploaded_docs(_FakeUpload("huge.txt", b"X" * (MAX_FILE_BYTES + 1)))

    doc = ingest_text("Margins: negative for tumor.", doc_id="ui_doc")
    res = PipelineResult(
        doc_id="ui_doc",
        configuration="agentic",
        status="ok",
        runtime_metadata=RuntimeMetadata("0.30.7", "qwen3.5:4b", "sha256:abc", 0.0, 42, 4096, True, "1.0.0"),
        fields={f: empty_field_dict(f) for f in FIELD_NAMES},
        validation_results={
            "margin_status": FieldValidationResult(
                field="margin_status",
                value="negative",
                evidence="Margins: negative for tumor.",
                match_status="exact",
                verified=True,
                raw_span=(0, 28),
            )
        },
    )
    assert app._field_status("margin_status", {"value": "negative", "evidence": "Margins: negative for tumor."}, res) == "verified"
    html_out = app._render_highlighted_report(doc, res)
    assert "<mark" in html_out
    assert "Margins: negative for tumor." in html_out

    wf = app._render_trace_waterfall(
        {
            "spans": [
                {
                    "span_id": "s1",
                    "parent_span_id": None,
                    "name": "pipeline.v3",
                    "kind": "pipeline",
                    "status": "ok",
                    "duration_ms": 100.0,
                    "attributes": {"num_ctx": 4096},
                }
            ]
        }
    )
    assert "pipeline.v3" in wf


def test_app_escapes_malformed_tumor_size_unit_html(monkeypatch) -> None:
    app = _load_app_module()
    captured_html: list[str] = []

    class _Col:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def metric(self, *args, **kwargs):
            return None

    def _fake_columns(spec):
        n = spec if isinstance(spec, int) else len(spec)
        return [_Col() for _ in range(n)]

    monkeypatch.setattr(app.st, "columns", _fake_columns)
    monkeypatch.setattr(app.st, "caption", lambda *a, **k: None)
    monkeypatch.setattr(app.st, "subheader", lambda *a, **k: None)
    monkeypatch.setattr(app.st, "info", lambda *a, **k: None)
    monkeypatch.setattr(app.st, "warning", lambda *a, **k: None)
    monkeypatch.setattr(app.st, "divider", lambda *a, **k: None)
    monkeypatch.setattr(app.st, "download_button", lambda *a, **k: None)
    monkeypatch.setattr(
        app.st,
        "markdown",
        lambda body, **k: captured_html.append(str(body)),
    )

    doc = ingest_text("Tumor size: 2.4 cm", doc_id="xss_doc")
    fields = {f: empty_field_dict(f) for f in FIELD_NAMES}
    fields["tumor_size"] = {
        "value": 2.4,
        "unit": "<script>alert(1)</script>",
        "raw_value": 2.4,
        "raw_unit": "<img src=x onerror=alert(1)>",
        "evidence": "Tumor size: 2.4 cm",
    }
    res = PipelineResult(
        doc_id="xss_doc",
        configuration="baseline",
        status="ok",
        runtime_metadata=RuntimeMetadata("0.30.7", "qwen3.5:4b", "sha256:abc", 0.0, 42, 4096, True, "1.0.0"),
        fields=fields,
    )
    app._render_extraction_tab(doc, res)
    joined = "\n".join(captured_html)
    assert "<script>alert(1)</script>" not in joined
    assert "<img src=x onerror=alert(1)>" not in joined
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in joined
    assert "&lt;img src=x onerror=alert(1)&gt;" in joined

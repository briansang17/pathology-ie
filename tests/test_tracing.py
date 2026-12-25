"""Unit tests for 100%-local LLMOps tracing and SQLite persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

from pathology_ie.config import load_config
from pathology_ie.ingestion import ingest_text
from pathology_ie.ollama_client import LLMCallResult, RuntimeMetadata, estimate_prompt_tokens
from pathology_ie.schema import FIELD_NAMES, empty_field_dict
from pathology_ie.tracing import LocalTraceRecorder, SQLiteTraceStore, hash_prompt
from pathology_ie.v3 import run_v3_document

ROOT = Path(__file__).resolve().parents[1]
CFG_V3 = load_config(ROOT / "configs" / "config_v3.yaml")


class _StubV3Client:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)

    def get_runtime_metadata(self, model_key_or_tag: str) -> RuntimeMetadata:
        return RuntimeMetadata(
            ollama_version="0.30.7-test",
            model_tag=model_key_or_tag,
            model_digest="sha256:tracev3digest",
            temperature=0.0,
            seed=42,
            num_ctx=4096,
            think_disabled=True,
            config_version="3.0.0",
        )

    def chat_v3(
        self,
        *,
        model_key_or_tag: str,
        messages: Sequence[Mapping[str, str]],
        response_schema: dict[str, Any] | None = None,
        expected_output_tokens: int | None = None,
        num_ctx_override: int | None = None,
        num_predict: int | None = None,
    ) -> LLMCallResult:
        payload = self._responses.pop(0) if self._responses else {}
        return LLMCallResult(
            content=json.dumps(payload),
            model_tag=model_key_or_tag,
            model_digest="sha256:tracev3digest",
            ollama_version="0.30.7-test",
            think_disabled=True,
            prompt_eval_count=estimate_prompt_tokens(messages),
            eval_count=48,
            done_reason="stop",
            latency_ms=12.5,
            estimated_prompt_tokens=estimate_prompt_tokens(messages),
        )

    def chat(self, **kwargs: Any) -> LLMCallResult:
        return self.chat_v3(**kwargs)

    def unload_model(self, model_tag: str | None = None) -> None:
        return None


def test_hash_prompt_is_deterministic_and_sensitive_to_changes() -> None:
    m1 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]
    m2 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello"}]
    m3 = [{"role": "system", "content": "sys"}, {"role": "user", "content": "world"}]
    h1 = hash_prompt(m1)
    assert len(h1) == 12
    assert h1 == hash_prompt(m2)
    assert h1 != hash_prompt(m3)


def test_trace_recorder_nested_spans_and_error_recording() -> None:
    rec = LocalTraceRecorder(doc_id="doc_1", workflow="agentic_v3", model_tag="qwen3.5:4b")
    with pytest.raises(ValueError, match="boom"):
        with rec.span("pipeline.v3", kind="pipeline") as root:
            with rec.span("node.extract", kind="node") as child:
                assert child.parent_span_id == root.span_id
                raise ValueError("boom")

    data = rec.to_dict(summary={"status": "failed"})
    assert data["trace_id"] == rec.trace_id
    assert len(data["spans"]) == 2
    by_name = {s["name"]: s for s in data["spans"]}
    assert by_name["pipeline.v3"]["parent_span_id"] is None
    assert by_name["node.extract"]["parent_span_id"] == by_name["pipeline.v3"]["span_id"]
    assert by_name["node.extract"]["status"] == "error"
    assert "boom" in by_name["node.extract"]["attributes"]["error"]
    assert by_name["pipeline.v3"]["status"] == "error"
    assert by_name["pipeline.v3"]["duration_ms"] >= 0.0


def test_sqlite_trace_store_round_trip_and_feedback(tmp_path: Path) -> None:
    store = SQLiteTraceStore(tmp_path / "traces.db")
    rec = LocalTraceRecorder(doc_id="doc_store", workflow="agentic_v3", model_tag="qwen3.5:4b")
    with rec.span("pipeline.v3", kind="pipeline"):
        with rec.span("node.validate", kind="node", attributes={"verified_count": 10}):
            pass
    trace_dict = rec.to_dict(
        summary={
            "status": "ok",
            "model_digest": "sha256:abc",
            "doc_tier": "auto_accept",
            "total_latency_ms": 123.4,
            "total_llm_calls": 1,
            "total_prompt_tokens": 700,
            "total_eval_tokens": 90,
            "unresolved_count": 0,
        }
    )
    store.record_trace(trace_dict)

    recent = store.list_recent_traces(limit=10)
    assert len(recent) == 1
    assert recent[0]["trace_id"] == rec.trace_id
    assert recent[0]["doc_tier"] == "auto_accept"

    loaded = store.get_trace(rec.trace_id)
    assert loaded is not None
    assert len(loaded["spans"]) == 2

    fb_id = store.record_feedback(rec.trace_id, "margin_status", "accept", "Exact match verified")
    assert fb_id > 0
    fb_rows = store.list_feedback(rec.trace_id)
    assert len(fb_rows) == 1
    assert fb_rows[0]["field_name"] == "margin_status"
    assert fb_rows[0]["verdict"] == "accept"


def test_run_v3_document_emits_nested_trace_and_persists(tmp_path: Path) -> None:
    doc = ingest_text(
        "Diagnosis: Invasive ductal carcinoma of left breast.\n"
        "Margins: Posterior margin is close (0.5 mm) but uninvolved.",
        doc_id="trace_e2e",
    )
    init_resp = {f: empty_field_dict(f) for f in FIELD_NAMES}
    init_resp["tumor_type"] = {
        "value": "Invasive ductal carcinoma",
        "evidence": "Invasive ductal carcinoma of left breast.",
    }
    init_resp["margin_status"] = {
        "value": "negative",
        "evidence": "Posterior margin is close (0.5 mm) but uninvolved.",
    }
    repair_resp = {
        "margin_status": {
            "value": "close",
            "evidence": "Posterior margin is close (0.5 mm) but uninvolved.",
        }
    }

    store = SQLiteTraceStore(tmp_path / "e2e_traces.db")
    client = _StubV3Client([init_resp, repair_resp])
    res = run_v3_document(doc, "qwen3.5:4b", CFG_V3, client, trace_store=store)

    assert res.status == "ok"
    assert res.fields["margin_status"]["value"] == "close"
    assert res.trace is not None

    span_names = [s["name"] for s in res.trace["spans"]]
    assert "pipeline.v3" in span_names
    assert "node.extract" in span_names
    assert "ollama.generate.extract" in span_names
    assert "node.validate" in span_names
    assert "node.review" in span_names
    assert "node.repair" in span_names
    assert "ollama.generate.repair.att1" in span_names

    # Verify parent/child linkage and LLM attributes
    by_id = {s["span_id"]: s for s in res.trace["spans"]}
    llm_ext = next(s for s in res.trace["spans"] if s["name"] == "ollama.generate.extract")
    assert by_id[llm_ext["parent_span_id"]]["name"] == "node.extract"
    assert llm_ext["attributes"]["prompt_hash"]
    assert llm_ext["attributes"]["eval_count"] == 48
    assert llm_ext["attributes"]["model_digest"] == "sha256:tracev3digest"

    # Verify persistence
    recent = store.list_recent_traces()
    assert len(recent) == 1
    assert recent[0]["trace_id"] == res.trace["trace_id"]
    assert recent[0]["total_llm_calls"] == 2

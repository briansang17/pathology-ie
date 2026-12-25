"""Unit tests for Review rules, missed-finding triggers, differentiated Attempt 1 vs 2 repair, and Config 2 reuse."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

import pytest

from pathology_ie.config import load_config
from pathology_ie.ingestion import ingest_text
from pathology_ie.ollama_client import LLMCallResult, RuntimeMetadata
from pathology_ie.pipeline import PathologyPipeline
from pathology_ie.review import check_cross_field_rules, check_missed_findings
from pathology_ie.schema import FIELD_NAMES, empty_field_dict
from pathology_ie.verification import validate_all_fields


class ScriptedLLMClient:
    """Deterministic mock LLM client recording every prompt and schema sent to it."""

    def __init__(self, responses: list[dict[str, Any] | str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.unloaded: list[str] = []

    def get_runtime_metadata(self, model_key_or_tag: str) -> RuntimeMetadata:
        return RuntimeMetadata(
            ollama_version="0.30.7-test",
            model_tag=model_key_or_tag,
            model_digest="sha256:testdigest0001",
            temperature=0.0,
            seed=42,
            num_ctx=4096,
            think_disabled=True,
            config_version="1.0.0",
        )

    def chat(
        self,
        *,
        model_key_or_tag: str,
        messages: Sequence[Mapping[str, str]],
        response_schema: dict[str, Any] | None = None,
        expected_output_tokens: int | None = None,
    ) -> LLMCallResult:
        self.calls.append(
            {
                "model": model_key_or_tag,
                "messages": [dict(m) for m in messages],
                "response_schema": response_schema,
                "expected_output_tokens": expected_output_tokens,
            }
        )
        if not self._responses:
            raise AssertionError("ScriptedLLMClient ran out of scripted responses")
        nxt = self._responses.pop(0)
        content = nxt if isinstance(nxt, str) else json.dumps(nxt)
        return LLMCallResult(
            content=content,
            model_tag=model_key_or_tag,
            model_digest="sha256:testdigest0001",
            ollama_version="0.30.7-test",
            think_disabled=True,
            prompt_eval_count=120,
            eval_count=64,
            done_reason="stop",
            latency_ms=12.5,
        )

    def unload_model(self, model_tag: str | None = None) -> None:
        if model_tag:
            self.unloaded.append(model_tag)


def _blank_12() -> dict[str, dict[str, Any]]:
    return {f: empty_field_dict(f) for f in FIELD_NAMES}


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def test_cross_field_lymph_node_rules(cfg) -> None:
    doc = ingest_text(
        "Regional lymph nodes: 2/18 positive. Also 0 of 10 negative. 5 of 3 invalid.",
        doc_id="cross_ln",
    )

    # Rule 1: positive > examined
    f1 = _blank_12()
    f1["lymph_node_status"] = {"value": "positive", "evidence": "2/18 positive."}
    f1["positive_lymph_nodes"] = {"value": 5, "evidence": "5 of 3 invalid."}
    f1["examined_lymph_nodes"] = {"value": 3, "evidence": "5 of 3 invalid."}
    v1 = validate_all_fields(f1, doc, cfg)
    c1 = check_cross_field_rules(v1, cfg)
    assert any(i.code == "positive_exceeds_examined" for i in c1["positive_lymph_nodes"])
    assert any(i.code == "positive_exceeds_examined" for i in c1["examined_lymph_nodes"])
    assert any(i.code == "positive_exceeds_examined" for i in c1["lymph_node_status"])

    # Rule 2: positive > 0 requires status == "positive"
    f2 = _blank_12()
    f2["lymph_node_status"] = {"value": "negative", "evidence": "0 of 10 negative."}
    f2["positive_lymph_nodes"] = {"value": 2, "evidence": "2/18 positive."}
    f2["examined_lymph_nodes"] = {"value": 18, "evidence": "2/18 positive."}
    v2 = validate_all_fields(f2, doc, cfg)
    c2 = check_cross_field_rules(v2, cfg)
    assert any(i.code == "positive_nodes_require_positive_status" for i in c2["lymph_node_status"])

    # Rule 3: positive == 0 and examined > 0 requires status == "negative"
    f3 = _blank_12()
    f3["lymph_node_status"] = {"value": None, "evidence": None}
    f3["positive_lymph_nodes"] = {"value": 0, "evidence": "0 of 10 negative."}
    f3["examined_lymph_nodes"] = {"value": 10, "evidence": "0 of 10 negative."}
    v3 = validate_all_fields(f3, doc, cfg)
    c3 = check_cross_field_rules(v3, cfg)
    assert any(
        i.code == "zero_positive_examined_requires_negative_status"
        for i in c3["lymph_node_status"]
    )


def test_missed_finding_keyword_triggers_from_config(cfg) -> None:
    doc = ingest_text(
        "FINAL DIAGNOSIS:\n"
        "LVI: present.\n"
        "PNI: absent.\n"
        "Surgical margin is negative.\n"
        "Nottingham grade 2.\n"
        "Pathologic stage pT2N0.\n",
        doc_id="missed_kw",
    )
    val = validate_all_fields(_blank_12(), doc, cfg)
    missed = check_missed_findings(val, doc, cfg)
    for expected in (
        "lymphovascular_invasion",
        "perineural_invasion",
        "margin_status",
        "histologic_grade",
        "pathologic_stage",
    ):
        assert any(i.code == "missed_finding_keyword" for i in missed[expected]), f"Expected trigger for {expected}"
    # No lymph node keywords in text -> must NOT trigger
    assert missed["lymph_node_status"] == []
    assert missed["positive_lymph_nodes"] == []


def test_differentiated_attempt1_vs_attempt2_repair_no_faulty_feedback_and_unresolved(cfg) -> None:
    report = (
        "CLINICAL HISTORY:\n"
        "Patient presents for routine surgical excision.\n\n"
        "GROSS DESCRIPTION:\n"
        "Specimen received in formalin labeled right excision.\n\n"
        "FINAL DIAGNOSIS:\n"
        "Tumor type: Invasive ductal carcinoma.\n"
        "Surgical margins: All surgical margins are uninvolved.\n"
        "Lymphovascular invasion: Present.\n"
        "Perineural invasion: Mentioned in clinical note only, not evaluated.\n"
    )
    doc = ingest_text(report, doc_id="repair_flow")

    # Initial extraction has:
    # - tumor_type: valid exact
    # - margin_status: FAULTY value ("positive" contradicting "uninvolved") -> fails Attempt 1 & Attempt 2 -> unresolved!
    # - lymphovascular_invasion: null (missed finding!) -> Attempt 1 returns null, Attempt 2 (passages) finds "present"!
    # - perineural_invasion: null (keyword present, genuinely not reported) -> Attempt 1 null, Attempt 2 null -> confirmed_null (NOT unresolved)!
    initial = _blank_12()
    initial["tumor_type"] = {"value": "Invasive ductal carcinoma", "evidence": "Tumor type: Invasive ductal carcinoma."}
    initial["margin_status"] = {
        "value": "positive",
        "evidence": "Surgical margins: All surgical margins are uninvolved.",
    }

    # Note: Config 2 (structured) makes 1 call; Validated reuses it (0 calls); Agentic reuses it + repair calls:
    # Round 1 (Attempt 1) repairs: margin_status, lymphovascular_invasion, perineural_invasion
    # Round 2 (Attempt 2) repairs: margin_status, lymphovascular_invasion, perineural_invasion
    scripted = [
        initial,  # Structured initial extraction
        # Attempt 1 responses (full_report):
        {"margin_status": {"value": "positive", "evidence": "Surgical margins: All surgical margins are uninvolved."}},
        {"lymphovascular_invasion": {"value": None, "evidence": None}},
        {"perineural_invasion": {"value": None, "evidence": None}},
        # Attempt 2 responses (keyword_passages only):
        {"margin_status": {"value": "positive", "evidence": "Hallucinated margin quote not in report."}},
        {"lymphovascular_invasion": {"value": "present", "evidence": "Lymphovascular invasion: Present."}},
        {"perineural_invasion": {"value": None, "evidence": None}},
    ]
    client = ScriptedLLMClient(scripted)
    pipeline = PathologyPipeline(cfg, client)

    structured_res, shared_initial = pipeline.run_structured(doc, "qwen3.5:2b")
    assert shared_initial is not None
    calls_after_structured = len(client.calls)
    assert calls_after_structured == 1

    # Validated (Ablation) MUST reuse exact initial extraction with ZERO new LLM calls
    validated_res = pipeline.run_validated(doc, "qwen3.5:2b", initial_extraction=shared_initial)
    assert len(client.calls) == calls_after_structured
    assert validated_res.initial_extraction_id == structured_res.initial_extraction_id
    assert len(validated_res.repair_trace) == 0
    assert validated_res.validation_results is not None
    assert validated_res.validation_results["margin_status"].verified is False

    # Agentic MUST reuse exact initial extraction (starts with 0 new extraction calls, only repair calls)
    agentic_res = pipeline.run_agentic(doc, "qwen3.5:2b", initial_extraction=shared_initial)
    assert agentic_res.initial_extraction_id == structured_res.initial_extraction_id
    assert len(agentic_res.repair_trace) == 6  # 3 fields x 2 attempts

    # Verify Attempt 1 vs Attempt 2 differentiation and strict isolation
    margin_traces = [t for t in agentic_res.repair_trace if t.fields == ["margin_status"]]
    assert len(margin_traces) == 2
    assert margin_traces[0].attempt == 1 and margin_traces[0].strategy == "full_report"
    assert margin_traces[1].attempt == 2 and margin_traces[1].strategy == "keyword_passages"
    # Attempt 2 prompt MUST contain only keyword-matched passage, NOT unrelated sections
    a1_user = margin_traces[0].prompt_messages[1]["content"]
    a2_user = margin_traces[1].prompt_messages[1]["content"]
    assert "CLINICAL HISTORY" in a1_user
    assert "CLINICAL HISTORY" not in a2_user
    assert "All surgical margins are uninvolved" in a2_user

    # Verify NO faulty value or full 12-field JSON was fed back in repair prompts
    for t in margin_traces:
        prompt_blob = "\n".join(m["content"] for m in t.prompt_messages)
        assert '"tumor_type"' not in prompt_blob
        assert '"perineural_invasion"' not in prompt_blob
        assert "Hallucinated margin quote" not in prompt_blob

    # Verify final outcomes:
    # 1. margin_status failed after 2 attempts -> set to null & marked unresolved, trace preserved
    assert agentic_res.fields["margin_status"]["value"] is None
    assert agentic_res.fields["margin_status"]["evidence"] is None
    assert "margin_status" in agentic_res.unresolved_fields

    # 2. lymphovascular_invasion recovered on Attempt 2 -> verified!
    assert agentic_res.fields["lymphovascular_invasion"]["value"] == "present"
    assert agentic_res.validation_results is not None
    assert agentic_res.validation_results["lymphovascular_invasion"].verified is True
    assert "lymphovascular_invasion" not in agentic_res.unresolved_fields

    # 3. perineural_invasion confirmed null on Attempt 2 -> valid null, NOT unresolved!
    assert agentic_res.fields["perineural_invasion"]["value"] is None
    assert "perineural_invasion" in agentic_res.confirmed_null_fields
    assert "perineural_invasion" not in agentic_res.unresolved_fields


def test_coupled_lymph_node_fields_repaired_together(cfg) -> None:
    doc = ingest_text(
        "FINAL DIAGNOSIS:\nRegional lymph nodes: 2 of 18 axillary lymph nodes positive for metastasis.\n",
        doc_id="coupled_ln",
    )
    initial = _blank_12()
    # Faulty cross-field state: positive=2, examined=18, but status="negative" (also polarity fail)
    initial["lymph_node_status"] = {"value": "negative", "evidence": "2 of 18 axillary lymph nodes positive for metastasis."}
    initial["positive_lymph_nodes"] = {"value": 2, "evidence": "2 of 18 axillary lymph nodes positive for metastasis."}
    initial["examined_lymph_nodes"] = {"value": 18, "evidence": "2 of 18 axillary lymph nodes positive for metastasis."}

    repaired_ln = {
        "lymph_node_status": {"value": "positive", "evidence": "2 of 18 axillary lymph nodes positive for metastasis."},
        "positive_lymph_nodes": {"value": 2, "evidence": "2 of 18 axillary lymph nodes positive for metastasis."},
        "examined_lymph_nodes": {"value": 18, "evidence": "2 of 18 axillary lymph nodes positive for metastasis."},
    }
    client = ScriptedLLMClient([initial, repaired_ln])
    pipeline = PathologyPipeline(cfg, client)
    _, shared = pipeline.run_structured(doc, "qwen3.5:2b")
    res = pipeline.run_agentic(doc, "qwen3.5:2b", initial_extraction=shared)

    assert len(res.repair_trace) == 1
    assert res.repair_trace[0].is_coupled is True
    assert set(res.repair_trace[0].fields) == {
        "lymph_node_status",
        "positive_lymph_nodes",
        "examined_lymph_nodes",
    }
    assert res.fields["lymph_node_status"]["value"] == "positive"
    assert res.fields["positive_lymph_nodes"]["value"] == 2
    assert res.fields["examined_lymph_nodes"]["value"] == 18
    assert res.unresolved_fields == []

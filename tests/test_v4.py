"""Unit tests for the v4 Hybrid pipeline (Stage-1 Deterministic Proposer + Stage-2 Selective LLM)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pathology_ie.config import load_config
from pathology_ie.ingestion import ingest_text
from pathology_ie.ollama_client import LLMCallResult, RuntimeMetadata
from pathology_ie.schema import empty_field_dict
from pathology_ie.v4 import propose_deterministic_fields_v4, run_v4_hybrid_document

CFG_V3 = load_config(Path(__file__).resolve().parents[1] / "configs" / "config_v3.yaml")


def test_v4_proposer_locks_verified_fields_and_respects_addendum() -> None:
    doc = ingest_text(
        "FINAL DIAGNOSIS:\n"
        "Invasive ductal carcinoma, Nottingham grade 2.\n"
        "Surgical margins: negative for carcinoma.\n"
        "Lymphovascular invasion: not identified.\n"
        "Perineural invasion: present.\n"
        "Sentinel lymph nodes: 0/2; Axillary lymph nodes: 1/12.\n"
        "ADDENDUM:\n"
        "On deeper levels, Nottingham grade revised to Grade 3.\n",
        doc_id="v4_prop_addendum",
    )
    prop = propose_deterministic_fields_v4(doc, CFG_V3)
    # Addendum overrides Final Diagnosis grade!
    assert prop.locked_fields["histologic_grade"]["value"] == "G3"
    assert prop.locked_fields["margin_status"]["value"] == "negative"
    assert prop.locked_fields["lymphovascular_invasion"]["value"] == "absent"
    assert prop.locked_fields["perineural_invasion"]["value"] == "present"
    # Multi-station sum 0/2 + 1/12 -> 1/14 positive!
    assert prop.locked_fields["positive_lymph_nodes"]["value"] == 1
    assert prop.locked_fields["examined_lymph_nodes"]["value"] == 14
    assert prop.locked_fields["lymph_node_status"]["value"] == "positive"


def test_v4_proposer_abstains_on_ambiguous_or_pnx_or_boilerplate() -> None:
    doc = ingest_text(
        "CLINICAL HISTORY:\nPrior biopsy showed Grade 1 carcinoma.\n"
        "FINAL DIAGNOSIS:\nComplete excision recommended for margin and staging evaluation.\n"
        "Lymph nodes: pNX (not sampled).\n",
        doc_id="v4_prop_abstain",
    )
    prop = propose_deterministic_fields_v4(doc, CFG_V3)
    assert "margin_status" not in prop.locked_fields
    assert "lymph_node_status" not in prop.locked_fields
    assert "positive_lymph_nodes" not in prop.locked_fields
    assert "examined_lymph_nodes" not in prop.locked_fields


def test_v4_hybrid_requests_only_remaining_subset_from_llm() -> None:
    doc = ingest_text(
        "FINAL DIAGNOSIS:\n"
        "Invasive ductal carcinoma of left breast, upper outer quadrant, measuring 2.4 cm.\n"
        "Histologic grade: G2.\n"
        "Margins: R0 (negative).\n"
        "Lymphovascular invasion: L0.\n"
        "Perineural invasion: Pn0.\n"
        "Lymph nodes: 0/12 lymph nodes positive (pN0).\n"
        "Pathologic stage: pT2 pN0.\n",
        doc_id="v4_hybrid_subset",
    )

    class _SubsetSpyClient:
        def __init__(self) -> None:
            self.requested_field_sets: list[list[str]] = []

        def get_runtime_metadata(self, model_key_or_tag: str) -> RuntimeMetadata:
            return RuntimeMetadata(
                ollama_version="0.30.7-mock",
                model_tag=model_key_or_tag,
                model_digest="sha256:mockv4",
                temperature=0.0,
                seed=42,
                num_ctx=4096,
                think_disabled=True,
                config_version="3.0.0",
                timestamp_utc="2026-01-01T00:00:00Z",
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
            props = sorted((response_schema or {}).get("properties", {}).keys())
            self.requested_field_sets.append(props)
            payload = {f: empty_field_dict(f) for f in props}
            if "tumor_type" in payload:
                payload["tumor_type"] = {"value": "invasive ductal carcinoma", "evidence": "Invasive ductal carcinoma"}
            if "tumor_site" in payload:
                payload["tumor_site"] = {"value": "left breast, upper outer quadrant", "evidence": "left breast, upper outer quadrant"}
            if "tumor_size" in payload:
                payload["tumor_size"] = {"value": 2.4, "unit": "cm", "evidence": "measuring 2.4 cm"}
            if "pathologic_stage" in payload:
                payload["pathologic_stage"] = {"value": "pT2 pN0", "evidence": "pT2 pN0"}
            return LLMCallResult(
                content=json.dumps(payload),
                model_tag=model_key_or_tag,
                model_digest="sha256:mockv4",
                ollama_version="0.30.7-mock",
                think_disabled=True,
                prompt_eval_count=120,
                eval_count=80,
                done_reason="stop",
                latency_ms=10.0,
                estimated_prompt_tokens=120,
            )

    spy = _SubsetSpyClient()
    res = run_v4_hybrid_document(doc, "qwen3.5:4b", CFG_V3, spy)
    assert res.v3_result.status == "ok"
    # Stage-1 locked 7 structured fields -> LLM was asked for ONLY 5 remaining fields!
    assert len(res.deterministic_locked_fields) == 7
    assert len(res.stage2_requested_fields) == 5
    assert spy.requested_field_sets[0] == sorted(res.stage2_requested_fields)
    assert res.v3_result.fields["histologic_grade"]["value"] == "G2"
    assert res.v3_result.fields["tumor_size"]["value"] == 24.0
    assert res.v3_result.fields["positive_lymph_nodes"]["value"] == 0
    assert res.v3_result.fields["examined_lymph_nodes"]["value"] == 12
    assert res.v3_result.total_llm_calls == 1

"""Unit tests for isolated v3 accuracy + speed/compute upgrades."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from pathology_ie.config import load_config
from pathology_ie.ingestion import ingest_text
from pathology_ie.ollama_client import LLMCallResult, RuntimeMetadata, estimate_prompt_tokens
from pathology_ie.prompts import build_extraction_messages, build_repair_messages
from pathology_ie.schema import FIELD_NAMES, empty_field_dict
from pathology_ie.v3 import (
    V3Options,
    build_extraction_messages_v3,
    build_repair_messages_v3,
    check_missed_findings_v3,
    extract_keyword_passages_with_addenda,
    run_v3_document,
    select_adaptive_num_ctx,
    validate_all_fields_v3,
)

ROOT = Path(__file__).resolve().parents[1]
CFG_V3 = load_config(ROOT / "configs" / "config_v3.yaml")


class _MockV3Client:
    """Deterministic stub supporting `chat_v3` and recording call args for verification."""

    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def get_runtime_metadata(self, model_key_or_tag: str) -> RuntimeMetadata:
        return RuntimeMetadata(
            ollama_version="0.30.7-mock",
            model_tag=model_key_or_tag,
            model_digest="sha256:mockv3",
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
        self.calls.append(
            {
                "model": model_key_or_tag,
                "messages": list(messages),
                "schema": response_schema,
                "num_ctx_override": num_ctx_override,
                "num_predict": num_predict,
            }
        )
        payload = self._responses.pop(0) if self._responses else {}
        return LLMCallResult(
            content=json.dumps(payload),
            model_tag=model_key_or_tag,
            model_digest="sha256:mockv3",
            ollama_version="0.30.7-mock",
            think_disabled=True,
            prompt_eval_count=estimate_prompt_tokens(messages),
            eval_count=64,
            done_reason="stop",
            latency_ms=10.0,
            estimated_prompt_tokens=estimate_prompt_tokens(messages),
        )

    def chat(self, **kwargs: Any) -> LLMCallResult:
        return self.chat_v3(**kwargs)

    def unload_model(self, model_tag: str | None = None) -> None:
        return None


def _base_empty() -> dict[str, Any]:
    return {f: empty_field_dict(f) for f in FIELD_NAMES}


def test_v3_prompts_are_significantly_more_compact_than_v1() -> None:
    report = "Diagnosis: Invasive ductal carcinoma of left breast, 1.8 cm, Nottingham grade 2, margins negative."
    v1_ext = estimate_prompt_tokens(build_extraction_messages(report))
    v3_ext = estimate_prompt_tokens(build_extraction_messages_v3(report))
    assert v3_ext < v1_ext, f"Expected extraction prompt reduction: v1={v1_ext}, v3={v3_ext}"

    v1_rep = estimate_prompt_tokens(
        build_repair_messages(
            fields=["margin_status"],
            context_text="Margins negative.",
            failed_rules=["Evidence required."],
            attempt=1,
            context_label="PASSAGES",
        )
    )
    v3_rep = estimate_prompt_tokens(
        build_repair_messages_v3(
            fields=["margin_status"],
            context_text="Margins negative.",
            failed_rules=["Evidence required."],
            attempt=1,
            context_label="PASSAGES",
        )
    )
    assert v3_rep < v1_rep * 0.50, f"Expected >=50% repair prompt reduction: v1={v1_rep}, v3={v3_rep}"


def test_v3_close_margin_labeled_negative_is_rejected() -> None:
    doc = ingest_text("POSTERIOR MARGIN IS CLOSE (0.7 MM) BUT UNINVOLVED.", doc_id="close_neg")
    fields = _base_empty()
    fields["margin_status"] = {
        "value": "negative",
        "evidence": "POSTERIOR MARGIN IS CLOSE (0.7 MM) BUT UNINVOLVED.",
    }
    res = validate_all_fields_v3(fields, doc, CFG_V3)
    assert not res["margin_status"].verified
    assert any(i.code == "close_margin_labeled_negative" for i in res["margin_status"].issues)


def test_v3_ajcc_pn0_and_pn1_and_compact_tnm_stage() -> None:
    doc = ingest_text(
        "PATHOLOGIC STAGE: PT1A PN0 L0 V0 Pn0 R0. Regional nodes: pN0.",
        doc_id="ajcc_compact",
    )
    fields = _base_empty()
    fields["pathologic_stage"] = {"value": "PT1AN0", "evidence": "PATHOLOGIC STAGE: PT1A PN0"}
    fields["lymph_node_status"] = {"value": "negative", "evidence": "Regional nodes: pN0."}
    fields["margin_status"] = {"value": "negative", "evidence": "PT1A PN0 L0 V0 Pn0 R0."}
    res = validate_all_fields_v3(fields, doc, CFG_V3)
    assert res["pathologic_stage"].verified
    assert res["lymph_node_status"].verified
    assert res["margin_status"].verified

    # Invented token MX MUST still be rejected!
    fields["pathologic_stage"] = {"value": "PT1AN0MX", "evidence": "PATHOLOGIC STAGE: PT1A PN0"}
    res_bad = validate_all_fields_v3(fields, doc, CFG_V3)
    assert not res_bad["pathologic_stage"].verified


def test_v3_grade_canonicalization_saves_llm_repair() -> None:
    doc = ingest_text("Histologic Grade: High-grade urothelial carcinoma.", doc_id="grade_canon")
    fields = _base_empty()
    fields["histologic_grade"] = {"value": "G3", "evidence": "Histologic Grade: High-grade urothelial carcinoma."}
    res = validate_all_fields_v3(fields, doc, CFG_V3, enable_grade_canonicalization=True)
    assert res["histologic_grade"].verified
    assert res["histologic_grade"].value == "high"
    assert any(i.code == "canonicalized_grade" for i in res["histologic_grade"].issues)


def test_v3_deterministic_missing_evidence_grounding() -> None:
    doc = ingest_text(
        "Diagnosis: Urothelial carcinoma. Lymph Nodes: 7/9 pelvic lymph nodes positive for metastasis.",
        doc_id="ground_ev",
    )
    fields = _base_empty()
    fields["lymph_node_status"] = {
        "value": "positive",
        "evidence": "Lymph Nodes: 7/9 pelvic lymph nodes positive for metastasis.",
    }
    # Small model forgot evidence on coupled counts
    fields["positive_lymph_nodes"] = {"value": 7, "evidence": None}
    fields["examined_lymph_nodes"] = {"value": 9, "evidence": None}
    res = validate_all_fields_v3(fields, doc, CFG_V3, enable_missing_evidence_grounding=True)
    assert res["positive_lymph_nodes"].verified
    assert res["examined_lymph_nodes"].verified
    assert res["positive_lymph_nodes"].evidence == "Lymph Nodes: 7/9 pelvic lymph nodes positive for metastasis."
    assert any(i.code == "grounded_from_report" for i in res["positive_lymph_nodes"].issues)


def test_v3_review_suppression_guards() -> None:
    doc = ingest_text(
        "Diagnosis: Clear cell renal cell carcinoma.\n"
        "Lymph Nodes: No pelvic lymph nodes submitted.\n"
        "Clinical Stage: cT2N0. No overall AJCC pathologic stage is stated.",
        doc_id="suppress_all",
    )
    fields = _base_empty()
    fields["tumor_type"] = {
        "value": "Clear cell renal cell carcinoma",
        "evidence": "Diagnosis: Clear cell renal cell carcinoma.",
    }
    val = validate_all_fields_v3(fields, doc, CFG_V3)
    issues, suppressed = check_missed_findings_v3(val, doc, CFG_V3)
    assert suppressed.get("histologic_subtype") == "subtype_already_in_tumor_type"
    assert suppressed.get("lymph_node_status") == "unassessed_lymph_nodes"
    assert suppressed.get("positive_lymph_nodes") == "unassessed_lymph_nodes"
    assert suppressed.get("examined_lymph_nodes") == "unassessed_lymph_nodes"
    assert suppressed.get("pathologic_stage") == "unreported_or_clinical_stage"
    assert not issues["histologic_subtype"]
    assert not issues["lymph_node_status"]
    assert not issues["pathologic_stage"]


def test_v3_fast_first_batched_attempt1_and_isolated_attempt2_and_single_pass_missed() -> None:
    doc = ingest_text(
        "Diagnosis: Invasive ductal carcinoma of left breast, upper outer quadrant.\n"
        "Tumor Size: 2.1 cm.\n"
        "Margins: Posterior margin is close (0.5 mm) but uninvolved.\n"
        "LVI: Present.\n"
        "PNI: Not identified.\n"
        "Addendum: Final pathologic stage is pT2.",
        doc_id="batched_flow",
    )
    # Initial extraction: gets margin wrong ("negative" on close margin), leaves LVI & PNI null (missed), stage null
    init_resp = _base_empty()
    init_resp["tumor_type"] = {
        "value": "Invasive ductal carcinoma",
        "evidence": "Invasive ductal carcinoma of left breast, upper outer quadrant.",
    }
    init_resp["tumor_site"] = {
        "value": "left breast, upper outer quadrant",
        "evidence": "left breast, upper outer quadrant",
    }
    init_resp["tumor_size"] = {
        "value": 2.1,
        "unit": "cm",
        "evidence": "Tumor Size: 2.1 cm.",
    }
    init_resp["margin_status"] = {
        "value": "negative",
        "evidence": "Posterior margin is close (0.5 mm) but uninvolved.",
    }

    # Attempt 1 batched call #1 (3 fields: margin_status, lymphovascular_invasion, perineural_invasion)
    # Intentionally keep margin_status bad ("negative") so it escalates to Attempt 2 isolated full-report,
    # while fixing LVI & confirming PNI=null (single-pass missed_finding confirmation -> no Attempt 2 for PNI!).
    att1_batch1 = {
        "margin_status": {"value": "negative", "evidence": "Posterior margin is close (0.5 mm) but uninvolved."},
        "lymphovascular_invasion": {"value": "present", "evidence": "LVI: Present."},
        "perineural_invasion": {"value": None, "evidence": None},
    }
    # Attempt 1 batch #2 (remaining missed field: pathologic_stage)
    att1_batch2 = {
        "pathologic_stage": {"value": "pT2", "evidence": "Addendum: Final pathologic stage is pT2."},
    }
    # Attempt 2 isolated full-report for margin_status ONLY
    att2_margin = {
        "margin_status": {"value": "close", "evidence": "Posterior margin is close (0.5 mm) but uninvolved."},
    }

    client = _MockV3Client([init_resp, att1_batch1, att1_batch2, att2_margin])
    res = run_v3_document(doc, "qwen3.5:4b", CFG_V3, client)

    assert res.status == "ok"
    assert res.num_ctx_used == 4096
    assert res.fields["margin_status"]["value"] == "close"
    assert res.fields["lymphovascular_invasion"]["value"] == "present"
    assert res.fields["pathologic_stage"]["value"] == "pT2"
    assert "perineural_invasion" in res.confirmed_null_fields

    # Verify Attempt 1 used keyword passages + addenda (batched) and Attempt 2 used isolated full_report
    assert res.repair_trace[0].attempt == 1
    assert "keyword_passages_with_addenda" in res.repair_trace[0].strategy
    assert len(res.repair_trace[0].fields) == 3  # Batched!
    assert res.repair_trace[-1].attempt == 2
    assert res.repair_trace[-1].strategy == "full_report_isolated"
    assert res.repair_trace[-1].fields == ["margin_status"]
    # Verify num_predict caps were passed
    assert client.calls[0]["num_predict"] == 768
    assert client.calls[1]["num_predict"] == 384  # batch cap
    assert client.calls[-1]["num_predict"] == 224  # single cap


def test_v3_adaptive_num_ctx_selection() -> None:
    short_doc = ingest_text("Diagnosis: Invasive carcinoma of breast, 1.5 cm.", doc_id="short")
    long_doc = ingest_text("Narrative pathology report sentence with details. " * 260, doc_id="long_8k")
    huge_doc = ingest_text("Narrative pathology report sentence with details. " * 700, doc_id="huge_chunk")

    opts = V3Options()
    ctx_short, _ = select_adaptive_num_ctx(short_doc, CFG_V3, opts)
    ctx_long, _ = select_adaptive_num_ctx(long_doc, CFG_V3, opts)
    ctx_huge, _ = select_adaptive_num_ctx(huge_doc, CFG_V3, opts)

    assert ctx_short == 4096
    assert ctx_long == 8192
    assert ctx_huge is None  # Triggers section chunking


def test_v3_extract_keyword_passages_includes_addenda() -> None:
    doc = ingest_text(
        "Diagnosis: Invasive carcinoma.\nMargins: Positive.\nAddendum: Revised margin status is negative.",
        doc_id="add_inc",
    )
    txt, passages, strat = extract_keyword_passages_with_addenda(doc, ["tumor_type"], CFG_V3)
    assert strat == "keyword_passages_with_addenda"
    assert "Addendum" in txt
    assert any("Addendum" in p for p in passages)


def test_v3_standalone_addendum_and_corrigendum_included() -> None:
    doc = ingest_text(
        "FINAL DIAGNOSIS:\nTumor type: Invasive ductal carcinoma.\nLymphovascular invasion: Absent.\n\n"
        "ADDENDUM:\nImmunostains confirm small-vessel lymphatic emboli (present).\n",
        doc_id="standalone_add",
    )
    txt, _, strat = extract_keyword_passages_with_addenda(doc, ["tumor_type"], CFG_V3)
    assert strat == "keyword_passages_with_addenda"
    assert "small-vessel lymphatic emboli" in txt

    doc_corr = ingest_text(
        "FINAL DIAGNOSIS:\nTumor type: Adenocarcinoma.\n\n"
        "CORRIGENDUM:\nMargin is positive.\n",
        doc_id="standalone_corr",
    )
    txt_corr, _, _ = extract_keyword_passages_with_addenda(doc_corr, ["tumor_type"], CFG_V3)
    assert "Margin is positive." in txt_corr


def test_v3_grounder_refuses_superseded_final_diagnosis_when_addendum_overrides() -> None:
    doc = ingest_text(
        "FINAL DIAGNOSIS:\nLymphovascular invasion: Absent.\n\n"
        "ADDENDUM:\nUpon IHC review, lymphovascular invasion is present on CD31/D2-40 stain.\n",
        doc_id="add_override_ground",
    )
    fields = _base_empty()
    fields["lymphovascular_invasion"] = {"value": "absent", "evidence": None}
    res = validate_all_fields_v3(fields, doc, CFG_V3, enable_missing_evidence_grounding=True)
    assert not res["lymphovascular_invasion"].verified

    # Current addendum value ("present") SHOULD ground cleanly to the addendum sentence
    fields["lymphovascular_invasion"] = {"value": "present", "evidence": None}
    res_ok = validate_all_fields_v3(fields, doc, CFG_V3, enable_missing_evidence_grounding=True)
    assert res_ok["lymphovascular_invasion"].verified
    assert "CD31/D2-40" in (res_ok["lymphovascular_invasion"].evidence or "")


def test_v3_client_raises_output_truncated_error_on_num_predict_hit() -> None:
    from types import SimpleNamespace
    import pytest
    from pathology_ie.ollama_client import OutputTruncatedError
    from pathology_ie.v3 import V3OllamaClient

    client = V3OllamaClient(CFG_V3)

    class _FakeOllama:
        def list(self):
            return SimpleNamespace(models=[SimpleNamespace(model="qwen3.5:4b", digest="sha256:v3")])

        def show(self, model: str):
            return SimpleNamespace(capabilities=["completion", "thinking"], digest="sha256:v3")

        def generate(self, **kwargs):
            return SimpleNamespace(
                response='{"tumor_type": {"value": "trunc',
                prompt_eval_count=200,
                eval_count=224,
                done_reason="length",
            )

    class _FakeHttp:
        def get(self, path: str):
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"version": "0.30.7"})

        def close(self):
            pass

    client._client = _FakeOllama()  # type: ignore[assignment]
    client._http = _FakeHttp()  # type: ignore[assignment]

    with pytest.raises(OutputTruncatedError):
        client.chat_v3(
            model_key_or_tag="qwen3.5:4b",
            messages=[{"role": "user", "content": "Short report."}],
            num_ctx_override=4096,
            num_predict=224,
        )
    client.close()


def test_v3_chunked_path_propagates_unresolved_fields() -> None:
    huge_doc = ingest_text(
        "FINAL DIAGNOSIS:\n"
        + ("Detailed surgical pathology report text. " * 700)
        + "\nMargins: Positive for carcinoma.\n",
        doc_id="huge_unres",
    )

    class _AlwaysBadMarginV3Client(_MockV3Client):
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
            props = list((response_schema or {}).get("properties", {}).keys())
            if len(props) == 12:
                payload = _base_empty()
                payload["margin_status"] = {"value": "negative", "evidence": "Hallucinated margin quote."}
            else:
                payload = {f: empty_field_dict(f) for f in props}
                if "margin_status" in payload:
                    payload["margin_status"] = {"value": "negative", "evidence": "Hallucinated margin quote."}
            return LLMCallResult(
                content=json.dumps(payload),
                model_tag=model_key_or_tag,
                model_digest="sha256:mockv3",
                ollama_version="0.30.7-mock",
                think_disabled=True,
                prompt_eval_count=100,
                eval_count=40,
                done_reason="stop",
                latency_ms=5.0,
                estimated_prompt_tokens=100,
            )

    res = run_v3_document(huge_doc, "qwen3.5:4b", CFG_V3, _AlwaysBadMarginV3Client([]))
    assert res.status == "ok"
    assert res.chunked is True
    assert "margin_status" in res.unresolved_fields
    assert res.doc_tier == "unresolved_abstain"


def test_v3_single_pass_missed_finding_respects_cross_field_ln_rules() -> None:
    doc = ingest_text(
        "FINAL DIAGNOSIS:\n"
        "Lymph nodes: 0 of 12 pelvic lymph nodes positive for metastatic carcinoma.\n",
        doc_id="ln_cross_single_pass",
    )
    init = _base_empty()
    init["tumor_type"] = {
        "value": "metastatic carcinoma",
        "evidence": "metastatic carcinoma",
    }
    init["positive_lymph_nodes"] = {
        "value": 0,
        "evidence": "0 of 12 pelvic lymph nodes positive for metastatic carcinoma.",
    }
    init["examined_lymph_nodes"] = {
        "value": 12,
        "evidence": "0 of 12 pelvic lymph nodes positive for metastatic carcinoma.",
    }
    # Attempt 1 still returns lymph_node_status=None (cross-field violation persists!)
    att1 = {
        "lymph_node_status": {"value": None, "evidence": None},
        "positive_lymph_nodes": {
            "value": 0,
            "evidence": "0 of 12 pelvic lymph nodes positive for metastatic carcinoma.",
        },
        "examined_lymph_nodes": {
            "value": 12,
            "evidence": "0 of 12 pelvic lymph nodes positive for metastatic carcinoma.",
        },
    }
    # Attempt 2 fixes lymph_node_status="negative"
    att2 = {
        "lymph_node_status": {
            "value": "negative",
            "evidence": "0 of 12 pelvic lymph nodes positive for metastatic carcinoma.",
        },
        "positive_lymph_nodes": {
            "value": 0,
            "evidence": "0 of 12 pelvic lymph nodes positive for metastatic carcinoma.",
        },
        "examined_lymph_nodes": {
            "value": 12,
            "evidence": "0 of 12 pelvic lymph nodes positive for metastatic carcinoma.",
        },
    }
    client = _MockV3Client([init, att1, att2])
    res = run_v3_document(doc, "qwen3.5:4b", CFG_V3, client)
    assert res.status == "ok"
    assert res.fields["lymph_node_status"]["value"] == "negative"
    assert "lymph_node_status" not in res.confirmed_null_fields
    assert res.total_llm_calls == 3


def test_v3_resilient_retry_on_output_truncated_error() -> None:
    from pathology_ie.ollama_client import OutputTruncatedError

    doc = ingest_text(
        "FINAL DIAGNOSIS:\nInvasive ductal carcinoma, Grade 2, margins negative.\n",
        doc_id="trunc_retry",
    )

    class _TruncOnceClient(_MockV3Client):
        def __init__(self) -> None:
            super().__init__([])
            self.seen_predicts: list[int | None] = []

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
            self.seen_predicts.append(num_predict)
            if len(self.seen_predicts) == 1:
                raise OutputTruncatedError("truncated at 768", eval_count=768, num_predict=768, num_ctx=4096)
            payload = _base_empty()
            payload["tumor_type"] = {"value": "invasive ductal carcinoma", "evidence": "Invasive ductal carcinoma"}
            payload["histologic_grade"] = {"value": "G2", "evidence": "Grade 2"}
            payload["margin_status"] = {"value": "negative", "evidence": "margins negative"}
            return LLMCallResult(
                content=json.dumps(payload),
                model_tag=model_key_or_tag,
                model_digest="sha256:mockv3",
                ollama_version="0.30.7-mock",
                think_disabled=True,
                prompt_eval_count=100,
                eval_count=120,
                done_reason="stop",
                latency_ms=5.0,
                estimated_prompt_tokens=100,
            )

    client = _TruncOnceClient()
    res = run_v3_document(doc, "qwen3.5:4b", CFG_V3, client)
    assert res.status == "ok"
    assert len(client.seen_predicts) >= 2
    assert (client.seen_predicts[1] or 0) > (client.seen_predicts[0] or 0)
    assert res.fields["histologic_grade"]["value"] == "G2"


def test_v3_multistation_and_word_number_lymph_nodes() -> None:
    doc_multi = ingest_text(
        "FINAL DIAGNOSIS:\nSentinel lymph nodes: 0/2; Axillary lymph nodes: 1/12.\n",
        doc_id="ln_multi",
    )
    fields = _base_empty()
    fields["positive_lymph_nodes"] = {
        "value": 1,
        "evidence": "Sentinel lymph nodes: 0/2; Axillary lymph nodes: 1/12.",
    }
    fields["examined_lymph_nodes"] = {
        "value": 14,
        "evidence": "Sentinel lymph nodes: 0/2; Axillary lymph nodes: 1/12.",
    }
    vr = validate_all_fields_v3(fields, doc_multi, CFG_V3)
    assert vr["positive_lymph_nodes"].verified is True
    assert vr["examined_lymph_nodes"].verified is True

    doc_word = ingest_text(
        "FINAL DIAGNOSIS:\nZero of fourteen lymph nodes positive for carcinoma.\n",
        doc_id="ln_word",
    )
    fields_w = _base_empty()
    fields_w["positive_lymph_nodes"] = {
        "value": 0,
        "evidence": "Zero of fourteen lymph nodes positive for carcinoma.",
    }
    fields_w["examined_lymph_nodes"] = {
        "value": 14,
        "evidence": "Zero of fourteen lymph nodes positive for carcinoma.",
    }
    vr_w = validate_all_fields_v3(fields_w, doc_word, CFG_V3)
    assert vr_w["positive_lymph_nodes"].verified is True
    assert vr_w["examined_lymph_nodes"].verified is True


def test_v3_specimen_size_and_stage_template_guards() -> None:
    doc = ingest_text(
        "GROSS DESCRIPTION:\nThe mastectomy specimen measures 18.0 x 12.0 x 4.5 cm.\n"
        "FINAL DIAGNOSIS:\nCarcinoma does not involve the surgical margins. Pathologic stage: pTX pNX.\n",
        doc_id="spec_stage_guard",
    )
    fields = _base_empty()
    fields["tumor_size"] = {
        "value": 180.0,
        "unit": "mm",
        "evidence": "The mastectomy specimen measures 18.0 x 12.0 x 4.5 cm.",
    }
    fields["margin_status"] = {
        "value": "negative",
        "evidence": "Carcinoma does not involve the surgical margins.",
    }
    fields["pathologic_stage"] = {
        "value": "pTX pNX",
        "evidence": "Pathologic stage: pTX pNX.",
    }
    vr = validate_all_fields_v3(fields, doc, CFG_V3)
    assert vr["tumor_size"].verified is False
    assert any(i.code == "specimen_size_not_tumor_size" for i in vr["tumor_size"].issues)
    assert vr["margin_status"].verified is True
    assert vr["pathologic_stage"].verified is False
    assert any(i.code == "stage_unassessed_or_template" for i in vr["pathologic_stage"].issues)


def test_v3_repair_node_isolates_truncation_without_failing_document() -> None:
    from pathology_ie.ollama_client import OutputTruncatedError

    doc = ingest_text(
        "FINAL DIAGNOSIS:\nInvasive ductal carcinoma, Grade 2. Margins: negative.\n",
        doc_id="repair_trunc_iso",
    )

    class _RepairAlwaysTruncatesClient(_MockV3Client):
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
            props = list((response_schema or {}).get("properties", {}).keys())
            if len(props) == 12:
                payload = _base_empty()
                payload["tumor_type"] = {"value": "invasive ductal carcinoma", "evidence": "Invasive ductal carcinoma"}
                payload["histologic_grade"] = {"value": "G2", "evidence": "Grade 2"}
                # Force a repair on margin_status with a bad quote
                payload["margin_status"] = {"value": "negative", "evidence": "Hallucinated margin quote"}
                return LLMCallResult(
                    content=json.dumps(payload),
                    model_tag=model_key_or_tag,
                    model_digest="sha256:mockv3",
                    ollama_version="0.30.7-mock",
                    think_disabled=True,
                    prompt_eval_count=100,
                    eval_count=80,
                    done_reason="stop",
                    latency_ms=5.0,
                    estimated_prompt_tokens=100,
                )
            raise OutputTruncatedError("repair truncated", eval_count=224, num_predict=224, num_ctx=4096)

    res = run_v3_document(doc, "qwen3.5:4b", CFG_V3, _RepairAlwaysTruncatesClient([]))
    # Document MUST stay ok and preserve verified fields instead of crashing to 0/12!
    assert res.status == "ok"
    assert res.fields["histologic_grade"]["value"] == "G2"
    assert res.fields["tumor_type"]["value"] == "invasive ductal carcinoma"
    # Failed repair field safely abstains
    assert res.fields["margin_status"]["value"] is None

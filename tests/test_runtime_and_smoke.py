"""Unit tests for Ollama runtime guardrails and 4-configuration smoke test on 5 synthetic reports."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Sequence

import pytest

from pathology_ie.config import (
    CloudModelForbiddenError,
    load_config,
    validate_local_model_tag,
    validate_local_ollama_url,
)
from pathology_ie.ingestion import ingest_path
from pathology_ie.ollama_client import (
    ContextLengthExceededError,
    LLMCallResult,
    LocalOllamaClient,
    RuntimeMetadata,
)
from pathology_ie.pipeline import ALL_CONFIGS, PathologyPipeline
from pathology_ie.schema import FIELD_NAMES, empty_field_dict

SYNTHETIC_DIR = Path(__file__).resolve().parents[1] / "data" / "synthetic_samples"


def test_cloud_tag_and_remote_url_rejected() -> None:
    with pytest.raises(CloudModelForbiddenError):
        validate_local_model_tag("qwen3.5:9b-cloud")
    with pytest.raises(CloudModelForbiddenError):
        validate_local_model_tag("deepseek-r1:cloud")
    with pytest.raises(CloudModelForbiddenError):
        validate_local_ollama_url("https://api.ollama.example.com")
    assert validate_local_ollama_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"


def test_ollama_client_top_level_think_false_pinned_options_unload_and_overflow() -> None:
    cfg = load_config()
    client = LocalOllamaClient(cfg)

    recorded_calls: list[dict[str, Any]] = []

    class FakeUnderlyingOllama:
        def list(self):
            return SimpleNamespace(
                models=[
                    SimpleNamespace(model="qwen3.5:2b", digest="sha256:aaa111"),
                    SimpleNamespace(model="gemma3:1b", digest="sha256:bbb222"),
                ]
            )

        def show(self, model: str):
            caps = ["completion", "thinking"] if "qwen3.5" in model else ["completion"]
            return SimpleNamespace(capabilities=caps, digest="sha256:fallback")

        def generate(self, **kwargs):
            recorded_calls.append(kwargs)
            return SimpleNamespace(
                response='{"ok": true}',
                prompt_eval_count=100,
                eval_count=20,
                done_reason="stop",
            )

    class FakeHttp:
        def get(self, path: str):
            assert path == "/api/version"
            return SimpleNamespace(
                raise_for_status=lambda: None,
                json=lambda: {"version": "0.30.7"},
            )

        def close(self):
            pass

    client._client = FakeUnderlyingOllama()  # type: ignore[assignment]
    client._http = FakeHttp()  # type: ignore[assignment]

    # 1. Thinking-capable model gets top-level think=False, NEVER inside options={}
    r1 = client.chat(
        model_key_or_tag="qwen3.5:2b",
        messages=[{"role": "user", "content": "Short report."}],
        response_schema={"type": "object"},
    )
    assert r1.ollama_version == "0.30.7"
    assert r1.model_digest == "sha256:aaa111"
    assert r1.think_disabled is True
    call1 = recorded_calls[-1]
    assert call1["think"] is False
    assert "think" not in call1["options"]
    assert call1["options"]["temperature"] == 0.0
    assert call1["options"]["seed"] == 42
    assert call1["options"]["num_ctx"] == 4096
    assert call1["keep_alive"] == cfg.ollama.keep_alive

    # 2. Staying on same model does NOT unload
    client.chat(
        model_key_or_tag="qwen3.5:2b",
        messages=[{"role": "user", "content": "Second doc on same model."}],
    )
    assert len(recorded_calls) == 2

    # 3. Switching models explicitly unloads previous model (keep_alive=0) BEFORE loading new model
    r3 = client.chat(
        model_key_or_tag="gemma3:1b",
        messages=[{"role": "user", "content": "Doc on gemma3:1b."}],
    )
    assert r3.think_disabled is False
    assert len(recorded_calls) == 4
    unload_call = recorded_calls[2]
    gemma_call = recorded_calls[3]
    assert unload_call["model"] == "qwen3.5:2b"
    assert unload_call["keep_alive"] == 0
    assert unload_call["prompt"] == ""
    assert gemma_call["model"] == "gemma3:1b"
    assert "think" not in gemma_call  # non-thinking model

    # 4. Prompt + expected output > num_ctx fails loudly with ContextLengthExceededError (no silent truncation)
    huge_text = "pathology finding " * 3000  # ~9000+ tokens >> 4096
    with pytest.raises(ContextLengthExceededError) as exc_info:
        client.chat(
            model_key_or_tag="qwen3.5:2b",
            messages=[{"role": "user", "content": huge_text}],
        )
    assert exc_info.value.num_ctx == 4096
    assert len(recorded_calls) == 4  # never sent to Ollama!

    client.close()


class SyntheticSmokeMockClient:
    """Deterministic local mock client for the 5-report, 4-configuration smoke test."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def get_runtime_metadata(self, model_key_or_tag: str) -> RuntimeMetadata:
        return RuntimeMetadata(
            ollama_version="0.30.7-smoke",
            model_tag=model_key_or_tag,
            model_digest="sha256:smoke123456",
            temperature=0.0,
            seed=42,
            num_ctx=4096,
            think_disabled=True,
            config_version="1.0.0",
        )

    def _gold_for_report(self, text: str, structured: bool) -> dict[str, Any]:
        fields = {f: empty_field_dict(f) for f in FIELD_NAMES}
        if "Left breast, upper outer quadrant" in text:
            fields["tumor_type"] = {"value": "Invasive ductal carcinoma", "evidence": "Tumor type: Invasive ductal carcinoma (no special type)"}
            fields["tumor_site"] = {"value": "Left breast, upper outer quadrant", "evidence": "Left breast, upper outer quadrant, lumpectomy:"}
            fields["tumor_size"] = {"value": 2.4, "unit": "cm", "evidence": "Invasive component measures 2.4 cm in greatest dimension"}
            fields["histologic_grade"] = {"value": "G2", "evidence": "Nottingham histologic grade 2"}
            fields["histologic_subtype"] = {"value": "no special type", "evidence": "Invasive ductal carcinoma (no special type)"}
            fields["margin_status"] = {"value": "negative", "evidence": "All surgical margins are uninvolved by invasive carcinoma"}
            fields["lymph_node_status"] = {"value": "positive", "evidence": "Metastatic carcinoma identified in 2 of 18 axillary lymph nodes (2/18 positive)."}
            fields["positive_lymph_nodes"] = {"value": 2, "evidence": "2 of 18 axillary lymph nodes (2/18 positive)."}
            fields["examined_lymph_nodes"] = {"value": 18, "evidence": "2 of 18 axillary lymph nodes (2/18 positive)."}
            # Deliberately omit LVI in structured initial pass so Agentic repairs it via missed-finding!
            fields["lymphovascular_invasion"] = (
                {"value": None, "evidence": None}
                if structured
                else {"value": "none", "evidence": "Lymphovascular invasion: None identified."}
            )
            fields["pathologic_stage"] = {"value": "pT2N1a", "evidence": "AJCC pathologic stage: pT2N1a."}
        elif "Radical prostatectomy" in text:
            fields["tumor_type"] = {"value": "Prostatic adenocarcinoma", "evidence": "Histologic type: Prostatic adenocarcinoma, acinar subtype."}
            fields["tumor_site"] = {"value": "Prostate, bilateral lobes", "evidence": "Tumor site: Prostate, bilateral lobes (predominantly right posterior peripheral zone)."}
            fields["tumor_size"] = {"value": 18.0, "unit": "mm", "evidence": "Dominant invasive tumor nodule measures 18 mm in greatest dimension."}
            fields["histologic_grade"] = {"value": "grade_group_3", "evidence": "Gleason score 4+3=7 (ISUP Grade Group 3)."}
            fields["histologic_subtype"] = {"value": "acinar", "evidence": "Prostatic adenocarcinoma, acinar subtype."}
            fields["margin_status"] = {"value": "positive", "evidence": "Positive for adenocarcinoma at the right apical surgical margin"}
            fields["lymph_node_status"] = {"value": "negative", "evidence": "0 of 12 pelvic lymph nodes positive for metastatic carcinoma"}
            fields["positive_lymph_nodes"] = {"value": 0, "evidence": "0 of 12 pelvic lymph nodes positive for metastatic carcinoma"}
            fields["examined_lymph_nodes"] = {"value": 12, "evidence": "0 of 12 pelvic lymph nodes positive for metastatic carcinoma"}
            fields["lymphovascular_invasion"] = {"value": "absent", "evidence": "Lymphovascular invasion: Absent."}
            fields["perineural_invasion"] = {"value": "present", "evidence": "Perineural invasion: Present, extensive."}
            fields["pathologic_stage"] = {"value": "pT3a pN0", "evidence": "Pathologic stage: pT3a pN0."}
        elif "Sigmoid colon" in text:
            fields["tumor_type"] = {"value": "Invasive adenocarcinoma", "evidence": "Tumor type: Invasive adenocarcinoma, mucinous subtype."}
            fields["tumor_site"] = {"value": "Sigmoid colon", "evidence": "Sigmoid colon, segmental resection:"}
            fields["tumor_size"] = {"value": 4.5, "unit": "cm", "evidence": "Tumor size: 4.5 x 3.2 x 2.0 cm invasive tumor mass."}
            fields["histologic_grade"] = {"value": "G2", "evidence": "Moderately differentiated (G2)."}
            fields["histologic_subtype"] = {"value": "mucinous", "evidence": "Invasive adenocarcinoma, mucinous subtype."}
            fields["margin_status"] = {"value": "close", "evidence": "radial resection margin is close (1.5 mm) but uninvolved."}
            fields["lymph_node_status"] = {"value": "positive", "evidence": "Metastatic adenocarcinoma in 3 of 19 pericolic lymph nodes."}
            fields["positive_lymph_nodes"] = {"value": 3, "evidence": "Metastatic adenocarcinoma in 3 of 19 pericolic lymph nodes."}
            fields["examined_lymph_nodes"] = {"value": 19, "evidence": "Metastatic adenocarcinoma in 3 of 19 pericolic lymph nodes."}
            fields["lymphovascular_invasion"] = {"value": "present", "evidence": "lymphovascular invasion is present (small-vessel lymphatic emboli identified)."}
            fields["perineural_invasion"] = {"value": "absent", "evidence": "Perineural invasion: Absent."}
            fields["pathologic_stage"] = {"value": "pT3N1b", "evidence": "Pathologic stage: pT3N1b."}
        elif "Right upper lobe of lung" in text:
            fields["tumor_type"] = {"value": "Invasive lung adenocarcinoma", "evidence": "Invasive lung adenocarcinoma, papillary subtype"}
            fields["tumor_site"] = {"value": "Right upper lobe of lung", "evidence": "Right upper lobe of lung, lobectomy:"}
            fields["tumor_size"] = {"value": 3.4, "unit": "cm", "evidence": "measuring 3.4 x 2.2 x 1.8 cm"}
            fields["histologic_grade"] = {"value": "G3", "evidence": "poorly differentiated (G3)."}
            fields["histologic_subtype"] = {"value": "papillary", "evidence": "Invasive lung adenocarcinoma, papillary subtype"}
            fields["margin_status"] = {"value": "negative", "evidence": "Bronchial and vascular resection margins: Clear of carcinoma."}
            fields["lymph_node_status"] = {"value": "negative", "evidence": "0/14 hilar and mediastinal lymph nodes involved by tumor (negative)."}
            fields["positive_lymph_nodes"] = {"value": 0, "evidence": "0/14 hilar and mediastinal lymph nodes involved by tumor (negative)."}
            fields["examined_lymph_nodes"] = {"value": 14, "evidence": "0/14 hilar and mediastinal lymph nodes involved by tumor (negative)."}
            fields["lymphovascular_invasion"] = {"value": "present", "evidence": "Lymphovascular invasion: Present."}
            fields["perineural_invasion"] = {"value": "absent", "evidence": "Perineural invasion: Not identified."}
            fields["pathologic_stage"] = {"value": "pT2a pN0", "evidence": "pathologic stage pT2a pN0"}
        else:  # Kidney minimal report
            fields["tumor_type"] = {"value": "Clear cell renal cell carcinoma", "evidence": "Tumor type: Clear cell renal cell carcinoma."}
            fields["tumor_site"] = {"value": "Right kidney, lower pole", "evidence": "Tumor site: Right kidney, lower pole."}
            fields["tumor_size"] = {"value": 5.5, "unit": "cm", "evidence": "Tumor size: 5.5 cm in greatest diameter."}
            fields["histologic_grade"] = {"value": "G3", "evidence": "WHO/ISUP nuclear grade 3."}
            fields["margin_status"] = {"value": "negative", "evidence": "Parenchymal resection margin uninvolved by carcinoma."}
        return fields

    def chat(
        self,
        *,
        model_key_or_tag: str,
        messages: Sequence[Mapping[str, str]],
        response_schema: dict[str, Any] | None = None,
        expected_output_tokens: int | None = None,
    ) -> LLMCallResult:
        user_content = messages[-1]["content"]
        self.calls.append({"model": model_key_or_tag, "schema": response_schema})

        if response_schema is not None and len(response_schema.get("properties", {})) < 12:
            # Targeted repair call
            target_fields = list(response_schema["properties"].keys())
            reply: dict[str, Any] = {}
            for f in target_fields:
                if f == "lymphovascular_invasion" and "Lymphovascular invasion: None identified." in user_content:
                    reply[f] = {"value": "absent", "evidence": "Lymphovascular invasion: None identified."}
                else:
                    reply[f] = empty_field_dict(f)
            content = json.dumps(reply)
        else:
            data = self._gold_for_report(user_content, structured=(response_schema is not None))
            content = json.dumps(data)

        return LLMCallResult(
            content=content,
            model_tag=model_key_or_tag,
            model_digest="sha256:smoke123456",
            ollama_version="0.30.7-smoke",
            think_disabled=True,
            prompt_eval_count=200,
            eval_count=150,
            done_reason="stop",
            latency_ms=10.0,
        )

    def unload_model(self, model_tag: str | None = None) -> None:
        pass


def test_smoke_all_4_configurations_on_5_synthetic_reports() -> None:
    cfg = load_config()
    docs = ingest_path(SYNTHETIC_DIR)
    assert len(docs) == 5

    client = SyntheticSmokeMockClient()
    pipeline = PathologyPipeline(cfg, client)
    batch = pipeline.run_batch(docs, cfg.models.default_model, unload_after=True)
    assert len(batch) == 5

    by_id = {bundle["structured"].doc_id: bundle for bundle in batch}

    for doc_id, bundle in by_id.items():
        assert set(bundle.keys()) == set(ALL_CONFIGS)
        for cfg_name in ALL_CONFIGS:
            res = bundle[cfg_name]
            assert res.status == "ok", f"{doc_id}/{cfg_name} failed: {res.error}"
            assert res.runtime_metadata.ollama_version == "0.30.7-smoke"
            assert res.runtime_metadata.model_digest == "sha256:smoke123456"

        # Configs 2, 3, and 4 MUST share the exact same initial_extraction_id
        ext_id = bundle["structured"].initial_extraction_id
        assert ext_id is not None
        assert bundle["validated"].initial_extraction_id == ext_id
        assert bundle["agentic"].initial_extraction_id == ext_id

    # Verify cm -> mm post-processing & breast LVI missed-finding recovery in Agentic
    breast = by_id["syn_01_breast_idc"]
    assert breast["structured"].fields["tumor_size"]["value"] == 24.0
    assert breast["structured"].fields["tumor_size"]["unit"] == "mm"
    assert breast["structured"].fields["lymphovascular_invasion"]["value"] is None
    assert breast["validated"].fields["lymphovascular_invasion"]["value"] is None
    assert any(
        i.code == "missed_finding_keyword"
        for i in (breast["validated"].review_flags or {})["lymphovascular_invasion"]
    )
    assert breast["agentic"].fields["lymphovascular_invasion"]["value"] == "absent"
    assert breast["agentic"].validation_results is not None
    assert breast["agentic"].validation_results["lymphovascular_invasion"].verified is True

    # Verify prostate Gleason -> grade_group_3 and mm preservation
    prostate = by_id["syn_02_prostate_gleason"]
    assert prostate["agentic"].fields["histologic_grade"]["value"] == "grade_group_3"
    assert prostate["agentic"].fields["tumor_size"]["value"] == 18.0

    # Verify colon addendum override & close margin
    colon = by_id["syn_03_colon_addendum"]
    assert colon["agentic"].fields["lymphovascular_invasion"]["value"] == "present"
    assert colon["agentic"].fields["margin_status"]["value"] == "close"
    assert colon["agentic"].fields["tumor_size"]["value"] == 45.0

    # Verify lung multi-tumor largest/highest stage
    lung = by_id["syn_04_lung_multitumor"]
    assert lung["agentic"].fields["tumor_size"]["value"] == 34.0
    assert lung["agentic"].fields["pathologic_stage"]["value"] == "pT2a pN0"

    # Verify kidney minimal report keeps unassessed lymph nodes as null (NOT negative, NOT unresolved)
    kidney = by_id["syn_05_kidney_minimal"]
    assert kidney["agentic"].fields["tumor_size"]["value"] == 55.0
    assert kidney["agentic"].fields["lymph_node_status"]["value"] is None
    assert kidney["agentic"].fields["pathologic_stage"]["value"] is None
    assert kidney["agentic"].unresolved_fields == []

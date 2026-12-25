"""v4 Hybrid Agentic Pipeline: Stage-1 Deterministic Proposer + Stage-2 Selective Agentic LLM.

Architecture (Cascade R-CNN / Classical-Deep Hybrid analogy):
  1. Safety Scan + Adaptive Context Router (`4K -> 8K -> section chunking`).
  2. Stage-1 Deterministic Proposer (`proposer_v4.py`, <10 ms CPU):
     Proposes exact-verbatim-grounded values for high-precision structured fields
     (`histologic_grade`, `margin_status`, `LVI`, `PNI`, coupled `lymph_nodes`),
     gated strictly by `validate_all_fields_v3` + `check_cross_field_rules`.
  3. Stage-2 Selective LLM Extraction:
     Builds a **smaller dynamic subset JSON schema** containing ONLY the fields
     NOT locked by Stage-1, slashing output tokens and latency while preserving
     full zero-shot LLM generalization on `tumor_type`, `tumor_site`, `tumor_size`,
     `histologic_subtype`, `pathologic_stage`, and any ambiguous/conflicting fields.
  4. Full v3 Verification, Review, and Fault-Isolated De-Anchored Repair loop
     (reuses `run_v3_document(..., initial_extraction=...)` for zero code duplication
     and 100% parity on tracing, safety escalation, and 3-tier HITL routing!).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from ..agent import InitialExtractionPayload, coerce_fields_best_effort, parse_json_payload
from ..config import AppConfig
from ..ingestion import IngestedDocument
from ..ollama_client import LLMCallResult, LLMClientProtocol, OutputTruncatedError
from ..safety import wrap_untrusted_report
from ..schema import (
    FIELD_NAMES,
    build_repair_schema,
    empty_field_dict,
    get_ollama_json_schema,
)
from ..v3.agent_v3 import (
    V3Options,
    V3Result,
    _invoke_client,
    run_v3_document,
    select_adaptive_num_ctx,
)
from ..v3.prompts_v3 import COMPACT_FIELD_SPECS, COMPACT_SYSTEM_EXTRACTION_PROMPT
from ..tracing import SQLiteTraceStore
from .proposer_v4 import ProposalResult, propose_deterministic_fields_v4

logger = logging.getLogger("pathology_ie.v4.agent")


@dataclass
class V4HybridResult:
    """Wrapper over V3Result adding Stage-1 hybrid proposer telemetry."""

    v3_result: V3Result
    deterministic_locked_fields: list[str] = field(default_factory=list)
    deterministic_rejected_fields: dict[str, str] = field(default_factory=dict)
    stage1_latency_ms: float = 0.0
    stage2_requested_fields: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = self.v3_result.to_dict()
        d["workflow"] = "agentic_v4_hybrid"
        d["deterministic_locked_fields"] = list(self.deterministic_locked_fields)
        d["deterministic_rejected_fields"] = dict(self.deterministic_rejected_fields)
        d["stage1_latency_ms"] = round(self.stage1_latency_ms, 2)
        d["stage2_requested_fields"] = list(self.stage2_requested_fields)
        return d


def _build_selective_extraction_messages_v4(
    normalized_report: str,
    remaining_fields: list[str],
) -> list[dict[str, str]]:
    """Build compact extraction prompt requesting ONLY the fields not locked by Stage-1."""
    field_block = "\n".join(f"- {COMPACT_FIELD_SPECS[f]}" for f in remaining_fields)
    return [
        {"role": "system", "content": COMPACT_SYSTEM_EXTRACTION_PROMPT},
        {
            "role": "user",
            "content": (
                f"Extract ONLY these {len(remaining_fields)} pathology fields with exact verbatim evidence spans "
                f"(return null if unreported):\n"
                f"{field_block}\n\n"
                f"PATHOLOGY REPORT:\n{wrap_untrusted_report(normalized_report)}"
            ),
        },
    ]


def run_v4_hybrid_document(
    doc: IngestedDocument,
    model_tag: str,
    config: AppConfig,
    client: LLMClientProtocol,
    *,
    options: V3Options | None = None,
    trace_store: SQLiteTraceStore | None = None,
) -> V4HybridResult:
    """Execute the v4 Hybrid pipeline (Stage-1 Deterministic Proposer -> Stage-2 Selective Agentic LLM)."""
    v3_opts = options or V3Options.from_config(config)
    spec = config.models.get_model_spec(model_tag)

    # 1. Stage-1 Deterministic Proposer (<10 ms CPU)
    t_s1 = time.perf_counter()
    prop: ProposalResult = propose_deterministic_fields_v4(doc, config)
    s1_ms = (time.perf_counter() - t_s1) * 1000.0
    locked = prop.locked_fields
    remaining = [f for f in FIELD_NAMES if f not in locked]

    # Check adaptive context tier; if doc exceeds max tier (>8K), let v3 chunking handle full doc
    selected_ctx, _ = select_adaptive_num_ctx(doc, config, v3_opts)
    if selected_ctx is None:
        v3_res = run_v3_document(doc, model_tag, config, client, options=v3_opts, trace_store=trace_store)
        return V4HybridResult(
            v3_result=v3_res,
            deterministic_locked_fields=[],
            deterministic_rejected_fields=prop.rejected_candidates,
            stage1_latency_ms=s1_ms,
            stage2_requested_fields=list(FIELD_NAMES),
        )

    # 2. Stage-2 Selective LLM Extraction for ONLY remaining fields
    merged_fields: dict[str, Any] = {f: empty_field_dict(f) for f in FIELD_NAMES}
    for f, entry in locked.items():
        merged_fields[f] = dict(entry)

    stage2_call: LLMCallResult | None = None
    parse_err: str | None = None

    if remaining:
        messages = _build_selective_extraction_messages_v4(doc.normalized_text, remaining)
        subset_schema = get_ollama_json_schema(build_repair_schema(remaining))
        # Scale num_predict proportionally to remaining field count (saves decoding time)
        scaled_predict = min(
            max(int(v3_opts.num_predict_extraction * (len(remaining) / len(FIELD_NAMES))) + 128, 384),
            v3_opts.num_predict_extraction,
        )
        try:
            stage2_call = _invoke_client(
                client,
                model_tag=spec.tag,
                messages=messages,
                response_schema=subset_schema,
                expected_output_tokens=scaled_predict,
                num_ctx_override=selected_ctx,
                num_predict=scaled_predict,
            )
        except OutputTruncatedError:
            expanded = min(max(scaled_predict * 2, 1024), 1536)
            stage2_call = _invoke_client(
                client,
                model_tag=spec.tag,
                messages=messages,
                response_schema=subset_schema,
                expected_output_tokens=expanded,
                num_ctx_override=selected_ctx,
                num_predict=expanded,
            )
        obj, parse_err = parse_json_payload(stage2_call.content)
        if obj is not None:
            coerced = coerce_fields_best_effort(obj)
            for f in remaining:
                if f in coerced:
                    merged_fields[f] = coerced[f]

    # 3. Hand merged Stage-1 + Stage-2 payload into v3's validate -> review -> fault-isolated repair graph!
    initial_payload = InitialExtractionPayload(
        extraction_id=f"v4_hybrid_{doc.doc_id}",
        raw_response=stage2_call.content if stage2_call else "",
        parsed_fields=merged_fields,
        parse_error=parse_err,
        call_result=stage2_call,
    )
    v3_res = run_v3_document(
        doc,
        model_tag,
        config,
        client,
        initial_extraction=initial_payload,
        options=v3_opts,
        trace_store=trace_store,
    )
    # Add Stage-1 deterministic proposer latency (Stage-2 call is already counted via initial_payload.call_result)
    v3_res.total_latency_ms += s1_ms
    if stage2_call is not None and v3_res.total_llm_calls == 0:
        v3_res.total_llm_calls += 1
        v3_res.total_prompt_tokens += stage2_call.prompt_eval_count or stage2_call.estimated_prompt_tokens
        v3_res.total_eval_tokens += stage2_call.eval_count or 0
        v3_res.total_latency_ms += stage2_call.latency_ms

    return V4HybridResult(
        v3_result=v3_res,
        deterministic_locked_fields=sorted(locked.keys()),
        deterministic_rejected_fields=prop.rejected_candidates,
        stage1_latency_ms=s1_ms,
        stage2_requested_fields=remaining,
    )

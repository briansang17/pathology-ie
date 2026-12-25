"""Orchestrator for all 4 configurations: Baseline, Structured, Validated (Ablation), Agentic."""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

from .agent import (
    InitialExtractionPayload,
    RepairTraceEntry,
    build_pathology_graph,
    coerce_fields_best_effort,
    parse_json_payload,
)
from .config import AppConfig
from .ingestion import IngestedDocument
from .ollama_client import (
    ContextLengthExceededError,
    LLMCallResult,
    LLMClientProtocol,
    OllamaRuntimeError,
    RuntimeMetadata,
)
from .prompts import build_extraction_messages
from .schema import (
    FIELD_NAMES,
    PathologyExtraction,
    empty_field_dict,
    get_ollama_json_schema,
    postprocess_extraction_dict,
)
from .verification import FieldValidationResult, ValidationIssue

logger = logging.getLogger("pathology_ie.pipeline")

ConfigName = Literal["baseline", "structured", "validated", "agentic"]
ALL_CONFIGS: tuple[ConfigName, ...] = ("baseline", "structured", "validated", "agentic")


@dataclass
class PipelineResult:
    """Standardized output contract for any configuration run on one document."""

    doc_id: str
    configuration: ConfigName
    status: Literal["ok", "failed"]
    runtime_metadata: RuntimeMetadata
    fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    initial_extraction_id: str | None = None
    parse_error: str | None = None
    error: str | None = None
    validation_results: dict[str, FieldValidationResult] | None = None
    review_flags: dict[str, list[ValidationIssue]] | None = None
    unresolved_fields: list[str] = field(default_factory=list)
    confirmed_null_fields: list[str] = field(default_factory=list)
    repair_attempts: dict[str, int] = field(default_factory=dict)
    repair_trace: list[RepairTraceEntry] = field(default_factory=list)
    raw_initial_response: str | None = None
    total_llm_calls: int = 0
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_eval_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "configuration": self.configuration,
            "status": self.status,
            "runtime_metadata": self.runtime_metadata.to_dict(),
            "initial_extraction_id": self.initial_extraction_id,
            "fields": self.fields,
            "parse_error": self.parse_error,
            "error": self.error,
            "validation_results": (
                {k: v.to_dict() for k, v in self.validation_results.items()}
                if self.validation_results is not None
                else None
            ),
            "review_flags": (
                {k: [i.to_dict() for i in v] for k, v in self.review_flags.items()}
                if self.review_flags is not None
                else None
            ),
            "unresolved_fields": self.unresolved_fields,
            "confirmed_null_fields": self.confirmed_null_fields,
            "repair_attempts": self.repair_attempts,
            "repair_trace": [t.to_dict() for t in self.repair_trace],
            "total_llm_calls": self.total_llm_calls,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_eval_tokens": self.total_eval_tokens,
        }


def _aggregate_call_stats(calls: Sequence[LLMCallResult]) -> tuple[int, float, int, int]:
    n = len(calls)
    latency = sum(c.latency_ms for c in calls)
    p_tok = sum(c.prompt_eval_count or 0 for c in calls)
    e_tok = sum(c.eval_count or 0 for c in calls)
    return n, latency, p_tok, e_tok


class PathologyPipeline:
    """Runs one document and one model at a time across all 4 extraction configurations."""

    def __init__(self, config: AppConfig, client: LLMClientProtocol) -> None:
        self.config = config
        self.client = client
        self._graph = build_pathology_graph(client, config)

    def _run_structured_initial_pass(
        self, doc: IngestedDocument, model_tag: str
    ) -> InitialExtractionPayload:
        messages = build_extraction_messages(doc.normalized_text, include_json_instructions=False)
        schema = get_ollama_json_schema(PathologyExtraction)
        call_res = self.client.chat(
            model_key_or_tag=model_tag,
            messages=messages,
            response_schema=schema,
            expected_output_tokens=self.config.ollama.inference.expected_output_tokens_extraction,
        )
        obj, parse_err = parse_json_payload(call_res.content)
        fields = (
            coerce_fields_best_effort(obj)
            if obj is not None
            else {f: empty_field_dict(f) for f in FIELD_NAMES}
        )
        return InitialExtractionPayload(
            extraction_id=f"ext_{doc.doc_id}_{uuid.uuid4().hex[:8]}",
            raw_response=call_res.content,
            parsed_fields=fields,
            parse_error=parse_err,
            call_result=call_res,
        )

    def run_baseline(self, doc: IngestedDocument, model_key_or_tag: str) -> PipelineResult:
        """Configuration 1: Single pass, free-form output, JSON parsing."""
        spec = self.config.models.get_model_spec(model_key_or_tag)
        meta = self.client.get_runtime_metadata(spec.tag)
        try:
            messages = build_extraction_messages(
                doc.normalized_text, include_json_instructions=True
            )
            call_res = self.client.chat(
                model_key_or_tag=spec.tag,
                messages=messages,
                response_schema=None,
                expected_output_tokens=self.config.ollama.inference.expected_output_tokens_extraction,
            )
            obj, parse_err = parse_json_payload(call_res.content)
            raw_fields = (
                coerce_fields_best_effort(obj)
                if obj is not None
                else {f: empty_field_dict(f) for f in FIELD_NAMES}
            )
            final_fields = postprocess_extraction_dict(raw_fields)
            n_calls, latency, p_tok, e_tok = _aggregate_call_stats([call_res])
            return PipelineResult(
                doc_id=doc.doc_id,
                configuration="baseline",
                status="ok",
                runtime_metadata=meta,
                fields=final_fields,
                parse_error=parse_err,
                raw_initial_response=call_res.content,
                total_llm_calls=n_calls,
                total_latency_ms=latency,
                total_prompt_tokens=p_tok,
                total_eval_tokens=e_tok,
            )
        except (ContextLengthExceededError, OllamaRuntimeError) as exc:
            logger.error(
                "Baseline extraction failed loudly",
                extra={"event": "doc_failed", "doc_id": doc.doc_id, "config": "baseline", "error": str(exc)},
            )
            return PipelineResult(
                doc_id=doc.doc_id,
                configuration="baseline",
                status="failed",
                runtime_metadata=meta,
                error=str(exc),
            )

    def run_structured(
        self,
        doc: IngestedDocument,
        model_key_or_tag: str,
        *,
        precomputed: InitialExtractionPayload | None = None,
    ) -> tuple[PipelineResult, InitialExtractionPayload | None]:
        """Configuration 2: Single pass, schema-constrained output."""
        spec = self.config.models.get_model_spec(model_key_or_tag)
        meta = self.client.get_runtime_metadata(spec.tag)
        try:
            payload = (
                precomputed
                if precomputed is not None
                else self._run_structured_initial_pass(doc, spec.tag)
            )
            final_fields = postprocess_extraction_dict(payload.parsed_fields)
            calls = [payload.call_result] if payload.call_result is not None else []
            n_calls, latency, p_tok, e_tok = _aggregate_call_stats(calls)
            result = PipelineResult(
                doc_id=doc.doc_id,
                configuration="structured",
                status="ok",
                runtime_metadata=meta,
                fields=final_fields,
                initial_extraction_id=payload.extraction_id,
                parse_error=payload.parse_error,
                raw_initial_response=payload.raw_response,
                total_llm_calls=n_calls,
                total_latency_ms=latency,
                total_prompt_tokens=p_tok,
                total_eval_tokens=e_tok,
            )
            return result, payload
        except (ContextLengthExceededError, OllamaRuntimeError) as exc:
            logger.error(
                "Structured extraction failed loudly",
                extra={"event": "doc_failed", "doc_id": doc.doc_id, "config": "structured", "error": str(exc)},
            )
            return (
                PipelineResult(
                    doc_id=doc.doc_id,
                    configuration="structured",
                    status="failed",
                    runtime_metadata=meta,
                    error=str(exc),
                ),
                None,
            )

    def run_validated(
        self,
        doc: IngestedDocument,
        model_key_or_tag: str,
        *,
        initial_extraction: InitialExtractionPayload | None = None,
    ) -> PipelineResult:
        """Configuration 3 (Ablation): Reuses Structured output + Validation & Review (flags only)."""
        spec = self.config.models.get_model_spec(model_key_or_tag)
        meta = self.client.get_runtime_metadata(spec.tag)
        try:
            payload = (
                initial_extraction
                if initial_extraction is not None
                else self._run_structured_initial_pass(doc, spec.tag)
            )
            final_state = self._graph.invoke(
                {
                    "document": doc,
                    "model_tag": spec.tag,
                    "enable_repair": False,
                    "initial_extraction": payload,
                    "llm_calls": [payload.call_result] if payload.call_result else [],
                }
            )
            final_fields = postprocess_extraction_dict(final_state["current_fields"])
            n_calls, latency, p_tok, e_tok = _aggregate_call_stats(final_state.get("llm_calls") or [])
            return PipelineResult(
                doc_id=doc.doc_id,
                configuration="validated",
                status="ok",
                runtime_metadata=meta,
                fields=final_fields,
                initial_extraction_id=payload.extraction_id,
                parse_error=final_state.get("extraction_parse_error"),
                validation_results=final_state.get("validation_results"),
                review_flags=final_state.get("review_flags"),
                raw_initial_response=payload.raw_response,
                total_llm_calls=n_calls,
                total_latency_ms=latency,
                total_prompt_tokens=p_tok,
                total_eval_tokens=e_tok,
            )
        except (ContextLengthExceededError, OllamaRuntimeError) as exc:
            logger.error(
                "Validated ablation failed loudly",
                extra={"event": "doc_failed", "doc_id": doc.doc_id, "config": "validated", "error": str(exc)},
            )
            return PipelineResult(
                doc_id=doc.doc_id,
                configuration="validated",
                status="failed",
                runtime_metadata=meta,
                error=str(exc),
            )

    def run_agentic(
        self,
        doc: IngestedDocument,
        model_key_or_tag: str,
        *,
        initial_extraction: InitialExtractionPayload | None = None,
    ) -> PipelineResult:
        """Configuration 4: Full 4-node LangGraph pipeline reusing Structured initial output."""
        spec = self.config.models.get_model_spec(model_key_or_tag)
        meta = self.client.get_runtime_metadata(spec.tag)
        try:
            payload = (
                initial_extraction
                if initial_extraction is not None
                else self._run_structured_initial_pass(doc, spec.tag)
            )
            final_state = self._graph.invoke(
                {
                    "document": doc,
                    "model_tag": spec.tag,
                    "enable_repair": True,
                    "initial_extraction": payload,
                    "llm_calls": [payload.call_result] if payload.call_result else [],
                }
            )
            final_fields = postprocess_extraction_dict(final_state["current_fields"])
            n_calls, latency, p_tok, e_tok = _aggregate_call_stats(final_state.get("llm_calls") or [])
            return PipelineResult(
                doc_id=doc.doc_id,
                configuration="agentic",
                status="ok",
                runtime_metadata=meta,
                fields=final_fields,
                initial_extraction_id=payload.extraction_id,
                parse_error=final_state.get("extraction_parse_error"),
                validation_results=final_state.get("validation_results"),
                review_flags=final_state.get("review_flags"),
                unresolved_fields=list(final_state.get("unresolved_fields") or []),
                confirmed_null_fields=list(final_state.get("confirmed_null_fields") or []),
                repair_attempts=dict(final_state.get("repair_attempts") or {}),
                repair_trace=list(final_state.get("repair_trace") or []),
                raw_initial_response=payload.raw_response,
                total_llm_calls=n_calls,
                total_latency_ms=latency,
                total_prompt_tokens=p_tok,
                total_eval_tokens=e_tok,
            )
        except (ContextLengthExceededError, OllamaRuntimeError) as exc:
            logger.error(
                "Agentic pipeline failed loudly",
                extra={"event": "doc_failed", "doc_id": doc.doc_id, "config": "agentic", "error": str(exc)},
            )
            return PipelineResult(
                doc_id=doc.doc_id,
                configuration="agentic",
                status="failed",
                runtime_metadata=meta,
                error=str(exc),
            )

    def run_all_configurations(
        self, doc: IngestedDocument, model_key_or_tag: str
    ) -> dict[ConfigName, PipelineResult]:
        """Run all 4 configurations sequentially on one document, strictly sharing Config 2's output."""
        baseline_res = self.run_baseline(doc, model_key_or_tag)
        structured_res, shared_initial = self.run_structured(doc, model_key_or_tag)

        if shared_initial is None:
            # Structured extraction failed (e.g., context overflow) -> propagate loud failure
            validated_res = PipelineResult(
                doc_id=doc.doc_id,
                configuration="validated",
                status="failed",
                runtime_metadata=structured_res.runtime_metadata,
                error=structured_res.error,
            )
            agentic_res = PipelineResult(
                doc_id=doc.doc_id,
                configuration="agentic",
                status="failed",
                runtime_metadata=structured_res.runtime_metadata,
                error=structured_res.error,
            )
        else:
            validated_res = self.run_validated(
                doc, model_key_or_tag, initial_extraction=shared_initial
            )
            agentic_res = self.run_agentic(
                doc, model_key_or_tag, initial_extraction=shared_initial
            )

        return {
            "baseline": baseline_res,
            "structured": structured_res,
            "validated": validated_res,
            "agentic": agentic_res,
        }

    def run_batch(
        self,
        docs: Sequence[IngestedDocument],
        model_key_or_tag: str,
        *,
        unload_after: bool = False,
    ) -> list[dict[ConfigName, PipelineResult]]:
        """Process documents strictly one at a time on a single loaded model."""
        results: list[dict[ConfigName, PipelineResult]] = []
        spec = self.config.models.get_model_spec(model_key_or_tag)
        for doc in docs:
            results.append(self.run_all_configurations(doc, spec.tag))
        if unload_after:
            self.client.unload_model(spec.tag)
        return results

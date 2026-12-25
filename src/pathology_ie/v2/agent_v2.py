"""v2 4-node LangGraph Agent with snap-to-exact-span, boilerplate suppression,
3-tier human-in-the-loop routing (`auto_accept` / `needs_review` / `unresolved_abstain`),
and pre-extraction chunking router for oversized documents.
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph

from ..agent import (
    InitialExtractionPayload,
    RepairTraceEntry,
    RepairUnit,
    coerce_fields_best_effort,
    parse_json_payload,
)
from ..chunking import chunk_document_by_sections, merge_chunk_results, needs_chunking
from ..config import AppConfig
from ..ingestion import IngestedDocument, ingest_text
from ..ollama_client import LLMCallResult, LLMClientProtocol, RuntimeMetadata
from ..prompts import build_extraction_messages, build_repair_messages
from ..review import extract_keyword_passages
from ..safety import scan_input_safety
from ..schema import (
    FIELD_MODELS,
    FIELD_NAMES,
    PathologyExtraction,
    build_repair_schema,
    empty_field_dict,
    get_ollama_json_schema,
    postprocess_extraction_dict,
)
from ..verification import FieldValidationResult, ValidationIssue
from .review_v2 import DEFAULT_BOILERPLATE_PATTERNS, run_review_v2
from .verification_v2 import validate_all_fields_v2

logger = logging.getLogger("pathology_ie.v2.agent")

FieldTier = Literal["auto_accept", "needs_review", "unresolved_abstain"]


@dataclass
class V2Result:
    """Standardized output contract for the v2 agentic pipeline."""

    doc_id: str
    status: Literal["ok", "failed"]
    runtime_metadata: RuntimeMetadata
    fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    initial_extraction_id: str | None = None
    validation_results: dict[str, FieldValidationResult] = field(default_factory=dict)
    review_flags: dict[str, list[ValidationIssue]] = field(default_factory=dict)
    field_tiers: dict[str, FieldTier] = field(default_factory=dict)
    doc_tier: FieldTier = "auto_accept"
    snapped_fields: list[str] = field(default_factory=list)
    boilerplate_suppressed: list[str] = field(default_factory=list)
    unresolved_fields: list[str] = field(default_factory=list)
    confirmed_null_fields: list[str] = field(default_factory=list)
    repair_attempts: dict[str, int] = field(default_factory=dict)
    repair_trace: list[RepairTraceEntry] = field(default_factory=list)
    chunked: bool = False
    chunk_count: int = 1
    parse_error: str | None = None
    error: str | None = None
    total_llm_calls: int = 0
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_eval_tokens: int = 0
    safety_flags: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "version": "v2",
            "status": self.status,
            "runtime_metadata": self.runtime_metadata.to_dict(),
            "initial_extraction_id": self.initial_extraction_id,
            "doc_tier": self.doc_tier,
            "field_tiers": self.field_tiers,
            "snapped_fields": self.snapped_fields,
            "boilerplate_suppressed": self.boilerplate_suppressed,
            "unresolved_fields": self.unresolved_fields,
            "confirmed_null_fields": self.confirmed_null_fields,
            "fields": self.fields,
            "validation_results": {k: v.to_dict() for k, v in self.validation_results.items()},
            "review_flags": {k: [i.to_dict() for i in v] for k, v in self.review_flags.items()},
            "repair_attempts": self.repair_attempts,
            "repair_trace": [t.to_dict() for t in self.repair_trace],
            "chunked": self.chunked,
            "chunk_count": self.chunk_count,
            "parse_error": self.parse_error,
            "error": self.error,
            "total_llm_calls": self.total_llm_calls,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_eval_tokens": self.total_eval_tokens,
            "safety_flags": self.safety_flags,
        }


class V2State(TypedDict, total=False):
    document: IngestedDocument
    model_tag: str
    initial_extraction: InitialExtractionPayload | None
    current_fields: dict[str, Any]
    extraction_parse_error: str | None
    validation_results: dict[str, FieldValidationResult]
    review_flags: dict[str, list[ValidationIssue]]
    boilerplate_suppressed: list[str]
    repair_attempts: dict[str, int]
    confirmed_null_fields: list[str]
    unresolved_fields: list[str]
    pending_repair_units: list[RepairUnit]
    repair_trace: list[RepairTraceEntry]
    last_repaired_trace_indices: list[int]
    llm_calls: list[LLMCallResult]


def _hard_issues(vr: FieldValidationResult) -> list[ValidationIssue]:
    """Return only blocking issues (exclude informational `snapped_from_fuzzy`)."""
    return [i for i in vr.issues if i.code != "snapped_from_fuzzy"]


def _compute_tiers(
    validation_results: dict[str, FieldValidationResult],
    review_flags: dict[str, list[ValidationIssue]],
    unresolved: set[str],
) -> tuple[dict[str, FieldTier], FieldTier, list[str]]:
    """Assign 3-tier human-in-the-loop review routing per field and per document."""
    tiers: dict[str, FieldTier] = {}
    snapped: list[str] = []
    for name in FIELD_NAMES:
        vr = validation_results[name]
        is_snapped = any(i.code == "snapped_from_fuzzy" for i in vr.issues)
        if is_snapped:
            snapped.append(name)

        if name in unresolved:
            tiers[name] = "unresolved_abstain"
        elif _hard_issues(vr) or any(i.source == "cross_field" for i in review_flags.get(name, [])):
            tiers[name] = "needs_review"
        elif is_snapped or str(vr.value or "").lower() == "indeterminate" or any(
            i.source == "missed_finding" for i in review_flags.get(name, [])
        ):
            tiers[name] = "needs_review"
        else:
            tiers[name] = "auto_accept"

    if any(t == "unresolved_abstain" for t in tiers.values()):
        doc_tier: FieldTier = "unresolved_abstain"
    elif any(t == "needs_review" for t in tiers.values()):
        doc_tier = "needs_review"
    else:
        doc_tier = "auto_accept"
    return tiers, doc_tier, snapped


def build_v2_graph(
    client: LLMClientProtocol,
    config: AppConfig,
    *,
    snap_threshold: float | None = None,
    boilerplate_patterns: tuple[str, ...] | None = None,
):
    """Compile the v2 LangGraph StateGraph."""
    eff_snap = float(config.v2.snap_threshold if snap_threshold is None else snap_threshold)
    eff_bp = tuple(config.v2.boilerplate_patterns if boilerplate_patterns is None else boilerplate_patterns)
    max_attempts = config.agent.max_repair_attempts_per_field
    coupled_ln_group = tuple(
        config.agent.coupled_field_groups.get(
            "lymph_nodes",
            ["lymph_node_status", "positive_lymph_nodes", "examined_lymph_nodes"],
        )
    )
    coupled_ln_set = frozenset(coupled_ln_group)

    def extract_node(state: V2State) -> dict[str, Any]:
        doc = state["document"]
        model_tag = state["model_tag"]
        pre = state.get("initial_extraction")
        calls = list(state.get("llm_calls") or [])
        if pre is not None:
            return {
                "current_fields": {k: (dict(v) if isinstance(v, dict) else v) for k, v in pre.parsed_fields.items()},
                "extraction_parse_error": pre.parse_error,
                "repair_attempts": {f: 0 for f in FIELD_NAMES},
                "confirmed_null_fields": [],
                "unresolved_fields": [],
                "boilerplate_suppressed": [],
                "repair_trace": [],
                "last_repaired_trace_indices": [],
                "llm_calls": calls,
            }
        messages = build_extraction_messages(doc.normalized_text, include_json_instructions=False)
        schema = get_ollama_json_schema(PathologyExtraction)
        call_res = client.chat(
            model_key_or_tag=model_tag,
            messages=messages,
            response_schema=schema,
            expected_output_tokens=config.ollama.inference.expected_output_tokens_extraction,
        )
        calls.append(call_res)
        obj, parse_err = parse_json_payload(call_res.content)
        fields = (
            coerce_fields_best_effort(obj)
            if obj is not None
            else {f: empty_field_dict(f) for f in FIELD_NAMES}
        )
        return {
            "current_fields": fields,
            "extraction_parse_error": parse_err,
            "repair_attempts": {f: 0 for f in FIELD_NAMES},
            "confirmed_null_fields": [],
            "unresolved_fields": [],
            "boilerplate_suppressed": [],
            "repair_trace": [],
            "last_repaired_trace_indices": [],
            "llm_calls": calls,
        }

    def validate_node(state: V2State) -> dict[str, Any]:
        doc = state["document"]
        current_fields = dict(state["current_fields"])
        validation_results = validate_all_fields_v2(
            current_fields, doc, config, snap_threshold=eff_snap
        )
        updated_fields: dict[str, Any] = {}
        for name in FIELD_NAMES:
            res = validation_results[name]
            if res.match_status != "invalid_schema":
                entry: dict[str, Any] = {"value": res.value, "evidence": res.evidence}
                if name == "tumor_size":
                    entry["unit"] = res.unit
                updated_fields[name] = entry
            else:
                updated_fields[name] = current_fields.get(name, empty_field_dict(name))

        trace = list(state.get("repair_trace") or [])
        for idx in state.get("last_repaired_trace_indices") or []:
            if 0 <= idx < len(trace):
                trace[idx].post_validation_issues = {
                    f: [iss.to_dict() for iss in validation_results[f].issues]
                    for f in trace[idx].fields
                }
        return {
            "current_fields": updated_fields,
            "validation_results": validation_results,
            "repair_trace": trace,
        }

    def review_node(state: V2State) -> dict[str, Any]:
        doc = state["document"]
        current_fields = dict(state["current_fields"])
        validation_results = dict(state["validation_results"])
        attempts = dict(state.get("repair_attempts") or {f: 0 for f in FIELD_NAMES})
        confirmed_null = set(state.get("confirmed_null_fields") or [])
        unresolved = set(state.get("unresolved_fields") or [])
        prev_suppressed = set(state.get("boilerplate_suppressed") or [])
        confirmed_null = {f for f in confirmed_null if validation_results[f].value is None}

        review_flags, suppressed = run_review_v2(
            validation_results,
            doc,
            config,
            skip_missed_fields=(confirmed_null | unresolved),
            boilerplate_patterns=eff_bp,
        )
        all_suppressed = sorted(prev_suppressed | set(suppressed))

        # Record cross-field issues onto latest repair trace entries (parity with v1)
        trace = list(state.get("repair_trace") or [])
        for idx in state.get("last_repaired_trace_indices") or []:
            if 0 <= idx < len(trace):
                entry_obj = trace[idx]
                for f in entry_obj.fields:
                    extra_rf = [iss.to_dict() for iss in review_flags.get(f, [])]
                    if extra_rf:
                        existing = list(entry_obj.post_validation_issues.get(f, []))
                        existing.extend(extra_rf)
                        entry_obj.post_validation_issues[f] = existing

        hard_by_field: dict[str, list[ValidationIssue]] = {}
        missed_by_field: dict[str, list[ValidationIssue]] = {}
        cross_ln = False
        for name in FIELD_NAMES:
            v_hard = _hard_issues(validation_results[name])
            r_cross = [i for i in review_flags[name] if i.source == "cross_field"]
            r_missed = [i for i in review_flags[name] if i.source == "missed_finding"]
            if r_cross and name in coupled_ln_set:
                cross_ln = True
            if v_hard + r_cross:
                hard_by_field[name] = v_hard + r_cross
            if r_missed:
                missed_by_field[name] = r_missed

        exhausted_changed = False
        for name in FIELD_NAMES:
            if attempts.get(name, 0) < max_attempts:
                continue
            if name in hard_by_field:
                current_fields[name] = empty_field_dict(name)
                unresolved.add(name)
                exhausted_changed = True
            elif name in missed_by_field:
                confirmed_null.add(name)
                missed_by_field.pop(name, None)

        if exhausted_changed:
            validation_results = validate_all_fields_v2(
                current_fields, doc, config, snap_threshold=eff_snap
            )
            review_flags, _ = run_review_v2(
                validation_results,
                doc,
                config,
                skip_missed_fields=(confirmed_null | unresolved),
                boilerplate_patterns=eff_bp,
            )
            hard_by_field = {}
            missed_by_field = {}
            cross_ln = False
            for name in FIELD_NAMES:
                v_hard = _hard_issues(validation_results[name])
                r_cross = [i for i in review_flags[name] if i.source == "cross_field"]
                r_missed = [i for i in review_flags[name] if i.source == "missed_finding"]
                if r_cross and name in coupled_ln_set:
                    cross_ln = True
                if v_hard + r_cross:
                    hard_by_field[name] = v_hard + r_cross
                if r_missed:
                    missed_by_field[name] = r_missed
            if cross_ln and all(attempts.get(f, 0) >= max_attempts for f in coupled_ln_group):
                for f in coupled_ln_group:
                    current_fields[f] = empty_field_dict(f)
                    unresolved.add(f)
                validation_results = validate_all_fields_v2(
                    current_fields, doc, config, snap_threshold=eff_snap
                )
                review_flags, _ = run_review_v2(
                    validation_results,
                    doc,
                    config,
                    skip_missed_fields=(confirmed_null | unresolved),
                    boilerplate_patterns=eff_bp,
                )
                hard_by_field = {
                    f: _hard_issues(validation_results[f])
                    + [i for i in review_flags[f] if i.source == "cross_field"]
                    for f in FIELD_NAMES
                    if _hard_issues(validation_results[f])
                    or any(i.source == "cross_field" for i in review_flags[f])
                }
                cross_ln = False

        flagged = [
            name
            for name in FIELD_NAMES
            if attempts.get(name, 0) < max_attempts
            and (name in hard_by_field or name in missed_by_field)
        ]

        pending: list[RepairUnit] = []
        handled: set[str] = set()
        ln_flagged = [f for f in coupled_ln_group if f in flagged]
        if cross_ln or len(ln_flagged) >= 2:
            eligible_ln = [f for f in coupled_ln_group if attempts.get(f, 0) < max_attempts]
            if eligible_ln:
                rules: list[str] = []
                for f in coupled_ln_group:
                    for iss in hard_by_field.get(f, []) + missed_by_field.get(f, []):
                        if iss.message not in rules:
                            rules.append(iss.message)
                pending.append(RepairUnit(fields=tuple(eligible_ln), failed_rules=tuple(rules), is_coupled=True))
                handled.update(eligible_ln)

        for name in flagged:
            if name in handled:
                continue
            rules = []
            for iss in hard_by_field.get(name, []) + missed_by_field.get(name, []):
                if iss.message not in rules:
                    rules.append(iss.message)
            pending.append(RepairUnit(fields=(name,), failed_rules=tuple(rules), is_coupled=False))
            handled.add(name)

        return {
            "current_fields": current_fields,
            "validation_results": validation_results,
            "review_flags": review_flags,
            "boilerplate_suppressed": all_suppressed,
            "confirmed_null_fields": sorted(confirmed_null),
            "unresolved_fields": sorted(unresolved),
            "pending_repair_units": pending,
            "last_repaired_trace_indices": [],
            "repair_trace": trace,
        }

    def repair_node(state: V2State) -> dict[str, Any]:
        doc = state["document"]
        model_tag = state["model_tag"]
        current_fields = dict(state["current_fields"])
        attempts = dict(state["repair_attempts"])
        trace = list(state.get("repair_trace") or [])
        calls = list(state.get("llm_calls") or [])
        new_indices: list[int] = []

        for unit in state.get("pending_repair_units") or []:
            for f in unit.fields:
                attempts[f] = attempts.get(f, 0) + 1
            attempt_num = min(attempts[f] for f in unit.fields)

            if attempt_num == 1:
                strategy = "full_report"
                context_text = doc.normalized_text
                context_label = "FULL PATHOLOGY REPORT"
                passages_used: list[str] = []
            else:
                context_text, passages_used, strategy = extract_keyword_passages(
                    doc, unit.fields, config
                )
                context_label = "RELEVANT REPORT PASSAGES (KEYWORD-FILTERED)"

            messages = build_repair_messages(
                fields=unit.fields,
                context_text=context_text,
                failed_rules=unit.failed_rules,
                attempt=attempt_num,
                context_label=context_label,
            )
            subset_schema = get_ollama_json_schema(build_repair_schema(unit.fields))
            call_res = client.chat(
                model_key_or_tag=model_tag,
                messages=messages,
                response_schema=subset_schema,
                expected_output_tokens=config.ollama.inference.expected_output_tokens_repair,
            )
            calls.append(call_res)
            obj, parse_err = parse_json_payload(call_res.content)
            parsed_update: dict[str, Any] = {}
            if obj is not None:
                for f in unit.fields:
                    rv = obj.get(f)
                    if rv is None:
                        parsed_update[f] = empty_field_dict(f)
                    elif isinstance(rv, dict):
                        try:
                            parsed_update[f] = FIELD_MODELS[f].model_validate(rv).model_dump()
                        except Exception:
                            parsed_update[f] = dict(rv)
                    else:
                        parsed_update[f] = rv
                    current_fields[f] = parsed_update[f]
            else:
                for f in unit.fields:
                    parsed_update[f] = {"parse_error": parse_err}
                    current_fields[f] = "INVALID_JSON_OUTPUT"

            trace.append(
                RepairTraceEntry(
                    attempt=attempt_num,
                    fields=list(unit.fields),
                    is_coupled=unit.is_coupled,
                    strategy=strategy,
                    failed_rules=list(unit.failed_rules),
                    passages_used=passages_used,
                    prompt_messages=messages,
                    raw_response=call_res.content,
                    parsed_update=parsed_update,
                    parse_error=parse_err,
                    latency_ms=call_res.latency_ms,
                    prompt_eval_count=call_res.prompt_eval_count,
                    eval_count=call_res.eval_count,
                )
            )
            new_indices.append(len(trace) - 1)

        return {
            "current_fields": current_fields,
            "repair_attempts": attempts,
            "repair_trace": trace,
            "last_repaired_trace_indices": new_indices,
            "pending_repair_units": [],
            "llm_calls": calls,
        }

    def route(state: V2State) -> str:
        return "repair" if state.get("pending_repair_units") else END

    g = StateGraph(V2State)
    g.add_node("extract", extract_node)
    g.add_node("validate", validate_node)
    g.add_node("review", review_node)
    g.add_node("repair", repair_node)
    g.add_edge(START, "extract")
    g.add_edge("extract", "validate")
    g.add_edge("validate", "review")
    g.add_conditional_edges("review", route, {"repair": "repair", END: END})
    g.add_edge("repair", "validate")
    return g.compile()


def run_v2_document(
    doc: IngestedDocument,
    model_tag: str,
    config: AppConfig,
    client: LLMClientProtocol,
    *,
    initial_extraction: InitialExtractionPayload | None = None,
    snap_threshold: float | None = None,
    boilerplate_patterns: tuple[str, ...] | None = None,
) -> V2Result:
    """Run v2 agentic extraction on one document (auto-chunking if it exceeds num_ctx)."""
    eff_snap = float(config.v2.snap_threshold if snap_threshold is None else snap_threshold)
    eff_bp = tuple(config.v2.boilerplate_patterns if boilerplate_patterns is None else boilerplate_patterns)
    spec = config.models.get_model_spec(model_tag)
    meta = client.get_runtime_metadata(spec.tag)
    graph = build_v2_graph(
        client,
        config,
        snap_threshold=eff_snap,
        boilerplate_patterns=eff_bp,
    )

    safety_report = scan_input_safety(doc.raw_text)
    safety_flags_list = [f.to_dict() for f in safety_report.flags]
    tracked_calls: list[LLMCallResult] = []

    try:
        # Pre-extraction chunking router (only when report exceeds num_ctx)
        if initial_extraction is None and needs_chunking(doc, config):
            chunks = chunk_document_by_sections(doc, config)
            chunk_results = []
            for ch in chunks:
                ch_doc = ingest_text(ch.text, doc_id=f"{doc.doc_id}_c{ch.chunk_index}")
                st = graph.invoke({"document": ch_doc, "model_tag": spec.tag, "llm_calls": []})
                tracked_calls.extend(st.get("llm_calls") or [])
                from ..pipeline import PipelineResult
                chunk_results.append(
                    PipelineResult(
                        doc_id=ch_doc.doc_id,
                        configuration="agentic",
                        status="ok",
                        runtime_metadata=meta,
                        fields=postprocess_extraction_dict(st["current_fields"]),
                        unresolved_fields=list(st.get("unresolved_fields") or []),
                    )
                )
            v2_validator = lambda f_map, d, c: validate_all_fields_v2(f_map, d, c, snap_threshold=eff_snap)
            merged_fields, _ = merge_chunk_results(
                doc, chunks, chunk_results, config, validator_fn=v2_validator
            )
            seen_unres = {f for cr in chunk_results for f in (cr.unresolved_fields or [])}
            merged_unres = {f for f in seen_unres if merged_fields[f].get("value") is None}
            val_res = validate_all_fields_v2(
                {
                    f: (
                        {"value": merged_fields[f].get("raw_value"), "unit": merged_fields[f].get("raw_unit"), "evidence": merged_fields[f].get("evidence")}
                        if f == "tumor_size" and merged_fields[f].get("raw_value") is not None
                        else merged_fields[f]
                    )
                    for f in FIELD_NAMES
                },
                doc,
                config,
                snap_threshold=eff_snap,
            )
            r_flags, suppressed = run_review_v2(
                val_res, doc, config, skip_missed_fields=merged_unres, boilerplate_patterns=eff_bp
            )
            tiers, doc_tier, snapped = _compute_tiers(val_res, r_flags, merged_unres)
            if safety_report.has_high_severity and doc_tier == "auto_accept":
                doc_tier = "needs_review"
            return V2Result(
                doc_id=doc.doc_id,
                status="ok",
                runtime_metadata=meta,
                fields=merged_fields,
                validation_results=val_res,
                review_flags=r_flags,
                field_tiers=tiers,
                doc_tier=doc_tier,
                snapped_fields=snapped,
                boilerplate_suppressed=suppressed,
                unresolved_fields=sorted(merged_unres),
                chunked=True,
                chunk_count=len(chunks),
                total_llm_calls=len(tracked_calls),
                total_latency_ms=round(sum(c.latency_ms for c in tracked_calls), 2),
                total_prompt_tokens=sum(int(c.prompt_eval_count or c.estimated_prompt_tokens) for c in tracked_calls),
                total_eval_tokens=sum(int(c.eval_count or 0) for c in tracked_calls),
                safety_flags=safety_flags_list,
            )

        init_calls = [initial_extraction.call_result] if (initial_extraction and initial_extraction.call_result) else []
        tracked_calls.extend(init_calls)
        final_state = graph.invoke(
            {
                "document": doc,
                "model_tag": spec.tag,
                "initial_extraction": initial_extraction,
                "llm_calls": list(init_calls),
            }
        )
        val_res = final_state["validation_results"]
        r_flags = final_state["review_flags"]
        unresolved = set(final_state.get("unresolved_fields") or [])
        tiers, doc_tier, snapped = _compute_tiers(val_res, r_flags, unresolved)
        if safety_report.has_high_severity and doc_tier == "auto_accept":
            doc_tier = "needs_review"
        all_calls = final_state.get("llm_calls") or []
        ext_id = initial_extraction.extraction_id if initial_extraction else f"v2_{doc.doc_id}_{uuid.uuid4().hex[:8]}"

        return V2Result(
            doc_id=doc.doc_id,
            status="ok",
            runtime_metadata=meta,
            fields=postprocess_extraction_dict(final_state["current_fields"]),
            initial_extraction_id=ext_id,
            validation_results=val_res,
            review_flags=r_flags,
            field_tiers=tiers,
            doc_tier=doc_tier,
            snapped_fields=snapped,
            boilerplate_suppressed=list(final_state.get("boilerplate_suppressed") or []),
            unresolved_fields=sorted(unresolved),
            confirmed_null_fields=list(final_state.get("confirmed_null_fields") or []),
            repair_attempts=dict(final_state.get("repair_attempts") or {}),
            repair_trace=list(final_state.get("repair_trace") or []),
            chunked=False,
            chunk_count=1,
            parse_error=final_state.get("extraction_parse_error"),
            total_llm_calls=len(all_calls),
            total_latency_ms=round(sum(c.latency_ms for c in all_calls), 2),
            total_prompt_tokens=sum(int(c.prompt_eval_count or c.estimated_prompt_tokens) for c in all_calls),
            total_eval_tokens=sum(int(c.eval_count or 0) for c in all_calls),
            safety_flags=safety_flags_list,
        )
    except Exception as exc:
        logger.error("v2 extraction failed loudly", extra={"event": "v2_failed", "doc_id": doc.doc_id, "error": str(exc)})
        return V2Result(
            doc_id=doc.doc_id,
            status="failed",
            runtime_metadata=meta,
            error=str(exc),
            total_llm_calls=len(tracked_calls),
            total_latency_ms=round(sum(c.latency_ms for c in tracked_calls), 2),
            total_prompt_tokens=sum(int(c.prompt_eval_count or c.estimated_prompt_tokens) for c in tracked_calls),
            total_eval_tokens=sum(int(c.eval_count or 0) for c in tracked_calls),
            safety_flags=safety_flags_list,
        )

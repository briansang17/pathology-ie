"""4-node LangGraph pathology extraction agent (Extract -> Validate -> Review -> Repair)."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .config import AppConfig
from .ingestion import IngestedDocument
from .ollama_client import LLMCallResult, LLMClientProtocol
from .prompts import build_extraction_messages, build_repair_messages
from .review import extract_keyword_passages, run_review
from .schema import (
    FIELD_MODELS,
    FIELD_NAMES,
    PathologyExtraction,
    build_repair_schema,
    empty_field_dict,
    get_ollama_json_schema,
)
from .verification import FieldValidationResult, ValidationIssue, validate_all_fields

logger = logging.getLogger("pathology_ie.agent")


@dataclass(frozen=True)
class InitialExtractionPayload:
    """Shared structured initial extraction reused identically by Configs 2, 3, and 4."""

    extraction_id: str
    raw_response: str
    parsed_fields: dict[str, dict[str, Any]]
    parse_error: str | None
    call_result: LLMCallResult | None = None


@dataclass(frozen=True)
class RepairUnit:
    """A single isolated field or coupled group scheduled for targeted repair."""

    fields: tuple[str, ...]
    failed_rules: tuple[str, ...]
    is_coupled: bool = False


@dataclass
class RepairTraceEntry:
    """Full audit record for a single targeted repair call."""

    attempt: int
    fields: list[str]
    is_coupled: bool
    strategy: str  # "full_report" | "keyword_passages" | "section_fallback" | "excerpt_fallback"
    failed_rules: list[str]
    passages_used: list[str]
    prompt_messages: list[dict[str, str]]
    raw_response: str
    parsed_update: dict[str, Any]
    parse_error: str | None = None
    latency_ms: float = 0.0
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    post_validation_issues: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "fields": self.fields,
            "is_coupled": self.is_coupled,
            "strategy": self.strategy,
            "failed_rules": self.failed_rules,
            "passages_used": self.passages_used,
            "raw_response": self.raw_response,
            "parsed_update": self.parsed_update,
            "parse_error": self.parse_error,
            "latency_ms": self.latency_ms,
            "prompt_eval_count": self.prompt_eval_count,
            "eval_count": self.eval_count,
            "post_validation_issues": self.post_validation_issues,
        }


class AgentState(TypedDict, total=False):
    document: IngestedDocument
    model_tag: str
    enable_repair: bool
    initial_extraction: InitialExtractionPayload | None
    current_fields: dict[str, Any]
    extraction_parse_error: str | None
    validation_results: dict[str, FieldValidationResult]
    review_flags: dict[str, list[ValidationIssue]]
    repair_attempts: dict[str, int]
    confirmed_null_fields: list[str]
    unresolved_fields: list[str]
    pending_repair_units: list[RepairUnit]
    repair_trace: list[RepairTraceEntry]
    last_repaired_trace_indices: list[int]
    llm_calls: list[LLMCallResult]


def parse_json_payload(raw_text: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a JSON object from LLM output, stripping optional outer markdown fences for baseline."""
    text = (raw_text or "").strip()
    if not text:
        return None, "Empty model output"

    # Strip ```json ... ``` wrapper if present (common in Baseline free-form output)
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 2 and lines[-1].strip().startswith("```"):
            text = "\n".join(lines[1:-1]).strip()

    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj, None
        return None, f"Expected JSON object at top level, got {type(obj).__name__}"
    except json.JSONDecodeError:
        # Fallback: locate outermost {...} block in free-form baseline prose
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                obj = json.loads(text[start : end + 1])
                if isinstance(obj, dict):
                    return obj, None
            except json.JSONDecodeError as exc:
                return None, f"JSON parse error: {exc.msg}"
        return None, "Could not locate valid JSON object in model output"


def coerce_fields_best_effort(raw_obj: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Apply Pydantic coercion per field where valid, preserving invalid raw entries for Node B."""
    out: dict[str, dict[str, Any]] = {}
    for name in FIELD_NAMES:
        raw_entry = raw_obj.get(name)
        if raw_entry is None:
            out[name] = empty_field_dict(name)
            continue
        if isinstance(raw_entry, dict):
            try:
                parsed = FIELD_MODELS[name].model_validate(raw_entry)
                out[name] = parsed.model_dump()
            except Exception:
                # Preserve invalid dict so Validation node reports exact Pydantic schema errors
                out[name] = dict(raw_entry)
        else:
            out[name] = raw_entry  # type: ignore[assignment]
    return out


def build_pathology_graph(
    client: LLMClientProtocol,
    config: AppConfig,
):
    """Compile the 4-node LangGraph StateGraph (extract -> validate -> review -> repair)."""
    max_attempts = config.agent.max_repair_attempts_per_field
    coupled_ln_group = tuple(
        config.agent.coupled_field_groups.get(
            "lymph_nodes",
            ["lymph_node_status", "positive_lymph_nodes", "examined_lymph_nodes"],
        )
    )
    coupled_ln_set = frozenset(coupled_ln_group)

    def extract_node(state: AgentState) -> dict[str, Any]:
        """Node A (LLM): Extract all 12 fields or reuse Config 2's pre-computed initial extraction."""
        doc = state["document"]
        model_tag = state["model_tag"]
        precomputed = state.get("initial_extraction")
        calls = list(state.get("llm_calls") or [])

        if precomputed is not None:
            logger.info(
                "Reusing pre-computed initial extraction",
                extra={
                    "event": "node_extract_reuse",
                    "doc_id": doc.doc_id,
                    "extraction_id": precomputed.extraction_id,
                },
            )
            return {
                "current_fields": {
                    k: (dict(v) if isinstance(v, dict) else v)
                    for k, v in precomputed.parsed_fields.items()
                },
                "extraction_parse_error": precomputed.parse_error,
                "repair_attempts": {f: 0 for f in FIELD_NAMES},
                "confirmed_null_fields": [],
                "unresolved_fields": [],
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
            "repair_trace": [],
            "last_repaired_trace_indices": [],
            "llm_calls": calls,
        }

    def validate_node(state: AgentState) -> dict[str, Any]:
        """Node B (Python): Validate JSON structure, types, enums, and evidence verification rules."""
        doc = state["document"]
        current_fields = dict(state["current_fields"])
        validation_results = validate_all_fields(current_fields, doc, config)

        # Normalize valid fields in current_fields (e.g., coerced values & clean evidence)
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

        # Annotate the most recent repair trace entries with post-validation outcomes
        trace = list(state.get("repair_trace") or [])
        for idx in state.get("last_repaired_trace_indices") or []:
            if 0 <= idx < len(trace):
                entry_obj = trace[idx]
                entry_obj.post_validation_issues = {
                    f: [iss.to_dict() for iss in validation_results[f].issues]
                    for f in entry_obj.fields
                }

        return {
            "current_fields": updated_fields,
            "validation_results": validation_results,
            "repair_trace": trace,
        }

    def review_node(state: AgentState) -> dict[str, Any]:
        """Node C (Python only, no LLM): Cross-field rules, missed-finding keywords, and repair routing."""
        doc = state["document"]
        enable_repair = bool(state.get("enable_repair", True))
        current_fields = dict(state["current_fields"])
        validation_results = dict(state["validation_results"])
        attempts = dict(state.get("repair_attempts") or {f: 0 for f in FIELD_NAMES})
        confirmed_null = set(state.get("confirmed_null_fields") or [])
        unresolved = set(state.get("unresolved_fields") or [])

        # Remove any field from confirmed_null if a coupled repair subsequently filled it with a non-null value
        confirmed_null = {
            f for f in confirmed_null if validation_results[f].value is None
        }

        skip_missed = confirmed_null | unresolved
        review_flags = run_review(
            validation_results, doc, config, skip_missed_fields=skip_missed
        )

        # Also record cross-field issues onto latest repair trace entries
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

        if not enable_repair:
            # Validated (Ablation): flags only, no repair and no unresolved mutation
            return {
                "review_flags": review_flags,
                "pending_repair_units": [],
                "last_repaired_trace_indices": [],
                "repair_trace": trace,
            }

        # Partition flagged fields into repairable vs exhausted (>= max_attempts)
        hard_issues_by_field: dict[str, list[ValidationIssue]] = {}
        missed_issues_by_field: dict[str, list[ValidationIssue]] = {}
        cross_field_ln_triggered = False

        for name in FIELD_NAMES:
            v_issues = list(validation_results[name].issues)
            r_cross = [i for i in review_flags[name] if i.source == "cross_field"]
            r_missed = [i for i in review_flags[name] if i.source == "missed_finding"]
            if r_cross and name in coupled_ln_set:
                cross_field_ln_triggered = True
            hard = v_issues + r_cross
            if hard:
                hard_issues_by_field[name] = hard
            if r_missed:
                missed_issues_by_field[name] = r_missed

        # Resolve any field that has exhausted max_attempts (2)
        exhausted_changed = False
        for name in FIELD_NAMES:
            if attempts.get(name, 0) < max_attempts:
                continue
            if name in hard_issues_by_field:
                # Failed after 2 attempts -> set value to null, mark unresolved, keep repair trace
                current_fields[name] = empty_field_dict(name)
                unresolved.add(name)
                exhausted_changed = True
                logger.info(
                    "Marking field unresolved after max repair attempts",
                    extra={"event": "field_unresolved", "doc_id": doc.doc_id, "field": name},
                )
            elif name in missed_issues_by_field:
                # Returned null on Attempt 2 with no hard errors -> null is a valid confirmed answer
                confirmed_null.add(name)
                missed_issues_by_field.pop(name, None)

        if exhausted_changed:
            # Recompute validation & review flags after clearing unresolved fields to null
            validation_results = validate_all_fields(current_fields, doc, config)
            review_flags = run_review(
                validation_results, doc, config, skip_missed_fields=(confirmed_null | unresolved)
            )
            # Re-check if any remaining cross-field conflict involves exhausted fields
            hard_issues_by_field = {}
            missed_issues_by_field = {}
            cross_field_ln_triggered = False
            for name in FIELD_NAMES:
                v_issues = list(validation_results[name].issues)
                r_cross = [i for i in review_flags[name] if i.source == "cross_field"]
                r_missed = [i for i in review_flags[name] if i.source == "missed_finding"]
                if r_cross and name in coupled_ln_set:
                    cross_field_ln_triggered = True
                if v_issues + r_cross:
                    hard_issues_by_field[name] = v_issues + r_cross
                if r_missed:
                    missed_issues_by_field[name] = r_missed
            # If cross-field conflict persists and any coupled field is exhausted, clear remaining conflicting ones
            if cross_field_ln_triggered and all(
                attempts.get(f, 0) >= max_attempts for f in coupled_ln_group
            ):
                for f in coupled_ln_group:
                    current_fields[f] = empty_field_dict(f)
                    unresolved.add(f)
                validation_results = validate_all_fields(current_fields, doc, config)
                review_flags = run_review(
                    validation_results, doc, config, skip_missed_fields=(confirmed_null | unresolved)
                )
                hard_issues_by_field = {
                    f: list(validation_results[f].issues)
                    + [i for i in review_flags[f] if i.source == "cross_field"]
                    for f in FIELD_NAMES
                    if validation_results[f].issues
                    or any(i.source == "cross_field" for i in review_flags[f])
                }
                cross_field_ln_triggered = False

        # Schedule repair units ONLY for flagged fields with remaining attempts (< max_attempts)
        flagged_repairable: list[str] = []
        for name in FIELD_NAMES:
            if attempts.get(name, 0) >= max_attempts:
                continue
            if name in hard_issues_by_field or name in missed_issues_by_field:
                flagged_repairable.append(name)

        pending_units: list[RepairUnit] = []
        ln_repairable = [f for f in coupled_ln_group if f in flagged_repairable]
        handled: set[str] = set()

        # Repair coupled lymph-node fields together whenever cross-field rule failed or >=2 LN fields flagged
        if cross_field_ln_triggered or len(ln_repairable) >= 2:
            eligible_ln = [f for f in coupled_ln_group if attempts.get(f, 0) < max_attempts]
            if eligible_ln:
                rules: list[str] = []
                for f in coupled_ln_group:
                    for iss in hard_issues_by_field.get(f, []) + missed_issues_by_field.get(f, []):
                        if iss.message not in rules:
                            rules.append(iss.message)
                pending_units.append(
                    RepairUnit(
                        fields=tuple(eligible_ln),
                        failed_rules=tuple(rules),
                        is_coupled=True,
                    )
                )
                handled.update(eligible_ln)

        for name in flagged_repairable:
            if name in handled:
                continue
            rules = []
            for iss in hard_issues_by_field.get(name, []) + missed_issues_by_field.get(name, []):
                if iss.message not in rules:
                    rules.append(iss.message)
            pending_units.append(
                RepairUnit(fields=(name,), failed_rules=tuple(rules), is_coupled=False)
            )
            handled.add(name)

        return {
            "current_fields": current_fields,
            "validation_results": validation_results,
            "review_flags": review_flags,
            "confirmed_null_fields": sorted(confirmed_null),
            "unresolved_fields": sorted(unresolved),
            "pending_repair_units": pending_units,
            "last_repaired_trace_indices": [],
            "repair_trace": trace,
        }

    def repair_node(state: AgentState) -> dict[str, Any]:
        """Node D (Targeted LLM): Isolated repair for flagged fields, Attempt 1 != Attempt 2."""
        doc = state["document"]
        model_tag = state["model_tag"]
        current_fields = dict(state["current_fields"])
        attempts = dict(state["repair_attempts"])
        trace = list(state.get("repair_trace") or [])
        calls = list(state.get("llm_calls") or [])
        new_trace_indices: list[int] = []

        for unit in state.get("pending_repair_units") or []:
            for f in unit.fields:
                attempts[f] = attempts.get(f, 0) + 1
            attempt_num = min(attempts[f] for f in unit.fields)

            # Attempt 1: full normalized report.
            # Attempt 2: ONLY report passages matching that field's configured keywords.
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

            subset_model = build_repair_schema(unit.fields)
            subset_schema = get_ollama_json_schema(subset_model)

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
                    raw_val = obj.get(f)
                    if raw_val is None:
                        parsed_update[f] = empty_field_dict(f)
                    elif isinstance(raw_val, dict):
                        try:
                            validated_f = FIELD_MODELS[f].model_validate(raw_val)
                            parsed_update[f] = validated_f.model_dump()
                        except Exception:
                            parsed_update[f] = dict(raw_val)
                    else:
                        parsed_update[f] = raw_val
                    current_fields[f] = parsed_update[f]
            else:
                # Parsing failed for the repair call; record raw failure and keep empty/error marker
                for f in unit.fields:
                    parsed_update[f] = {"parse_error": parse_err}
                    current_fields[f] = "INVALID_JSON_OUTPUT"

            trace_entry = RepairTraceEntry(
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
            trace.append(trace_entry)
            new_trace_indices.append(len(trace) - 1)

            logger.info(
                "Completed targeted repair call",
                extra={
                    "event": "node_repair",
                    "doc_id": doc.doc_id,
                    "fields": list(unit.fields),
                    "attempt": attempt_num,
                    "strategy": strategy,
                    "is_coupled": unit.is_coupled,
                },
            )

        return {
            "current_fields": current_fields,
            "repair_attempts": attempts,
            "repair_trace": trace,
            "last_repaired_trace_indices": new_trace_indices,
            "pending_repair_units": [],
            "llm_calls": calls,
        }

    def route_after_review(state: AgentState) -> str:
        if state.get("enable_repair", True) and state.get("pending_repair_units"):
            return "repair"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("extract", extract_node)
    graph.add_node("validate", validate_node)
    graph.add_node("review", review_node)
    graph.add_node("repair", repair_node)

    graph.add_edge(START, "extract")
    graph.add_edge("extract", "validate")
    graph.add_edge("validate", "review")
    graph.add_conditional_edges("review", route_after_review, {"repair": "repair", END: END})
    graph.add_edge("repair", "validate")

    return graph.compile()

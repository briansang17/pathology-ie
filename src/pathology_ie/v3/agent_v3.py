"""v3 LangGraph Agent: Accuracy + Speed/Compute Optimized Architecture.

Key v3 improvements over v1 and v2:
1. Compact prompts (~40% fewer initial prompt tokens, ~65% fewer repair prompt tokens).
2. Adaptive `num_ctx` (4096 fast M1 KV cache by default, escalates to 8192 ONLY when doc > 4096,
   and auto-chunks only when doc > 8192) + explicit `num_predict` caps.
3. Fast-first differentiated repair routing:
   - Attempt 1 (`keyword_passages_batched`): focused keyword-matched passages (+ addenda), batching
     up to `max_batch_repair_fields` (default 3) independent fields per LLM call (coupled LN group
     still repaired together as one unit). Strictly de-anchored (no faulty values, no full JSON).
   - Single-pass confirmation for `missed_finding`-only flags: if Attempt 1 confirms `null` on the
     exact keyword passages, mark `confirmed_null` immediately (no nagging Attempt 2).
   - Attempt 2 (`full_report_isolated`): triggered ONLY for fields that still have a hard
     validation/cross-field failure after Attempt 1, using isolated full-report context.
4. Deterministic saves before LLM repair: snap-to-exact-span (>=94), grade canonicalization,
   missing-evidence grounding, and high-precision missed-finding suppression.
5. Full compute telemetry (prompt tokens, eval tokens, tokens/s, deterministic saves, num_ctx used).
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence, TypedDict

from langgraph.graph import END, START, StateGraph

from ..agent import (
    InitialExtractionPayload,
    RepairTraceEntry,
    RepairUnit,
    coerce_fields_best_effort,
    parse_json_payload,
)
from ..chunking import chunk_document_by_sections, merge_chunk_results
from ..config import AppConfig
from ..ingestion import IngestedDocument, ingest_text
from ..ollama_client import (
    LLMCallResult,
    LLMClientProtocol,
    OutputTruncatedError,
    RuntimeMetadata,
    estimate_prompt_tokens,
)
from ..review import check_cross_field_rules
from ..safety import redact_pii, scan_input_safety
from ..tracing import LocalTraceRecorder, SQLiteTraceStore, hash_prompt
from ..schema import (
    FIELD_MODELS,
    FIELD_NAMES,
    PathologyExtraction,
    build_repair_schema,
    empty_field_dict,
    get_ollama_json_schema,
    postprocess_extraction_dict,
)
from ..v2.review_v2 import DEFAULT_BOILERPLATE_PATTERNS
from ..verification import FieldValidationResult, ValidationIssue
from .client_v3 import V3OllamaClient
from .prompts_v3 import build_extraction_messages_v3, build_repair_messages_v3
from .review_v3 import extract_keyword_passages_with_addenda, run_review_v3
from .verification_v3 import INFO_ISSUE_CODES, validate_all_fields_v3

logger = logging.getLogger("pathology_ie.v3.agent")

FieldTier = Literal["auto_accept", "needs_review", "unresolved_abstain"]


@dataclass
class V3Options:
    """Tunable v3 runtime and compute parameters."""

    snap_threshold: float = 94.0
    adaptive_num_ctx_tiers: tuple[int, ...] = (4096, 8192)
    num_predict_extraction: int = 768
    num_predict_repair_single: int = 224
    num_predict_repair_batch: int = 384
    max_batch_repair_fields: int = 3
    single_pass_missed_finding: bool = True
    enable_grade_canonicalization: bool = True
    enable_missing_evidence_grounding: bool = True
    boilerplate_patterns: tuple[str, ...] = DEFAULT_BOILERPLATE_PATTERNS

    @classmethod
    def from_config(cls, config: AppConfig) -> "V3Options":
        """Construct V3Options directly from validated `config.v3` YAML settings."""
        c = config.v3
        return cls(
            snap_threshold=float(c.snap_threshold),
            adaptive_num_ctx_tiers=tuple(int(t) for t in c.adaptive_num_ctx_tiers),
            num_predict_extraction=int(c.num_predict_extraction),
            num_predict_repair_single=int(c.num_predict_repair_single),
            num_predict_repair_batch=int(c.num_predict_repair_batch),
            max_batch_repair_fields=int(c.max_batch_repair_fields),
            single_pass_missed_finding=bool(c.single_pass_missed_finding),
            enable_grade_canonicalization=bool(c.enable_grade_canonicalization),
            enable_missing_evidence_grounding=bool(c.enable_missing_evidence_grounding),
            boilerplate_patterns=tuple(c.boilerplate_patterns),
        )


@dataclass
class V3Result:
    """Standardized output contract for the v3 agentic pipeline with compute telemetry."""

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
    canonicalized_grade_fields: list[str] = field(default_factory=list)
    grounded_evidence_fields: list[str] = field(default_factory=list)
    suppressed_missed_findings: dict[str, str] = field(default_factory=dict)
    unresolved_fields: list[str] = field(default_factory=list)
    confirmed_null_fields: list[str] = field(default_factory=list)
    repair_attempts: dict[str, int] = field(default_factory=dict)
    repair_trace: list[RepairTraceEntry] = field(default_factory=list)
    num_ctx_used: int = 4096
    chunked: bool = False
    chunk_count: int = 1
    parse_error: str | None = None
    error: str | None = None
    total_llm_calls: int = 0
    total_latency_ms: float = 0.0
    total_prompt_tokens: int = 0
    total_eval_tokens: int = 0
    safety_flags: list[dict[str, Any]] = field(default_factory=list)
    trace: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "version": "v3",
            "status": self.status,
            "runtime_metadata": self.runtime_metadata.to_dict(),
            "initial_extraction_id": self.initial_extraction_id,
            "doc_tier": self.doc_tier,
            "field_tiers": self.field_tiers,
            "snapped_fields": self.snapped_fields,
            "canonicalized_grade_fields": self.canonicalized_grade_fields,
            "grounded_evidence_fields": self.grounded_evidence_fields,
            "suppressed_missed_findings": self.suppressed_missed_findings,
            "unresolved_fields": self.unresolved_fields,
            "confirmed_null_fields": self.confirmed_null_fields,
            "fields": self.fields,
            "validation_results": {k: v.to_dict() for k, v in self.validation_results.items()},
            "review_flags": {k: [i.to_dict() for i in v] for k, v in self.review_flags.items()},
            "repair_attempts": self.repair_attempts,
            "repair_trace": [t.to_dict() for t in self.repair_trace],
            "num_ctx_used": self.num_ctx_used,
            "chunked": self.chunked,
            "chunk_count": self.chunk_count,
            "parse_error": self.parse_error,
            "error": self.error,
            "total_llm_calls": self.total_llm_calls,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_eval_tokens": self.total_eval_tokens,
            "safety_flags": self.safety_flags,
            "trace": self.trace,
        }


class V3State(TypedDict, total=False):
    document: IngestedDocument
    model_tag: str
    num_ctx_used: int
    initial_extraction: InitialExtractionPayload | None
    current_fields: dict[str, Any]
    extraction_parse_error: str | None
    validation_results: dict[str, FieldValidationResult]
    review_flags: dict[str, list[ValidationIssue]]
    suppressed_missed_findings: dict[str, str]
    repair_attempts: dict[str, int]
    missed_checked_fields: list[str]
    confirmed_null_fields: list[str]
    unresolved_fields: list[str]
    pending_repair_units: list[RepairUnit]
    repair_trace: list[RepairTraceEntry]
    last_repaired_trace_indices: list[int]
    llm_calls: list[LLMCallResult]


def _hard_issues(vr: FieldValidationResult) -> list[ValidationIssue]:
    """Return only blocking validation issues (exclude informational deterministic saves)."""
    return [i for i in vr.issues if i.code not in INFO_ISSUE_CODES]


def _invoke_client(
    client: LLMClientProtocol,
    *,
    model_tag: str,
    messages: Sequence[dict[str, str]],
    response_schema: dict[str, Any] | None,
    expected_output_tokens: int,
    num_ctx_override: int | None,
    num_predict: int | None,
) -> LLMCallResult:
    """Call `chat_v3` on V3OllamaClient, or gracefully fall back to `chat` for test doubles."""
    if isinstance(client, V3OllamaClient) or hasattr(client, "chat_v3"):
        return client.chat_v3(  # type: ignore[attr-defined]
            model_key_or_tag=model_tag,
            messages=messages,
            response_schema=response_schema,
            expected_output_tokens=expected_output_tokens,
            num_ctx_override=num_ctx_override,
            num_predict=num_predict,
        )
    return client.chat(
        model_key_or_tag=model_tag,
        messages=messages,
        response_schema=response_schema,
        expected_output_tokens=expected_output_tokens,
    )


def select_adaptive_num_ctx(
    doc: IngestedDocument,
    config: AppConfig,
    opts: V3Options,
) -> tuple[int | None, int]:
    """Choose the smallest `num_ctx` tier that fits the extraction prompt + output budget.

    Returns `(selected_num_ctx_or_None_if_chunking_needed, estimated_prompt_tokens)`.
    """
    messages = build_extraction_messages_v3(doc.normalized_text)
    est_prompt = estimate_prompt_tokens(
        messages, chars_per_token=config.ollama.inference.chars_per_token_estimate
    )
    out_budget = config.ollama.inference.expected_output_tokens_extraction
    for tier in sorted(opts.adaptive_num_ctx_tiers):
        if est_prompt + out_budget <= tier:
            return tier, est_prompt
    return None, est_prompt


def _compute_tiers_v3(
    validation_results: dict[str, FieldValidationResult],
    review_flags: dict[str, list[ValidationIssue]],
    unresolved: set[str],
) -> tuple[dict[str, FieldTier], FieldTier, list[str], list[str], list[str]]:
    """Assign 3-tier human-in-the-loop routing and summarize deterministic saves."""
    tiers: dict[str, FieldTier] = {}
    snapped: list[str] = []
    canon_grade: list[str] = []
    grounded: list[str] = []

    for name in FIELD_NAMES:
        vr = validation_results[name]
        codes = {i.code for i in vr.issues}
        is_snapped = "snapped_from_fuzzy" in codes
        is_canon = "canonicalized_grade" in codes
        is_grounded = "grounded_from_report" in codes
        if is_snapped:
            snapped.append(name)
        if is_canon:
            canon_grade.append(name)
        if is_grounded:
            grounded.append(name)

        if name in unresolved:
            tiers[name] = "unresolved_abstain"
        elif _hard_issues(vr) or any(i.source == "cross_field" for i in review_flags.get(name, [])):
            tiers[name] = "needs_review"
        elif (
            is_snapped
            or is_canon
            or is_grounded
            or str(vr.value or "").lower() == "indeterminate"
            or any(i.source == "missed_finding" for i in review_flags.get(name, []))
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
    return tiers, doc_tier, snapped, canon_grade, grounded


def build_v3_graph(
    client: LLMClientProtocol,
    config: AppConfig,
    opts: V3Options | None = None,
    *,
    tracer: LocalTraceRecorder | None = None,
):
    """Compile the v3 LangGraph StateGraph (optionally emitting node & LLM spans to `tracer`)."""
    v3_opts = opts or V3Options.from_config(config)
    max_attempts = config.agent.max_repair_attempts_per_field
    coupled_ln_group = tuple(
        config.agent.coupled_field_groups.get(
            "lymph_nodes",
            ["lymph_node_status", "positive_lymph_nodes", "examined_lymph_nodes"],
        )
    )
    coupled_ln_set = frozenset(coupled_ln_group)

    def _run_extract_node(state: V3State) -> dict[str, Any]:
        doc = state["document"]
        model_tag = state["model_tag"]
        num_ctx_used = state.get("num_ctx_used") or config.ollama.inference.num_ctx
        pre = state.get("initial_extraction")
        calls = list(state.get("llm_calls") or [])
        base_init = {
            "repair_attempts": {f: 0 for f in FIELD_NAMES},
            "missed_checked_fields": [],
            "confirmed_null_fields": [],
            "unresolved_fields": [],
            "suppressed_missed_findings": {},
            "repair_trace": [],
            "last_repaired_trace_indices": [],
            "llm_calls": calls,
        }
        if pre is not None:
            return {
                **base_init,
                "current_fields": {
                    k: (dict(v) if isinstance(v, dict) else v) for k, v in pre.parsed_fields.items()
                },
                "extraction_parse_error": pre.parse_error,
            }

        messages = build_extraction_messages_v3(doc.normalized_text)
        schema = get_ollama_json_schema(PathologyExtraction)
        try:
            call_res = _invoke_client(
                client,
                model_tag=model_tag,
                messages=messages,
                response_schema=schema,
                expected_output_tokens=config.ollama.inference.expected_output_tokens_extraction,
                num_ctx_override=num_ctx_used,
                num_predict=v3_opts.num_predict_extraction,
            )
        except OutputTruncatedError:
            # Resilient 1-time retry with expanded num_predict cap for noisy/long OCR reports
            expanded_predict = min(max(v3_opts.num_predict_extraction * 2, 1024), 1536)
            call_res = _invoke_client(
                client,
                model_tag=model_tag,
                messages=messages,
                response_schema=schema,
                expected_output_tokens=expanded_predict,
                num_ctx_override=num_ctx_used,
                num_predict=expanded_predict,
            )
        if tracer is not None:
            tracer.record_llm_span(
                "ollama.generate.extract",
                call_res,
                num_ctx=num_ctx_used,
                prompt_hash=hash_prompt(messages),
                fields=FIELD_NAMES,
                strategy="compact_schema_extraction",
            )
        calls.append(call_res)
        obj, parse_err = parse_json_payload(call_res.content)
        fields = (
            coerce_fields_best_effort(obj)
            if obj is not None
            else {f: empty_field_dict(f) for f in FIELD_NAMES}
        )
        return {
            **base_init,
            "current_fields": fields,
            "extraction_parse_error": parse_err,
            "llm_calls": calls,
        }

    def extract_node(state: V3State) -> dict[str, Any]:
        if tracer is None:
            return _run_extract_node(state)
        with tracer.span(
            "node.extract",
            kind="node",
            attributes={"num_ctx": state.get("num_ctx_used") or config.ollama.inference.num_ctx},
        ) as sp:
            out = _run_extract_node(state)
            sp.attributes["reused_initial"] = state.get("initial_extraction") is not None
            sp.attributes["parse_error"] = out.get("extraction_parse_error")
            return out

    def _run_validate_node(state: V3State) -> dict[str, Any]:
        doc = state["document"]
        current_fields = dict(state["current_fields"])
        validation_results = validate_all_fields_v3(
            current_fields,
            doc,
            config,
            snap_threshold=v3_opts.snap_threshold,
            enable_grade_canonicalization=v3_opts.enable_grade_canonicalization,
            enable_missing_evidence_grounding=v3_opts.enable_missing_evidence_grounding,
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

    def validate_node(state: V3State) -> dict[str, Any]:
        if tracer is None:
            return _run_validate_node(state)
        with tracer.span("node.validate", kind="node") as sp:
            out = _run_validate_node(state)
            vr_map = out["validation_results"]
            sp.attributes["verified_count"] = sum(1 for v in vr_map.values() if v.verified)
            sp.attributes["hard_issue_fields"] = [k for k, v in vr_map.items() if _hard_issues(v)]
            return out

    def _run_review_node(state: V3State) -> dict[str, Any]:
        doc = state["document"]
        current_fields = dict(state["current_fields"])
        validation_results = dict(state["validation_results"])
        attempts = dict(state.get("repair_attempts") or {f: 0 for f in FIELD_NAMES})
        missed_checked = set(state.get("missed_checked_fields") or [])
        confirmed_null = set(state.get("confirmed_null_fields") or [])
        unresolved = set(state.get("unresolved_fields") or [])
        prev_suppressed = dict(state.get("suppressed_missed_findings") or {})

        # Drop any field from confirmed_null if a coupled repair filled it with a non-null value
        confirmed_null = {f for f in confirmed_null if validation_results[f].value is None}

        # Check cross-field rules BEFORE single-pass missed-finding confirmation so conflicting
        # coupled lymph-node fields are never prematurely marked confirmed_null.
        pre_cross = check_cross_field_rules(validation_results, config)
        if v3_opts.single_pass_missed_finding:
            for name in list(missed_checked):
                vr = validation_results[name]
                if vr.value is None and not _hard_issues(vr) and not pre_cross.get(name):
                    confirmed_null.add(name)

        review_flags, suppressed = run_review_v3(
            validation_results,
            doc,
            config,
            skip_missed_fields=(confirmed_null | unresolved),
            boilerplate_patterns=v3_opts.boilerplate_patterns,
        )
        all_suppressed = {**prev_suppressed, **suppressed}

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

        def _partition_issues(
            v_res: dict[str, FieldValidationResult], r_fl: dict[str, list[ValidationIssue]]
        ) -> tuple[dict[str, list[ValidationIssue]], dict[str, list[ValidationIssue]], bool]:
            hb: dict[str, list[ValidationIssue]] = {}
            mb: dict[str, list[ValidationIssue]] = {}
            c_ln = False
            for fname in FIELD_NAMES:
                vh = _hard_issues(v_res[fname])
                rc = [i for i in r_fl[fname] if i.source == "cross_field"]
                rm = [i for i in r_fl[fname] if i.source == "missed_finding"]
                if rc and fname in coupled_ln_set:
                    c_ln = True
                if vh + rc:
                    hb[fname] = vh + rc
                if rm:
                    mb[fname] = rm
            return hb, mb, c_ln

        hard_by_field, missed_by_field, cross_ln = _partition_issues(validation_results, review_flags)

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
            validation_results = validate_all_fields_v3(
                current_fields,
                doc,
                config,
                snap_threshold=v3_opts.snap_threshold,
                enable_grade_canonicalization=v3_opts.enable_grade_canonicalization,
                enable_missing_evidence_grounding=v3_opts.enable_missing_evidence_grounding,
            )
            review_flags, _ = run_review_v3(
                validation_results,
                doc,
                config,
                skip_missed_fields=(confirmed_null | unresolved),
                boilerplate_patterns=v3_opts.boilerplate_patterns,
            )
            hard_by_field, missed_by_field, cross_ln = _partition_issues(validation_results, review_flags)
            if cross_ln and all(attempts.get(f, 0) >= max_attempts for f in coupled_ln_group):
                for f in coupled_ln_group:
                    current_fields[f] = empty_field_dict(f)
                    unresolved.add(f)
                validation_results = validate_all_fields_v3(
                    current_fields,
                    doc,
                    config,
                    snap_threshold=v3_opts.snap_threshold,
                    enable_grade_canonicalization=v3_opts.enable_grade_canonicalization,
                    enable_missing_evidence_grounding=v3_opts.enable_missing_evidence_grounding,
                )
                review_flags, _ = run_review_v3(
                    validation_results,
                    doc,
                    config,
                    skip_missed_fields=(confirmed_null | unresolved),
                    boilerplate_patterns=v3_opts.boilerplate_patterns,
                )
                hard_by_field, missed_by_field, cross_ln = _partition_issues(validation_results, review_flags)

        flagged = [
            name
            for name in FIELD_NAMES
            if attempts.get(name, 0) < max_attempts
            and (name in hard_by_field or name in missed_by_field)
        ]

        pending: list[RepairUnit] = []
        handled: set[str] = set()

        # 1. Coupled lymph-node group always repaired together when cross-field conflict or >=2 LN fields flagged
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

        # 2. Separate remaining fields into Attempt 1 (eligible for fast batching) vs Attempt 2 (isolated full-report)
        att1_independent: list[str] = []
        att2_isolated: list[str] = []
        for name in flagged:
            if name in handled:
                continue
            if attempts.get(name, 0) == 0:
                att1_independent.append(name)
            else:
                att2_isolated.append(name)
            handled.add(name)

        # Batch Attempt-1 independent fields (max `max_batch_repair_fields` per call -> huge speed/compute win!)
        batch_sz = max(1, int(v3_opts.max_batch_repair_fields))
        for idx in range(0, len(att1_independent), batch_sz):
            chunk = att1_independent[idx : idx + batch_sz]
            rules = []
            for f in chunk:
                for iss in hard_by_field.get(f, []) + missed_by_field.get(f, []):
                    if iss.message not in rules:
                        rules.append(iss.message)
            pending.append(RepairUnit(fields=tuple(chunk), failed_rules=tuple(rules), is_coupled=False))

        # Attempt-2 fields run isolated on the full report for maximum precision
        for name in att2_isolated:
            rules = []
            for iss in hard_by_field.get(name, []) + missed_by_field.get(name, []):
                if iss.message not in rules:
                    rules.append(iss.message)
            pending.append(RepairUnit(fields=(name,), failed_rules=tuple(rules), is_coupled=False))

        # Track which fields are being checked for missed_finding on Attempt 1
        for unit in pending:
            for f in unit.fields:
                if f in missed_by_field and f not in hard_by_field:
                    missed_checked.add(f)

        return {
            "current_fields": current_fields,
            "validation_results": validation_results,
            "review_flags": review_flags,
            "suppressed_missed_findings": all_suppressed,
            "missed_checked_fields": sorted(missed_checked),
            "confirmed_null_fields": sorted(confirmed_null),
            "unresolved_fields": sorted(unresolved),
            "pending_repair_units": pending,
            "last_repaired_trace_indices": [],
            "repair_trace": trace,
        }

    def review_node(state: V3State) -> dict[str, Any]:
        if tracer is None:
            return _run_review_node(state)
        with tracer.span("node.review", kind="node") as sp:
            out = _run_review_node(state)
            sp.attributes["pending_repair_units"] = len(out["pending_repair_units"])
            sp.attributes["suppressed_count"] = len(out["suppressed_missed_findings"])
            sp.attributes["unresolved_count"] = len(out["unresolved_fields"])
            sp.attributes["confirmed_null_count"] = len(out["confirmed_null_fields"])
            return out

    def _run_repair_node(state: V3State) -> dict[str, Any]:
        doc = state["document"]
        model_tag = state["model_tag"]
        num_ctx_used = state.get("num_ctx_used") or config.ollama.inference.num_ctx
        current_fields = dict(state["current_fields"])
        attempts = dict(state["repair_attempts"])
        trace = list(state.get("repair_trace") or [])
        calls = list(state.get("llm_calls") or [])
        new_indices: list[int] = []

        for unit in state.get("pending_repair_units") or []:
            for f in unit.fields:
                attempts[f] = attempts.get(f, 0) + 1
            attempt_num = min(attempts[f] for f in unit.fields)

            # Fast-first differentiated repair:
            # Attempt 1: focused keyword-matched passages (+ addenda) — fast, compact, high signal!
            # Attempt 2: full report isolated — broad context ONLY for fields still failing after Attempt 1!
            if attempt_num == 1:
                context_text, passages_used, base_strat = extract_keyword_passages_with_addenda(
                    doc, unit.fields, config
                )
                strategy = f"{base_strat}_batched" if len(unit.fields) > 1 and not unit.is_coupled else base_strat
                context_label = "RELEVANT REPORT PASSAGES (KEYWORD + ADDENDUM FILTERED)"
            else:
                strategy = "full_report_isolated"
                context_text = doc.normalized_text
                context_label = "FULL PATHOLOGY REPORT"
                passages_used = []

            messages = build_repair_messages_v3(
                fields=unit.fields,
                context_text=context_text,
                failed_rules=unit.failed_rules,
                attempt=attempt_num,
                context_label=context_label,
            )
            subset_schema = get_ollama_json_schema(build_repair_schema(unit.fields))
            predict_cap = (
                v3_opts.num_predict_repair_batch
                if len(unit.fields) > 1
                else v3_opts.num_predict_repair_single
            )
            trunc_error_msg: str | None = None
            try:
                call_res = _invoke_client(
                    client,
                    model_tag=model_tag,
                    messages=messages,
                    response_schema=subset_schema,
                    expected_output_tokens=config.ollama.inference.expected_output_tokens_repair,
                    num_ctx_override=num_ctx_used,
                    num_predict=predict_cap,
                )
            except OutputTruncatedError as exc:
                # Resilient 1-time repair retry with 2x num_predict; if still truncated, isolate
                # failure to ONLY this repair unit rather than destroying the entire document!
                expanded_repair_cap = min(max(predict_cap * 2, 512), 1024)
                try:
                    call_res = _invoke_client(
                        client,
                        model_tag=model_tag,
                        messages=messages,
                        response_schema=subset_schema,
                        expected_output_tokens=expanded_repair_cap,
                        num_ctx_override=num_ctx_used,
                        num_predict=expanded_repair_cap,
                    )
                except OutputTruncatedError as exc2:
                    trunc_error_msg = str(exc2) or str(exc)
                    call_res = None

            if call_res is None:
                parsed_update = {f: empty_field_dict(f) for f in unit.fields}
                for f in unit.fields:
                    current_fields[f] = empty_field_dict(f)
                trace.append(
                    RepairTraceEntry(
                        attempt=attempt_num,
                        fields=list(unit.fields),
                        is_coupled=unit.is_coupled,
                        strategy=strategy,
                        failed_rules=list(unit.failed_rules),
                        passages_used=passages_used,
                        prompt_messages=messages,
                        raw_response="",
                        parsed_update=parsed_update,
                        parse_error=f"repair_output_truncated: {trunc_error_msg}",
                        latency_ms=0.0,
                        prompt_eval_count=0,
                        eval_count=0,
                    )
                )
                new_indices.append(len(trace) - 1)
                continue

            if tracer is not None:
                tracer.record_llm_span(
                    f"ollama.generate.repair.att{attempt_num}",
                    call_res,
                    num_ctx=num_ctx_used,
                    prompt_hash=hash_prompt(messages),
                    fields=unit.fields,
                    strategy=strategy,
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

    def repair_node(state: V3State) -> dict[str, Any]:
        if tracer is None:
            return _run_repair_node(state)
        units = state.get("pending_repair_units") or []
        with tracer.span(
            "node.repair",
            kind="node",
            attributes={"unit_count": len(units), "fields": [f for u in units for f in u.fields]},
        ) as sp:
            out = _run_repair_node(state)
            sp.attributes["trace_entries_added"] = len(out["last_repaired_trace_indices"])
            return out

    def route(state: V3State) -> str:
        return "repair" if state.get("pending_repair_units") else END

    g = StateGraph(V3State)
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


def run_v3_document(
    doc: IngestedDocument,
    model_tag: str,
    config: AppConfig,
    client: LLMClientProtocol,
    *,
    initial_extraction: InitialExtractionPayload | None = None,
    options: V3Options | None = None,
    trace_store: SQLiteTraceStore | None = None,
) -> V3Result:
    """Run v3 agentic extraction with adaptive `num_ctx` (4K -> 8K -> section chunking) and local tracing."""
    v3_opts = options or V3Options.from_config(config)
    spec = config.models.get_model_spec(model_tag)
    meta = client.get_runtime_metadata(spec.tag)
    tracer = LocalTraceRecorder(doc_id=doc.doc_id, workflow="agentic_v3", model_tag=spec.tag)
    graph = build_v3_graph(client, config, opts=v3_opts, tracer=tracer)

    def _persist_trace(result: V3Result) -> V3Result:
        summary = {
            "status": result.status,
            "model_digest": meta.model_digest,
            "doc_tier": result.doc_tier,
            "num_ctx_used": result.num_ctx_used,
            "chunked": result.chunked,
            "chunk_count": result.chunk_count,
            "total_latency_ms": round(result.total_latency_ms, 2),
            "total_llm_calls": result.total_llm_calls,
            "total_prompt_tokens": result.total_prompt_tokens,
            "total_eval_tokens": result.total_eval_tokens,
            "unresolved_count": len(result.unresolved_fields),
            "safety_flag_count": len(result.safety_flags),
            "error": redact_pii(result.error) if result.error else None,
        }
        result.trace = tracer.to_dict(summary=summary)
        if trace_store is not None:
            try:
                trace_store.record_trace(result.trace)
            except Exception as store_exc:
                logger.warning(
                    "Failed to persist local trace",
                    extra={"event": "trace_persist_warning", "doc_id": doc.doc_id, "error": str(store_exc)},
                )
        return result

    safety_flags_list: list[dict[str, Any]] = []
    tracked_calls: list[LLMCallResult] = []
    try:
        with tracer.span("node.safety_scan", kind="node") as sp_safe:
            safety_report = scan_input_safety(doc.raw_text)
            safety_flags_list = [f.to_dict() for f in safety_report.flags]
            sp_safe.attributes["flag_codes"] = [f.code for f in safety_report.flags]
            sp_safe.attributes["has_high_severity"] = safety_report.has_high_severity

        selected_ctx, _ = select_adaptive_num_ctx(doc, config, v3_opts)

        # Oversized report (> largest adaptive tier, e.g. >8192) -> section chunking at 4096
        if initial_extraction is None and selected_ctx is None:
            base_ctx = min(v3_opts.adaptive_num_ctx_tiers)
            chunks = chunk_document_by_sections(doc, config)
            chunk_results = []
            with tracer.span(
                "pipeline.v3",
                kind="pipeline",
                attributes={"num_ctx_used": base_ctx, "chunked": True, "chunk_count": len(chunks)},
            ):
                for ch in chunks:
                    ch_doc = ingest_text(ch.text, doc_id=f"{doc.doc_id}_c{ch.chunk_index}")
                    with tracer.span(
                        f"chunk.{ch.chunk_index}",
                        kind="node",
                        attributes={"chunk_index": ch.chunk_index},
                    ):
                        st = graph.invoke(
                            {
                                "document": ch_doc,
                                "model_tag": spec.tag,
                                "num_ctx_used": base_ctx,
                                "llm_calls": [],
                            }
                        )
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
                v3_validator = lambda f_map, d, c: validate_all_fields_v3(
                    f_map,
                    d,
                    c,
                    snap_threshold=v3_opts.snap_threshold,
                    enable_grade_canonicalization=v3_opts.enable_grade_canonicalization,
                    enable_missing_evidence_grounding=v3_opts.enable_missing_evidence_grounding,
                )
                merged_fields, _ = merge_chunk_results(
                    doc, chunks, chunk_results, config, validator_fn=v3_validator
                )
                seen_unres = {f for cr in chunk_results for f in (cr.unresolved_fields or [])}
                merged_unres = {f for f in seen_unres if merged_fields[f].get("value") is None}
                val_res = validate_all_fields_v3(
                    {
                        f: (
                            {
                                "value": merged_fields[f].get("raw_value"),
                                "unit": merged_fields[f].get("raw_unit"),
                                "evidence": merged_fields[f].get("evidence"),
                            }
                            if f == "tumor_size" and merged_fields[f].get("raw_value") is not None
                            else merged_fields[f]
                        )
                        for f in FIELD_NAMES
                    },
                    doc,
                    config,
                    snap_threshold=v3_opts.snap_threshold,
                    enable_grade_canonicalization=v3_opts.enable_grade_canonicalization,
                    enable_missing_evidence_grounding=v3_opts.enable_missing_evidence_grounding,
                )
                r_flags, suppressed = run_review_v3(
                    val_res,
                    doc,
                    config,
                    skip_missed_fields=merged_unres,
                    boilerplate_patterns=v3_opts.boilerplate_patterns,
                )
                tiers, doc_tier, snapped, canon_grade, grounded = _compute_tiers_v3(
                    val_res, r_flags, merged_unres
                )
                if safety_report.has_high_severity and doc_tier == "auto_accept":
                    doc_tier = "needs_review"
            return _persist_trace(
                V3Result(
                    doc_id=doc.doc_id,
                    status="ok",
                    runtime_metadata=meta,
                    fields=merged_fields,
                    validation_results=val_res,
                    review_flags=r_flags,
                    field_tiers=tiers,
                    doc_tier=doc_tier,
                    snapped_fields=snapped,
                    canonicalized_grade_fields=canon_grade,
                    grounded_evidence_fields=grounded,
                    suppressed_missed_findings=suppressed,
                    unresolved_fields=sorted(merged_unres),
                    num_ctx_used=base_ctx,
                    chunked=True,
                    chunk_count=len(chunks),
                    total_llm_calls=len(tracked_calls),
                    total_latency_ms=round(sum(c.latency_ms for c in tracked_calls), 2),
                    total_prompt_tokens=sum(int(c.prompt_eval_count or c.estimated_prompt_tokens) for c in tracked_calls),
                    total_eval_tokens=sum(int(c.eval_count or 0) for c in tracked_calls),
                    safety_flags=safety_flags_list,
                )
            )

        effective_ctx = selected_ctx or config.ollama.inference.num_ctx
        init_calls = (
            [initial_extraction.call_result]
            if (initial_extraction and initial_extraction.call_result)
            else []
        )
        tracked_calls.extend(init_calls)
        with tracer.span(
            "pipeline.v3",
            kind="pipeline",
            attributes={"num_ctx_used": effective_ctx, "chunked": False, "chunk_count": 1},
        ):
            final_state = graph.invoke(
                {
                    "document": doc,
                    "model_tag": spec.tag,
                    "num_ctx_used": effective_ctx,
                    "initial_extraction": initial_extraction,
                    "llm_calls": list(init_calls),
                }
            )
        val_res = final_state["validation_results"]
        r_flags = final_state["review_flags"]
        unresolved = set(final_state.get("unresolved_fields") or [])
        tiers, doc_tier, snapped, canon_grade, grounded = _compute_tiers_v3(val_res, r_flags, unresolved)
        if safety_report.has_high_severity and doc_tier == "auto_accept":
            doc_tier = "needs_review"
        all_calls = final_state.get("llm_calls") or []
        ext_id = (
            initial_extraction.extraction_id
            if initial_extraction
            else f"v3_{doc.doc_id}_{uuid.uuid4().hex[:8]}"
        )

        return _persist_trace(
            V3Result(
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
                canonicalized_grade_fields=canon_grade,
                grounded_evidence_fields=grounded,
                suppressed_missed_findings=dict(final_state.get("suppressed_missed_findings") or {}),
                unresolved_fields=sorted(unresolved),
                confirmed_null_fields=list(final_state.get("confirmed_null_fields") or []),
                repair_attempts=dict(final_state.get("repair_attempts") or {}),
                repair_trace=list(final_state.get("repair_trace") or []),
                num_ctx_used=effective_ctx,
                chunked=False,
                chunk_count=1,
                parse_error=final_state.get("extraction_parse_error"),
                total_llm_calls=len(all_calls),
                total_latency_ms=round(sum(c.latency_ms for c in all_calls), 2),
                total_prompt_tokens=sum(int(c.prompt_eval_count or c.estimated_prompt_tokens) for c in all_calls),
                total_eval_tokens=sum(int(c.eval_count or 0) for c in all_calls),
                safety_flags=safety_flags_list,
            )
        )
    except Exception as exc:
        logger.error(
            "v3 extraction failed loudly",
            extra={"event": "v3_failed", "doc_id": doc.doc_id, "error": str(exc)},
        )
        return _persist_trace(
            V3Result(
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
        )

"""Section-based chunking and deterministic precedence merge for long reports (Option 3).

Splits reports that exceed `num_ctx` cleanly along section boundaries (with optional line
overlap), extracts each chunk independently using the unmodified Slice 1 pipeline, and merges
per-field candidates deterministically using ANNOTATION_GUIDE.md precedence:
  1. Section authority: ADDENDUM/AMENDED/CORRECTION (4) > SYNOPTIC/FINAL DIAGNOSIS/
     PATHOLOGIC STAGE/DIAGNOSIS (3) > MICROSCOPIC (2) > REPORT/COMMENT/GROSS (1) >
     FROZEN SECTION/CLINICAL HISTORY (0).
  2. Verified evidence beats unverified evidence at equal section authority.
  3. On equal authority + verification status, apply conservative clinical precedence:
     - margin_status: positive > close > indeterminate > negative
     - LVI / PNI: present > indeterminate > absent
     - lymph_node_status: positive > indeterminate > negative
     - positive/examined lymph nodes: keep highest examined/positive count from verified chunk
     - tumor_size: keep largest invasive dimension (in mm)
     - other fields: keep the later chunk in document order (addenda appear last).

All evidence spans are re-verified against the FULL original `IngestedDocument` so
character offsets remain exact and nothing is silently truncated.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

from .config import AppConfig
from .ingestion import IngestedDocument, ingest_text
from .ollama_client import LLMClientProtocol, estimate_prompt_tokens
from .pipeline import ConfigName, PathologyPipeline, PipelineResult
from .prompts import build_extraction_messages
from .review import split_report_passages
from .schema import FIELD_NAMES, empty_field_dict, postprocess_extraction_dict
from .verification import validate_all_fields

logger = logging.getLogger("pathology_ie.chunking")

SECTION_AUTHORITY: dict[str, int] = {
    "ADDENDUM": 4,
    "AMENDED": 4,
    "CORRECTION": 4,
    "SYNOPTIC": 3,
    "FINAL DIAGNOSIS": 3,
    "PATHOLOGIC STAGE": 3,
    "DIAGNOSIS": 3,
    "MICROSCOPIC": 2,
    "REPORT": 1,
    "COMMENT": 1,
    "GROSS DESCRIPTION": 1,
    "SPECIMEN": 0,
    "FROZEN SECTION": 0,
    "CLINICAL HISTORY": 0,
}

MARGIN_RANK = {"positive": 4, "close": 3, "indeterminate": 2, "negative": 1}
INVASION_RANK = {"present": 3, "indeterminate": 2, "absent": 1}
LN_STATUS_RANK = {"positive": 3, "indeterminate": 2, "negative": 1}
COUPLED_LN_FIELDS: tuple[str, ...] = (
    "lymph_node_status",
    "positive_lymph_nodes",
    "examined_lymph_nodes",
)


def _split_text_word_aware(text: str, max_chars: int) -> list[str]:
    """Split an oversized passage cleanly on whitespace boundaries without breaking numbers/units."""
    if len(text) <= max_chars:
        return [text]
    words = text.split(" ")
    pieces: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for w in words:
        if not cur:
            if len(w) > max_chars:
                # Extreme single non-space token fallback
                for i in range(0, len(w), max_chars):
                    pieces.append(w[i : i + max_chars])
            else:
                cur = [w]
                cur_len = len(w)
        elif cur_len + 1 + len(w) <= max_chars:
            cur.append(w)
            cur_len += 1 + len(w)
        else:
            pieces.append(" ".join(cur))
            if len(w) > max_chars:
                for i in range(0, len(w), max_chars):
                    pieces.append(w[i : i + max_chars])
                cur = []
                cur_len = 0
            else:
                cur = [w]
                cur_len = len(w)
    if cur:
        pieces.append(" ".join(cur))
    return pieces


@dataclass(frozen=True)
class DocumentChunk:
    """One section-aligned text chunk derived from an IngestedDocument."""

    chunk_index: int
    total_chunks: int
    section_names: tuple[str, ...]
    max_authority: int
    text: str


def needs_chunking(doc: IngestedDocument, cfg: AppConfig) -> bool:
    """Return True if full-report extraction prompt + output budget exceeds num_ctx."""
    inf = cfg.ollama.inference
    msgs = build_extraction_messages(doc.normalized_text, include_json_instructions=True)
    est = estimate_prompt_tokens(msgs, chars_per_token=inf.chars_per_token_estimate)
    return (est + inf.expected_output_tokens_extraction) > inf.num_ctx


def chunk_document_by_sections(
    doc: IngestedDocument,
    cfg: AppConfig,
    *,
    overlap_lines: int = 2,
    safety_margin_tokens: int = 250,
) -> list[DocumentChunk]:
    """Split a long normalized report into section-aligned chunks that each fit in `num_ctx`."""
    inf = cfg.ollama.inference
    # Reserve tokens for system prompt + instructions + expected output + safety margin
    base_msgs = build_extraction_messages("", include_json_instructions=True)
    base_tokens = estimate_prompt_tokens(base_msgs, chars_per_token=inf.chars_per_token_estimate)
    max_doc_tokens = max(
        400,
        inf.num_ctx - base_tokens - inf.expected_output_tokens_extraction - safety_margin_tokens,
    )
    # Conservative char cap matching `max(chars/3, words*1.35)` estimator
    max_chunk_chars = int(max_doc_tokens * min(inf.chars_per_token_estimate, 2.8))

    passages = split_report_passages(doc.normalized_text)
    if not passages:
        return [
            DocumentChunk(
                chunk_index=0,
                total_chunks=1,
                section_names=("REPORT",),
                max_authority=1,
                text=doc.normalized_text,
            )
        ]

    raw_chunks: list[tuple[list[str], list[str]]] = []
    cur_lines: list[str] = []
    cur_secs: list[str] = []
    cur_len = 0

    for p in passages:
        # Keep verbatim report text (do NOT prepend synthetic `[SECTION]` prefixes that break exact matching).
        line_text = p.text
        sub_pieces = _split_text_word_aware(line_text, max_chunk_chars)
        for piece in sub_pieces:
            add_len = len(piece) + 1
            candidate_lines = cur_lines + [piece]
            candidate_text = "\n".join(candidate_lines)
            cand_est_tokens = estimate_prompt_tokens(
                build_extraction_messages(candidate_text, include_json_instructions=True),
                chars_per_token=inf.chars_per_token_estimate,
            )
            fits_budget = (
                cand_est_tokens + inf.expected_output_tokens_extraction <= inf.num_ctx - max(0, safety_margin_tokens // 2)
            )
            if cur_lines and (cur_len + add_len > max_chunk_chars or not fits_budget):
                raw_chunks.append((cur_secs, cur_lines))
                # Carry small trailing overlap from previous chunk for cross-boundary context
                ov_lines = cur_lines[-overlap_lines:] if overlap_lines > 0 else []
                ov_secs = [cur_secs[-1]] if (ov_lines and cur_secs) else []
                cur_lines = list(ov_lines)
                cur_secs = list(ov_secs)
                cur_len = sum(len(x) + 1 for x in cur_lines)
            cur_lines.append(piece)
            if p.section not in cur_secs:
                cur_secs.append(p.section)
            cur_len += add_len

    if cur_lines:
        raw_chunks.append((cur_secs, cur_lines))

    total = len(raw_chunks)
    out: list[DocumentChunk] = []
    for idx, (secs, lines) in enumerate(raw_chunks):
        max_auth = max((SECTION_AUTHORITY.get(s, 1) for s in secs), default=1)
        out.append(
            DocumentChunk(
                chunk_index=idx,
                total_chunks=total,
                section_names=tuple(secs),
                max_authority=max_auth,
                text="\n".join(lines),
            )
        )
    return out


def _pick_better_candidate(
    field_name: str,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Deterministically select the winning non-null candidate for one field."""
    non_null = [c for c in candidates if c["entry"].get("value") is not None]
    if not non_null:
        return empty_field_dict(field_name)

    def _sort_key(c: dict[str, Any]) -> tuple[Any, ...]:
        val = c["entry"].get("value")
        auth = c["authority"]
        ver = 1 if c["verified"] else 0
        idx = c["chunk_index"]

        tie = 0.0
        if field_name == "margin_status":
            tie = float(MARGIN_RANK.get(str(val).lower(), 0))
        elif field_name in {"lymphovascular_invasion", "perineural_invasion"}:
            tie = float(INVASION_RANK.get(str(val).lower(), 0))
        elif field_name == "lymph_node_status":
            tie = float(LN_STATUS_RANK.get(str(val).lower(), 0))
        elif field_name == "tumor_size":
            try:
                tie = float(val)
            except (TypeError, ValueError):
                tie = 0.0
        elif field_name in {"positive_lymph_nodes", "examined_lymph_nodes"}:
            try:
                tie = float(val)
            except (TypeError, ValueError):
                tie = 0.0
        return (auth, ver, tie, idx)

    winner = max(non_null, key=_sort_key)
    return dict(winner["entry"])


def merge_chunk_results(
    doc: IngestedDocument,
    chunks: list[DocumentChunk],
    chunk_results: list[PipelineResult],
    cfg: AppConfig,
    *,
    validator_fn: Callable[[dict[str, Any], IngestedDocument, AppConfig], dict[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Merge per-chunk PipelineResults into one 12-field dict verified against the FULL doc.

    Coupled lymph-node fields are selected atomically from a single winning chunk so chunk
    merging can never introduce cross-field contradictions (`positive > examined`, etc.).
    """
    validate_fn = validator_fn or validate_all_fields
    by_field: dict[str, list[dict[str, Any]]] = {f: [] for f in FIELD_NAMES}
    ln_chunk_candidates: list[dict[str, Any]] = []

    for chunk, res in zip(chunks, chunk_results):
        if res.status != "ok":
            continue
        ln_entries: dict[str, dict[str, Any]] = {}
        ln_verified_count = 0
        ln_non_null_count = 0
        for f in FIELD_NAMES:
            entry = dict(res.fields.get(f) or empty_field_dict(f))
            # Determine if this field's evidence verifies on the FULL original document
            val_input = (
                {"value": entry.get("raw_value"), "unit": entry.get("raw_unit"), "evidence": entry.get("evidence")}
                if f == "tumor_size" and entry.get("raw_value") is not None
                else entry
            )
            vr_full = validate_fn({f: val_input}, doc, cfg)[f]
            by_field[f].append(
                {
                    "entry": entry,
                    "authority": chunk.max_authority,
                    "verified": vr_full.verified,
                    "chunk_index": chunk.chunk_index,
                }
            )
            if f in COUPLED_LN_FIELDS:
                ln_entries[f] = entry
                if entry.get("value") is not None:
                    ln_non_null_count += 1
                if vr_full.verified:
                    ln_verified_count += 1

        if ln_non_null_count > 0:
            st_val = str(ln_entries["lymph_node_status"].get("value") or "").lower()
            try:
                pos_val = int(ln_entries["positive_lymph_nodes"].get("value") or -1)
            except (TypeError, ValueError):
                pos_val = -1
            try:
                exam_val = int(ln_entries["examined_lymph_nodes"].get("value") or -1)
            except (TypeError, ValueError):
                exam_val = -1
            ln_chunk_candidates.append(
                {
                    "entries": ln_entries,
                    "key": (
                        chunk.max_authority,
                        ln_verified_count,
                        ln_non_null_count,
                        LN_STATUS_RANK.get(st_val, 0),
                        pos_val,
                        exam_val,
                        chunk.chunk_index,
                    ),
                }
            )

    merged_raw: dict[str, Any] = {}
    for f in FIELD_NAMES:
        if f in COUPLED_LN_FIELDS:
            continue
        merged_raw[f] = _pick_better_candidate(f, by_field[f])

    if ln_chunk_candidates:
        winner_ln = max(ln_chunk_candidates, key=lambda c: c["key"])["entries"]
        for f in COUPLED_LN_FIELDS:
            merged_raw[f] = dict(winner_ln[f])
    else:
        for f in COUPLED_LN_FIELDS:
            merged_raw[f] = empty_field_dict(f)

    # Convert merged raw dict cleanly (keep tumor_size raw_value/raw_unit if already post-processed)
    merged_fields: dict[str, dict[str, Any]] = {}
    for f in FIELD_NAMES:
        e = merged_raw[f]
        if f == "tumor_size" and e.get("raw_value") is not None:
            merged_fields[f] = e
        else:
            merged_fields[f] = postprocess_extraction_dict({f: e})[f]

    val_input_all: dict[str, Any] = {}
    for f in FIELD_NAMES:
        e = merged_fields[f]
        if f == "tumor_size" and e.get("raw_value") is not None:
            val_input_all[f] = {
                "value": e.get("raw_value"),
                "unit": e.get("raw_unit"),
                "evidence": e.get("evidence"),
            }
        else:
            val_input_all[f] = e
    final_val = validate_fn(val_input_all, doc, cfg)
    return merged_fields, {k: v.to_dict() for k, v in final_val.items()}


def run_chunked_document(
    doc: IngestedDocument,
    model_tag: str,
    cfg: AppConfig,
    client: LLMClientProtocol,
    config_name: ConfigName = "agentic",
) -> dict[str, Any]:
    """Run extraction across section chunks (or single pass if doc fits) and merge cleanly."""
    pipeline = PathologyPipeline(cfg, client)
    if not needs_chunking(doc, cfg):
        if config_name == "baseline":
            res = pipeline.run_baseline(doc, model_tag)
        elif config_name == "structured":
            res, _ = pipeline.run_structured(doc, model_tag)
        elif config_name == "validated":
            res = pipeline.run_validated(doc, model_tag)
        else:
            res = pipeline.run_agentic(doc, model_tag)
        d = res.to_dict()
        d["chunk_count"] = 1
        d["chunked"] = False
        return d

    chunks = chunk_document_by_sections(doc, cfg)
    logger.info(
        "Document exceeds num_ctx; splitting into section chunks",
        extra={"event": "doc_chunked", "doc_id": doc.doc_id, "num_chunks": len(chunks)},
    )
    chunk_results: list[PipelineResult] = []
    tot_latency = 0.0
    tot_calls = 0
    tot_unres = 0
    any_ok = False
    parse_ok_all = True

    for ch in chunks:
        ch_doc = ingest_text(ch.text, doc_id=f"{doc.doc_id}_c{ch.chunk_index}")
        if config_name == "baseline":
            r = pipeline.run_baseline(ch_doc, model_tag)
        elif config_name == "structured":
            r, _ = pipeline.run_structured(ch_doc, model_tag)
        elif config_name == "validated":
            r = pipeline.run_validated(ch_doc, model_tag)
        else:
            r = pipeline.run_agentic(ch_doc, model_tag)
        chunk_results.append(r)
        tot_latency += r.total_latency_ms
        tot_calls += r.total_llm_calls
        tot_unres += len(r.unresolved_fields or [])
        if r.status == "ok":
            any_ok = True
        if r.parse_error is not None or r.status != "ok":
            parse_ok_all = False

    merged_fields, merged_val = merge_chunk_results(doc, chunks, chunk_results, cfg)
    seen_unresolved = {f for r in chunk_results for f in (r.unresolved_fields or [])}
    merged_unresolved = [
        f for f in FIELD_NAMES if f in seen_unresolved and merged_fields[f].get("value") is None
    ]
    return {
        "doc_id": doc.doc_id,
        "configuration": config_name,
        "status": "ok" if any_ok else "failed",
        "fields": merged_fields,
        "validation_results": merged_val,
        "parse_error": None if parse_ok_all else "one_or_more_chunks_failed",
        "error": None if any_ok else "all_chunks_failed",
        "unresolved_fields": merged_unresolved,
        "unresolved_count_raw": tot_unres,
        "total_llm_calls": tot_calls,
        "total_latency_ms": round(tot_latency, 2),
        "chunk_count": len(chunks),
        "chunked": True,
    }

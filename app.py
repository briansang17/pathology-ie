"""Streamlit UI for Local Agentic Pathology Information Extraction.

Wired directly into the core modules (`v1` PathologyPipeline, `v2`, `v3`, and
100%-local SQLite LLMOps tracing) with zero duplicated extraction logic.
"""

from __future__ import annotations

import html
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pathology_ie.config import AppConfig, load_config
from pathology_ie.ingestion import IngestedDocument, IngestionError, MAX_FILE_BYTES, ingest_file
from pathology_ie.ollama_client import LocalOllamaClient
from pathology_ie.pipeline import PathologyPipeline, PipelineResult
from pathology_ie.safety import scan_input_safety
from pathology_ie.schema import FIELD_NAMES
from pathology_ie.tracing import LocalTraceRecorder, SQLiteTraceStore, SpanRecord
from pathology_ie.v2 import V2Result, run_v2_document
from pathology_ie.v3 import V3OllamaClient, V3Options, V3Result, run_v3_document

AnyResult = PipelineResult | V2Result | V3Result

TRACE_DB_PATH = ROOT / "outputs" / "traces.db"

WORKFLOW_LABELS: dict[str, str] = {
    "Agentic v3 (Adaptive 4K/8K + Fast-First Repair)": "agentic_v3",
    "Agentic v2 (8K + Snap + Boilerplate Filter)": "agentic_v2",
    "Agentic v1 (Core LangGraph + Repair)": "agentic",
    "Validated (Structured + Flags only)": "validated",
    "Structured (JSON Schema)": "structured",
    "Baseline (free-form JSON)": "baseline",
}

BADGE_STYLES: dict[str, tuple[str, str, str]] = {
    "verified": ("#d1fae5", "#065f46", "VERIFIED"),
    "null": ("#f3f4f6", "#4b5563", "NULL"),
    "fuzzy": ("#fef3c7", "#92400e", "FUZZY"),
    "unverified": ("#fee2e2", "#991b1b", "UNVERIFIED"),
    "unresolved": ("#fce7f3", "#9d174d", "UNRESOLVED"),
}

TIER_STYLES: dict[str, tuple[str, str]] = {
    "auto_accept": ("#d1fae5", "#065f46"),
    "needs_review": ("#fef3c7", "#92400e"),
    "unresolved_abstain": ("#fce7f3", "#9d174d"),
}


def _result_workflow_name(result: AnyResult) -> str:
    if isinstance(result, V3Result):
        return "agentic_v3"
    if isinstance(result, V2Result):
        return "agentic_v2"
    return result.configuration


def _config_path_for_workflow(workflow: str) -> Path:
    if workflow == "agentic_v3":
        return ROOT / "configs" / "config_v3.yaml"
    if workflow == "agentic_v2":
        return ROOT / "configs" / "config_v2.yaml"
    return ROOT / "configs" / "config.yaml"


def _fetch_installed_local_models(cfg: AppConfig) -> tuple[list[str], str | None]:
    """Query local Ollama /api/tags and intersect with configured non-cloud model tags."""
    configured = set(cfg.models.registry.keys()) | {s.tag for s in cfg.models.registry.values()}
    try:
        resp = httpx.get(f"{cfg.ollama.base_url}/api/tags", timeout=3.0)
        resp.raise_for_status()
        models = resp.json().get("models", [])
        installed = []
        for m in models:
            name = str(m.get("name") or m.get("model") or "").strip()
            if not name or ":cloud" in name.lower():
                continue
            if name in configured:
                installed.append(name)
        return sorted(set(installed)), None
    except Exception as exc:
        return [], str(exc)


def _field_status(
    field_name: str,
    field_data: dict[str, Any],
    result: AnyResult,
) -> str:
    """Classify a field into verified | null | fuzzy | unverified | unresolved."""
    if field_name in (result.unresolved_fields or []):
        return "unresolved"
    val = field_data.get("value")
    if val is None:
        return "null"
    val_map = result.validation_results or {}
    vr = val_map.get(field_name)
    if vr is None:
        # Baseline / Structured do not run Node B validation unless inspected
        return "verified" if field_data.get("evidence") else "unverified"
    if vr.verified:
        return "verified"
    if vr.match_status == "fuzzy":
        return "fuzzy"
    return "unverified"


def _render_badge(status: str) -> str:
    bg, fg, label = BADGE_STYLES.get(status, BADGE_STYLES["unverified"])
    return (
        f'<span style="background:{bg};color:{fg};padding:2px 8px;border-radius:10px;'
        f'font-size:0.75rem;font-weight:600;white-space:nowrap;">{label}</span>'
    )


def _render_tier_badge(tier: str) -> str:
    bg, fg = TIER_STYLES.get(tier, ("#f3f4f6", "#374151"))
    return (
        f'<span style="background:{bg};color:{fg};padding:2px 10px;border-radius:10px;'
        f'font-size:0.78rem;font-weight:700;white-space:nowrap;">{html.escape(tier)}</span>'
    )


def _render_highlighted_report(doc: IngestedDocument, result: AnyResult) -> str:
    """Highlight exact verified evidence spans directly on raw_text using raw_span offsets."""
    spans: list[tuple[int, int, str]] = []
    for name, vr in (result.validation_results or {}).items():
        if vr.verified and vr.raw_span is not None:
            s, e = vr.raw_span
            if 0 <= s < e <= len(doc.raw_text):
                spans.append((s, e, name))

    if not spans:
        return f"<pre style='white-space:pre-wrap;font-size:0.86rem;line-height:1.5;'>{html.escape(doc.raw_text)}</pre>"

    spans.sort(key=lambda x: (x[0], -(x[1] - x[0])))
    merged: list[tuple[int, int, list[str]]] = []
    for s, e, name in spans:
        if not merged or s >= merged[-1][1]:
            merged.append((s, e, [name]))
        else:
            prev_s, prev_e, names = merged[-1]
            merged[-1] = (prev_s, max(prev_e, e), names + [name])

    parts: list[str] = []
    cursor = 0
    for s, e, names in merged:
        if s > cursor:
            parts.append(html.escape(doc.raw_text[cursor:s]))
        title = html.escape(", ".join(sorted(set(names))))
        chunk = html.escape(doc.raw_text[s:e])
        parts.append(
            f'<mark title="{title}" style="background:#d1fae5;color:#064e3b;'
            f'border-radius:3px;padding:0 2px;">{chunk}</mark>'
        )
        cursor = e
    if cursor < len(doc.raw_text):
        parts.append(html.escape(doc.raw_text[cursor:]))

    return (
        "<div style='white-space:pre-wrap;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
        "font-size:0.84rem;line-height:1.55;background:#f9fafb;border:1px solid #e5e7eb;"
        "border-radius:6px;padding:12px;'>"
        + "".join(parts)
        + "</div>"
    )


def _render_trace_waterfall(trace: dict[str, Any]) -> str:
    """Render a nested parent/child span waterfall as lightweight HTML."""
    spans: list[dict[str, Any]] = list(trace.get("spans") or [])
    if not spans:
        return "<p>No spans recorded.</p>"

    children: dict[str | None, list[dict[str, Any]]] = {}
    for sp in spans:
        children.setdefault(sp.get("parent_span_id"), []).append(sp)

    ordered: list[tuple[int, dict[str, Any]]] = []

    def _walk(parent_id: str | None, depth: int) -> None:
        for sp in children.get(parent_id, []):
            ordered.append((depth, sp))
            _walk(sp.get("span_id"), depth + 1)

    _walk(None, 0)
    max_dur = max((float(sp.get("duration_ms") or 0.0) for sp in spans), default=1.0) or 1.0

    rows = [
        "<table style='width:100%;border-collapse:collapse;font-size:0.83rem;'>"
        "<thead><tr style='border-bottom:2px solid #cbd5e1;text-align:left;'>"
        "<th style='padding:6px;'>Span</th>"
        "<th style='padding:6px;'>Kind</th>"
        "<th style='padding:6px;'>Status</th>"
        "<th style='padding:6px;'>Duration (ms)</th>"
        "<th style='padding:6px;width:24%;'>Relative Timing</th>"
        "<th style='padding:6px;'>Key Attributes</th>"
        "</tr></thead><tbody>"
    ]
    kind_colors = {"pipeline": "#0f766e", "node": "#1d4ed8", "llm": "#b45309"}
    for depth, sp in ordered:
        indent = "&nbsp;" * (depth * 4)
        prefix = "└─ " if depth > 0 else ""
        kind = str(sp.get("kind", "node"))
        status = str(sp.get("status", "ok"))
        dur = float(sp.get("duration_ms") or 0.0)
        bar_pct = max(2.0, min(100.0, (dur / max_dur) * 100.0))
        color = kind_colors.get(kind, "#475569")
        status_color = "#065f46" if status == "ok" else "#991b1b"

        attrs = sp.get("attributes") or {}
        parts: list[str] = []
        if attrs.get("prompt_eval_count") is not None:
            parts.append(f"in={attrs['prompt_eval_count']} tok")
        if attrs.get("eval_count") is not None:
            parts.append(f"out={attrs['eval_count']} tok")
        if attrs.get("prompt_hash"):
            parts.append(f"hash={attrs['prompt_hash']}")
        if attrs.get("num_ctx"):
            parts.append(f"ctx={attrs['num_ctx']}")
        if attrs.get("strategy"):
            parts.append(f"strat={attrs['strategy']}")
        if attrs.get("fields"):
            f_list = attrs["fields"]
            parts.append(f"fields={len(f_list)}" if len(f_list) > 3 else f"fields={','.join(f_list)}")
        if attrs.get("verified_count") is not None:
            parts.append(f"verified={attrs['verified_count']}/12")
        if attrs.get("pending_repair_units") is not None:
            parts.append(f"pending={attrs['pending_repair_units']}")
        if attrs.get("suppressed_count"):
            parts.append(f"suppressed={attrs['suppressed_count']}")
        if attrs.get("error"):
            parts.append(f"error={attrs['error']}")
        attr_str = html.escape(" · ".join(parts)) if parts else "—"

        rows.append(
            "<tr style='border-bottom:1px solid #e2e8f0;'>"
            f"<td style='padding:6px;font-family:ui-monospace,Menlo,monospace;'>{indent}{prefix}{html.escape(str(sp.get('name')))}</td>"
            f"<td style='padding:6px;color:{color};font-weight:600;'>{html.escape(kind)}</td>"
            f"<td style='padding:6px;color:{status_color};font-weight:600;'>{html.escape(status)}</td>"
            f"<td style='padding:6px;'>{dur:.2f}</td>"
            f"<td style='padding:6px;'><div style='background:#e2e8f0;border-radius:4px;height:10px;width:100%;'>"
            f"<div style='background:{color};border-radius:4px;height:10px;width:{bar_pct:.1f}%;'></div></div></td>"
            f"<td style='padding:6px;color:#334155;'>{attr_str}</td>"
            "</tr>"
        )
    rows.append("</tbody></table>")
    return "".join(rows)


def _record_non_v3_trace(
    doc: IngestedDocument,
    result: AnyResult,
    workflow: str,
    trace_store: SQLiteTraceStore,
) -> dict[str, Any]:
    """Build and persist a lightweight local trace for v1/v2/baseline/structured/validated runs."""
    meta = result.runtime_metadata
    rec = LocalTraceRecorder(doc_id=doc.doc_id, workflow=workflow, model_tag=meta.model_tag)
    with rec.span(
        f"pipeline.{workflow}",
        kind="pipeline",
        attributes={"num_ctx": meta.num_ctx, "total_llm_calls": result.total_llm_calls},
    ) as root_sp:
        safety_rep = scan_input_safety(doc.raw_text)
        rec.spans.append(
            SpanRecord(
                trace_id=rec.trace_id,
                span_id=f"sp_safe_{rec.trace_id[-8:]}",
                parent_span_id=root_sp.span_id,
                name="node.safety_scan",
                kind="node",
                status="ok",
                start_time_utc=root_sp.start_time_utc,
                duration_ms=0.1,
                attributes={
                    "flag_codes": [f.code for f in safety_rep.flags],
                    "has_high_severity": safety_rep.has_high_severity,
                },
            )
        )
        for idx, entry in enumerate(result.repair_trace or [], start=1):
            rec.spans.append(
                SpanRecord(
                    trace_id=rec.trace_id,
                    span_id=f"sp_rep_{idx}_{rec.trace_id[-6:]}",
                    parent_span_id=root_sp.span_id,
                    name=f"ollama.repair.att{entry.attempt}",
                    kind="llm",
                    status="ok" if not entry.parse_error else "error",
                    start_time_utc=root_sp.start_time_utc,
                    duration_ms=round(float(entry.latency_ms or 0.0), 2),
                    attributes={
                        "fields": list(entry.fields),
                        "strategy": entry.strategy,
                        "prompt_eval_count": entry.prompt_eval_count,
                        "eval_count": entry.eval_count,
                    },
                )
            )
    # Use reported total latency on the root span for faithful waterfall scaling
    root_sp.duration_ms = round(float(result.total_latency_ms or root_sp.duration_ms), 2)
    doc_tier = result.doc_tier if isinstance(result, (V2Result, V3Result)) else None
    p_tok = sum(int(e.prompt_eval_count or 0) for e in (result.repair_trace or []))
    e_tok = sum(int(e.eval_count or 0) for e in (result.repair_trace or []))
    if isinstance(result, PipelineResult):
        p_tok = int(result.total_prompt_tokens or p_tok)
        e_tok = int(result.total_eval_tokens or e_tok)
    trace_dict = rec.to_dict(
        summary={
            "status": result.status,
            "model_digest": meta.model_digest,
            "doc_tier": doc_tier,
            "total_latency_ms": round(float(result.total_latency_ms or 0.0), 2),
            "total_llm_calls": int(result.total_llm_calls or 0),
            "total_prompt_tokens": p_tok,
            "total_eval_tokens": e_tok,
            "unresolved_count": len(result.unresolved_fields or []),
        }
    )
    try:
        trace_store.record_trace(trace_dict)
    except Exception:
        pass
    return trace_dict


def _run_workflow(
    cfg: AppConfig,
    doc: IngestedDocument,
    model_tag: str,
    workflow: str,
    trace_store: SQLiteTraceStore,
) -> AnyResult:
    """Invoke v3, v2, or v1 pipeline directly for the selected workflow."""
    if workflow == "agentic_v3":
        client_v3 = V3OllamaClient(cfg)
        try:
            return run_v3_document(
                doc,
                model_tag,
                cfg,
                client_v3,
                options=V3Options.from_config(cfg),
                trace_store=trace_store,
            )
        finally:
            client_v3.close()

    client = LocalOllamaClient(cfg)
    try:
        if workflow == "agentic_v2":
            return run_v2_document(
                doc,
                model_tag,
                cfg,
                client,
                snap_threshold=cfg.v2.snap_threshold,
                boilerplate_patterns=tuple(cfg.v2.boilerplate_patterns),
            )
        pipeline = PathologyPipeline(cfg, client)
        if workflow == "baseline":
            return pipeline.run_baseline(doc, model_tag)
        if workflow == "structured":
            res, _ = pipeline.run_structured(doc, model_tag)
            return res
        if workflow == "validated":
            return pipeline.run_validated(doc, model_tag)
        return pipeline.run_agentic(doc, model_tag)
    finally:
        client.close()


def _load_uploaded_docs(uploaded_file) -> list[IngestedDocument]:
    data = uploaded_file.getvalue()
    if len(data) > MAX_FILE_BYTES:
        raise IngestionError(
            f"Uploaded file '{uploaded_file.name}' size ({len(data)} bytes) "
            f"exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})."
        )
    safe_name = Path(uploaded_file.name).name or "uploaded.txt"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir) / safe_name
        tmp_path.write_bytes(data)
        return ingest_file(tmp_path)


def _render_extraction_tab(res_doc: IngestedDocument, result: AnyResult) -> None:
    if result.status == "failed":
        st.error(f"Extraction failed loudly: {result.error}")
        return

    wf_name = _result_workflow_name(result)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Workflow", wf_name)
    m2.metric("LLM Calls", result.total_llm_calls)
    m3.metric("Latency (s)", f"{result.total_latency_ms / 1000.0:.2f}")
    m4.metric("Unresolved Fields", len(result.unresolved_fields))
    m5.metric("Repair Steps", len(result.repair_trace))

    meta = result.runtime_metadata
    extra_meta = ""
    if isinstance(result, V3Result):
        extra_meta = (
            f" | `num_ctx_used={result.num_ctx_used}`"
            f" | `prompt_tok={result.total_prompt_tokens}`"
            f" | `eval_tok={result.total_eval_tokens}`"
        )
    st.caption(
        f"Ollama `{meta.ollama_version}` | Model `{meta.model_tag}` "
        f"(digest `{meta.model_digest[:12]}…`) | `think_disabled={meta.think_disabled}` | "
        f"`seed={meta.seed}`{extra_meta}"
    )

    if isinstance(result, (V2Result, V3Result)):
        st.markdown(
            f"Document routing tier: {_render_tier_badge(result.doc_tier)}",
            unsafe_allow_html=True,
        )
        if isinstance(result, (V2Result, V3Result)) and result.safety_flags:
            flag_summary = "; ".join(f"`{f['code']}` ({f['severity']})" for f in result.safety_flags)
            st.warning(f"**Input Safety Flags:** {flag_summary} — document escalated for review where applicable.")
        saves: list[str] = []
        if result.snapped_fields:
            saves.append(f"Snapped (≥94 fuzzy→exact): {', '.join(result.snapped_fields)}")
        if isinstance(result, V3Result):
            if result.canonicalized_grade_fields:
                saves.append(f"Grade canonicalized: {', '.join(result.canonicalized_grade_fields)}")
            if result.grounded_evidence_fields:
                saves.append(f"Evidence grounded: {', '.join(result.grounded_evidence_fields)}")
            if result.suppressed_missed_findings:
                supp = ", ".join(f"{k} ({v})" for k, v in result.suppressed_missed_findings.items())
                saves.append(f"Suppressed missed-finding flags: {supp}")
        elif result.boilerplate_suppressed:
            saves.append(f"Boilerplate suppressed: {', '.join(result.boilerplate_suppressed)}")
        if saves:
            st.info(" **Deterministic Saves & Guards:** " + " · ".join(saves))

    if result.parse_error:
        st.warning(f"JSON parse warning: {result.parse_error}")

    st.markdown(
        "Status legend: "
        + " ".join(_render_badge(k) for k in ("verified", "null", "fuzzy", "unverified", "unresolved")),
        unsafe_allow_html=True,
    )

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Extracted Fields (12-Field Shallow Schema)")
        rows_html = [
            "<table style='width:100%;border-collapse:collapse;font-size:0.86rem;'>"
            "<thead><tr style='border-bottom:2px solid #d1d5db;text-align:left;'>"
            "<th style='padding:6px;'>Field</th>"
            "<th style='padding:6px;'>Value</th>"
            "<th style='padding:6px;'>Status</th>"
            "<th style='padding:6px;'>Supporting Evidence Span</th>"
            "</tr></thead><tbody>"
        ]
        for fname in FIELD_NAMES:
            fdata = result.fields.get(fname, {"value": None, "evidence": None})
            status = _field_status(fname, fdata, result)
            val = fdata.get("value")
            if fname == "tumor_size" and val is not None:
                unit = fdata.get("unit") or ""
                raw_v = fdata.get("raw_value")
                raw_u = fdata.get("raw_unit")
                val_str = f"{html.escape(str(val))} {html.escape(str(unit))}"
                if raw_u and raw_u != unit:
                    val_str += f" (raw: {html.escape(str(raw_v))} {html.escape(str(raw_u))})"
            elif val is None:
                val_str = "<em>null</em>"
            else:
                val_str = html.escape(str(val))

            ev = fdata.get("evidence")
            ev_str = html.escape(str(ev)) if ev else "<em>—</em>"

            issues_txt = ""
            vr = (result.validation_results or {}).get(fname)
            if vr and vr.issues:
                issues_txt += "<br><span style='color:#991b1b;font-size:0.76rem;'>" + html.escape(
                    "; ".join(i.code for i in vr.issues)
                ) + "</span>"
            r_flags = (result.review_flags or {}).get(fname) or []
            if r_flags:
                issues_txt += "<br><span style='color:#92400e;font-size:0.76rem;'>" + html.escape(
                    "; ".join(i.code for i in r_flags)
                ) + "</span>"

            row_bg = (
                "#fff7ed"
                if status == "fuzzy"
                else "#fdf2f8"
                if status == "unresolved"
                else "#fef2f2"
                if status == "unverified"
                else "transparent"
            )
            rows_html.append(
                f"<tr style='border-bottom:1px solid #e5e7eb;background:{row_bg};vertical-align:top;'>"
                f"<td style='padding:6px;font-weight:600;'><code>{fname}</code></td>"
                f"<td style='padding:6px;'>{val_str}</td>"
                f"<td style='padding:6px;'>{_render_badge(status)}</td>"
                f"<td style='padding:6px;'>{ev_str}{issues_txt}</td>"
                f"</tr>"
            )
        rows_html.append("</tbody></table>")
        st.markdown("".join(rows_html), unsafe_allow_html=True)

    with right:
        st.subheader("Highlighted Source Report")
        st.markdown(_render_highlighted_report(res_doc, result), unsafe_allow_html=True)

    if result.repair_trace:
        st.subheader("Targeted Repair Trace")
        for idx, entry in enumerate(result.repair_trace, start=1):
            coupled_tag = " [coupled]" if entry.is_coupled else ""
            title = (
                f"#{idx} — Attempt {entry.attempt} ({entry.strategy}) "
                f"on {', '.join(entry.fields)}{coupled_tag} · {entry.latency_ms:.0f} ms"
            )
            with st.expander(title, expanded=(idx <= 2)):
                st.markdown("**Rule(s) that triggered repair:**")
                for rule in entry.failed_rules:
                    st.markdown(f"- {rule}")
                if entry.passages_used:
                    st.markdown("**Passages supplied:**")
                    st.code("\n".join(entry.passages_used), language="text")
                st.markdown("**Parsed update:**")
                st.json(entry.parsed_update)
                if entry.post_validation_issues and any(entry.post_validation_issues.values()):
                    st.markdown("**Post-validation issues:**")
                    st.json(entry.post_validation_issues)
    elif wf_name.startswith("agentic"):
        st.info("No fields required repair on this document.")

    if result.unresolved_fields:
        st.warning(
            "Unresolved fields (failed after 2 repair attempts, set to `null`): "
            + ", ".join(f"`{f}`" for f in result.unresolved_fields)
        )

    st.divider()
    json_bytes = json.dumps(result.to_dict(), indent=2).encode("utf-8")
    st.download_button(
        label="Download Structured JSON",
        data=json_bytes,
        file_name=f"{result.doc_id}_{wf_name}.json",
        mime="application/json",
    )


def _render_llmops_tab(
    trace_store: SQLiteTraceStore,
    active_trace: dict[str, Any] | None,
) -> None:
    st.subheader("Local LLMOps Traces & History")
    st.caption(
        f"100% local SQLite trace store (`{TRACE_DB_PATH.relative_to(ROOT)}`). "
        "Zero external telemetry or cloud tracing."
    )

    recent = trace_store.list_recent_traces(limit=50)
    selected_trace: dict[str, Any] | None = active_trace

    if recent:
        trace_options = {
            f"{r['trace_id']} | {r['workflow']} | {r['doc_id']} | {r['model_tag']} ({r['created_at_utc'][:19]})": r["trace_id"]
            for r in recent
        }
        default_idx = 0
        if active_trace and active_trace.get("trace_id"):
            for i, tid in enumerate(trace_options.values()):
                if tid == active_trace["trace_id"]:
                    default_idx = i
                    break
        chosen_label = st.selectbox(
            "Inspect Trace Waterfall",
            list(trace_options.keys()),
            index=default_idx,
        )
        chosen_id = trace_options[chosen_label]
        loaded_trace = trace_store.get_trace(chosen_id)
        if loaded_trace is not None:
            selected_trace = loaded_trace

    if selected_trace:
        st.markdown(f"### Trace Waterfall (`{selected_trace['trace_id']}` — `{selected_trace['workflow']}`)")
        st.markdown(_render_trace_waterfall(selected_trace), unsafe_allow_html=True)

        with st.expander("Human-in-the-Loop Feedback (Saved Locally)", expanded=False):
            with st.form("feedback_form"):
                fb_field = st.selectbox("Field", list(FIELD_NAMES))
                fb_verdict = st.selectbox("Verdict", ["accept", "edit", "flag"])
                fb_note = st.text_input("Optional note (no PHI; PII auto-redacted)")
                submitted = st.form_submit_button("Save Feedback")
                if submitted:
                    trace_store.record_feedback(
                        selected_trace["trace_id"], fb_field, fb_verdict, fb_note
                    )
                    st.success(f"Saved feedback `{fb_verdict}` for `{fb_field}` on `{selected_trace['trace_id']}`.")
    else:
        st.info("Run any workflow to inspect its local trace waterfall here (Agentic v3 records full nested node + LLM spans).")

    if not recent:
        st.info("No persisted local traces yet. Run a report to start recording history.")
        return

    st.divider()
    st.markdown("### Local Run History (Aggregate KPIs)")
    n_runs = len(recent)
    avg_lat = sum(float(r["total_latency_ms"]) for r in recent) / n_runs / 1000.0
    avg_ptok = sum(int(r["total_prompt_tokens"]) for r in recent) / n_runs
    total_unres = sum(int(r["unresolved_count"]) for r in recent)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Recorded Runs", n_runs)
    k2.metric("Avg Latency (s)", f"{avg_lat:.2f}")
    k3.metric("Avg Prompt Tokens", f"{avg_ptok:.0f}")
    k4.metric("Total Unresolved", total_unres)

    st.dataframe(recent, use_container_width=True, hide_index=True)

    fb_rows = trace_store.list_feedback()
    if fb_rows:
        st.markdown("### Logged Feedback")
        st.dataframe(fb_rows, use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title="Local Pathology IE",
        page_icon="🔬",
        layout="wide",
    )
    st.title("🔬 Local Agentic Pathology Information Extraction")
    st.caption(
        "Local-only Ollama + LangGraph extraction (v1 / v2 / v3) with built-in local LLMOps tracing. "
        "**Synthetic data only — no clinical validity.**"
    )

    trace_store = SQLiteTraceStore(TRACE_DB_PATH)

    with st.sidebar:
        st.header("Configuration")
        workflow_label = st.selectbox(
            "Workflow",
            list(WORKFLOW_LABELS.keys()),
            index=0,  # Default to Agentic v3
        )
        selected_workflow = WORKFLOW_LABELS[workflow_label]
        cfg = load_config(_config_path_for_workflow(selected_workflow))

        installed_models, conn_err = _fetch_installed_local_models(cfg)
        if conn_err:
            st.warning(
                "Could not connect to local Ollama at "
                f"`{cfg.ollama.base_url}`. Start it with `ollama serve`.\n\nDetail: {conn_err}"
            )
            available_models = list(cfg.models.registry.keys())
        elif installed_models:
            available_models = installed_models
        else:
            st.info("No configured models are pulled yet. Run e.g. `ollama pull qwen3.5:4b`.")
            available_models = list(cfg.models.registry.keys())

        default_idx = 0
        if "qwen3.5:4b" in available_models:
            default_idx = available_models.index("qwen3.5:4b")
        elif cfg.models.default_model in available_models:
            default_idx = available_models.index(cfg.models.default_model)

        selected_model = st.selectbox("Installed Local Ollama Model", available_models, index=default_idx)

        st.divider()
        st.markdown(f"**Runtime Settings (`{_config_path_for_workflow(selected_workflow).name}`)**")
        inf = cfg.ollama.inference
        ctx_line = (
            f"adaptive {list(cfg.v3.adaptive_num_ctx_tiers)}"
            if selected_workflow == "agentic_v3"
            else str(inf.num_ctx)
        )
        st.code(
            f"temperature: {inf.temperature}\n"
            f"seed: {inf.seed}\n"
            f"num_ctx: {ctx_line}\n"
            f"think=False: {inf.disable_thinking}\n"
            f"keep_alive: {cfg.ollama.keep_alive}",
            language="yaml",
        )

    input_col, info_col = st.columns([2, 1])
    with input_col:
        uploaded = st.file_uploader("Upload a TXT or JSON pathology report", type=["txt", "json"])
    with info_col:
        sample_dir = ROOT / "data" / "synthetic_samples"
        sample_files = sorted(p.name for p in sample_dir.glob("*") if p.suffix.lower() in {".txt", ".json"})
        use_sample = st.selectbox("…or pick a built-in synthetic sample", ["(none)"] + sample_files)

    docs: list[IngestedDocument] = []
    if uploaded is not None:
        try:
            docs = _load_uploaded_docs(uploaded)
        except IngestionError as exc:
            st.error(f"Failed to ingest uploaded file: {exc}")
            return
    elif use_sample != "(none)":
        docs = ingest_file(sample_dir / use_sample)

    if docs:
        active_doc = docs[0]
        if len(docs) > 1:
            doc_choices = {d.doc_id: d for d in docs}
            chosen_id = st.selectbox("Select document from JSON batch", list(doc_choices.keys()))
            active_doc = doc_choices[chosen_id]

        with st.expander(f"Raw Report Preview (`{active_doc.doc_id}`)", expanded=False):
            st.text(active_doc.raw_text)

        safety_rep = scan_input_safety(active_doc.raw_text)
        if safety_rep.flags:
            lines = [f"- **`{f.code}`** ({f.severity}): {f.message}" for f in safety_rep.flags]
            st.warning(
                "**Input Safety Warning** (synthetic/de-identified reports only):\n" + "\n".join(lines)
            )

        if st.button("Run Extraction", type="primary", disabled=(conn_err is not None)):
            with st.spinner(f"Running {selected_workflow} on `{selected_model}` (local Ollama)…"):
                result = _run_workflow(cfg, active_doc, selected_model, selected_workflow, trace_store)
                if isinstance(result, V3Result) and result.trace:
                    active_trace = result.trace
                else:
                    active_trace = _record_non_v3_trace(active_doc, result, selected_workflow, trace_store)
                st.session_state["last_result"] = result
                st.session_state["last_doc"] = active_doc
                st.session_state["last_trace"] = active_trace
    else:
        st.info("Upload a `.txt` / `.json` report or choose a synthetic sample to begin.")

    result: AnyResult | None = st.session_state.get("last_result")
    res_doc: IngestedDocument | None = st.session_state.get("last_doc")
    last_trace: dict[str, Any] | None = st.session_state.get("last_trace")

    tab_extract, tab_ops = st.tabs(["Extraction & Evidence", "Local LLMOps Traces & History"])
    with tab_extract:
        if result is not None and res_doc is not None:
            _render_extraction_tab(res_doc, result)
        else:
            st.info("Run an extraction to view structured fields, evidence spans, and repair traces.")
    with tab_ops:
        _render_llmops_tab(trace_store, last_trace)


if __name__ == "__main__":
    main()

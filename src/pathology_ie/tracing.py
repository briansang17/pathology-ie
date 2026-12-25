"""100%-local, stdlib-only LLMOps tracing & SQLite persistence for Pathology IE.

Provides nested parent/child span recording (`pipeline` -> `node` -> `llm`) with
SHA-256 prompt-version hashing, exact millisecond timings, token counts, and
optional append-only SQLite storage with human-in-the-loop feedback logging.

Zero network calls. Zero external telemetry. Safe for local-only evaluation.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, Mapping, Sequence

from .safety import redact_pii

SpanKind = Literal["pipeline", "node", "llm"]
SpanStatus = Literal["ok", "error"]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def hash_prompt(messages: Sequence[Mapping[str, Any]]) -> str:
    """Return a deterministic 12-char SHA-256 hex digest for a prompt message sequence."""
    canonical = json.dumps(
        [{"role": str(m.get("role", "")), "content": str(m.get("content", ""))} for m in messages],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:12]


@dataclass
class SpanRecord:
    """Single timed span within a local execution trace."""

    trace_id: str
    span_id: str
    parent_span_id: str | None
    name: str
    kind: SpanKind
    status: SpanStatus
    start_time_utc: str
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "kind": self.kind,
            "status": self.status,
            "start_time_utc": self.start_time_utc,
            "duration_ms": round(self.duration_ms, 2),
            "attributes": self.attributes,
        }


class LocalTraceRecorder:
    """Records nested parent/child spans for one document execution."""

    def __init__(
        self,
        *,
        doc_id: str,
        workflow: str,
        model_tag: str,
        trace_id: str | None = None,
    ) -> None:
        self.trace_id = trace_id or f"tr_{uuid.uuid4().hex[:16]}"
        self.doc_id = doc_id
        self.workflow = workflow
        self.model_tag = model_tag
        self.created_at_utc = _utc_now_iso()
        self._stack: list[str] = []
        self.spans: list[SpanRecord] = []

    @contextmanager
    def span(
        self,
        name: str,
        *,
        kind: SpanKind = "node",
        attributes: dict[str, Any] | None = None,
    ) -> Iterator[SpanRecord]:
        """Context manager recording a timed span linked to the currently active parent span."""
        span_id = f"sp_{uuid.uuid4().hex[:12]}"
        parent_id = self._stack[-1] if self._stack else None
        record = SpanRecord(
            trace_id=self.trace_id,
            span_id=span_id,
            parent_span_id=parent_id,
            name=name,
            kind=kind,
            status="ok",
            start_time_utc=_utc_now_iso(),
            duration_ms=0.0,
            attributes=dict(attributes or {}),
        )
        self._stack.append(span_id)
        t0 = time.perf_counter()
        try:
            yield record
        except Exception as exc:
            record.status = "error"
            record.attributes["error"] = redact_pii(f"{type(exc).__name__}: {exc}")
            raise
        finally:
            record.duration_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self._stack.pop()
            self.spans.append(record)

    def record_llm_span(
        self,
        name: str,
        call_result: Any,
        *,
        num_ctx: int | None = None,
        prompt_hash: str | None = None,
        fields: Sequence[str] | None = None,
        strategy: str | None = None,
    ) -> SpanRecord:
        """Append a child `llm` span capturing token usage, model digest, and latency."""
        parent_id = self._stack[-1] if self._stack else None
        attrs: dict[str, Any] = {
            "model_tag": getattr(call_result, "model_tag", self.model_tag),
            "model_digest": getattr(call_result, "model_digest", None),
            "ollama_version": getattr(call_result, "ollama_version", None),
            "think_disabled": getattr(call_result, "think_disabled", None),
            "prompt_eval_count": getattr(call_result, "prompt_eval_count", None),
            "eval_count": getattr(call_result, "eval_count", None),
            "estimated_prompt_tokens": getattr(call_result, "estimated_prompt_tokens", None),
            "done_reason": getattr(call_result, "done_reason", None),
        }
        if num_ctx is not None:
            attrs["num_ctx"] = num_ctx
        if prompt_hash is not None:
            attrs["prompt_hash"] = prompt_hash
        if fields is not None:
            attrs["fields"] = list(fields)
        if strategy is not None:
            attrs["strategy"] = strategy

        record = SpanRecord(
            trace_id=self.trace_id,
            span_id=f"sp_{uuid.uuid4().hex[:12]}",
            parent_span_id=parent_id,
            name=name,
            kind="llm",
            status="ok",
            start_time_utc=_utc_now_iso(),
            duration_ms=round(float(getattr(call_result, "latency_ms", 0.0)), 2),
            attributes=attrs,
        )
        self.spans.append(record)
        return record

    def to_dict(self, summary: dict[str, Any] | None = None) -> dict[str, Any]:
        """Serialize the complete trace and optional summary metrics."""
        return {
            "trace_id": self.trace_id,
            "doc_id": self.doc_id,
            "workflow": self.workflow,
            "model_tag": self.model_tag,
            "created_at_utc": self.created_at_utc,
            "summary": dict(summary or {}),
            "spans": [s.to_dict() for s in self.spans],
        }


class SQLiteTraceStore:
    """Append-only local SQLite store for execution traces and human-in-the-loop feedback."""

    def __init__(self, db_path: Path | str = Path("outputs/traces.db")) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL,
                    workflow TEXT NOT NULL,
                    model_tag TEXT NOT NULL,
                    model_digest TEXT,
                    status TEXT NOT NULL,
                    doc_tier TEXT,
                    total_latency_ms REAL NOT NULL,
                    total_llm_calls INTEGER NOT NULL,
                    total_prompt_tokens INTEGER NOT NULL,
                    total_eval_tokens INTEGER NOT NULL,
                    unresolved_count INTEGER NOT NULL,
                    created_at_utc TEXT NOT NULL,
                    trace_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_traces_created_at
                    ON traces (created_at_utc DESC);

                CREATE TABLE IF NOT EXISTS feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    field_name TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at_utc TEXT NOT NULL,
                    FOREIGN KEY (trace_id) REFERENCES traces (trace_id)
                );
                CREATE INDEX IF NOT EXISTS idx_feedback_trace_id
                    ON feedback (trace_id);
                """
            )

    def record_trace(self, trace_dict: Mapping[str, Any]) -> None:
        """Persist a serialized trace dictionary into the local SQLite database."""
        safe_trace = dict(trace_dict)
        summary = dict(safe_trace.get("summary") or {})
        if summary.get("error"):
            summary["error"] = redact_pii(str(summary["error"]))
        safe_trace["summary"] = summary
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO traces (
                    trace_id, doc_id, workflow, model_tag, model_digest,
                    status, doc_tier, total_latency_ms, total_llm_calls,
                    total_prompt_tokens, total_eval_tokens, unresolved_count,
                    created_at_utc, trace_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    str(safe_trace["trace_id"]),
                    str(safe_trace["doc_id"]),
                    str(safe_trace["workflow"]),
                    str(safe_trace["model_tag"]),
                    summary.get("model_digest"),
                    str(summary.get("status", "ok")),
                    summary.get("doc_tier"),
                    float(summary.get("total_latency_ms", 0.0)),
                    int(summary.get("total_llm_calls", 0)),
                    int(summary.get("total_prompt_tokens", 0)),
                    int(summary.get("total_eval_tokens", 0)),
                    int(summary.get("unresolved_count", 0)),
                    str(safe_trace.get("created_at_utc") or _utc_now_iso()),
                    json.dumps(safe_trace, default=str),
                ),
            )

    def list_recent_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent trace summaries ordered newest-first."""
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    trace_id, doc_id, workflow, model_tag, model_digest,
                    status, doc_tier, total_latency_ms, total_llm_calls,
                    total_prompt_tokens, total_eval_tokens, unresolved_count,
                    created_at_utc
                FROM traces
                ORDER BY created_at_utc DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        """Retrieve a full serialized trace (including all spans) by `trace_id`."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT trace_json FROM traces WHERE trace_id = ?",
                (trace_id,),
            ).fetchone()
        if row is None:
            return None
        return json.loads(row["trace_json"])

    def record_feedback(
        self,
        trace_id: str,
        field_name: str,
        verdict: str,
        note: str = "",
    ) -> int:
        """Log a human-in-the-loop review verdict (`accept` | `edit` | `flag`) for one field."""
        safe_note = redact_pii(note)
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO feedback (trace_id, field_name, verdict, note, created_at_utc)
                VALUES (?, ?, ?, ?, ?)
                """,
                (trace_id, field_name, verdict, safe_note, _utc_now_iso()),
            )
            return int(cur.lastrowid or 0)

    def list_feedback(self, trace_id: str | None = None) -> list[dict[str, Any]]:
        """Return recorded feedback entries, optionally filtered to one `trace_id`."""
        with self._connect() as conn:
            if trace_id is not None:
                rows = conn.execute(
                    """
                    SELECT id, trace_id, field_name, verdict, note, created_at_utc
                    FROM feedback
                    WHERE trace_id = ?
                    ORDER BY id DESC
                    """,
                    (trace_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT id, trace_id, field_name, verdict, note, created_at_utc
                    FROM feedback
                    ORDER BY id DESC
                    """
                ).fetchall()
        return [dict(r) for r in rows]

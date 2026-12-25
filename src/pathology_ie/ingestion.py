"""Document ingestion (TXT/JSON) and lossless whitespace normalization with raw offset mapping."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

HORIZONTAL_WHITESPACE = frozenset({" ", "\t", "\u00a0", "\u2007", "\u202f", "\u2009", "\f", "\v"})
TEXT_KEYS = ("text", "report_text", "report", "content", "body")
ID_KEYS = ("doc_id", "document_id", "id", "report_id")

MAX_FILE_BYTES = 5 * 1024 * 1024  # 5 MB safety limit
MAX_TEXT_CHARS = 150_000          # 150K chars per report safety limit
MAX_BATCH_DOCS = 200              # Max JSON list records per file


class IngestionError(ValueError):
    """Raised when an input report file or payload cannot be ingested."""


@dataclass(frozen=True)
class IngestedDocument:
    """Normalized pathology document with exact bidirectional character-offset mapping to raw text."""

    doc_id: str
    raw_text: str
    normalized_text: str
    norm_to_raw: tuple[tuple[int, int], ...]
    source_path: str | None = None
    source_format: Literal["txt", "json", "memory"] = "memory"
    metadata: dict[str, Any] = field(default_factory=dict)

    def map_norm_span_to_raw(self, norm_start: int, norm_end: int) -> tuple[int, int]:
        """Map a half-open span [norm_start, norm_end) on normalized_text back to raw_text."""
        if norm_start < 0 or norm_end <= norm_start or norm_end > len(self.normalized_text):
            raise ValueError(
                f"Invalid normalized span ({norm_start}, {norm_end}) "
                f"for normalized_text of length {len(self.normalized_text)}."
            )
        raw_start = self.norm_to_raw[norm_start][0]
        raw_end = self.norm_to_raw[norm_end - 1][1]
        return raw_start, raw_end

    def slice_raw_for_norm_span(self, norm_start: int, norm_end: int) -> str:
        """Return the exact raw substring corresponding to [norm_start, norm_end)."""
        raw_start, raw_end = self.map_norm_span_to_raw(norm_start, norm_end)
        return self.raw_text[raw_start:raw_end]


def normalize_with_offsets(raw_text: str) -> tuple[str, tuple[tuple[int, int], ...]]:
    """Normalize whitespace/newlines while maintaining an exact index map back to raw_text.

    Rules:
    - Convert '\\r\\n' and '\\r' into '\\n', mapping each '\\n' to its exact raw slice.
    - Convert horizontal whitespace (spaces, tabs, NBSP, etc.) into single ASCII spaces ' '.
    - Remove leading/trailing horizontal spaces on every line.
    - Collapse 3+ consecutive newlines into at most 2 newlines ('\\n\\n').
    - Strip leading and trailing document whitespace/newlines.

    For every i in range(len(normalized_text)), norm_to_raw[i] = (raw_start, raw_end)
    gives the exact half-open character slice in raw_text that produced normalized_text[i].
    """
    if not raw_text:
        return "", ()

    # Step 1: Tokenize raw_text into atomic characters with exact raw spans, merging \r\n -> \n
    tokens: list[tuple[str, int, int]] = []
    i = 0
    n = len(raw_text)
    while i < n:
        ch = raw_text[i]
        if ch == "\r":
            if i + 1 < n and raw_text[i + 1] == "\n":
                tokens.append(("\n", i, i + 2))
                i += 2
            else:
                tokens.append(("\n", i, i + 1))
                i += 1
        elif ch in HORIZONTAL_WHITESPACE:
            # Collapse contiguous horizontal whitespace run into a single ' ' token
            run_start = i
            i += 1
            while i < n and raw_text[i] in HORIZONTAL_WHITESPACE:
                i += 1
            tokens.append((" ", run_start, i))
        else:
            tokens.append((ch, i, i + 1))
            i += 1

    # Step 2: Strip horizontal spaces adjacent to newlines and trim document edges
    out_chars: list[str] = []
    out_spans: list[tuple[int, int]] = []
    newline_run = 0
    seen_content = False

    for idx, (ch, start, end) in enumerate(tokens):
        if ch == "\n":
            # Drop trailing horizontal space right before a newline
            if out_chars and out_chars[-1] == " ":
                out_chars.pop()
                out_spans.pop()
            if not seen_content:
                continue
            newline_run += 1
            if newline_run <= 2:
                out_chars.append("\n")
                out_spans.append((start, end))
            else:
                # Extend the second newline's raw end so collapsed blank lines stay covered
                prev_start, _ = out_spans[-1]
                out_spans[-1] = (prev_start, end)
        elif ch == " ":
            # Skip leading space at start of doc or immediately after a newline
            if not seen_content or (out_chars and out_chars[-1] == "\n"):
                continue
            # Also skip if immediately followed by a newline or end-of-doc
            if idx + 1 >= len(tokens) or tokens[idx + 1][0] == "\n":
                continue
            out_chars.append(" ")
            out_spans.append((start, end))
        else:
            seen_content = True
            newline_run = 0
            out_chars.append(ch)
            out_spans.append((start, end))

    # Strip trailing newlines or spaces
    while out_chars and out_chars[-1] in {"\n", " "}:
        out_chars.pop()
        out_spans.pop()

    return "".join(out_chars), tuple(out_spans)


def normalize_text(text: str) -> str:
    """Convenience helper returning only the normalized string."""
    normalized, _ = normalize_with_offsets(text)
    return normalized


def _make_unique_doc_id(
    preferred_id: str | None,
    raw_text: str,
    stem: str | None,
    seen_ids: set[str],
) -> str:
    if preferred_id and str(preferred_id).strip():
        candidate = str(preferred_id).strip()
        if candidate not in seen_ids:
            seen_ids.add(candidate)
            return candidate
        # Collision: disambiguate deterministically with short hash + counter
        suffix = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:6]
        disamb = f"{candidate}_{suffix}"
        counter = 1
        while disamb in seen_ids:
            counter += 1
            disamb = f"{candidate}_{suffix}_{counter}"
        seen_ids.add(disamb)
        return disamb

    digest = hashlib.sha256(raw_text.encode("utf-8")).hexdigest()[:10]
    prefix = f"{stem}_" if stem else "doc_"
    candidate = f"{prefix}{digest}"
    if candidate in seen_ids:
        candidate = f"{candidate}_{uuid.uuid4().hex[:6]}"
    seen_ids.add(candidate)
    return candidate


def ingest_text(
    raw_text: str,
    *,
    doc_id: str | None = None,
    source_path: str | None = None,
    source_format: Literal["txt", "json", "memory"] = "memory",
    metadata: dict[str, Any] | None = None,
    seen_ids: set[str] | None = None,
    max_chars: int = MAX_TEXT_CHARS,
) -> IngestedDocument:
    """Ingest a raw text report into an IngestedDocument with offset mapping."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise IngestionError("Report text must be a non-empty string.")
    if "\x00" in raw_text:
        raise IngestionError("Report text contains invalid null byte (\\x00).")
    if len(raw_text) > max_chars:
        raise IngestionError(
            f"Report text length ({len(raw_text)} chars) exceeds MAX_TEXT_CHARS ({max_chars})."
        )
    tracker = seen_ids if seen_ids is not None else set()
    stem = Path(source_path).stem if source_path else None
    unique_id = _make_unique_doc_id(doc_id, raw_text, stem, tracker)
    normalized, norm_to_raw = normalize_with_offsets(raw_text)
    if not normalized:
        raise IngestionError(f"Report '{unique_id}' is empty after whitespace normalization.")
    return IngestedDocument(
        doc_id=unique_id,
        raw_text=raw_text,
        normalized_text=normalized,
        norm_to_raw=norm_to_raw,
        source_path=source_path,
        source_format=source_format,
        metadata=dict(metadata or {}),
    )


def _extract_json_record(
    record: dict[str, Any],
    *,
    source_path: str,
    seen_ids: set[str],
    index: int | None = None,
) -> IngestedDocument:
    text_val: str | None = None
    used_text_key: str | None = None
    for key in TEXT_KEYS:
        if key in record and isinstance(record[key], str) and record[key].strip():
            text_val = record[key]
            used_text_key = key
            break
    if text_val is None:
        raise IngestionError(
            f"JSON record in '{source_path}' missing non-empty text field "
            f"(expected one of {TEXT_KEYS})."
        )

    preferred_id: str | None = None
    for key in ID_KEYS:
        if key in record and record[key] is not None and str(record[key]).strip():
            preferred_id = str(record[key]).strip()
            break
    if preferred_id is None and index is not None:
        preferred_id = f"{Path(source_path).stem}_{index}"

    meta = {k: v for k, v in record.items() if k != used_text_key}
    return ingest_text(
        text_val,
        doc_id=preferred_id,
        source_path=source_path,
        source_format="json",
        metadata=meta,
        seen_ids=seen_ids,
    )


def ingest_file(
    path: str | Path,
    *,
    seen_ids: set[str] | None = None,
) -> list[IngestedDocument]:
    """Ingest a single .txt or .json pathology report file."""
    file_path = Path(path)
    if not file_path.exists():
        raise IngestionError(f"Report file not found: {file_path}")
    file_size = file_path.stat().st_size
    if file_size > MAX_FILE_BYTES:
        raise IngestionError(
            f"File '{file_path}' size ({file_size} bytes) exceeds MAX_FILE_BYTES ({MAX_FILE_BYTES})."
        )
    tracker = seen_ids if seen_ids is not None else set()
    suffix = file_path.suffix.lower()

    if suffix == ".txt":
        raw_text = file_path.read_text(encoding="utf-8")
        return [
            ingest_text(
                raw_text,
                doc_id=file_path.stem,
                source_path=str(file_path),
                source_format="txt",
                seen_ids=tracker,
            )
        ]

    if suffix == ".json":
        try:
            payload = json.loads(file_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise IngestionError(f"Invalid JSON in '{file_path}': {exc}") from exc

        if isinstance(payload, dict):
            return [
                _extract_json_record(payload, source_path=str(file_path), seen_ids=tracker)
            ]
        if isinstance(payload, list):
            if len(payload) > MAX_BATCH_DOCS:
                raise IngestionError(
                    f"JSON list in '{file_path}' has {len(payload)} items, exceeding MAX_BATCH_DOCS ({MAX_BATCH_DOCS})."
                )
            docs: list[IngestedDocument] = []
            for idx, item in enumerate(payload):
                if not isinstance(item, dict):
                    raise IngestionError(
                        f"JSON list element {idx} in '{file_path}' must be an object."
                    )
                docs.append(
                    _extract_json_record(
                        item, source_path=str(file_path), seen_ids=tracker, index=idx
                    )
                )
            if not docs:
                raise IngestionError(f"JSON list in '{file_path}' is empty.")
            return docs
        raise IngestionError(f"Unsupported JSON root type in '{file_path}': {type(payload).__name__}")

    raise IngestionError(
        f"Unsupported report file format '{suffix}' for '{file_path}'. Expected .txt or .json."
    )


def ingest_path(path: str | Path) -> list[IngestedDocument]:
    """Ingest a single file or all .txt/.json files in a directory (sorted deterministically)."""
    target = Path(path)
    seen_ids: set[str] = set()
    if target.is_file():
        return ingest_file(target, seen_ids=seen_ids)
    if target.is_dir():
        docs: list[IngestedDocument] = []
        files = sorted(
            p for p in target.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".json"}
        )
        for fp in files:
            docs.extend(ingest_file(fp, seen_ids=seen_ids))
        return docs
    raise IngestionError(f"Path does not exist: {target}")

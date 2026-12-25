# Pathology Information Extraction — System Architecture (v1–v3)

This document describes the architecture, data contracts, LangGraph state machines (`v1`, `v2`, `v3`), deterministic verification/review rules, chunking, safety controls, local LLMOps tracing, and Streamlit UI.

---

## 1. System Overview & Module Layout

```text
pathology_ie/
├── ANNOTATION_GUIDE.md         # Clinical extraction rules + adopted edge-case rules
├── ARCHITECTURE.md             # This architecture specification
├── app.py                      # Streamlit UI (v1/v2/v3 extraction, highlights, Trace Explorer)
├── configs/
│   ├── config.yaml             # v1 config (num_ctx=4096) — strict Pydantic validation (extra="forbid")
│   ├── config_8k.yaml          # v1 8K override config for longer reports
│   ├── config_v2.yaml          # v2 config (snap_threshold, boilerplate_patterns, num_ctx=8192)
│   └── config_v3.yaml          # v3 config (adaptive num_ctx tiers, num_predict caps, batching, guards)
├── data/
│   ├── synthetic_samples/      # 5 synthetic pathology reports (TXT & JSON) for smoke testing
│   └── benchmark/              # 100 validated synthetic reports (40 dev / 60 test)
├── src/pathology_ie/
│   ├── config.py               # Strict YAML config loader (AppConfig incl. V2Config/V3Config) + no-cloud guardrails
│   ├── logging_utils.py        # Structured JSON logger
│   ├── ingestion.py            # TXT/JSON ingestion, size/null-byte limits, lossless raw offset map
│   ├── schema.py               # Pydantic v2 shallow 12-field schema, coercions, per-field "none", cm->mm
│   ├── prompts.py              # Shared annotation-guided extraction & isolated repair prompts (XML-wrapped)
│   ├── safety.py               # Indirect prompt-injection / hidden Unicode scanner, XML wrapper, PII redactor
│   ├── tracing.py              # Stdlib-only nested span recorder + SQLite trace & feedback store (WAL + FK)
│   ├── ollama_client.py        # Local Ollama client (think=False top-level, num_ctx guard, OutputTruncatedError)
│   ├── verification.py         # Exact (word-boundary, last-match) vs fuzzy (>=90), topic/polarity/unit/grade/stage checks
│   ├── review.py               # Cross-field rules, missed-finding keyword scanner, section parser (incl. Corrigendum/Supplemental)
│   ├── chunking.py             # Word-aware section chunking (verbatim text) + atomic LN precedence merge
│   ├── eval_metrics.py         # Evaluation metrics, compact TNM normalization, bootstrap CIs, repair impact
│   ├── agent.py                # v1 4-node LangGraph StateGraph (extract -> validate -> review -> repair)
│   ├── pipeline.py             # 4-configuration orchestrator (baseline, structured, validated, agentic)
│   ├── v2/                     # Isolated v2: snap-to-exact-span (>=94), R/L/V/Pn polarity, boilerplate filter, 3-tier routing
│   └── v3/                     # Isolated v3: adaptive num_ctx + num_predict, compact prompts, grade canon, evidence grounder, batched repair
├── scripts/                    # Smoke, v1/v2/v3 eval, k-fold statistical benchmark, HANCOCK zero-shot, plotters
└── tests/                      # CPU-only pytest suite (no Ollama required)
```

### Design Principles
- **Local-only deterministic runtime**: Strictly sequential execution (1 model, 1 document at a time) for Apple Silicon M1 16 GB unified memory. Pins `temperature=0.0`, fixed `seed`, `num_ctx=4096`, and top-level `think=False` (never inside `options={}`) for thinking-capable models. Uses Ollama `/api/generate` (`system=`, `prompt=`, top-level `think=False`, `format=Schema.model_json_schema()`) because live testing on Ollama `0.30.7` confirmed `/api/generate` reliably enforces GBNF JSON Schema alongside `think=False` on `qwen3.5`, whereas `/api/chat` drops the grammar sampler.
- **No silent failures**: Exceeding `num_ctx` (prompt + expected output) raises `ContextLengthExceededError` loudly rather than truncating. `:cloud` tags and non-local hosts raise errors at config/runtime load.
- **Fair ablation isolation**: Configurations 2 (`structured`), 3 (`validated`), and 4 (`agentic`) share the **exact same initial extraction output**, guaranteeing that downstream differences come solely from Validation, Review, and Targeted Repair.
- **Reused domain assets (read-only from `pathology_text`)**: Field cue lexicons (`cue_trim.py`), negation/status vocabularies (`normalize.py`), evidence polarity/ratio checks (`verifier.py`), and section authority headers (`extract_v2.py`). Zero patient data copied.

---

## 2. Document Ingestion & Character-Offset Mapping

`ingestion.py` accepts `.txt` and `.json` files (single objects or lists of report dicts) and assigns a unique `doc_id`.

### Normalization & Bidirectional Offset Invariant
`normalize_with_offsets(raw_text)` performs:
1. Line ending normalization (`\r\n` and `\r` → `\n`).
2. Unicode space / tab normalization (`\t`, `\u00a0`, `\u2007`, `\u202f` → `' '`).
3. Horizontal whitespace run collapsing (`"   "` → `" "`).
4. Stripping leading/trailing spaces on each line and collapsing 3+ consecutive newlines to `\n\n`.
5. Trimming leading/trailing document whitespace.

For every character index `i` in `normalized_text`, `norm_to_raw[i] = (raw_start, raw_end)` stores the exact half-open slice in `raw_text` that produced `normalized_text[i]`. Given any evidence span `[norm_start, norm_end)` on `normalized_text`:

```python
raw_start = doc.norm_to_raw[norm_start][0]
raw_end   = doc.norm_to_raw[norm_end - 1][1]
```

`doc.raw_text[raw_start:raw_end]` recovers the exact raw text span for Slice 3 UI highlighting with zero offset drift.

---

## 3. Shallow Pydantic v2 Schema & Post-Processing

Every field is shallow: `{value, evidence}` (`tumor_size` adds `unit: "mm" | "cm"`). Constrained decoding passes `format=PathologyExtraction.model_json_schema()` directly to Ollama.

| Field | Pydantic Field Class | Type / Allowed Values | `"none"` Coercion |
| :--- | :--- | :--- | :--- |
| `tumor_type` | `StringField` | `str \| None` | `None` |
| `tumor_site` | `StringField` | `str \| None` | `None` |
| `tumor_size` | `TumorSizeField` | `value: float \| None`, `unit: "mm" \| "cm" \| None` | `None` |
| `histologic_grade` | `GradeField` | `G1`–`G4`, `GX`, `grade_group_1`–`grade_group_5`, `low`, `high`, `indeterminate` | `None` |
| `histologic_subtype` | `StringField` | `str \| None` | `None` |
| `margin_status` | `MarginField` | `negative`, `positive`, `close`, `indeterminate` | `"negative"` |
| `lymph_node_status` | `LymphNodeStatusField` | `negative`, `positive`, `indeterminate` | `"negative"` |
| `positive_lymph_nodes` | `PositiveNodesField` | `int (>= 0) \| None` | `0` |
| `examined_lymph_nodes` | `ExaminedNodesField` | `int (>= 0) \| None` | `None` |
| `lymphovascular_invasion` | `InvasionField` | `present`, `absent`, `indeterminate` | `"absent"` |
| `perineural_invasion` | `InvasionField` | `present`, `absent`, `indeterminate` | `"absent"` |
| `pathologic_stage` | `StringField` | `str \| None` (explicit only) | `None` |

### Schema Invariants
- Placeholder missing tokens (`""`, `"N/A"`, `"not reported"`, `"not stated"`, `"not mentioned"`, `"unknown"`, `"null"`) coerce to `None` before enum/type validation.
- If `value is None`, `evidence` (and `unit` for `tumor_size`) is strictly enforced to `None`.
- **Unit post-processing**: `tumor_size` stays in its reported `mm` or `cm` unit through LLM extraction and evidence verification, then post-processing converts `cm` to `mm` (`value_mm = round(value * 10.0, 4)`) while retaining `raw_value` and `raw_unit` in the field record.

---

## 4. Deterministic Rules (Validation & Review)

### Node B — Validation (`verification.py` + `schema.py`)
1. **Structural & Type Validation**: Validates all 12 fields against Pydantic types, non-negativity (`>= 0` for counts, `> 0` for size), required `unit` when `tumor_size.value` is present, and `value is None => evidence is None`.
2. **Evidence Span Matching**:
   - **Exact (`verified`)**: Case-insensitive exact substring match of normalized `evidence` inside `doc.normalized_text`, returning exact `norm_span` and mapped `raw_span`.
   - **Fuzzy (`fuzzy`, NOT verified)**: No exact match, but `rapidfuzz.fuzz.partial_ratio_alignment` score `>= 90.0`. Flagged for repair.
   - **Unmatched (`unmatched`, NOT verified)**: Score `< 90.0` or empty/too-short evidence. Flagged for repair.
3. **Value-Evidence Support Consistency**:
   - **Numbers & Units (`tumor_size`)**: Parses `A x B [x C] (cm|mm)` and scalar `N (cm|mm)` from evidence; verifies unit and value agreement (e.g., `2.5 cm` rejects `2.5 mm`; `3.2 x 2.1 cm` requires largest dimension `3.2 cm` unless a separate scalar exists).
   - **Lymph Node Counts**: Parses digits, word counts (`zero`–`thirty`), and `A/B` or `A of B` ratios with positional enforcement (`positive == A`, `examined == B`).
   - **Negation / Polarity**: Enforces negation alignment on `margin_status`, `lymph_node_status`, `lymphovascular_invasion`, and `perineural_invasion` (distinguishing `"involved"` vs. `"uninvolved"`, `"identified"` vs. `"not identified"`, and requiring explicit `"close"` for `margin_status == "close"`).
   - **Grade & Stage Consistency**: Checks Nottingham `1–3` ↔ `G1–G3`, Gleason scores ↔ `grade_group_1–5`, verbal differentiation consistency, and explicit pathologic stage tokens (`pT`/`pN`/`Stage ...`, rejecting purely clinical `cT`/`cN`).

### Node C — Review (`review.py`, Pure Python, No LLM)
1. **Cross-Field Lymph Node Rules** (failures flag the coupled lymph-node group together):
   - `positive_lymph_nodes <= examined_lymph_nodes` (when both non-null).
   - `positive_lymph_nodes > 0` requires `lymph_node_status == "positive"`.
   - `positive_lymph_nodes == 0` with `examined_lymph_nodes > 0` requires `lymph_node_status == "negative"`.
   - `lymph_node_status == "positive"` cannot coexist with `positive_lymph_nodes == 0`.
2. **Missed-Finding Keyword Check**:
   - For each `null` field (not yet confirmed `null` or `unresolved`), scans `doc.normalized_text` with the field's configured regexes in `config.yaml:field_keywords`. Matches trigger a `missed_finding` flag.

---

## 5. LangGraph State Machine (`agent.py`)

```mermaid
flowchart TD
    START((START)) --> A["Node A: extract (LLM or pre-computed Config 2)"]
    A --> B["Node B: validate (Python: schema + evidence + consistency)"]
    B --> C["Node C: review (Python: cross-field + missed-finding keywords + resolution)"]
    C -->|"pending_repair_fields non-empty (attempts < 2)"| D["Node D: repair (Targeted LLM: isolated field/group)"]
    D --> B
    C -->|"no pending repairs (all resolved, confirmed null, or unresolved)"| END((END))
```

### `AgentState` Schema
- `document`: `IngestedDocument` (raw text, normalized text, offset map)
- `initial_extraction`: optional pre-computed `ExtractionAttemptPayload` injected from Configuration 2
- `current_fields`: `dict[str, dict[str, Any]]` (current raw/coerced `{value, unit?, evidence}` per field)
- `validation_results`: `dict[str, FieldValidationState]` (match status, spans, score, issues)
- `review_flags`: `dict[str, list[RuleIssue]]` (cross-field + missed-finding flags)
- `repair_attempts`: `dict[str, int]` (0, 1, or 2 per field)
- `confirmed_null_fields`: `list[str]` (fields explicitly confirmed `null` after repair review)
- `unresolved_fields`: `list[str]` (fields still failing after 2 attempts → forced to `value=None, evidence=None`)
- `pending_repair_units`: `list[RepairUnit]` (grouped single fields or coupled lymph-node group)
- `repair_trace`: `list[RepairTraceEntry]` (full audit history of attempts, prompts strategy, passages, failed rules, outputs)

### Differentiated Repair Routing (Node D)
- **Trigger**: Conditional edge only when `pending_repair_units` is non-empty and `repair_attempts[field] < 2`.
- **No faulty value / no full JSON**: Repair prompts receive ONLY the text, an isolated question about the flagged field(s), and the exact rule description(s) that failed.
- **Coupled repair**: Any lymph-node cross-field failure repairs `[lymph_node_status, positive_lymph_nodes, examined_lymph_nodes]` together in a single constrained schema call.
- **Attempt 1 vs. Attempt 2**:
  - **Attempt 1 (`strategy="full_report"`)**: Full normalized report + isolated field question + exact failed rule(s).
  - **Attempt 2 (`strategy="keyword_passages"`)**: **Only** the section-labeled passages matching the field's configured keywords (falling back to high-authority sections if no keyword matched), giving the model focused context.
- **Valid `null` vs. `unresolved`**:
  - If a field flagged only for `missed_finding` returns `null` on Attempt 2 (and has no cross-field violation), `null` is accepted as a valid confirmed answer (`confirmed_null`).
  - If a field still fails a validation or cross-field rule after Attempt 2, its `value` (and `evidence`/`unit`) is set to `None`, it is marked `unresolved`, and its full history remains in `repair_trace`.

---

## 6. Four Configurations & Slice 2/3 Extension Points

| Config | Initial Pass | Validation + Review | Repair Loop | Output Contract |
| :--- | :--- | :---: | :---: | :--- |
| `1. baseline` | Free-form LLM + JSON parser | — | — | `PipelineResult` (parse status + extracted fields) |
| `2. structured` | Constrained JSON Schema LLM | — | — | `PipelineResult` (produces shared `initial_extraction`) |
| `3. validated` | Reuses Config 2 `initial_extraction` | Yes (flags only) | No | `PipelineResult` (with `validation_results` & `review_flags`) |
| `4. agentic` | Reuses Config 2 `initial_extraction` | Yes | Yes (<=2 attempts) | `PipelineResult` (with `repair_trace`, `unresolved_fields`, verified spans) |

### Hooks for Slices 2 and 3
- **Slice 2 (Evaluation & Benchmarking)**: Consume `PipelineResult.model_dump(mode="json")`, which includes `runtime_metadata` (`ollama_version`, `model_tag`, `model_digest`, `seed`, `temperature`, `num_ctx`, `think_disabled`), `initial_extraction_id` (proving Configs 2/3/4 identity), per-field `verified`/`fuzzy`/`unmatched`/`unresolved` statuses, `repair_trace`, and token/latency telemetry.
- **Slice 3 (UI / Review App)**: Every verified field includes `raw_span: [raw_start, raw_end]` mapping directly into `doc.raw_text` for inline highlighting, alongside structured `issues`, `unresolved` badges, and expandable `repair_trace` timelines.

---

## 7. v2 / v3 Extensions, Chunking, Safety & Local LLMOps

- **v2 (`src/pathology_ie/v2/`, `configs/config_v2.yaml`)**: Adds auditable deterministic snap-to-exact-span (`rapidfuzz >= snap_threshold`), universal AJCC/UICC `R/L/V/Pn` polarity checks, boilerplate-only missed-finding suppression, input safety scan escalation, and 3-tier routing (`auto_accept` / `needs_review` / `unresolved_abstain`).
- **v3 (`src/pathology_ie/v3/`, `configs/config_v3.yaml`)**: Adds adaptive `num_ctx` routing (`4096 → 8192 → section chunking`), explicit `num_predict` caps (raising `OutputTruncatedError` loudly if hit), compact prompts with micro field-specific repair rules, close-margin contradiction guard, `pN0/pN1-3` polarity, compact TNM stage matching, grade canonicalization, addendum-safe missing-evidence grounding, 4 missed-finding suppression guards, fast-first batched Attempt 1 repair (`keyword_passages_with_addenda`) with isolated Attempt 2 (`full_report_isolated`), and native nested span tracing.
- **Chunking (`src/pathology_ie/chunking.py`)**: Word-aware section chunking preserves verbatim report text (no synthetic `[SECTION]` prefixes), re-verifies candidates against the full original document using the caller's validator (`v1`/`v2`/`v3`), merges coupled lymph-node fields atomically from a single winning chunk, and tracks `unresolved_fields` across chunks.
- **Safety (`src/pathology_ie/safety.py`)**: Scans for indirect prompt injections and hidden zero-width/BiDi Unicode (escalating `doc_tier` from `auto_accept` to `needs_review` in v2/v3), wraps report text in `<untrusted_pathology_report>` tags with breakout escaping across v1/v2/v3 prompts, and conservatively redacts PII-like tokens in trace errors, summaries, and feedback notes.
- **Local LLMOps Tracing (`src/pathology_ie/tracing.py`, `app.py`)**: Records nested `pipeline → node → llm` spans with SHA-256 `prompt_hash`, timings, and token counts in local SQLite (`outputs/traces.db`, WAL mode, foreign keys enabled). `app.py` lets reviewers inspect any persisted trace waterfall and log local `accept`/`edit`/`flag` feedback.

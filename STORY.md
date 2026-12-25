# The Story of Local Agentic Pathology Information Extraction

*Written for readers who understand basic LLMs (prompts, tokens, temperature) — explaining **what** we built, **what broke**, and **why** every architectural turn happened on a single 16 GB Apple Silicon M1 laptop.*

> **Disclaimer:** This project uses **synthetic pathology reports only** for engineering and research evaluation. It has **no clinical validity** and contains **zero patient data**.

---

## Prologue — Why One Prompt Isn't Enough

If you only know basic LLMs, the obvious first idea is simple:

> *"Paste a pathology report into an LLM, ask for JSON with 12 fields, and you're done."*

In practice, that breaks almost immediately on real-style pathology text:

- **Silence looks like a negative finding.** A report that never mentions lymphovascular invasion (`LVI`) is **`null`** (*not reported*), **not** `absent`. Mixing those two up is a serious clinical error.
- **Plausible-sounding quotes can be slightly wrong or invented.** Saying *"margins negative"* when the report actually says *"posterior margin is close (0.7 mm) but uninvolved"* looks confident and reads nicely—while violating the annotation rule.
- **Later text overrides earlier text.** An *Addendum* at the bottom of a report changes the diagnosis or stage written at the top.
- **LLMs struggle to audit themselves in a single prompt.** Asking *"are you sure?"* inside the same context window makes a small model agree with its own mistake.

So the goal became clear: build a **100% local, zero-cost, reproducible system** on an Apple M1 (16 GB unified memory) where a small LLM only does narrow reading—and **deterministic Python** owns the schema, proof-checking, routing, safety, and memory.

---

## Act I — Hidden Runtime Traps & Building the Core Engine (`v1`)

Before tuning a single prompt, we locked down the hardware and runtime rules:
- **Local only:** Reject `:cloud` tags and any host other than `127.0.0.1`.
- **Deterministic settings:** Pin `temperature: 0.0`, `seed: 42`, and `num_ctx: 4096`.
- **Fail loudly, never truncate silently:** If a prompt + expected output exceeds `num_ctx`, raise `ContextLengthExceededError` rather than quietly chopping off the *Addendum* at the bottom.
- **Explicit memory lifecycle:** Keep one model loaded across a batch, and unload it (`keep_alive=0`) before switching models so a 16 GB M1 never swaps to death.

### The Silent Ollama Bug We Caught
Early tests on Ollama `0.30.7` turned up a subtle trap: when we turned off reasoning mode with `think=False` (a *top-level* API parameter—putting it inside `options={}` is silently ignored!), `/api/chat` **quietly dropped the JSON Schema grammar sampler** on `qwen3.5`. Switching to `/api/generate` with explicit `system=`, `prompt=`, top-level `think=False`, and `format=Schema.model_json_schema()` fixed both at once—and marking all 12 field keys + subkeys `required` stopped the grammar from skipping `evidence`.

### Turning One Prompt Into a 4-Node LangGraph Assembly Line
Instead of trusting one big answer, we used **LangGraph** as a typed state machine:

1. **Node A — Extract (LLM):** Read the report and output `{value, evidence}` for all 12 fields using Pydantic v2 + GBNF grammar.
2. **Node B — Validate (Python):** Check types, enums, case-insensitive exact substring matches against the normalized text (mapped back to exact `raw_text` character offsets), `rapidfuzz` fuzzy detection (`>=90` flagged, not trusted), number/unit agreement, polarity/negation consistency, and grade/stage rules.
3. **Node C — Review (Python, zero LLM):** Check cross-field lymph-node math (`positive <= examined`, `positive > 0 => status == positive`, `0/N => status == negative`) and run a **missed-finding keyword check** (if a field is `null` but keywords like `LVI`, `PNI`, `margin`, or `pT` appear in the report, flag it).
4. **Node D — Targeted Repair (LLM, max 2 attempts):**
   - **De-anchored by design:** We **never** show the LLM its faulty value or the full 12-field JSON. If you say *"you wrote `negative`, is that wrong?"*, small models rationalize their mistake. Instead, we ask an isolated question about *only* the flagged field(s) plus the exact rule that failed.
   - **Two different attempts:** Attempt 1 and Attempt 2 must use different context strategies so the model doesn't repeat the same mistake.
   - **Safe abstention:** If a field still fails after 2 attempts, set `value: null`, mark it `unresolved`, and keep the full trace.

---

## Act II — Scaling Models & Hitting the Real World (Slice 2 & HANCOCK)

To measure whether the agentic loop *actually* helped, we built **100 ground-truth-first synthetic reports** (40 `dev`, 60 `test`) across 4 styles (`synoptic`, `narrative`, `incomplete`, `adversarial`) and **6 vendor formats**—writing the ground-truth JSON *first*, then generating varied reports to match.

We ran **4 strictly controlled configurations** where `Validated` and `Agentic` reused the **exact same initial pass** as `Structured`:
- `gemma3:1b` (0.81 GB) couldn't keep up with strict verbatim quote copying: **102 unresolved fields** in Agentic mode (`0.458` acc vs `0.507` Structured).
- `qwen3.5:2b` (2.68 GB) improved (`0.653 → 0.681`), cutting unsupported claims from `40.8% → 1.4%`.
- **`qwen3.5:4b` (3.32 GB) was the M1 sweet spot:** Agentic jumped from `0.854 → 0.896` accuracy and **`0.784 → 0.912` Macro-F1**, with **`100%` evidence coverage** and only **`1.98%` unsupported claims**—**beating single-pass `qwen3.5:9b` Structured (`0.882` acc, `0.833` Macro-F1)** at half the footprint!

Then we ran our **zero-shot, read-only test on HANCOCK** (real German hospital surgical notes, aggregate metrics only, zero text copied). Immediately, our `num_ctx: 4096` guard caught a real-world problem loudly: **half of the longer surgical notes didn't fit in 4K** (`6/12` fit), proving why silent truncation would have been disastrous.

---

## Act III — The Error & Compute Audit That Built `v2` and `v3`

### First Attempt: `v2` (Good Accuracy Fixes, Hidden Compute Cost)
In `v2`, we added:
- **Snap-to-exact-span** (`rapidfuzz >= 94`, re-verified on every rule) to rescue harmless punctuation drift,
- **Boilerplate suppression** (ignore keywords inside *"excision recommended"* or *"electronically signed"* sentences),
- Universal AJCC/UICC shorthand (`R0/R1/R2/RX`, `L0/L1`, `V0/V1`, `Pn0/Pn1`),
- **3-tier human-in-the-loop routing** (`auto_accept`, `needs_review`, `unresolved_abstain`),
- And globally bumped **`num_ctx: 8192`**.

Result: HANCOCK fit jumped from `6/12 → 12/12` (`100%`), and synthetic LLM calls dropped `26%`. **Surprise:** wall-clock latency got *worse* on short synthetic reports (`66.6s → 111.8s` in the `k=5` run)! Why? Because allocating an **8K KV cache on Apple M1 Metal slows down every single call**, even for a 1-page report.

### Deep Dive → Building `v3` (Fixing Both Accuracy *and* Compute)
When we audited every remaining error and token on `qwen3.5:4b`, five root causes jumped straight out:
1. **Prompt bloat on every repair call:** `v1`/`v2` re-sent the entire ~450-token annotation rulebook even when repairing *one* field. On `4b`, average prompt tokens jumped `1,204 → 4,986` per doc!
2. **Subtype regressions:** **100%** of regressions on both `4b` and `9b` came from broad words like `"clear cell"` or `"endometrioid"` sitting in `histologic_subtype` keywords—flagging a false missed finding even when `"clear cell renal cell carcinoma"` was already in `tumor_type`.
3. **Wasted `pNX` and clinical-stage calls:** Node C kept nagging the LLM about lymph nodes when the report explicitly said *"no lymph nodes submitted"*, or about `pathologic_stage` when only clinical `cT2` appeared.
4. **Preventable formatting mismatches:** `"high-grade"` was extracted as `"G3"` (rejected!), `tumor_site` dropped subsites (`"left kidney"` instead of `"left kidney, upper pole"`), `"close but uninvolved"` was labeled `"negative"`, and `pT1aN0` failed against `"pT1a pN0"`.
5. **Sequential 1-field-per-call repair:** If 4 fields needed checking, Node D sent the full report 4 separate times.

**`v3` solved all five cleanly—without overfitting to any single report:**
- **Adaptive `num_ctx` (`4096 → 8192 → section chunking`) + `num_predict` caps** — fast 4K Metal KV cache for short docs, 8K only when needed, chunking beyond 8K.
- **Compact extraction prompt + micro field-specific repair rules.**
- **Deterministic saves (0 LLM calls):** grade canonicalization (`"high-grade" → "high"`), `pN0/pN1-3` nodal polarity, compact TNM token check, close-margin contradiction guard, and missing-evidence grounding from coupled sibling spans.
- **4 high-precision missed-finding guards** (boilerplate + subtype-in-`tumor_type` + unassessed nodes + unreported/clinical-only stage).
- **Fast-first batched repair:** Attempt 1 uses **batched keyword-filtered passages + addenda** (max 3 fields/call, tiny prompt, single-pass `null` confirmation); Attempt 2 escalates to **isolated full-report** *only* for hard errors still failing.

### The `k=5` Statistical Verdict (`qwen3.5:4b`)
We ran `v1`, `v2`, and `v3` head-to-head across `k=5` disjoint stratified folds:
- **Synthetic Test (`n=20`, 240 fields/method):**
  - Accuracy climbed to **`94.17% ± 2.72%`** (lowest variance!), **Macro-F1 jumped `0.9229 → 0.9584`**, unsupported claims fell **`1.69% → 0.58%` (`−66%`)** with **`100%` evidence coverage**.
  - Prompt tokens dropped **`−58.84%` vs `v1` (`p = 0.000334`)** and **`−44.11%` vs `v2` (`p = 0.00507`)**. LLM calls dropped **`−38.10%` vs `v1` (`p = 0.0205`)**.
  - Wall-clock latency beat `v2` by **`−20.39%` (`p = 0.0296`)**. *(Fairness note: `v1` ran first on a cool M1 and `v3` ran 1.5 hours later, so thermal throttling affected raw wall-clock comparisons against `v1`—making hardware-invariant token/call counts the cleanest speedup metric.)*
- **Zero-Shot HANCOCK (`n=15`, 105 fields/method, aggregate-only):**
  - **`15/15` docs fit (`100%`)**, accuracy jumped **`7.62% → 11.43% → 17.14%` (`2.25×` `v1`)**, **McNemar exact `p = 0.00195` (`10 gains, 0 regressions`)**, while cutting prompt tokens **`−35.69%` vs `v2` (`p = 0.00537`)**.

---

## Act IV — Surprising Convergence with Fine-Tuned SLMs (`pathology_text`)

Before comparing numbers, notice how the two projects are **architecturally different bets** on the same 16 GB M1:

- **`pathology_text` (Model-Centric Research):** MLX `1B–3B` SLMs, LoRA SFT, DPO, 4-call EW-SC Test-Time Scaling (voting), and ultra-fast `rules_v2` regex (`0.01s/doc` CPU) on noisy OCR'd **TCGA-242** PDFs. Built for low RAM (`~1.6–1.8 GB`) and fast fixed-template / single-field triage.
- **`pathology_ie` v3 (Systems-Centric Agentic Engineering):** Zero-training Ollama `qwen3.5:4b` wrapped in GBNF JSON Schema (`100%` valid JSON), a 12-field schema with cross-field lymph-node invariants, lossless `norm_to_raw` UI highlighting, de-anchored LangGraph repair + safe abstention, two-tab Streamlit UI, SQLite WAL LLMOps tracing, and IBM-aligned safety controls. *(Reused domain lexicon/polarity/header concepts from `pathology_text` read-only — **zero patient data copied**.)*

Comparing our zero-shot agentic `4B` engine (`pathology_ie` v3) against **`pathology_text`** shows **how accuracy, grounding, generalization, and speed actually compare**:

> **Apples-to-oranges caveat:** Only **HANCOCK** is shared across both projects. `pathology_ie` was scored on clean/adversarial **synthetic reports** (`n=20`), whereas `pathology_text` was scored on messy, OCR'd real-world **TCGA-242** reports (`n=119` final, `n=20` dev pilot). Compare *structural reliability* and *HANCOCK* directly, and keep raw synthetic vs. TCGA-242 accuracy separate.

| System | Accuracy / F1 (in-domain) | Strict JSON | Evidence Grounding | Unsupp. Rate ↓ | HANCOCK Cross-Hospital | Speed / RAM / Training |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **`pathology_text` Base SLMs** (`1B–3B`) | `0.00–0.539` Macro-F1 *(TCGA pilot)* | `0%–20%` | `0%–71.1%` | `28%–72%` | `75.9%` when grade stated (`9.9%` table) | `9–48s/doc`, `~1.6 GB`, `0` train |
| **`pathology_text` LoRA SFT** (`1B–1.5B`) | `0.426` Verif. F1 / `0.487` vote5 *(TCGA; DPO collapsed `0.686→0.101`)* | `89.9%–100%` (Gemma) / `45%` (Qwen) | `47.5%–64.3%` (`93.5%` vote5) | `43.8%` greedy → `7.7%` vote5 | Multitask: `10.1%–20.3%` stated; `gemma_choice`: **`100%`** (`13.1%` table) | `15–30 tok/s`, `~1.8 GB`, hours of LoRA |
| **`pathology_text` TTS** (`Qwen-1.5B S8`) | `0.600` acc / `0.443` Macro-F1 *(TCGA pilot)* | **`100%`** | `93.2%` | `3.4%` | Not run | `~25 tok/s`, `1.58 GB`, `0` train |
| **`pathology_text` Rules v2 / Hybrid** | `0.643` Verif. F1 *(TCGA)* | **`100%`** | `96.4%` | `13.0%–14.8%` | v1 regex: **`1.3%`** (`0.2%` table); v2: `82.3%` | **`0.01s/doc` CPU**, `0` train |
| **`pathology_ie` v3** (`Qwen3.5-4B` Agentic) | **`0.9417` acc / `0.9584` Macro-F1** *(Synthetic)* | **`100%`** (GBNF) | **`100.0%`** | **`0.58%`** | **`17.14%`** across 7 fields (`100%` fit, `100%` verified) | `~89s/doc`, `3.3 GB`, **`0` train** |

### 4 Plain-English Reasons the Numbers Differ
1. **Different report difficulty (don't compare raw accuracy blindly):** Synthetic reports are cleaner than scanned OCR'd `TCGA-242` PDFs—so `94.17%` vs. `0.426–0.643` reflects *both* architecture and text noise. The true shared cross-hospital test is **HANCOCK**, where zero-shot `v3` (`17.14%` across 7 fields, `100%` doc fit) beat collapsed TCGA v1 regex (`1.3%`), multitask SFT (`10.1%–20.3%` stated), and even exceeded the `13.1%` grade-only table recovery of specialized `gemma_choice`.
2. **Reliability & hallucinations:** Without guardrails, `1B–3B` base SLMs broke strict JSON `80%–100%` of the time and had `28%–72%` unsupported claims. Combining **GBNF JSON grammar + deterministic Python quote checks + de-anchored repair** drives `pathology_ie` v3 to **`100%` valid JSON, `100%` verified evidence, and `0.58%` unsupported claims** with zero training.
3. **Generalization vs. template lock-in:** Both projects independently proved the same law: **zero-shot + deterministic verification / test-time compute beats `1B–1.5B` LoRA SFT**. Fine-tuning small models on TCGA silver labels caused prompt-template lock-in (even changing prompt wording dropped Qwen SFT from `0.485 → 0.380`), over-abstention on unseen hospitals, and outright DPO collapse (`0.686 → 0.101`).
4. **Speed & RAM vs. zero training:** Use `pathology_text` `1B–1.5B` MLX (`9–15s/doc`, `1.6–1.8 GB`) or `rules_v2` (`0.01s/doc` CPU) when you need ultra-fast, fixed-template, or single-field triage. Use `pathology_ie` v3 (`4B`, `3.3 GB`, `~89s/doc`, `0` training) when you need **multi-field accuracy, exact evidence proofs, and zero retraining across changing hospital formats**.

*(Why `17.14%` on HANCOCK is near the text ceiling: only **`79/604` (`13.1%`)** HANCOCK surgical notes actually state histologic grade in text, **`0/595` (`0%`)** state the pathology node count, and **`1/612` (`0.16%`)** state tumor depth in a depth sentence.)*

---

## Act V — Making It Observable, Safe & Publishable

A strong research script still isn't a finished engineering system until you can **see inside it**, **trust its boundaries**, and **share it cleanly**:

1. **100%-Local LLMOps Tracing (`tracing.py` + `app.py`):**
   - Instead of sending sensitive text to cloud LangSmith, we built a stdlib-only nested span recorder (`pipeline → node → llm`) with 12-char SHA-256 `prompt_hash`, token counts, millisecond timings, and an append-only SQLite store (`outputs/traces.db`).
   - Upgraded the Streamlit UI to **two tabs** covering **all workflows** (`v1`, `v2`, `v3`, `Validated`, `Structured`, `Baseline`): live offset-highlighted spans + repair trace in Tab 1, and a live span waterfall + KPIs + human-in-the-loop feedback (`accept` / `edit` / `flag`) in Tab 2.
2. **Right-Sized AI Agent Safety (IBM *Guide to Architect Secure AI Agents*):**
   - We implemented the **4 obvious, high-ROI defenses** that actually fit a local, tool-less app:
     1. Indirect prompt-injection & hidden-Unicode smuggling scanner (`safety.py`), automatically escalating high-severity hits from `auto_accept → needs_review`.
     2. Strict `<untrusted_pathology_report>...</untrusted_pathology_report>` XML delimiter separation with breakout escaping in `v3` prompts.
     3. Ingestion resource limits (`5 MB`, `150K` chars, `200` JSON docs, reject `\x00` null bytes).
     4. Conservative PII/PHI-like redaction (`SSN`, `email`, `phone`, labeled `MRN:`/`DOB:`) in trace error spans and feedback notes—without corrupting clinical values like `2.4 cm`, `pT2 pN0`, or `0/14`.
   - And we **deliberately skipped enterprise bloat** (IAM/OBO tokens, HashiCorp Vault, MCP gateways, tool sandboxing) because this agent has **zero** external tools or write APIs.
3. **GitHub Publication Readiness:**
   - Removed every hardcoded machine-specific home-directory path (optional `--hancock-dir` / `HANCOCK_DATA_DIR`).
   - Added MIT `LICENSE`, `CONTRIBUTING.md`, `pyproject.toml` (`v0.3.0` with `"wheel"` for editable installs), updated `.gitignore`, and GitHub Actions CI (`.github/workflows/ci.yml`) running CPU-only `pytest` (**`68/68` passing**), `py_compile`, and a hardcoded-path guard.

---

## Act VI — The Full-Repo Audit, Hardening & Live Rerun

Before calling the project finished, we read every file in `src/`, `scripts/`, `configs/`, `app.py`, and `tests/` line by line—and caught **10 real holes** hiding behind passing unit tests:

1. **Silently ignored YAML blocks (`config.py`):** `AppConfig` lacked `v2:` and `v3:` fields, so Pydantic quietly discarded them and callers fell back to hardcoded defaults. Fixed with `ConfigDict(extra="forbid")`, `V2Config`, `V3Config`, and `V3Options.from_config(cfg)`.
2. **Verifier blind spots (`verification.py`):** Bare `clear` let *"Clear cell renal cell carcinoma"* verify negative margins/LVI/nodes; polarity checks skipped field-topic relevance; `well/poorly differentiated` disagreed with `ANNOTATION_GUIDE.md`; and `.find()` matched the *first* occurrence (Frozen Section) instead of the *last* (Final Diagnosis / Addendum). Fixed with `clear\b(?!\s+cell\b)`, `_check_topic_relevance()`, and word-boundary last-match span selection.
3. **Dropped standalone Addenda & superseded grounding (`review.py`, `v3/`):** Standalone `ADDENDUM:` / `CORRIGENDUM:` headers were stripped into `p.section`, so `p.text` regexes missed their bodies—and the v3 grounder could falsely verify an old superseded Final Diagnosis value. Fixed by checking `p.section` and restricting grounding candidates strictly to Addendum passages when present.
4. **Chunking bugs (`chunking.py`, `v2/`, `v3/`):** A literal `and False` cleared `unresolved_fields`; synthetic `[SECTION]` prefixes broke exact quote matching; coupled lymph-node fields merged independently across chunks; and oversized lines split mid-word. Fixed with verbatim word-aware chunking, caller-matched `validator_fn`, atomic LN chunk selection, and full `unresolved_fields` propagation.
5. **Silent `num_predict` JSON truncation (`ollama_client.py`, `v3/client_v3.py`):** Added `OutputTruncatedError` so `num_predict` cutoffs fail loudly instead of feeding broken JSON downstream (it immediately caught an undersized `num_predict=8` warm-up ping in our eval scripts!).
6. **State-machine parity, safety & UI polish (`agent.py`, `v2/`, `v3/`, `safety.py`, `tracing.py`, `app.py`):** Shared `<untrusted_pathology_report>` XML delimiters across **v1/v2/v3**, added safety tier escalation to **v2**, checked cross-field LN rules before `single_pass_missed_finding`, enabled SQLite `WAL` mode + `PRAGMA foreign_keys = ON` + PII redaction on `summary["error"]`, HTML-escaped `tumor_size` values/units in `app.py`, enforced `MAX_FILE_BYTES` before writing uploads (keeping the real filename stem as `doc_id`), and wired `SQLiteTraceStore.get_trace()` into the Trace Explorer history dropdown.
7. **Fairer evaluation & packaging (`eval_metrics.py`, `eval_hancock.py`, `run_kfold_stat_benchmark.py`, `run_v3_eval.py`):** Unified compact TNM normalization (`pT1aN0` == `pT1a pN0`), stopped giving free `gt=None` credit on failed HANCOCK docs, added document-level `wilcoxon_doc_accuracy` alongside pooled McNemar, implemented `results/v1_v2_v3_comparison.csv`, and installed `pathology-ie 0.3.0` editable cleanly in `.venv`.

### Fresh Live Rerun After Hardening (`qwen3.5:4b`, Ollama `0.30.7`)
- **Tests & GT checks:** **`68/68` pytest passing**, `py_compile` clean, zero hardcoded local paths, and **`100/100` benchmark reports** passing `v1`, `v2`, and `v3` validators with `0` errors.
- **`v1` smoke test (`run_smoke.py`):** **`20/20` ok** across 5 reports × 4 configs, **`0` unresolved**, **`100%` verified evidence** in `agentic` mode (rescuing `syn_03_colon_addendum` from `0/12` verified in `validated` to `12/12` in `agentic`).
- **`v3` held-out test (`n=12`, 3/style):** **`93.06%` accuracy** (`[88.89%, 96.53%]`), **`0.9529` balanced acc / `0.9133` Macro-F1**, **`100%` evidence coverage**, **`0.0%` unsupported claims**, **`2.88%` false-null**, **`48.24 s/doc`** (`−35.2%` faster than `v1` `74.49s` and `−35.3%` faster than `v2` `74.53s`), **`2.50` calls/doc**, **`1,749.2` prompt tokens**, **`0` `OutputTruncatedError` hits**, and **`19` suppressed missed-finding flags**.

---

## Act VII — True Apples-to-Apples vs. `pathology_text` & the v4 Hybrid Cascade

Once `v3` was hardened, we asked the hardest scientific question: **how does `pathology_ie` perform against `pathology_text` when every confounder (dataset, split, field schema, canonicalizer, and Apple M1 thermal order) is eliminated?**

1. **True Apples-to-Apples on `TCGA-242 final` (`scripts/eval_tcga_comparison.py`, `n=12`, 9 shared fields, interleaved):**
   - Zero-shot `ie_v3_qwen3.5_4b` beat every MLX LoRA SFT model (`0.173–0.206` Verified F1) and even beat in-distribution `pt_rules_v2_tool` (`0.400` VF1) on **Verified F1 (`0.462`)** and **Known-Field Accuracy (`0.411` vs `0.384`)** with **`100%` evidence grounding**.
   - Even on the exact same `Gemma-3-1B` backbone, zero-shot `ie_v3_gemma3_1b` beat `pt_v3_seed42_vote5` on Verified F1 (`0.252` vs `0.186`), while `pt_rules_v2_tool` dominated raw speed (`0.01 s/doc`) and overall in-distribution accuracy (`0.537`).
   - **Critical bug uncovered by noisy OCR reports:** When a tight repair call (`num_predict=224/384`) truncated inside `Node D (Repair)`, the unhandled `OutputTruncatedError` aborted the entire document—throwing away 11 already-verified fields (`tcga3_4.txt` and `tcga4_30.txt`). Adding **Repair-Node Fault Isolation** (retry once at `2× num_predict`, else abstain on *only* that field) immediately lifted `parse_valid_rate` to **`12/12` (`100%`)**.
2. **Combining Both Worlds — The `v4` Hybrid Cascade (`src/pathology_ie/v4/`):**
   - Instead of treating fast deterministic rules (`pathology_text`) and zero-shot agentic LLMs (`pathology_ie`) as rivals, `v4` pairs a **`<10 ms` Stage-1 Deterministic Proposer** (`proposer_v4.py`, proposing unambiguous `grade`, `margins`, `LVI`, `PNI`, and multi-station `lymph_nodes`, strictly gated by `validate_all_fields_v3` + `check_cross_field_rules`) with a **Stage-2 Selective Subset-Schema LLM** (`agent_v4.py`) that extracts *only* the remaining unlocked fields.
   - **Full 10-System 1-to-1 Matrix Across All 3 Datasets (`scripts/run_full_1to1_matrix.py`):**
     - **TCGA-242 (`n=12`, 9 shared fields):** `v4_hybrid` improved *every* backbone to **`12/12` (`100%`) parse valid** and **`100%` grounding**: exact iso-backbone `ie_v4_hybrid_gemma3_1b` jumped `+12.0 pp` (`0.389 → 0.509` acc, `0.460` VF1 — beating every `pathology_text` 1B MLX LoRA SFT model!), `ie_v4_hybrid_qwen3.5_2b` tied `pt_rules_v2_tool` for **`#1` Overall Acc (`0.537`)** with **`#1` Verified F1 (`0.472`)**, and `ie_v4_hybrid_qwen3.5_4b` led **`#1` Known-Field Acc (`0.425`)**.
     - **HANCOCK (`n=16`: 8 stated + 8 silent, zero knowledge sharing):** `v4_hybrid` beat `v3` on **both accuracy (`+6.2–6.3 pp`) and latency (`-10%` to `-25%`)** on *every* backbone (`1B` `0.938`, `2B` `0.938`, `4B` **`1.000` Balanced Acc** matching fine-tuned `pt_gemma_choice` with zero training!).
     - **Held-out Synthetic (`n=12`, 12 fields):** `ie_v4_hybrid_qwen3.5_4b` matched hardened `v3`'s **`93.06%` accuracy** with **`0.0%` unsupported claims** while cutting latency **`-21.0%`** (`48.24s → 38.13 s/doc`, locking `4.33` fields/doc deterministically).
   - Total CPU-only unit test suite grew to **`79/79` passing** (adding `test_comparison.py` and `test_v4.py`), with all 5 HTML teaching guides validated and CI-clean.

---

## Epilogue — 5 Lessons for Anyone Building Local Agents

1. **Wrap the LLM in Python, not in more prompts.** Deterministic checks (`rapidfuzz`, schema grammar, cross-field math) beat asking a small model to double-check itself.
2. **De-anchor repairs.** Showing an LLM its own wrong answer makes it stubborn; ask an isolated question with only the rule that failed.
3. **Measure tokens *and* KV-cache cost, not just accuracy.** On Apple Silicon, a global `8K` context can double latency even when LLM calls drop.
4. **Right-size security to the actual blast radius.** Delimiters, injection flags, size caps, and log redaction cost <1 ms and protect real failure modes—skip IAM/Vault until you add real tools.
5. **Trace everything locally.** Knowing *which* node took time, *which* prompt hash ran, and *why* a field abstained turns black-box prompting into real engineering.

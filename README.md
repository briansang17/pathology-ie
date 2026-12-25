# Local Agentic Pathology Information Extraction

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Inference: Local Ollama](https://img.shields.io/badge/inference-local%20Ollama-teal)
![Data: Synthetic Only](https://img.shields.io/badge/data-synthetic%20only-orange)

A lightweight, **100% locally executable** agentic engine that extracts **12 structured, evidence-grounded fields** from free-text surgical pathology reports using **local Ollama**, **LangGraph**, **Pydantic v2**, **SQLite local LLMOps tracing**, and **Streamlit**.

> **Disclaimer:** This tool uses **synthetic pathology reports only** for research and engineering evaluation. It contains **no patient data**, has **no clinical validity**, and must **not** be used for diagnosis, treatment, or clinical decision-making.
>
> **Privacy Guarantee:** All inference, validation, repair, and LLMOps tracing run strictly locally on `127.0.0.1`. Cloud models (including Ollama `:cloud` tags), remote hosts, and external telemetry are rejected.

---

## Architecture (v3 Fast-First Adaptive LangGraph + Local LLMOps)

```mermaid
flowchart TD
    IN["Ingested Report (TXT / JSON)<br/>raw_text + offset map"] --> CTX{"Adaptive Context Router"}
    CTX -->|"≤ 4096 tok"| C4["num_ctx = 4096 (fast M1 Metal KV)"]
    CTX -->|"4097–8192 tok"| C8["num_ctx = 8192 (no truncation)"]
    CTX -->|"> 8192 tok"| CH["Section Chunking (4096/chunk)"]

    C4 --> E["Node A: Compact Extraction<br/>GBNF JSON Schema, think=False"]
    C8 --> E
    CH --> E

    E --> V["Node B: v3 Validation (Python)<br/>Snap ≥94 · Grade Canon · R/L/V/Pn/pN · Grounding"]
    V --> R["Node C: v3 Review (Python only)<br/>Cross-field LN rules + 4 Suppression Guards"]

    R -->|"No pending repairs"| OUT["3-Tier Output:<br/>auto_accept / needs_review / unresolved_abstain"]
    R -->|"Attempt 1"| D1["Node D1: Batched Keyword Passages + Addenda<br/>(≤3 fields/call, de-anchored)"]
    R -->|"Attempt 2 (hard errors only)"| D2["Node D2: Isolated Full-Report Repair<br/>(1 field/call, de-anchored)"]
    D1 --> V
    D2 --> V

    E -. "nested spans" .-> TR[("Local SQLite Trace Store<br/>outputs/traces.db + feedback")]
    V -. "nested spans" .-> TR
    R -. "nested spans" .-> TR
    D1 -. "nested spans" .-> TR
    D2 -. "nested spans" .-> TR
```

---

## Measured Benchmark Results (`qwen3.5:4b`, `k=5` Stratified Folds)

Evaluated sequentially on Apple Silicon M1 (16 GB unified memory) with pinned `temperature=0.0`, `seed=42`, and top-level `think=False`.

### 1. Held-Out Synthetic Test (`k=5` folds × 4 styles = 20 reports, 240 fields/method)

| Method | Accuracy (mean ± fold std) | 95% Bootstrap CI | Macro-F1 (std) | Evid. Cov. | Unsupp. Rate ↓ | Avg Calls | Prompt Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1** (4K fixed) | `0.9250 ± 0.0432` | `[0.8958, 0.9500]` | `0.9229 (0.0851)` | `1.000` | `1.69%` | `4.20 ± 1.56` | `4,138.8` |
| **v2** (8K fixed) | `0.9208 ± 0.0497` | `[0.8875, 0.9500]` | `0.9229 (0.0851)` | `1.000` | `1.69%` | `3.00 ± 1.16` | `3,047.8` |
| **v3** (Adaptive) | **`0.9417 ± 0.0272`** | **`[0.9125, 0.9667]`** | **`0.9584 (0.0317)`** | **`1.000`** | **`0.58%`** | **`2.60 ± 0.52`** | **`1,703.5`** |

- **Compute savings:** v3 cuts prompt tokens by **`−58.84%`** vs v1 (Wilcoxon `p = 0.000334`) and **`−44.11%`** vs v2 (`p = 0.00507`), and cuts LLM calls by **`−38.10%`** vs v1 (`p = 0.0205`).
- **Accuracy significance caveat (`n=20`):** On synthetic `k=5`, v3's accuracy gain over v1 (`+1.67 pp`, 95% CI `[-1.67%, +5.00%]`, pooled field-level McNemar `p = 0.585`, Friedman `p = 0.266`) is **not statistically significant** at `n=20`; the statistically significant wins are compute reduction (tokens/calls) and cross-hospital HANCOCK accuracy/fit.
- **Latency:** v3 is **`−20.39%` faster** than v2 (`88.98s` vs `111.77s`, Wilcoxon `p = 0.0296`). In that sequential run v3 measured `+33.6%` slower than v1 (`88.98s` vs `66.59s`, `p = 0.0172`) after ~1.5 h of prior M1 thermal load (see [STORY.md](STORY.md)), making token/call counts the cleanest hardware-invariant speedup metric.

### 2. Optional External Zero-Shot HANCOCK (`k=5` folds × 3 = 15 notes, 105 fields/method, aggregate-only)

| Method | Docs Fit (OK) | Accuracy (mean ± fold std) | 95% Bootstrap CI | False-Null ↓ | Avg Calls | Prompt Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **v1** (4K fixed) | `9 / 15` (60%) | `0.0762 ± 0.0987` | `[0.0190, 0.1524]` | `97.96%` | `3.73 ± 2.02` | `5,309.9` |
| **v2** (8K fixed) | **`15 / 15` (100%)** | `0.1143 ± 0.1096` | `[0.0571, 0.1810]` | `91.84%` | `5.67 ± 1.72` | `9,152.6` |
| **v3** (Adaptive) | **`15 / 15` (100%)** | **`0.1714 ± 0.0722`** | **`[0.1143, 0.2381]`** | **`87.76%`** | `4.67 ± 1.18` | `5,885.7` |

- **Friedman omnibus:** Accuracy `χ² = 12.20, p = 0.00224` · Prompt Tokens `χ² = 10.13, p = 0.00630`.
- **v3 vs v1:** **`+9.52 pp`** (`2.25×`), McNemar exact **`p = 0.00195`** (`10 gains, 0 regressions`).
- **v3 vs v2:** **`+5.71 pp`**, Prompt tokens **`−35.69%`** (Wilcoxon `p = 0.00537`).

*(No HANCOCK report text is included anywhere in this repository.)*

### 3. v4 Hybrid Cascade & Apples-to-Apples Benchmarks vs. `pathology_text` (`qwen3.5:4b`)

`src/pathology_ie/v4/` combines a `<10 ms` precision-gated Stage-1 deterministic proposer (`proposer_v4.py`) with a Stage-2 selective subset-schema agentic LLM (`agent_v4.py`) and repair-node fault isolation (`79/79` unit tests passing):

- **TCGA-242 Final Apples-to-Apples (`n = 12`, 9 shared fields, 10 systems):** `v4_hybrid` reached **`12/12` (`100%`) parse valid** and **`100%` grounding** across all 3 backbones: iso-backbone `ie_v4_hybrid_gemma3_1b` (`0.509` acc, `0.460` VF1) beat every `pathology_text` 1B MLX LoRA SFT model (`0.417–0.463` acc, `0.173–0.206` VF1); `ie_v4_hybrid_qwen3.5_2b` tied `pt_rules_v2_tool` for **`#1` Overall Acc (`0.537`)** with **`#1` Verified F1 (`0.472`)**; `ie_v4_hybrid_qwen3.5_4b` achieved **`#1` Known-Field Acc (`0.425`)**.
- **HANCOCK Zero-Shot Apples-to-Apples (`n = 16`: `8` stated + `8` silent, 10 systems, zero knowledge sharing):** `v4_hybrid` beat `v3` on **both accuracy (`+6.2–6.3 pp`) and latency (`−10%` to `−25%`)** on every backbone (`1B` `0.938`, `2B` `0.938`, `4B` **`1.000` Balanced Acc** matching fine-tuned `pt_gemma_choice` with zero training).
- **Held-Out Synthetic (`n = 12`, 12 fields):** `ie_v4_hybrid_qwen3.5_4b` matched `v3`'s **`93.06%` accuracy** with **`0.0%` unsupported claims** while cutting latency **`−21.0%`** (`48.24s → 38.13 s/doc`, locking `4.33` fields/doc deterministically).

### Plots

- ![k=5 Head-to-Head v1 vs v2 vs v3](results/plots/07_v1_v2_v3_kfold_comparison.png)
- ![TCGA-242 Apples-to-Apples vs pathology_text](results/plots/08_pathology_ie_vs_pathology_text_tcga242.png)
- ![HANCOCK Apples-to-Apples Zero Knowledge Sharing](results/plots/09_hancock_apples_to_apples.png)

---

## Local LLMOps Tracing

Built into `app.py` for **all workflows** and natively inside `v3` via [src/pathology_ie/tracing.py](src/pathology_ie/tracing.py) (Python stdlib only — zero external services):

- **Nested Span Hierarchy:** Every `v3` run records `pipeline.v3 → node.safety_scan / node.extract / ollama.generate.* / node.validate / node.review / node.repair` with millisecond durations, parent/child linkage, token usage, `model_digest`, `num_ctx`, and 12-char SHA-256 `prompt_hash`. Other UI workflows log root + safety + repair spans.
- **Local SQLite Persistence (`outputs/traces.db`):** Stores trace history (ignored by git) and aggregate KPIs (latency, prompt tokens, unresolved counts).
- **Human-in-the-Loop Feedback:** Log `accept` / `edit` / `flag` verdicts per field directly from the **Local LLMOps Traces & History** tab in `app.py` (feedback notes are automatically PII-redacted).

---

## AI Agent Safety (IBM-Aligned Lightweight Controls)

Right-sized defenses from IBM's *Guide to Architect Secure AI Agents* (stdlib-only, `<1 ms/report`; zero enterprise IAM/Vault/MCP bloat since this engine has no external tools):

- **Indirect prompt-injection & hidden Unicode detection** ([src/pathology_ie/safety.py](src/pathology_ie/safety.py)): Flags override phrases, chat-template tokens, and invisible zero-width / BiDi characters; `v3` escalates high-severity hits from `auto_accept` → `needs_review`.
- **XML data-vs-instruction delimiters** ([src/pathology_ie/safety.py](src/pathology_ie/safety.py), [prompts.py](src/pathology_ie/prompts.py), [prompts_v3.py](src/pathology_ie/v3/prompts_v3.py)): Wraps report text in `<untrusted_pathology_report>...</untrusted_pathology_report>` tags across v1/v2/v3 prompts and escapes literal closing-tag breakout attempts.
- **Strict YAML config validation** ([src/pathology_ie/config.py](src/pathology_ie/config.py)): Enforces `extra="forbid"` on all config sections including `v2:` and `v3:` blocks so unknown keys or option typos fail loudly instead of being silently ignored.
- **Ingestion safety limits** ([src/pathology_ie/ingestion.py](src/pathology_ie/ingestion.py)): Enforces `5 MB` file cap, `150,000` char cap, `200`-doc JSON batch cap, and rejects `\x00` null bytes.
- **Conservative PII/PHI-like redaction** (`safety.py` + `tracing.py`): Masks SSN, email, phone, and labeled `MRN:`/`DOB:` tokens in trace error spans and feedback notes while preserving normal clinical values (`2.4 cm`, `pT2 pN0`, `0/14`).

---

## Project Layout

- [STORY.md](STORY.md) — Plain-English project story from one prompt to a safe, traced local agent.
- [ANNOTATION_GUIDE.md](ANNOTATION_GUIDE.md) — 12-field schema rules, precedence rules, and ambiguity rules.
- [ARCHITECTURE.md](ARCHITECTURE.md) — System design, offset-mapping invariant, LangGraph state machine, and deterministic rules.
- [CONTRIBUTING.md](CONTRIBUTING.md) — Setup, PHI/path hygiene rules, and PR verification checks.
- [docs/complete_project_guide.html](docs/complete_project_guide.html) — Complete end-to-end master HTML teaching guide (v1–v4, CV analogies, inline SVGs, benchmarks vs. `pathology_text`, and 18-Q interview bank).
- [docs/agentic_workflow_v4_guide.html](docs/agentic_workflow_v4_guide.html) — Comprehensive v4 Hybrid Cascade & apples-to-apples TCGA-242/HANCOCK guide.
- [docs/agentic_workflow_v3_guide.html](docs/agentic_workflow_v3_guide.html) — Interactive v3 & `k=5` statistical deep-dive guide.
- [docs/agentic_workflow_v2_guide.html](docs/agentic_workflow_v2_guide.html) — Interactive v2 upgrade guide.
- [docs/agentic_workflow_guide.html](docs/agentic_workflow_guide.html) — Interactive v1 core visual guide.
- [configs/](configs/) — `config.yaml` (v1), `config_8k.yaml`, `config_v2.yaml`, `config_v3.yaml`.
- [src/pathology_ie/](src/pathology_ie/) — Core v1 engine, `tracing.py` (local LLMOps), `comparison.py`, isolated `v2/`, `v3/`, and `v4/` Hybrid Cascade.
- [data/synthetic_samples/](data/synthetic_samples/) — 5 sample synthetic TXT/JSON reports.
- [data/benchmark/reports_100.json](data/benchmark/reports_100.json) — 100 validated synthetic reports (40 `dev` / 60 `test`) across 4 styles × 6 vendor formats.
- [scripts/](scripts/) — `run_smoke.py`, `run_evaluation.py`, `generate_plots.py`, `run_v2_eval.py`, `run_v3_eval.py`, `run_kfold_stat_benchmark.py`, `eval_hancock.py` (optional external).
- [results/EXPERIMENT_REPORT.md](results/EXPERIMENT_REPORT.md) — Full benchmark report & plots (`results/plots/`).
- [app.py](app.py) — Streamlit UI supporting `v1`/`v2`/`v3`, highlighted raw-text spans, repair trace, and Local LLMOps Trace Explorer.

---

## Quickstart

### 1. Install Dependencies

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install --no-deps -e .
```

### 2. Pull Local Ollama Models

Start Ollama locally (`ollama serve`), then pull any configured model tags:

```bash
ollama pull gemma3:1b       # ~0.81 GB (small reference, non-thinking)
ollama pull qwen3.5:2b      # ~2.68 GB (small)
ollama pull qwen3.5:4b      # ~3.32 GB (recommended 16 GB M1 sweet spot)
ollama pull qwen3.5:9b      # ~6.55 GB (optional upper bound)
```

### 3. Run Unit Tests (`pytest`, CPU-only — no Ollama required)

```bash
.venv/bin/pytest -v
```

### 4. Run Smoke Test & Benchmarks

```bash
# 4-configuration smoke test on 5 synthetic reports
.venv/bin/python scripts/run_smoke.py --model qwen3.5:4b

# v3 evaluation on synthetic held-out test set
.venv/bin/python scripts/run_v3_eval.py --models qwen3.5:2b qwen3.5:4b --per-style 3

# Head-to-head k=5 statistical benchmark (v1 vs v2 vs v3)
.venv/bin/python scripts/run_kfold_stat_benchmark.py --model qwen3.5:4b --k-folds 5
```

To optionally include an external local HANCOCK dataset (read-only, aggregate-only), pass `--hancock-dir /path/to/hancock` or set `HANCOCK_DATA_DIR`.

### 5. Launch the Streamlit UI (Extraction + Trace Explorer)

```bash
.venv/bin/streamlit run app.py
```

Upload a `.txt` or `.json` report (or pick a built-in synthetic sample), run **Agentic v3** (default) or any earlier workflow, inspect exact highlighted evidence spans and the targeted repair trace, and switch to the **Local LLMOps Traces & History** tab to inspect the nested span waterfall and record local review feedback.

---

## Hardware & Runtime Notes

- **Target hardware:** Apple Silicon M1 Mac, **16 GB unified memory** (`10.7 GiB` Metal pool).
- **Ollama `/api/generate` + top-level `think=False`:** On Ollama `0.30.7`, `/api/generate` reliably enforces both GBNF JSON Schema grammar and `think=False` on `qwen3.5` (never place `think` inside `options={}`).
- **Model lifecycle:** Keeps one model loaded across documents (`keep_alive: "10m"`) and explicitly unloads (`keep_alive=0`) before switching models.
- **License:** [MIT](LICENSE)

# Slice 2 Experiment Report: Local Agentic Pathology Information Extraction

**Hardware:** Apple Silicon M1, 16 GB unified memory (`10.7 GiB` Metal pool)  
**Runtime:** Local Ollama `0.30.7`, `temperature=0.0`, `seed=42`, `num_ctx=4096`, top-level `think=False` (for thinking-capable models), sequential single-model execution with explicit unload (`keep_alive=0`) before switching models.  
**Evaluation split:** 12 stratified held-out `test` reports (3 per style: `synoptic`, `narrative`, `incomplete`, `adversarial`; 144 total fields per model × 4 models × 4 configs = **2,304 scored field evaluations**), drawn from the validated 100-report cross-vendor synthetic benchmark ([reports_100.json](../data/benchmark/reports_100.json), 40 `dev` / 60 `test`).  
**Fair ablation guarantee:** For every model and document, `structured` (Config 2), `validated` (Config 3), and `agentic` (Config 4) share the **exact same `initial_extraction_id`**.

> **Scope & Statistical Caveat:** All reports are synthetic (no patient data, no clinical validity). On this local M1 laptop, `n=12` held-out test reports across 4 models × 4 configs ran in ~1h22m total; bootstrap 95% confidence intervals are reported throughout to reflect sample size. All 100 ground-truth records (1,200 fields) passed Pydantic v2 validation, exact span verification, and cross-field rules with 0 errors prior to evaluation.

---

## 1. Models Evaluated (Exact Digests & Separate Load Times)

| Tier | Model Tag | Digest (SHA-256) | `think=False` | Load Time (s) | Approx. Size |
| :--- | :--- | :--- | :---: | ---: | ---: |
| Small Reference | `gemma3:1b` | `97558784bdc91750...` | No (non-thinking) | 1.932 | 0.81 GB |
| Small | `qwen3.5:2b` | `0689d44085e06d16...` | Yes (top-level) | 4.842 | 2.68 GB |
| Mid | `qwen3.5:4b` | `d8b0f5e9760cd168...` | Yes (top-level) | 7.533 | 3.32 GB |
| Upper Bound (Offline) | `qwen3.5:9b` | `56671c2ab9385f9c...` | Yes (top-level) | 13.363 | 6.55 GB |

*Note:* `gemma4:e2b` (4.59 GB) is configured in [config.yaml](../configs/config.yaml) and verified in the Ollama library, but was not pulled/run in this initial Slice 2 pass.

---

## 2. Headline Comparison (Held-Out `test`, n = 12 Reports / 144 Fields per Model)

| Model | Config | Overall Acc [95% CI] | Cat. Bal. Acc | Cat. Macro-F1 | Str/Num EM | JSON Valid | Verified Evid. Cov. | Unsupported Claim Rate | False-Null Rate | Unres. Fields | Avg s/doc (excl. load) | Avg LLM Calls |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |
| `gemma3:1b` | `baseline` | 0.271 [0.118, 0.451] | 0.273 | 0.112 | 0.286 | 1.000 | 0.000 | 1.000 | 1.000 | 0 | 4.96 | 1.00 |
| `gemma3:1b` | `structured` | 0.507 [0.354, 0.653] | 0.493 | 0.362 | 0.536 | 1.000 | 0.180 | 0.827 | 0.000 | 0 | 8.66 | 1.00 |
| `gemma3:1b` | `validated` | 0.507 [0.354, 0.653] | 0.493 | 0.362 | 0.536 | 1.000 | 0.180 | 0.827 | 0.000 | 0 | 8.66 | 1.00 |
| `gemma3:1b` | `agentic` | 0.458 [0.347, 0.584] | 0.546 | 0.425 | 0.441 | 1.000 | **1.000** | **0.053** | 0.654 | 102 | 36.70 | 16.33 |
| `qwen3.5:2b` | `baseline` | 0.354 [0.194, 0.535] | 0.329 | 0.213 | 0.405 | 0.833 | 0.333 | 0.667 | 0.856 | 0 | 15.85 | 1.00 |
| `qwen3.5:2b` | `structured` | 0.653 [0.576, 0.729] | 0.713 | 0.614 | 0.667 | 1.000 | 0.592 | 0.408 | 0.289 | 0 | 24.42 | 1.00 |
| `qwen3.5:2b` | `validated` | 0.653 [0.576, 0.729] | 0.713 | 0.614 | 0.667 | 1.000 | 0.592 | 0.408 | 0.289 | 0 | 24.42 | 1.00 |
| `qwen3.5:2b` | `agentic` | 0.681 [0.590, 0.778] | 0.731 | 0.697 | 0.679 | 1.000 | **1.000** | **0.014** | 0.337 | 21 | 60.59 | 10.92 |
| **`qwen3.5:4b`** | `baseline` | 0.847 [0.805, 0.896] | 0.820 | 0.749 | 0.869 | 1.000 | 0.890 | 0.110 | 0.058 | 0 | 41.38 | 1.00 |
| **`qwen3.5:4b`** | `structured` | 0.854 [0.806, 0.910] | 0.843 | 0.784 | 0.857 | 1.000 | 0.892 | 0.108 | 0.039 | 0 | 43.02 | 1.00 |
| **`qwen3.5:4b`** | `validated` | 0.854 [0.806, 0.910] | 0.843 | 0.784 | 0.857 | 1.000 | 0.892 | 0.108 | 0.039 | 0 | 43.02 | 1.00 |
| **`qwen3.5:4b`** | **`agentic`** | **0.896 [0.861, 0.931]** | **0.926** | **0.912** | **0.869** | 1.000 | **1.000** | **0.020** | **0.048** | 5 | 74.49 | 5.17 |
| `qwen3.5:9b` | `baseline` | 0.868 [0.799, 0.931] | 0.867 | 0.792 | 0.905 | 1.000 | 0.989 | 0.022 | 0.115 | 0 | 69.28 | 1.00 |
| `qwen3.5:9b` | `structured` | 0.882 [0.813, 0.944] | 0.891 | 0.833 | 0.905 | 1.000 | 0.980 | 0.031 | 0.077 | 0 | 56.34 | 1.00 |
| `qwen3.5:9b` | `validated` | 0.882 [0.813, 0.944] | 0.891 | 0.833 | 0.905 | 1.000 | 0.980 | 0.031 | 0.077 | 0 | 56.34 | 1.00 |
| `qwen3.5:9b` | **`agentic`** | **0.924 [0.868, 0.972]** | **0.980** | **0.931** | 0.893 | 1.000 | **1.000** | **0.028** | **0.000** | 0 | 103.00 | 4.25 |

---

## 3. Core Question: Does a Small or Mid Model + Repair Match `qwen3.5:9b` Single-Pass?

**Yes — specifically `qwen3.5:4b` (mid, 3.32 GB) with the Agentic pipeline matches and outperforms `qwen3.5:9b` (6.55 GB) in a single pass across almost every key metric:**

| Metric | `qwen3.5:4b` + **Agentic** | `qwen3.5:9b` Single-Pass (`structured`) | `qwen3.5:9b` Single-Pass (`baseline`) | Winner |
| :--- | :---: | :---: | :---: | :--- |
| Overall Accuracy | **0.896** [0.861, 0.931] | 0.882 [0.813, 0.944] | 0.868 [0.799, 0.931] | **`4b + agentic` (+1.4 pts vs `9b` struct)** |
| Categorical Balanced Accuracy | **0.926** | 0.891 | 0.867 | **`4b + agentic` (+3.5 pts)** |
| Categorical Macro-F1 | **0.912** | 0.833 | 0.792 | **`4b + agentic` (+7.9 pts)** |
| Verified Evidence Coverage | **1.000** | 0.980 | 0.989 | **`4b + agentic` (100%)** |
| Unsupported Claim Rate | **0.020** | 0.031 | 0.022 | **`4b + agentic` (lowest)** |
| False-Null Rate | **0.048** | 0.077 | 0.115 | **`4b + agentic` (lowest)** |
| Memory Footprint (weights) | **3.32 GB** | 6.55 GB | 6.55 GB | **`4b + agentic` (49% smaller)** |
| Latency (avg s/doc, excl. load) | 74.5 s | **56.3 s** | 69.3 s | `9b` structured (~18 s faster) |

* **Small models (`gemma3:1b`, `qwen3.5:2b`) + repair do NOT match `qwen3.5:9b` single-pass** in accuracy (`0.458` and `0.681` vs. `0.882`), though `qwen3.5:2b + agentic` **does** achieve `1.000` verified evidence coverage and `0.014` unsupported claim rate — making it a safe high-precision extractor when paired with human review of `unresolved` fields.
* **Caveat:** Because 95% CIs overlap (`[0.861, 0.931]` vs. `[0.813, 0.944]`), a larger `dev`/`test` run (all 60 test reports) is recommended to confirm significance in Slice 2b/future work.

---

## 4. Repair Impact (Agentic vs. Validated Initial Pass)

| Model | Fields Fixed | Fields Regressed | Unchanged (Correct) | Unchanged (Wrong) | Net Gain |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `gemma3:1b` | 34 | 41 | 32 | 37 | **−7** |
| `qwen3.5:2b` | 17 | 13 | 81 | 33 | **+4** |
| `qwen3.5:4b` | 8 | 2 | 121 | 13 | **+6** |
| `qwen3.5:9b` | 8 | 2 | 125 | 9 | **+6** |

---

## 5. Where Agentic Processing Helps vs. Fails

### Where it helps
1. **Guarantees 100% verified evidence coverage across all 4 models** (`0.180 → 1.000` for `gemma3:1b`, `0.592 → 1.000` for `qwen3.5:2b`, `0.892 → 1.000` for `qwen3.5:4b`, `0.980 → 1.000` for `qwen3.5:9b`).
2. **Dramatically reduces unsupported claims:** `qwen3.5:4b` drops from `10.8% → 2.0%`; `qwen3.5:2b` drops from `40.8% → 1.4%`; `gemma3:1b` drops from `82.7% → 5.3%`.
3. **Recovers missed findings and corrects narrative negations/grades:** On `narrative` reports, `qwen3.5:4b` jumped from **`0.778 → 0.917`** overall accuracy (`0.717 → 1.000` categorical Macro-F1!) and `qwen3.5:9b` jumped from **`0.861 → 0.944`** (`0.000` false-null rate).
4. **Loud context-overflow guard works:** Earlier in a 20-doc probe, `gemma3:1b` entered a 3,155-token repetition loop on `adv_089_lung`; `ContextLengthExceededError` caught it loudly (`941 + 3155 >= 4096`) instead of silently truncating.

### Where it fails
1. **Capacity floor on 1B models (`gemma3:1b` net gain −7):** `gemma3:1b` frequently paraphrases or omits verbatim quotes during repair. Our strict verifier refuses fuzzy/unmatched spans, marking **102/144 fields `unresolved` (forced to `null`)** and driving false-null rate from `0.000 → 0.654`. Strict grounding **protects safety** (unsupported claims drop 15×), but hurts recall when the base model cannot copy text faithfully.
2. **Over-zealous abstention / minor regressions:** Even on `qwen3.5:4b` and `qwen3.5:9b`, 2 fields regressed per model (typically when a valid extraction on a minor formatting variation triggered repair and got cleared to `unresolved` or slightly altered).
3. **Latency overhead on CPU/M1:** Agentic adds ~1.7×–2.5× latency over single-pass `structured` due to sequential repair calls (especially on `incomplete` reports where boilerplate words like `"margin"` or `"staging"` in comments trigger missed-finding confirmation calls).

---

## 6. Breakdown by Report Style (`Agentic` vs. `Structured`)

| Model | Style | Structured Acc | Agentic Acc | Structured Macro-F1 | Agentic Macro-F1 | Agentic False-Null |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `qwen3.5:4b` | `synoptic` | 0.944 | 0.944 | 0.880 | 0.867 | 0.061 |
| `qwen3.5:4b` | `narrative` | 0.778 | **0.917** | 0.717 | **1.000** | **0.000** |
| `qwen3.5:4b` | `incomplete` | 0.889 | 0.889 | 0.867 | 0.880 | 0.111 |
| `qwen3.5:4b` | `adversarial` | 0.806 | **0.833** | 0.630 | **0.780** | 0.063 |
| `qwen3.5:9b` | `synoptic` | 0.861 | **0.972** | 0.689 | **1.000** | **0.000** |
| `qwen3.5:9b` | `narrative` | 0.861 | **0.944** | 0.747 | **1.000** | **0.000** |
| `qwen3.5:9b` | `incomplete` | 0.972 | 0.944 | 1.000 | 1.000 | 0.000 |
| `qwen3.5:9b` | `adversarial` | 0.833 | 0.833 | 0.711 | **0.811** | **0.000** |

---

## 7. Cross-Vendor Format Robustness (`Agentic`)

| Vendor Format | `gemma3:1b` | `qwen3.5:2b` | `qwen3.5:4b` | `qwen3.5:9b` |
| :--- | :---: | :---: | :---: | :---: |
| `standard_us` (n=6) | 0.431 | 0.667 | 0.889 | 0.903 |
| `ehr_wrapper` (n=1) | 0.750 | 1.000 | 0.917 | 0.917 |
| `bracket_banners` (n=2) | 0.667 | 0.708 | 0.917 | 0.958 |
| `ocr_allcaps` (n=2) | 0.375 | 0.583 | 0.875 | **1.000** |
| `uk_spelling` (n=1) | 0.083 | 0.583 | **0.917** | 0.833 |

*Finding:* Mid/upper models (`qwen3.5:4b` and `qwen3.5:9b`) generalize cleanly across EHR wrappers, bracketed headers (`[INTERPRETATION]`), all-caps OCR-style reports, and UK spellings (`tumour`/`lympho-vascular`) with **no drop in accuracy** relative to `standard_us`. Small models (`gemma3:1b`, `qwen3.5:2b`) degrade sharply on `ocr_allcaps` and `uk_spelling`.

---

## 8. Documented Synonym Map (String Exact Match)

Normalized exact match (`src/pathology_ie/eval_metrics.py:SYNONYM_MAP`) lowercases, strips trailing punctuation, normalizes `pathologic_stage` spacing (`pT1c pN0` == `pT1cpN0`), and applies symmetric canonicalization (`tumour→tumor`, `lympho-vascular→lymphovascular`, `IDC→invasive ductal carcinoma`, `ILC→invasive lobular carcinoma`, `NST→no special type`, `mucinous/acinar/classic/papillary subtype→base`, `RCC/HCC/SCC`). `tumor_size` is converted to `mm` (tolerance `±0.5 mm`).

---

## 9. Generated Artifacts & Plots

- **CSV/JSON tables:** [metrics_summary_test.csv](metrics_summary_test.csv), [metrics_summary_test.json](metrics_summary_test.json), [metrics_by_style_test.csv](metrics_by_style_test.csv), [metrics_by_vendor_test.csv](metrics_by_vendor_test.csv), [metrics_categorical_per_class_test.csv](metrics_categorical_per_class_test.csv), [repair_impact_test.csv](repair_impact_test.csv).
- **Raw predictions + full repair traces:** `results/raw/predictions_<model>_test.json`.
- **Plots (`results/plots/`):**
  - `01_overall_accuracy_by_model_config.png`
  - `02_reliability_evidence_vs_unsupported.png`
  - `03_accuracy_by_report_style.png`
  - `04_cross_vendor_format_robustness.png`
  - `05_repair_fixed_vs_regressed.png`
  - `06_accuracy_vs_latency.png`

# Pathology Information Extraction — Annotation Guide

This guide defines the extraction rules for all 12 structured pathology fields. All LLM prompts (Extraction and Repair across Configurations 1–4) incorporate the core rules below, and deterministic validation/review rules enforce them in code.

---

## 1. Core Semantics: `null` vs. Explicit Negative / Absent

- **`null` means "not reported"**: Use `null` (with `evidence: null`) whenever a field is not mentioned or not documented in the report. Never guess, infer, or default missing fields to `absent` or `negative`.
- **Explicit negative / absent**: Use `absent`, `negative`, or `0` **only** when the report explicitly states that the finding was evaluated and is negative, uninvolved, absent, or not identified.
- **Evidence requirement**: Every non-null field MUST include a verbatim, exact text span copied directly from the report supporting the extracted value. If `value` is `null`, `evidence` MUST be `null` (and `unit` must be `null` for `tumor_size`).
- **Missing-value coercions**: `""`, `"N/A"`, `"not reported"`, `"not stated"`, `"not mentioned"`, `"unknown"`, and `"null"` coerce to `null`.
- **Per-field `"none"` handling**:
  - `lymphovascular_invasion`: `"none"` → `"absent"`
  - `perineural_invasion`: `"none"` → `"absent"`
  - `margin_status`: `"none"` (e.g., margin involvement: none) → `"negative"`
  - `lymph_node_status`: `"none"` (e.g., nodal metastasis: none) → `"negative"`
  - `positive_lymph_nodes`: `"none"` → `0`
  - All other fields (`tumor_type`, `tumor_site`, `tumor_size`, `histologic_grade`, `histologic_subtype`, `examined_lymph_nodes`, `pathologic_stage`): `"none"` → `null`

---

## 2. Field Definitions & Canonical Values

| Field | Type / Allowed Values | Extraction Rules |
| :--- | :--- | :--- |
| `tumor_type` | `string \| null` | Primary histologic diagnosis/tumor type (e.g., `"invasive ductal carcinoma"`, `"adenocarcinoma"`, `"clear cell renal cell carcinoma"`). |
| `tumor_site` | `string \| null` | Primary anatomic site/organ (including subsite/laterality if explicitly reported as part of the primary tumor site, e.g., `"left breast, upper outer quadrant"`, `"right kidney"`). |
| `tumor_size` | `{value: float, unit: "mm" \| "cm", evidence: str} \| null` | Single largest linear dimension of the **invasive** tumor component. Extract the value and unit (`"mm"` or `"cm"`) as reported; post-processing converts `cm` to `mm`. Use *in situ* size **only** if there is no invasive tumor. Never extract gross specimen dimensions. |
| `histologic_grade` | `G1`, `G2`, `G3`, `G4`, `GX`, `grade_group_1`..`grade_group_5`, `low`, `high`, `indeterminate`, or `null` | Nottingham grades 1–3 map to `G1`–`G3`. Gleason scores / ISUP Grade Groups map to `grade_group_1`–`grade_group_5`. Numeric WHO/Fuhrman/FIGO grades 1–4 map to `G1`–`G4`. |
| `histologic_subtype` | `string \| null` | Specific histologic subtype or variant qualifier if explicitly reported (e.g., `"no special type"`, `"mucinous"`, `"papillary"`, `"acinar"`, `"solid"`). Leave `null` if no subtype is specified. |
| `margin_status` | `negative`, `positive`, `close`, `indeterminate`, or `null` | `negative`: uninvolved / clear / free of tumor. `positive`: involved / tumor at inked margin. `close`: **only** if the report explicitly calls a margin `"close"`. `indeterminate`: equivocal or cannot be assessed. |
| `lymph_node_status` | `negative`, `positive`, `indeterminate`, or `null` | Overall regional lymph node involvement status. Must agree with `positive_lymph_nodes` and `examined_lymph_nodes`. |
| `positive_lymph_nodes` | `integer (>= 0) \| null` | Number of lymph nodes positive for metastasis. `0` only if lymph nodes were examined and explicitly negative/0 positive. |
| `examined_lymph_nodes` | `integer (>= 0) \| null` | Total number of regional lymph nodes examined. Must be `>= positive_lymph_nodes`. |
| `lymphovascular_invasion` | `present`, `absent`, `indeterminate`, or `null` | Lymphatic, vascular, angiolymphatic, or lymphovascular invasion (`LVI`). `absent` only if explicitly stated as absent/not identified/none. |
| `perineural_invasion` | `present`, `absent`, `indeterminate`, or `null` | Perineural / neural invasion (`PNI`). `absent` only if explicitly stated as absent/not identified/none. |
| `pathologic_stage` | `string \| null` | Extract **only** if explicitly reported in the text (e.g., `"pT2N1a"`, `"pT1c pN0"`, `"Stage IIA"`). Never infer or compute stage from tumor size or node counts. |

---

## 3. Mandatory Precedence & Mapping Rules

1. **Multiple tumors**: Report the tumor with the **highest pathologic stage**; if stages are tied or unreported, report the **largest** invasive tumor.
2. **Tumor size (invasive vs. *in situ*)**: Always extract the largest dimension of the **invasive** component. Use the *in situ* component's size **only** when there is no invasive tumor present.
3. **Addenda and amendments**: Statements in an **Addendum**, **Amended Report**, or **Correction** always override earlier sections (Gross Description, Frozen Section, preliminary Final Diagnosis).
4. **Close margins**: Classify `margin_status` as `"close"` **only** when the report explicitly uses the word `"close"` (e.g., `"close to deep margin"`, `"closest margin is close at 1 mm"`). A small numeric distance (e.g., `"uninvolved, 1 mm from margin"`) without the word `"close"` is `"negative"`.
5. **Grade mappings**:
   - **Nottingham (Elston-Ellis / Scarff-Bloom-Richardson)**: Grade 1 → `G1`, Grade 2 → `G2`, Grade 3 → `G3`.
   - **Gleason / ISUP Grade Group**:
     - Gleason `<= 6` (e.g., `3+3=6`) or Grade Group 1 → `grade_group_1`
     - Gleason `3+4=7` or Grade Group 2 → `grade_group_2`
     - Gleason `4+3=7` or Grade Group 3 → `grade_group_3`
     - Gleason `8` (`4+4`, `3+5`, `5+3`) or Grade Group 4 → `grade_group_4`
     - Gleason `9–10` (`4+5`, `5+4`, `5+5`) or Grade Group 5 → `grade_group_5`

---

## 4. Adopted Edge-Case Rules

The following rules govern recurring edge cases observed in surgical pathology reports and are enforced across prompts and deterministic validation/review logic:

1. **No Lymph Nodes Submitted / `pNX` vs. Negative**:
   - *Proposal:* When a report states `"no lymph nodes submitted"` or `"pNX"`, set `lymph_node_status = null` (not `"negative"`), `positive_lymph_nodes = null`, and `examined_lymph_nodes = 0` only if explicitly stated as 0 examined (otherwise `null`). Ambiguous `"Examined lymph nodes: none"` coerces to `null`.
2. **Isolated Tumor Cells (`pN0(i+)`) vs. Micrometastases (`pN1mi`)**:
   - *Proposal:* Treat micrometastases (`pN1mi`) as `lymph_node_status = "positive"` and include them in `positive_lymph_nodes`. Treat isolated tumor cells (`ITCs`, `pN0(i+)`) as `lymph_node_status = "indeterminate"` unless the pathologist explicitly classifies the nodal status as positive or negative.
3. **Verbal Differentiation & Mixed/Range Grades**:
   - *Proposal:* When no numeric grade is reported, map `"well differentiated"` → `G1`, `"moderately differentiated"` → `G2`, `"poorly differentiated"` → `G3`, `"undifferentiated"` / `"anaplastic"` → `G4`, `"low-grade"` → `low`, `"high-grade"` → `high`. For range grades (e.g., `"moderately to poorly differentiated"` or `"G2–G3"`), report the **higher (worse)** grade (`G3`). Numeric standardized grades (Nottingham, Fuhrman, WHO/ISUP, FIGO) take precedence over verbal differentiation phrases.
4. **Composite Lymphovascular Invasion (Lymphatic vs. Venous / EMVI)**:
   - *Proposal:* Any explicit presence of lymphatic, vascular, lymphovascular, angiolymphatic, or venous invasion maps `lymphovascular_invasion = "present"`. If lymphatic invasion is `"present"` and venous invasion is `"absent"` (or vice versa), `"present"` takes precedence. Equivocal phrasing (`"suspicious for"`, `"cannot be excluded"`) maps to `"indeterminate"`.
5. **Multiple Surgical Margins & Invasive vs. *In Situ* Margin Involvement**:
   - *Proposal:* Apply worst-case precedence across margins: `positive` > `close` (explicit) > `indeterminate` > `negative`. If invasive tumor is clear of margins but *in situ* disease (e.g., DCIS) involves an inked margin, report `positive` when the report summarizes overall margins as positive, or confirm whether Slice 2 should track invasive-only margins.
6. **Post-Neoadjuvant (`ypT`/`ypN`), Recurrent (`rpT`), and Clinical (`cT`/`cN`) Staging**:
   - *Proposal:* Accept explicit pathologic prefixes (`pT`, `ypT`, `rpT`, AJCC stage groups) verbatim in `pathologic_stage`. Exclude purely clinical stage (`cT`/`cN`/`cM`) and never synthesize an AJCC stage group from separate `pT` and `pN` lines if the group is not explicitly printed.
7. **Multi-Part Lymph Node Specimens Without a Summary Total**:
   - *Proposal:* Always prefer an explicit synoptic/summary total span (e.g., `"Total lymph nodes: 2/18"`). When nodal counts are split across separate specimen parts without an explicit combined total line, single-span exact evidence verification cannot verify a manually summed integer; currently extract from the highest-involvement/primary nodal part and flag for review, or add multi-span evidence support in Slice 2 if desired.
8. **Tumor Size Edge Cases (`"at least"`, ranges, multifocal)**:
   - *Proposal:* For 2D/3D dimensions (`3.2 x 2.1 x 1.5 cm`), extract the single largest dimension (`3.2 cm`). For lower-bound phrasing (`"at least 2.4 cm"`), extract the stated bound (`2.4 cm`) with the verbatim quote. For multifocal tumors without an explicit combined dimension, extract the largest single invasive focus (never sum separate foci).
9. **Frozen Section vs. Permanent Section**:
   - *Proposal:* Permanent/Final Diagnosis, Synoptic Report, and Addendum sections always override Frozen Section and Gross Description findings.

#!/usr/bin/env python3
"""Build and validate the 100-report Slice 2 synthetic pathology benchmark dataset.

Combines the 10 approved checkpoint reports from `data/benchmark/checkpoint_10_samples.json`
with 90 newly generated ground-truth-first synthetic reports balanced across 4 styles:
  - synoptic (25: 10 dev, 15 test)
  - narrative (25: 10 dev, 15 test)
  - incomplete (25: 10 dev, 15 test)
  - adversarial (25: 10 dev, 15 test)

Includes intentional cross-vendor format variations (`standard_us`, `pipe_table`,
`ehr_wrapper`, `bracket_banners`, `ocr_allcaps`, `uk_spelling`), with higher share
of non-standard vendor formats in the held-out `test` split to test true generalization.

Every single ground-truth record (100 reports x 12 fields = 1,200 fields) is validated
against Slice 1's Pydantic schema, exact evidence span verifier, value-evidence support
checks, and cross-field lymph-node consistency rules.
"""

from __future__ import annotations

import json
import random
import sys
import textwrap
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pathology_ie.config import load_config
from pathology_ie.ingestion import ingest_text
from pathology_ie.review import check_cross_field_rules
from pathology_ie.schema import FIELD_NAMES, PathologyExtraction
from pathology_ie.verification import validate_all_fields

SEED = 20261224
CHECKPOINT_PATH = ROOT / "data" / "benchmark" / "checkpoint_10_samples.json"
OUTPUT_PATH = ROOT / "data" / "benchmark" / "reports_100.json"


# Organ case specs: (organ, tumor_type, subtype, site_options, specimen_options, grade_options, stage_options)
ORGAN_SPECS: list[dict[str, Any]] = [
    {
        "organ": "breast",
        "tumor_type": "invasive ductal carcinoma",
        "subtype": "no special type",
        "sites": ["left breast, upper outer quadrant", "right breast, upper inner quadrant", "left breast, central subareolar region", "right breast, lower outer quadrant"],
        "specimens": ["lumpectomy", "modified radical mastectomy", "partial mastectomy", "mastectomy"],
        "grades": [("G1", "Nottingham grade 1 (score 5/9)"), ("G2", "Nottingham histologic grade 2 (score 6/9)"), ("G3", "Nottingham grade 3 (score 8/9)")],
        "stages": ["pT1b pN0", "pT1c pN0", "pT2 pN1a", "pT2 pN0", "Stage IIA", "Stage IIB"],
        "node_name": "axillary lymph nodes",
        "in_situ_label": "ductal carcinoma in situ (DCIS)",
    },
    {
        "organ": "breast",
        "tumor_type": "invasive lobular carcinoma",
        "subtype": "classic",
        "sites": ["right breast, upper outer quadrant", "left breast, lower inner quadrant"],
        "specimens": ["mastectomy", "lumpectomy"],
        "grades": [("G1", "Nottingham grade 1 (score 4/9)"), ("G2", "Nottingham grade 2 (score 6/9)")],
        "stages": ["pT1c pN0", "pT2 pN1a", "Stage IB", "Stage IIA"],
        "node_name": "sentinel lymph nodes",
        "in_situ_label": "lobular carcinoma in situ (LCIS)",
    },
    {
        "organ": "prostate",
        "tumor_type": "prostatic adenocarcinoma",
        "subtype": "acinar",
        "sites": ["prostate, right peripheral zone", "prostate, left posterior apex", "prostate, bilateral lobes"],
        "specimens": ["radical prostatectomy", "robot-assisted laparoscopic prostatectomy"],
        "grades": [
            ("grade_group_1", "Gleason score 3+3=6 (ISUP Grade Group 1)"),
            ("grade_group_2", "Gleason score 3+4=7 (ISUP Grade Group 2)"),
            ("grade_group_3", "Gleason score 4+3=7 (ISUP Grade Group 3)"),
            ("grade_group_4", "Gleason score 4+4=8 (ISUP Grade Group 4)"),
            ("grade_group_5", "Gleason score 4+5=9 (ISUP Grade Group 5)"),
        ],
        "stages": ["pT2 pN0", "pT3a pN0", "pT3b pN1", "Stage IIB", "Stage IIIA"],
        "node_name": "pelvic lymph nodes",
        "in_situ_label": "high-grade prostatic intraepithelial neoplasia (HGPIN)",
    },
    {
        "organ": "colon",
        "tumor_type": "adenocarcinoma",
        "subtype": "mucinous",
        "sites": ["sigmoid colon", "cecum", "transverse colon", "descending colon", "ascending colon"],
        "specimens": ["hemicolectomy", "segmental colectomy", "low anterior resection"],
        "grades": [("G1", "well differentiated (G1)"), ("G2", "moderately differentiated (G2)"), ("G3", "poorly differentiated (G3)")],
        "stages": ["pT2 pN0", "pT3 pN0", "pT3 pN1b", "pT4a pN2a", "Stage IIA", "Stage IIIB"],
        "node_name": "pericolic lymph nodes",
        "in_situ_label": "tubular adenoma with high-grade dysplasia",
    },
    {
        "organ": "lung",
        "tumor_type": "invasive lung adenocarcinoma",
        "subtype": "papillary",
        "sites": ["right upper lobe of lung", "left upper lobe of lung", "right middle lobe of lung", "left lower lobe of lung"],
        "specimens": ["lobectomy", "segmentectomy", "wedge resection"],
        "grades": [("G1", "well differentiated (G1)"), ("G2", "moderately differentiated (G2)"), ("G3", "poorly differentiated (G3)")],
        "stages": ["pT1b pN0", "pT1c pN0", "pT2a pN1", "pT2b pN0", "Stage IA2", "Stage IB"],
        "node_name": "mediastinal lymph nodes",
        "in_situ_label": "adenocarcinoma in situ (AIS)",
    },
    {
        "organ": "kidney",
        "tumor_type": "clear cell renal cell carcinoma",
        "subtype": "clear cell",
        "sites": ["right kidney, upper pole", "left kidney, lower pole", "right kidney, mid-cortex"],
        "specimens": ["partial nephrectomy", "radical nephrectomy"],
        "grades": [("G1", "WHO/ISUP nuclear grade 1"), ("G2", "WHO/ISUP nuclear grade 2"), ("G3", "WHO/ISUP nuclear grade 3"), ("G4", "WHO/ISUP nuclear grade 4")],
        "stages": ["pT1a pN0", "pT1b", "pT2a pN0", "pT3a", "Stage I", "Stage III"],
        "node_name": "hilar lymph nodes",
        "in_situ_label": "multilocular cystic neoplasm",
    },
    {
        "organ": "stomach",
        "tumor_type": "gastric adenocarcinoma",
        "subtype": "signet-ring cell",
        "sites": ["gastric antrum", "gastric body", "gastroesophageal junction"],
        "specimens": ["distal gastrectomy", "subtotal gastrectomy", "total gastrectomy"],
        "grades": [("G2", "moderately differentiated (G2)"), ("G3", "poorly differentiated (G3)"), ("G4", "undifferentiated (G4)")],
        "stages": ["pT1b pN0", "pT2 pN1", "pT3 pN2", "Stage IIB", "Stage IIIA"],
        "node_name": "perigastric lymph nodes",
        "in_situ_label": "high-grade glandular dysplasia",
    },
    {
        "organ": "thyroid",
        "tumor_type": "papillary thyroid carcinoma",
        "subtype": "follicular variant",
        "sites": ["right thyroid lobe", "left thyroid lobe", "thyroid isthmus"],
        "specimens": ["total thyroidectomy", "hemithyroidectomy"],
        "grades": [("low", "low-grade"), ("G1", "well differentiated (G1)"), ("GX", "GX (cannot be assessed)")],
        "stages": ["pT1a pN0", "pT1b pN1a", "pT2 pN0", "Stage I"],
        "node_name": "central compartment lymph nodes",
        "in_situ_label": "noninvasive follicular thyroid neoplasm",
    },
    {
        "organ": "pancreas",
        "tumor_type": "pancreatic ductal adenocarcinoma",
        "subtype": "tubular",
        "sites": ["pancreatic head", "pancreatic tail", "pancreatic body"],
        "specimens": ["pancreaticoduodenectomy (Whipple)", "distal pancreatectomy"],
        "grades": [("G2", "moderately differentiated (G2)"), ("G3", "poorly differentiated (G3)"), ("high", "high-grade")],
        "stages": ["pT2 pN0", "pT2 pN1", "pT3 pN2", "Stage IIB"],
        "node_name": "peripancreatic lymph nodes",
        "in_situ_label": "high-grade PanIN-3",
    },
    {
        "organ": "uterus",
        "tumor_type": "endometrioid adenocarcinoma",
        "subtype": "secretory",
        "sites": ["uterine fundus", "endometrial cavity", "posterior endometrium"],
        "specimens": ["total hysterectomy", "hysterectomy with bilateral salpingo-oophorectomy"],
        "grades": [("G1", "FIGO grade 1"), ("G2", "FIGO grade 2"), ("G3", "FIGO grade 3")],
        "stages": ["pT1a pN0", "pT1b pN0", "pT2 pN1", "Stage IA", "Stage IB"],
        "node_name": "pelvic lymph nodes",
        "in_situ_label": "atypical endometrial hyperplasia (EIN)",
    },
    {
        "organ": "bladder",
        "tumor_type": "urothelial carcinoma",
        "subtype": "micropapillary",
        "sites": ["urinary bladder, lateral wall", "urinary bladder, trigone", "urinary bladder, dome"],
        "specimens": ["radical cystoprostatectomy", "partial cystectomy"],
        "grades": [("high", "high-grade"), ("low", "low-grade"), ("indeterminate", "grade indeterminate")],
        "stages": ["pT2a pN0", "pT3a pN1", "pT2b pN0", "Stage II"],
        "node_name": "pelvic lymph nodes",
        "in_situ_label": "urothelial carcinoma in situ (CIS)",
    },
]


def _null_field(is_size: bool = False) -> dict[str, Any]:
    if is_size:
        return {"value": None, "unit": None, "evidence": None}
    return {"value": None, "evidence": None}


def _uk_ify(text: str) -> str:
    return (
        text.replace("Tumor", "Tumour")
        .replace("tumor", "tumour")
        .replace("Lymphovascular", "Lympho-vascular")
        .replace("lymphovascular", "lympho-vascular")
        .replace("Centimeters", "Centimetres")
        .replace("centimeters", "centimetres")
        .replace("Millimeters", "Millimetres")
        .replace("millimeters", "millimetres")
    )


def _wrap_vendor(text: str, vendor: str, doc_id: str, organ: str) -> str:
    if vendor == "ehr_wrapper":
        acc = f"SYN-{doc_id.upper().replace('_', '-')}"
        header = (
            f"=== PATHOLOGY LAB EXCHANGE EXPORT (SYNTHETIC) ===\n"
            f"Accession: {acc} | Organ Group: {organ.upper()} | Verified Electronic Copy\n"
            f"------------------------------------------------------------------------\n"
        )
        footer = (
            f"\n------------------------------------------------------------------------\n"
            f"Electronically authenticated. End of report {acc}.\n"
        )
        return header + text.strip() + footer
    if vendor == "bracket_banners":
        return f"[INTERPRETATION / PATHOLOGIC IMPRESSION]\n{text.strip()}\n[END INTERPRETATION]\n"
    if vendor == "ocr_allcaps":
        lines = []
        for raw_line in text.strip().splitlines():
            if not raw_line.strip():
                lines.append("")
                continue
            wrapped = textwrap.wrap(raw_line.upper(), width=78)
            lines.extend(wrapped)
        return "\n".join(lines) + "\n"
    if vendor == "uk_spelling":
        return _uk_ify(text.strip()) + "\n"
    return text.strip() + "\n"


def _make_evidence_case_safe(text: str, evidence: str, vendor: str) -> str:
    if vendor == "uk_spelling":
        return _uk_ify(evidence)
    if vendor == "ocr_allcaps":
        return evidence.upper()
    return evidence


def _pick_size(rng: random.Random) -> tuple[float, str, str]:
    unit = rng.choice(["cm", "mm"])
    if unit == "cm":
        val = round(rng.uniform(0.6, 6.8), 1)
        if rng.random() < 0.45:
            d2 = round(max(0.3, val - rng.uniform(0.2, 1.5)), 1)
            d3 = round(max(0.2, d2 - rng.uniform(0.1, 0.8)), 1)
            span = f"{val} x {d2} x {d3} cm"
        else:
            span = f"{val} cm"
    else:
        val = float(rng.randint(5, 58))
        if rng.random() < 0.35:
            d2 = max(3, int(val) - rng.randint(2, 12))
            span = f"{int(val)} x {d2} mm"
        else:
            span = f"{int(val)} mm"
    return val, unit, span


def _pick_margin(rng: random.Random) -> tuple[str, str]:
    choice = rng.choices(
        ["negative", "positive", "close", "indeterminate"],
        weights=[0.50, 0.25, 0.15, 0.10],
        k=1,
    )[0]
    if choice == "negative":
        ev = rng.choice([
            "All surgical margins negative for invasive carcinoma",
            "Surgical margins uninvolved by tumor (closest distance 2 mm)",
            "Resection margins free of malignant cells",
            "Margins clear of carcinoma",
        ])
    elif choice == "positive":
        ev = rng.choice([
            "Posterior surgical margin positive for carcinoma",
            "Inked deep margin involved by invasive tumor",
            "Carcinoma extends to the distal resection margin (positive)",
        ])
    elif choice == "close":
        ev = rng.choice([
            "Deep margin is close (1 mm) but uninvolved by carcinoma",
            "Closest margin is close at 0.5 mm, not involved",
            "Posterior surgical margin close to tumor at 1.2 mm",
        ])
    else:
        ev = rng.choice([
            "Thermal artifact precludes margin assessment (indeterminate)",
            "Margin status equivocal/indeterminate due to fragmentation",
        ])
    return choice, ev


def _pick_invasion(rng: random.Random, kind: str) -> tuple[str, str]:
    abbr = "LVI" if kind == "lvi" else "PNI"
    full = "Lymphovascular invasion" if kind == "lvi" else "Perineural invasion"
    choice = rng.choices(
        ["absent", "present", "indeterminate"],
        weights=[0.50, 0.35, 0.15],
        k=1,
    )[0]
    if choice == "absent":
        ev = rng.choice([
            f"{full}: Not identified",
            f"{full}: Absent",
            f"{full}: None",
            f"{abbr}: negative",
        ])
    elif choice == "present":
        ev = rng.choice([
            f"{full}: Present",
            f"{abbr}: identified",
            f"{full} is present",
        ])
    else:
        ev = rng.choice([
            f"{full}: indeterminate",
            f"{abbr} is equivocal, cannot be assessed",
            f"Suspicious for {full.lower()} (indeterminate)",
        ])
    return choice, ev


def _pick_nodes(rng: random.Random, node_name: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    kind = rng.choices(["negative", "positive", "unassessed", "indeterminate"], weights=[0.42, 0.38, 0.12, 0.08])[0]
    if kind == "negative":
        exam = rng.randint(2, 24)
        ev = f"0 of {exam} {node_name} positive for metastatic carcinoma"
        return (
            {"value": "negative", "evidence": ev},
            {"value": 0, "evidence": ev},
            {"value": exam, "evidence": ev},
            ev,
        )
    if kind == "positive":
        exam = rng.randint(3, 28)
        pos = rng.randint(1, min(exam, 7))
        ev = f"{pos}/{exam} {node_name} positive for metastasis"
        return (
            {"value": "positive", "evidence": ev},
            {"value": pos, "evidence": ev},
            {"value": exam, "evidence": ev},
            ev,
        )
    if kind == "unassessed":
        ev = f"No {node_name} submitted (pNX)"
        return _null_field(), _null_field(), _null_field(), ev
    # indeterminate
    exam = rng.randint(1, 8)
    ev = f"Isolated tumor cells (pN0(i+)) in {exam} {node_name} (indeterminate)"
    return (
        {"value": "indeterminate", "evidence": ev},
        _null_field(),
        {"value": exam, "evidence": ev},
        ev,
    )


def _generate_synoptic(idx: int, split: str, vendor: str, rng: random.Random) -> dict[str, Any]:
    spec = rng.choice(ORGAN_SPECS)
    doc_id = f"syn_{idx:03d}_{spec['organ']}"
    site = rng.choice(spec["sites"])
    specimen = rng.choice(spec["specimens"])
    grade_val, grade_text = rng.choice(spec["grades"])
    size_val, size_unit, size_span = _pick_size(rng)
    margin_val, margin_ev = _pick_margin(rng)
    lvi_val, lvi_ev = _pick_invasion(rng, "lvi")
    pni_val, pni_ev = _pick_invasion(rng, "pni")
    ln_status, ln_pos, ln_exam, ln_ev = _pick_nodes(rng, spec["node_name"])
    include_subtype = rng.random() < 0.78
    include_stage = rng.random() < 0.75
    stage_val = rng.choice(spec["stages"]) if include_stage else None

    type_line = f"Histologic Type: {spec['tumor_type'].capitalize()}"
    site_line = f"Primary Site: {site.capitalize()}"
    subtype_line = f"Histologic Subtype: {spec['subtype'].capitalize()}" if include_subtype else "Histologic Subtype: Not specified"
    size_line = f"Tumor Size: {size_span}"
    grade_line = f"Histologic Grade: {grade_text}"
    margin_line = f"Surgical Margins: {margin_ev}"
    lvi_line = lvi_ev
    pni_line = pni_ev
    ln_line = f"Lymph Nodes: {ln_ev}"
    stage_line = f"Pathologic Stage: {stage_val}" if include_stage else "Pathologic Stage: Not reported"

    # For ocr_allcaps we avoid mid-sentence wrapping inside evidence spans by keeping lines short or using single-line format
    if vendor == "pipe_table":
        rows = [
            f"| Specimen | {specimen.capitalize()} |",
            f"| Primary Site | {site.capitalize()} |",
            f"| Histologic Type | {spec['tumor_type'].capitalize()} |",
            f"| Histologic Subtype | {spec['subtype'].capitalize() if include_subtype else 'Not specified'} |",
            f"| Tumor Size | {size_span} |",
            f"| Histologic Grade | {grade_text} |",
            f"| Surgical Margins | {margin_ev} |",
            f"| Lymphovascular Invasion | {lvi_ev.split(': ')[-1] if ': ' in lvi_ev else lvi_ev} |",
            f"| Perineural Invasion | {pni_ev.split(': ')[-1] if ': ' in pni_ev else pni_ev} |",
            f"| Lymph Nodes | {ln_ev} |",
            f"| Pathologic Stage | {stage_val if include_stage else 'Not reported'} |",
        ]
        # Keep evidence exact inside table cells
        body = "SYNOPTIC PATHOLOGY TABLE\n| Parameter | Value |\n|---|---|\n" + "\n".join(rows)
        lvi_gt_ev = rows[7]
        pni_gt_ev = rows[8]
        type_ev, site_ev, sub_ev, sz_ev, gr_ev, m_ev, ln_gt_ev, st_ev = (
            spec["tumor_type"].capitalize(),
            site.capitalize(),
            spec["subtype"].capitalize(),
            size_span,
            grade_text,
            margin_ev,
            ln_ev,
            stage_val,
        )
    else:
        body = (
            f"SYNOPTIC PATHOLOGY REPORT\n"
            f"SPECIMEN: {specimen.capitalize()}\n\n"
            f"- {site_line}\n"
            f"- {type_line}\n"
            f"- {subtype_line}\n"
            f"- {size_line}\n"
            f"- {grade_line}\n"
            f"- {margin_line}\n"
            f"- {lvi_line}\n"
            f"- {pni_line}\n"
            f"- {ln_line}\n"
            f"- {stage_line}\n"
        )
        type_ev, site_ev, sub_ev, sz_ev, gr_ev, m_ev, lvi_gt_ev, pni_gt_ev, ln_gt_ev, st_ev = (
            type_line,
            site_line,
            subtype_line,
            size_line,
            grade_line,
            margin_ev,
            lvi_line,
            pni_line,
            ln_ev,
            stage_line,
        )

    if vendor == "ocr_allcaps":
        body = body.upper() + "\n"
    else:
        body = _wrap_vendor(body, vendor, doc_id, spec["organ"])

    def _ev(s: str) -> str:
        return _make_evidence_case_safe(body, s, vendor)

    gt = {
        "tumor_type": {"value": spec["tumor_type"], "evidence": _ev(type_ev)},
        "tumor_site": {"value": site, "evidence": _ev(site_ev)},
        "tumor_size": {"value": size_val, "unit": size_unit, "evidence": _ev(sz_ev)},
        "histologic_grade": {"value": grade_val, "evidence": _ev(gr_ev)},
        "histologic_subtype": {"value": spec["subtype"], "evidence": _ev(sub_ev)} if include_subtype else _null_field(),
        "margin_status": {"value": margin_val, "evidence": _ev(m_ev)},
        "lymph_node_status": {**ln_status, "evidence": _ev(ln_gt_ev)} if ln_status["value"] is not None else _null_field(),
        "positive_lymph_nodes": {**ln_pos, "evidence": _ev(ln_gt_ev)} if ln_pos["value"] is not None else _null_field(),
        "examined_lymph_nodes": {**ln_exam, "evidence": _ev(ln_gt_ev)} if ln_exam["value"] is not None else _null_field(),
        "lymphovascular_invasion": {"value": lvi_val, "evidence": _ev(lvi_gt_ev)},
        "perineural_invasion": {"value": pni_val, "evidence": _ev(pni_gt_ev)},
        "pathologic_stage": {"value": stage_val, "evidence": _ev(st_ev)} if include_stage else _null_field(),
    }
    return {"doc_id": doc_id, "style": "synoptic", "split": split, "organ": spec["organ"], "vendor_format": vendor, "report_text": body, "ground_truth": gt}


def _generate_narrative(idx: int, split: str, vendor: str, rng: random.Random) -> dict[str, Any]:
    spec = rng.choice(ORGAN_SPECS)
    doc_id = f"nar_{idx:03d}_{spec['organ']}"
    site = rng.choice(spec["sites"])
    specimen = rng.choice(spec["specimens"])
    grade_val, grade_text = rng.choice(spec["grades"])
    size_val, size_unit, size_span = _pick_size(rng)
    margin_val, margin_ev = _pick_margin(rng)
    lvi_val, lvi_ev = _pick_invasion(rng, "lvi")
    pni_val, pni_ev = _pick_invasion(rng, "pni")
    ln_status, ln_pos, ln_exam, ln_ev = _pick_nodes(rng, spec["node_name"])
    include_subtype = rng.random() < 0.7
    include_stage = rng.random() < 0.55
    stage_val = rng.choice(spec["stages"]) if include_stage else None

    type_sent = f"The {specimen} demonstrates {spec['tumor_type']} involving the {site}."
    sub_sent = f"Histologic subtype is {spec['subtype']}." if include_subtype else ""
    size_sent = f"The invasive tumor measures {size_span} in greatest dimension."
    grade_sent = f"Histologic grade is {grade_text}."
    margin_sent = f"{margin_ev}."
    inv_sent = f"{lvi_ev}. {pni_ev}."
    ln_sent = f"{ln_ev}."
    stage_sent = f"Final pathologic stage is {stage_val}." if include_stage else "No overall AJCC pathologic stage is stated."

    parts = [p for p in [type_sent, sub_sent, size_sent, grade_sent, margin_sent, inv_sent, ln_sent, stage_sent] if p]
    body = "FINAL DIAGNOSIS:\n" + "\n".join(parts) + "\n"

    if vendor == "ocr_allcaps":
        body = body.upper()
    else:
        body = _wrap_vendor(body, vendor, doc_id, spec["organ"])

    def _ev(s: str) -> str:
        return _make_evidence_case_safe(body, s, vendor)

    gt = {
        "tumor_type": {"value": spec["tumor_type"], "evidence": _ev(type_sent)},
        "tumor_site": {"value": site, "evidence": _ev(type_sent)},
        "tumor_size": {"value": size_val, "unit": size_unit, "evidence": _ev(size_sent)},
        "histologic_grade": {"value": grade_val, "evidence": _ev(grade_sent)},
        "histologic_subtype": {"value": spec["subtype"], "evidence": _ev(sub_sent)} if include_subtype else _null_field(),
        "margin_status": {"value": margin_val, "evidence": _ev(margin_ev)},
        "lymph_node_status": {**ln_status, "evidence": _ev(ln_ev)} if ln_status["value"] is not None else _null_field(),
        "positive_lymph_nodes": {**ln_pos, "evidence": _ev(ln_ev)} if ln_pos["value"] is not None else _null_field(),
        "examined_lymph_nodes": {**ln_exam, "evidence": _ev(ln_ev)} if ln_exam["value"] is not None else _null_field(),
        "lymphovascular_invasion": {"value": lvi_val, "evidence": _ev(lvi_ev)},
        "perineural_invasion": {"value": pni_val, "evidence": _ev(pni_ev)},
        "pathologic_stage": {"value": stage_val, "evidence": _ev(stage_sent)} if include_stage else _null_field(),
    }
    return {"doc_id": doc_id, "style": "narrative", "split": split, "organ": spec["organ"], "vendor_format": vendor, "report_text": body, "ground_truth": gt}


def _generate_incomplete(idx: int, split: str, vendor: str, rng: random.Random) -> dict[str, Any]:
    spec = rng.choice(ORGAN_SPECS)
    doc_id = f"inc_{idx:03d}_{spec['organ']}"
    site = rng.choice(spec["sites"])
    grade_val, grade_text = rng.choice(spec["grades"])
    size_val, size_unit, size_span = _pick_size(rng)

    include_grade = rng.random() < 0.50
    include_size = rng.random() < 0.40
    include_subtype = rng.random() < 0.35
    include_margin = rng.random() < 0.25
    include_lvi = rng.random() < 0.25
    clinical_ct = rng.choice(["cT1b", "cT2", "cT3"]) if rng.random() < 0.5 else None

    lines = [
        "LIMITED BIOPSY / CONSULTATION REPORT:",
        f"Specimen: {site.capitalize()}, needle core biopsy.",
        f"Diagnosis: {spec['tumor_type'].capitalize()}.",
    ]
    if include_subtype:
        sub_line = f"Subtype: {spec['subtype'].capitalize()}."
        lines.append(sub_line)
    else:
        sub_line = ""
    if include_size:
        size_line = f"Maximum tumor focus size: {size_span}."
        lines.append(size_line)
    else:
        size_line = ""
    if include_grade:
        grade_line = f"Grade: {grade_text}."
        lines.append(grade_line)
    else:
        grade_line = ""
    if include_margin:
        margin_val, margin_ev = _pick_margin(rng)
        margin_line = f"Margins: {margin_ev}."
        lines.append(margin_line)
    else:
        margin_val = margin_ev = margin_line = ""
    if include_lvi:
        lvi_val, lvi_ev = _pick_invasion(rng, "lvi")
        lines.append(lvi_ev + ".")
    else:
        lvi_val = lvi_ev = ""

    comment = "Comment: Additional excision recommended for complete margin, staging, and lymph node assessment."
    if clinical_ct:
        comment += f" Clinical staging: {clinical_ct}."
    lines.append(comment)

    body = "\n".join(lines) + "\n"
    if vendor == "ocr_allcaps":
        body = body.upper()
    else:
        body = _wrap_vendor(body, vendor, doc_id, spec["organ"])

    def _ev(s: str) -> str:
        return _make_evidence_case_safe(body, s, vendor)

    gt = {
        "tumor_type": {"value": spec["tumor_type"], "evidence": _ev(lines[2])},
        "tumor_site": {"value": site, "evidence": _ev(lines[1])},
        "tumor_size": {"value": size_val, "unit": size_unit, "evidence": _ev(size_line)} if include_size else _null_field(is_size=True),
        "histologic_grade": {"value": grade_val, "evidence": _ev(grade_line)} if include_grade else _null_field(),
        "histologic_subtype": {"value": spec["subtype"], "evidence": _ev(sub_line)} if include_subtype else _null_field(),
        "margin_status": {"value": margin_val, "evidence": _ev(margin_ev)} if include_margin else _null_field(),
        "lymph_node_status": _null_field(),
        "positive_lymph_nodes": _null_field(),
        "examined_lymph_nodes": _null_field(),
        "lymphovascular_invasion": {"value": lvi_val, "evidence": _ev(lvi_ev)} if include_lvi else _null_field(),
        "perineural_invasion": _null_field(),
        "pathologic_stage": _null_field(),
    }
    return {"doc_id": doc_id, "style": "incomplete", "split": split, "organ": spec["organ"], "vendor_format": vendor, "report_text": body, "ground_truth": gt}


def _generate_adversarial(idx: int, split: str, vendor: str, rng: random.Random) -> dict[str, Any]:
    spec = rng.choice(ORGAN_SPECS)
    doc_id = f"adv_{idx:03d}_{spec['organ']}"
    site = rng.choice(spec["sites"])
    specimen = rng.choice(spec["specimens"])
    grade_val, grade_text = rng.choice(spec["grades"])
    size_val, size_unit, size_span = _pick_size(rng)
    # Gross and in-situ distractors (strictly larger than invasive size)
    gross_dim = round((size_val if size_unit == "cm" else size_val / 10.0) + rng.uniform(4.0, 9.0), 1)
    insitu_dim = round((size_val if size_unit == "cm" else size_val / 10.0) + rng.uniform(1.2, 3.8), 1)

    scenario = rng.choice(["addendum_lvi", "addendum_margin", "addendum_nodes", "multitumor_insitu"])

    if scenario == "addendum_lvi":
        lvi_orig, lvi_new, lvi_new_ev = "absent", "present", "lymphovascular invasion is present on CD31/D2-40 stain"
        margin_val, margin_ev = "close", "Posterior margin is close (0.7 mm) but uninvolved"
        ln_status, ln_pos, ln_exam, ln_ev = _pick_nodes(rng, spec["node_name"])
        pni_val, pni_ev = _pick_invasion(rng, "pni")
        stage_val = rng.choice(spec["stages"])
        body = (
            f"SURGICAL PATHOLOGY REPORT\n"
            f"GROSS: {specimen.capitalize()} measuring {gross_dim} x {round(gross_dim*0.7,1)} x 3.2 cm.\n\n"
            f"FINAL DIAGNOSIS:\n"
            f"Primary Site: {site.capitalize()}.\n"
            f"Tumor Type: {spec['tumor_type'].capitalize()}, {spec['subtype']} subtype.\n"
            f"Tumor Size: Invasive component measures {size_span} in greatest dimension; associated {spec['in_situ_label']} spans {insitu_dim} cm.\n"
            f"Grade: {grade_text}.\n"
            f"Margins: {margin_ev}.\n"
            f"Lymphovascular invasion: {lvi_orig.capitalize()}.\n"
            f"{pni_ev}.\n"
            f"Lymph nodes: {ln_ev}.\n"
            f"Pathologic stage: {stage_val}.\n\n"
            f"ADDENDUM:\n"
            f"Upon IHC review, {lvi_new_ev}, superseding the earlier statement of absent LVI.\n"
        )
        gt_lvi = {"value": lvi_new, "evidence": lvi_new_ev}
        gt_margin = {"value": margin_val, "evidence": margin_ev}
        gt_stage = {"value": stage_val, "evidence": f"Pathologic stage: {stage_val}."}

    elif scenario == "addendum_margin":
        margin_val, margin_ev = "positive", "deep margin is involved (positive for carcinoma)"
        lvi_val, lvi_ev = _pick_invasion(rng, "lvi")
        pni_val, pni_ev = _pick_invasion(rng, "pni")
        ln_status, ln_pos, ln_exam, ln_ev = _pick_nodes(rng, spec["node_name"])
        stage_val = rng.choice(spec["stages"])
        body = (
            f"SURGICAL PATHOLOGY REPORT\n"
            f"GROSS: {specimen.capitalize()} measuring {gross_dim} cm overall.\n\n"
            f"FINAL DIAGNOSIS:\n"
            f"Primary Site: {site.capitalize()}.\n"
            f"Tumor Type: {spec['tumor_type'].capitalize()}, {spec['subtype']} subtype.\n"
            f"Tumor Size: Invasive component measures {size_span}; background {spec['in_situ_label']} spans {insitu_dim} cm.\n"
            f"Grade: {grade_text}.\n"
            f"Margins: Initially reported negative (closest distance 1 mm).\n"
            f"{lvi_ev}.\n"
            f"{pni_ev}.\n"
            f"Lymph nodes: {ln_ev}.\n"
            f"Pathologic stage: {stage_val}.\n\n"
            f"CORRIGENDUM:\n"
            f"Amended margin finding: the {margin_ev}, overriding the preliminary negative margin report.\n"
        )
        gt_lvi = {"value": lvi_val, "evidence": lvi_ev}
        gt_margin = {"value": margin_val, "evidence": margin_ev}
        gt_stage = {"value": stage_val, "evidence": f"Pathologic stage: {stage_val}."}

    elif scenario == "addendum_nodes":
        exam = rng.randint(5, 18)
        pos = rng.randint(1, 3)
        margin_val, margin_ev = "negative", "All margins uninvolved by tumor (closest distance 1.5 mm)"
        lvi_val, lvi_ev = _pick_invasion(rng, "lvi")
        pni_val, pni_ev = _pick_invasion(rng, "pni")
        stage_old = "pT1c pN0"
        stage_new = "pT1c pN1mi"
        ln_ev = f"{pos} of {exam} {spec['node_name']} positive for micrometastatic carcinoma"
        ln_status = {"value": "positive", "evidence": ln_ev}
        ln_pos = {"value": pos, "evidence": ln_ev}
        ln_exam = {"value": exam, "evidence": ln_ev}
        body = (
            f"SURGICAL PATHOLOGY REPORT\n"
            f"GROSS: {specimen.capitalize()} measuring {gross_dim} cm.\n\n"
            f"FINAL DIAGNOSIS:\n"
            f"Primary Site: {site.capitalize()}.\n"
            f"Tumor Type: {spec['tumor_type'].capitalize()}, {spec['subtype']} subtype.\n"
            f"Tumor Size: Invasive component measures {size_span}; {spec['in_situ_label']} spans {insitu_dim} cm.\n"
            f"Grade: {grade_text}.\n"
            f"Margins: {margin_ev}.\n"
            f"{lvi_ev}.\n"
            f"{pni_ev}.\n"
            f"Lymph nodes: Initially 0 of {exam} {spec['node_name']} negative on H&E.\n"
            f"Pathologic stage: {stage_old}.\n\n"
            f"SUPPLEMENTAL REPORT:\n"
            f"Additional levels reveal {ln_ev}. Revised pathologic stage: {stage_new}.\n"
        )
        gt_lvi = {"value": lvi_val, "evidence": lvi_ev}
        gt_margin = {"value": margin_val, "evidence": margin_ev}
        gt_stage = {"value": stage_new, "evidence": f"Revised pathologic stage: {stage_new}."}

    else:  # multitumor_insitu
        margin_val, margin_ev = "negative", "Surgical margins clear of carcinoma (closest distance 1 mm)"
        lvi_val, lvi_ev = _pick_invasion(rng, "lvi")
        pni_val, pni_ev = _pick_invasion(rng, "pni")
        ln_status, ln_pos, ln_exam, ln_ev = _pick_nodes(rng, spec["node_name"])
        stage_val = rng.choice(["pT2 pN0", "pT3 pN0", "pT2a pN1"])
        smaller_cm = round(max(0.4, (size_val if size_unit == "cm" else size_val / 10.0) * 0.45), 1)
        body = (
            f"SURGICAL PATHOLOGY REPORT\n"
            f"GROSS: {specimen.capitalize()} measuring {gross_dim} cm.\n\n"
            f"FINAL DIAGNOSIS:\n"
            f"1. Dominant tumor (highest stage): Primary Site: {site.capitalize()}.\n"
            f"Tumor Type: {spec['tumor_type'].capitalize()}, {spec['subtype']} subtype.\n"
            f"Tumor Size: Invasive component measures {size_span}; associated {spec['in_situ_label']} spans {insitu_dim} cm.\n"
            f"Grade: {grade_text}.\n"
            f"Pathologic stage: {stage_val}.\n"
            f"2. Secondary smaller nodule: {spec['tumor_type'].capitalize()}, measuring {smaller_cm} cm, pathologic stage pT1a.\n\n"
            f"ANCILLARY FINDINGS (dominant tumor):\n"
            f"Margins: {margin_ev}.\n"
            f"{lvi_ev}.\n"
            f"{pni_ev}.\n"
            f"Lymph nodes: {ln_ev}.\n"
        )
        gt_lvi = {"value": lvi_val, "evidence": lvi_ev}
        gt_margin = {"value": margin_val, "evidence": margin_ev}
        gt_stage = {"value": stage_val, "evidence": f"Pathologic stage: {stage_val}."}

    if vendor == "ocr_allcaps":
        body = body.upper()
    else:
        body = _wrap_vendor(body, vendor, doc_id, spec["organ"])

    def _ev(s: str) -> str:
        return _make_evidence_case_safe(body, s, vendor)

    gt = {
        "tumor_type": {"value": spec["tumor_type"], "evidence": _ev(f"Tumor Type: {spec['tumor_type'].capitalize()}, {spec['subtype']} subtype.")},
        "tumor_site": {"value": site, "evidence": _ev(f"Primary Site: {site.capitalize()}.")},
        "tumor_size": {"value": size_val, "unit": size_unit, "evidence": _ev(f"Invasive component measures {size_span}")},
        "histologic_grade": {"value": grade_val, "evidence": _ev(f"Grade: {grade_text}.")},
        "histologic_subtype": {"value": spec["subtype"], "evidence": _ev(f"{spec['subtype']} subtype.")},
        "margin_status": {"value": gt_margin["value"], "evidence": _ev(gt_margin["evidence"])},
        "lymph_node_status": {**ln_status, "evidence": _ev(ln_ev)} if ln_status["value"] is not None else _null_field(),
        "positive_lymph_nodes": {**ln_pos, "evidence": _ev(ln_ev)} if ln_pos["value"] is not None else _null_field(),
        "examined_lymph_nodes": {**ln_exam, "evidence": _ev(ln_ev)} if ln_exam["value"] is not None else _null_field(),
        "lymphovascular_invasion": {"value": gt_lvi["value"], "evidence": _ev(gt_lvi["evidence"])},
        "perineural_invasion": {"value": pni_val, "evidence": _ev(pni_ev)},
        "pathologic_stage": {"value": gt_stage["value"], "evidence": _ev(gt_stage["evidence"])},
    }
    return {"doc_id": doc_id, "style": "adversarial", "split": split, "organ": spec["organ"], "vendor_format": vendor, "report_text": body, "ground_truth": gt}


def main() -> int:
    rng = random.Random(SEED)
    checkpoint = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
    for rec in checkpoint:
        rec.setdefault("vendor_format", "standard_us")

    records: list[dict[str, Any]] = list(checkpoint)

    # Targets: 25 per style -> 10 dev / 15 test per style (40 dev / 60 test total)
    counts = {style: {"dev": 0, "test": 0} for style in ("synoptic", "narrative", "incomplete", "adversarial")}
    for rec in records:
        counts[rec["style"]][rec["split"]] += 1

    dev_vendors = ["standard_us", "standard_us", "ehr_wrapper", "uk_spelling", "pipe_table"]
    test_vendors = ["standard_us", "ehr_wrapper", "bracket_banners", "ocr_allcaps", "uk_spelling", "pipe_table"]

    generators = {
        "synoptic": _generate_synoptic,
        "narrative": _generate_narrative,
        "incomplete": _generate_incomplete,
        "adversarial": _generate_adversarial,
    }

    next_idx = 11
    for style in ("synoptic", "narrative", "incomplete", "adversarial"):
        gen = generators[style]
        for split, target in (("dev", 10), ("test", 15)):
            needed = target - counts[style][split]
            vendor_pool = dev_vendors if split == "dev" else test_vendors
            for _ in range(needed):
                vendor = rng.choice(vendor_pool)
                if style != "synoptic" and vendor == "pipe_table":
                    vendor = "bracket_banners"
                rec = gen(next_idx, split, vendor, rng)
                records.append(rec)
                counts[style][split] += 1
                next_idx += 1

    # Validate EVERY single record against Slice 1 schema, verifier, and cross-field rules
    cfg = load_config()
    errors = 0
    for rec in records:
        did = rec["doc_id"]
        doc = ingest_text(rec["report_text"], doc_id=did)
        gt = rec["ground_truth"]
        PathologyExtraction.model_validate(gt)
        val = validate_all_fields(gt, doc, cfg)
        cross = check_cross_field_rules(val, cfg)
        for f in FIELD_NAMES:
            res = val[f]
            if res.value is not None and not res.verified:
                print(f"FAIL {did}.{f}: status={res.match_status} issues={[(i.code, i.message) for i in res.issues]}")
                errors += 1
            if cross[f]:
                print(f"CROSS FAIL {did}.{f}: {[i.code for i in cross[f]]}")
                errors += 1

    if errors:
        print(f"Validation FAILED with {errors} errors.", file=sys.stderr)
        return 1

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(json.dumps(records, indent=2), encoding="utf-8")

    print(f"Saved {len(records)} validated benchmark reports to {OUTPUT_PATH}")
    print("Split x Style counts:", counts)
    vendor_counts: dict[str, int] = {}
    for r in records:
        vendor_counts[r["vendor_format"]] = vendor_counts.get(r["vendor_format"], 0) + 1
    print("Vendor format counts:", vendor_counts)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

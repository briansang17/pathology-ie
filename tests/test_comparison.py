"""Unit tests for the unified apples-to-apples TCGA-242 comparison module."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from pathology_ie.comparison import (
    SHARED_TCGA_FIELDS,
    canonicalize_shared_value,
    convert_pathology_ie_result,
    load_tcga242_cases,
    map_tcga242_gold_to_shared,
    paired_comparison_stats,
    parse_pathology_text_prediction,
    score_shared_predictions,
    select_stratified_tcga_cases,
    shared_values_match,
)


def test_map_tcga242_gold_to_shared() -> None:
    payload = {
        "_meta": {"filename": "TCGA-AB-1234.txt"},
        "cancer_data": {
            "histology": "Infiltrating ductal carcinoma",
            "grade": 2,
            "tumor_size": 24,  # mm in TCGA-242 gold
            "margins": [{"margin_involved": False}, {"margin_involved": False}],
            "lymphovascular_invasion": True,
            "perineural_invasion": False,
            "regional_lymph_node": [{"involved": 1, "examined": 10}, {"involved": 1, "examined": 4}],
            "pathologic_stage_group": "IIA",
        },
    }
    gold = map_tcga242_gold_to_shared(payload)
    assert gold is not None
    assert set(gold.keys()) == set(SHARED_TCGA_FIELDS)
    assert gold["tumor_type"]["value"] == "Infiltrating ductal carcinoma"
    assert gold["histologic_grade"]["value"] == "G2"
    assert gold["tumor_size"]["value"] == 24.0
    assert gold["margin_status"] == {"status": "absent", "value": "negative"}
    assert gold["lymphovascular_invasion"] == {"status": "present", "value": "present"}
    assert gold["perineural_invasion"] == {"status": "absent", "value": "absent"}
    assert gold["positive_lymph_nodes"] == {"status": "present", "value": 2}
    assert gold["examined_lymph_nodes"] == {"status": "present", "value": 14}
    assert gold["pathologic_stage"] == {"status": "present", "value": "IIA"}


def test_parse_pathology_text_compact_and_json() -> None:
    compact = "\n".join(
        [
            'histology: present=Invasive ductal carcinoma | "Invasive ductal carcinoma"',
            'histologic_grade: present=2 | "Grade 2"',
            'tumor_size: present=2.4 cm | "2.4 cm"',
            'margins: absent | "Margins free of tumor"',
            'lymphovascular_invasion: present | "LVI present"',
            'perineural_invasion: unknown',
            'lymph_nodes_positive: present=2 | "2/14 nodes"',
            'lymph_nodes_examined: present=14 | "2/14 nodes"',
            'pathologic_stage: present=IIA | "Stage IIA"',
            "END",
        ]
    )
    parsed = parse_pathology_text_prediction(compact)
    assert parsed["parse_valid"] is True
    f = parsed["fields"]
    assert f["tumor_type"]["value"] == "invasive ductal carcinoma"
    assert f["tumor_type"]["evidence"] == "Invasive ductal carcinoma"
    assert f["histologic_grade"]["value"] == "G2"
    assert f["histologic_grade"]["evidence"] == "Grade 2"
    assert f["tumor_size"]["value"] == 24.0
    assert f["margin_status"]["value"] == "negative"
    assert f["lymphovascular_invasion"]["value"] == "present"
    assert f["perineural_invasion"]["value"] is None
    assert f["positive_lymph_nodes"]["value"] == 2
    assert f["examined_lymph_nodes"]["value"] == 14

    json_pred = json.dumps(
        {
            "histology": {"status": "present", "value": "adenocarcinoma", "evidence": "adenocarcinoma"},
            "tumor_size": {"status": "present", "value": 3.0, "unit": "cm", "evidence": "3.0 cm"},
            "margins": {"status": "absent", "value": None, "evidence": "margins negative"},
        }
    )
    parsed_j = parse_pathology_text_prediction(json_pred)
    assert parsed_j["parse_valid"] is True
    assert parsed_j["fields"]["tumor_size"]["value"] == 30.0
    assert parsed_j["fields"]["margin_status"]["value"] == "negative"


def test_canonicalize_and_shared_values_match() -> None:
    assert canonicalize_shared_value("histologic_grade", "well differentiated") == "G1"
    assert canonicalize_shared_value("histologic_grade", "Grade III") == "G3"
    assert shared_values_match("tumor_size", 24.0, "2.5 cm") is True  # within 1.5 mm
    assert shared_values_match("tumor_size", 24.0, "3.0 cm") is False
    assert shared_values_match("tumor_type", "Infiltrating ductal carcinoma", "IDC") is True
    assert shared_values_match("margin_status", "negative", "R0") is True
    assert shared_values_match("pathologic_stage", "IIA", "pT2 pN1 (Stage IIA)") is True


def test_convert_ie_score_and_paired_stats(tmp_path: Path) -> None:
    zpath = tmp_path / "synthetic_tcga.zip"
    split_path = tmp_path / "split.json"
    with zipfile.ZipFile(zpath, "w") as zf:
        for idx, (fname, size_mm, grade) in enumerate(
            [("tcga1_1.txt", 24, 2), ("tcga1_2.txt", 35, 3)], start=1
        ):
            zf.writestr(
                f"tcga/reports/{fname}",
                f"patient_filename: TCGA-AA-000{idx}\ntext: Invasive ductal carcinoma, Grade {grade}, size {size_mm/10:.1f} cm, margins negative.",
            )
            zf.writestr(
                f"tcga/annotations/gold/1/{fname.replace('.txt', '.json')}",
                json.dumps(
                    {
                        "_meta": {"filename": fname},
                        "cancer_data": {
                            "histology": "Invasive ductal carcinoma",
                            "grade": grade,
                            "tumor_size": size_mm,
                            "margins": [{"margin_involved": False}],
                        },
                    }
                ),
            )
    split_path.write_text(json.dumps({"final_report_ids": ["tcga1_1.txt", "tcga1_2.txt"]}), encoding="utf-8")

    cases = load_tcga242_cases(zpath, split_json_path=split_path, split="final")
    assert len(cases) == 2
    assert len(select_stratified_tcga_cases(cases, 1, seed=42)) == 1

    # System A: perfect via pathology_ie converter
    preds_a = {}
    for c in cases:
        g = c["gold"]
        ie_res = {
            "status": "ok",
            "fields": {
                "tumor_type": {"value": "invasive ductal carcinoma", "evidence": "Invasive ductal carcinoma"},
                "histologic_grade": {"value": g["histologic_grade"]["value"], "evidence": f"Grade {g['histologic_grade']['value'][-1]}"},
                "tumor_size": {"value": g["tumor_size"]["value"], "unit": "mm", "evidence": f"{g['tumor_size']['value']/10:.1f} cm"},
                "margin_status": {"value": "negative", "evidence": "margins negative"},
            },
            "validation": {},
        }
        preds_a[c["report_id"]] = convert_pathology_ie_result(ie_res)

    # System B: misses size and hallucinates LVI on absent gold
    preds_b = {
        c["report_id"]: parse_pathology_text_prediction(
            'histology: present=Invasive ductal carcinoma | "Invasive ductal carcinoma"\n'
            'lymphovascular_invasion: present | "invented quote"\n'
            "END"
        )
        for c in cases
    }

    score_a = score_shared_predictions(cases, preds_a, system_name="ie_v3", latency_s_per_doc=40.0, n_boot=50)
    score_b = score_shared_predictions(cases, preds_b, system_name="pt_sft", latency_s_per_doc=7.5, n_boot=50)

    assert score_a["overall_accuracy"] == 1.0
    assert score_a["verified_f1"] == 1.0
    assert score_a["hallucination_rate_on_absent"] == 0.0
    assert score_b["overall_accuracy"] < score_a["overall_accuracy"]
    assert score_b["hallucination_rate_on_absent"] > 0.0

    stats = paired_comparison_stats(score_a, score_b, n_boot=50)
    assert stats["acc_delta_a_minus_b"] > 0.0
    assert stats["mcnemar_a_only"] > 0
    assert stats["mcnemar_b_only"] == 0

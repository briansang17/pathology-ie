"""Unit tests for Pydantic v2 schema coercions, per-field 'none' handling, and cm->mm post-processing."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from pathology_ie.schema import (
    FIELD_NAMES,
    PathologyExtraction,
    build_repair_schema,
    get_ollama_json_schema,
    postprocess_extraction_dict,
    postprocess_tumor_size,
)


@pytest.mark.parametrize("placeholder", ["", "  ", "N/A", "n/a", "not reported", "NOT STATED", "Unknown", "null"])
def test_missing_placeholder_coercions_to_null(placeholder: str) -> None:
    payload = {
        "tumor_type": {"value": placeholder, "evidence": "some quote"},
        "tumor_site": {"value": placeholder, "evidence": placeholder},
        "tumor_size": {"value": placeholder, "unit": "cm", "evidence": "2.0 cm"},
        "histologic_grade": {"value": placeholder, "evidence": "Grade 2"},
        "histologic_subtype": {"value": placeholder, "evidence": "acinar"},
        "margin_status": {"value": placeholder, "evidence": "Margins negative"},
        "lymph_node_status": {"value": placeholder, "evidence": "0/10"},
        "positive_lymph_nodes": {"value": placeholder, "evidence": "0/10"},
        "examined_lymph_nodes": {"value": placeholder, "evidence": "0/10"},
        "lymphovascular_invasion": {"value": placeholder, "evidence": "LVI absent"},
        "perineural_invasion": {"value": placeholder, "evidence": "PNI absent"},
        "pathologic_stage": {"value": placeholder, "evidence": "pT2N0"},
    }
    ext = PathologyExtraction.model_validate(payload)
    for name in FIELD_NAMES:
        field_obj = getattr(ext, name)
        assert field_obj.value is None, f"{name}.value should coerce to None for {placeholder!r}"
        assert field_obj.evidence is None, f"{name}.evidence must be None when value is None"
    assert ext.tumor_size.unit is None


def test_null_value_enforces_null_evidence_and_unit() -> None:
    payload = {f: {"value": None, "evidence": None} for f in FIELD_NAMES}
    payload["tumor_type"] = {"value": None, "evidence": "Invasive ductal carcinoma"}
    payload["tumor_size"] = {"value": None, "unit": "cm", "evidence": "2.4 cm"}
    ext = PathologyExtraction.model_validate(payload)
    assert ext.tumor_type.value is None
    assert ext.tumor_type.evidence is None
    assert ext.tumor_size.value is None
    assert ext.tumor_size.unit is None
    assert ext.tumor_size.evidence is None


def test_per_field_none_handling() -> None:
    ext = PathologyExtraction.model_validate(
        {
            "tumor_type": {"value": "none", "evidence": "Tumor type: none"},
            "tumor_site": {"value": "none", "evidence": "Site: none"},
            "tumor_size": {"value": "none", "unit": "cm", "evidence": "Size: none"},
            "histologic_grade": {"value": "none", "evidence": "Grade: none"},
            "histologic_subtype": {"value": "none", "evidence": "Subtype: none"},
            "margin_status": {"value": "none", "evidence": "Margin involvement: none"},
            "lymph_node_status": {"value": "none", "evidence": "Lymph node metastasis: none"},
            "positive_lymph_nodes": {"value": "none", "evidence": "Positive nodes: none"},
            "examined_lymph_nodes": {"value": "none", "evidence": "Examined nodes: none"},
            "lymphovascular_invasion": {"value": "none", "evidence": "LVI: none"},
            "perineural_invasion": {"value": "None identified", "evidence": "PNI: none identified"},
            "pathologic_stage": {"value": "none", "evidence": "Stage: none"},
        }
    )
    # Fields where "none" represents a real negative / zero finding
    assert ext.lymphovascular_invasion.value == "absent"
    assert ext.lymphovascular_invasion.evidence == "LVI: none"
    assert ext.perineural_invasion.value == "absent"
    assert ext.perineural_invasion.evidence == "PNI: none identified"
    assert ext.margin_status.value == "negative"
    assert ext.lymph_node_status.value == "negative"
    assert ext.positive_lymph_nodes.value == 0

    # Fields where "none" means not reported -> null (with evidence cleared)
    for null_field in (
        "tumor_type",
        "tumor_site",
        "tumor_size",
        "histologic_grade",
        "histologic_subtype",
        "examined_lymph_nodes",
        "pathologic_stage",
    ):
        obj = getattr(ext, null_field)
        assert obj.value is None, f"{null_field} should map 'none' -> None"
        assert obj.evidence is None


def test_invalid_enums_and_types_rejected() -> None:
    def _with_override(field: str, entry: dict) -> dict:
        base = {
            f: ({"value": None, "unit": None, "evidence": None} if f == "tumor_size" else {"value": None, "evidence": None})
            for f in FIELD_NAMES
        }
        base[field] = entry
        return base

    with pytest.raises(ValidationError):
        PathologyExtraction.model_validate(
            _with_override("histologic_grade", {"value": "G5", "evidence": "Grade 5"})
        )
    with pytest.raises(ValidationError):
        PathologyExtraction.model_validate(
            _with_override("margin_status", {"value": "involved", "evidence": "Margins involved"})
        )
    with pytest.raises(ValidationError):
        PathologyExtraction.model_validate(
            _with_override("tumor_size", {"value": 2.4, "unit": None, "evidence": "2.4 cm"})
        )
    with pytest.raises(ValidationError):
        PathologyExtraction.model_validate(
            _with_override("positive_lymph_nodes", {"value": -1, "evidence": "-1 nodes"})
        )
    with pytest.raises(ValidationError):
        PathologyExtraction.model_validate(
            _with_override("positive_lymph_nodes", {"value": True, "evidence": "positive"})
        )


def test_tumor_size_cm_to_mm_postprocessing() -> None:
    cm_out = postprocess_tumor_size({"value": 2.4, "unit": "cm", "evidence": "2.4 cm"})
    assert cm_out == {
        "value": 24.0,
        "unit": "mm",
        "evidence": "2.4 cm",
        "raw_value": 2.4,
        "raw_unit": "cm",
    }
    mm_out = postprocess_tumor_size({"value": 18, "unit": "mm", "evidence": "18 mm"})
    assert mm_out["value"] == 18.0
    assert mm_out["unit"] == "mm"
    assert mm_out["raw_unit"] == "mm"

    null_out = postprocess_tumor_size({"value": None, "unit": None, "evidence": None})
    assert null_out["value"] is None and null_out["unit"] is None

    full = postprocess_extraction_dict(
        {
            "tumor_size": {"value": 3.4, "unit": "cm", "evidence": "3.4 cm"},
            "tumor_type": "Invasive ductal carcinoma",  # malformed non-dict baseline output
            "histologic_grade": {"value": "G2", "evidence": "Grade 2"},
        }
    )
    assert full["tumor_size"]["value"] == 34.0
    assert full["tumor_size"]["unit"] == "mm"
    assert full["tumor_type"]["value"] is None
    assert full["tumor_type"]["raw_malformed"] == "Invasive ductal carcinoma"


def test_shallow_json_schema_and_repair_subset_schema() -> None:
    schema = get_ollama_json_schema(PathologyExtraction)
    assert set(schema["properties"].keys()) == set(FIELD_NAMES)
    assert set(schema["required"]) == set(FIELD_NAMES)
    for def_name, def_obj in schema["$defs"].items():
        assert "value" in def_obj["required"]
        assert "evidence" in def_obj["required"]
        if def_name == "TumorSizeField":
            assert "unit" in def_obj["required"]

    subset = build_repair_schema(["lymph_node_status", "positive_lymph_nodes", "examined_lymph_nodes"])
    subset_schema = get_ollama_json_schema(subset)
    assert set(subset_schema["properties"].keys()) == {
        "lymph_node_status",
        "positive_lymph_nodes",
        "examined_lymph_nodes",
    }
    assert set(subset_schema["required"]) == {
        "lymph_node_status",
        "positive_lymph_nodes",
        "examined_lymph_nodes",
    }
    parsed = subset.model_validate(
        {
            "lymph_node_status": {"value": "none", "evidence": "Nodes: none"},
            "positive_lymph_nodes": {"value": "none", "evidence": "Positive: none"},
            "examined_lymph_nodes": {"value": 12, "evidence": "12 nodes examined"},
        }
    )
    assert parsed.lymph_node_status.value == "negative"
    assert parsed.positive_lymph_nodes.value == 0
    assert parsed.examined_lymph_nodes.value == 12

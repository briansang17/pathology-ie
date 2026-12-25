"""Shallow Pydantic v2 pathology extraction schema, coercions, and post-processing."""

from __future__ import annotations

import re
from typing import Any, Literal, Sequence

from pydantic import BaseModel, ConfigDict, Field, create_model, field_validator, model_validator

FIELD_NAMES: tuple[str, ...] = (
    "tumor_type",
    "tumor_site",
    "tumor_size",
    "histologic_grade",
    "histologic_subtype",
    "margin_status",
    "lymph_node_status",
    "positive_lymph_nodes",
    "examined_lymph_nodes",
    "lymphovascular_invasion",
    "perineural_invasion",
    "pathologic_stage",
)

TumorSizeUnit = Literal["mm", "cm"]

HistologicGrade = Literal[
    "G1",
    "G2",
    "G3",
    "G4",
    "GX",
    "grade_group_1",
    "grade_group_2",
    "grade_group_3",
    "grade_group_4",
    "grade_group_5",
    "low",
    "high",
    "indeterminate",
]

MarginStatus = Literal["negative", "positive", "close", "indeterminate"]
LymphNodeStatus = Literal["negative", "positive", "indeterminate"]
InvasionStatus = Literal["present", "absent", "indeterminate"]

MISSING_PLACEHOLDERS = frozenset(
    {
        "",
        "n/a",
        "na",
        "not applicable",
        "not reported",
        "not stated",
        "not mentioned",
        "not specified",
        "not documented",
        "unknown",
        "null",
        "unreported",
        "n/r",
        "nr",
        "-",
        "--",
    }
)

NONE_TOKENS = frozenset({"none", "none identified", "none seen"})

GRADE_CANONICAL_MAP: dict[str, str] = {
    "g1": "G1",
    "g2": "G2",
    "g3": "G3",
    "g4": "G4",
    "gx": "GX",
    "grade_group_1": "grade_group_1",
    "grade_group_2": "grade_group_2",
    "grade_group_3": "grade_group_3",
    "grade_group_4": "grade_group_4",
    "grade_group_5": "grade_group_5",
    "grade group 1": "grade_group_1",
    "grade group 2": "grade_group_2",
    "grade group 3": "grade_group_3",
    "grade group 4": "grade_group_4",
    "grade group 5": "grade_group_5",
    "low": "low",
    "low grade": "low",
    "low-grade": "low",
    "high": "high",
    "high grade": "high",
    "high-grade": "high",
    "indeterminate": "indeterminate",
}

EVIDENCE_DESC = (
    "Exact verbatim text span copied from the report supporting value, or null if value is null."
)


def _normalize_token(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip()).lower()


def _coerce_missing_str(value: Any) -> Any:
    """Coerce empty/placeholder missing strings to None."""
    if value is None:
        return None
    if isinstance(value, str):
        norm = _normalize_token(value)
        if norm in MISSING_PLACEHOLDERS:
            return None
        return value.strip()
    return value


def _coerce_evidence(value: Any) -> str | None:
    coerced = _coerce_missing_str(value)
    if coerced is None:
        return None
    if isinstance(coerced, str):
        norm = _normalize_token(coerced)
        if norm in NONE_TOKENS:
            return None
        return coerced
    raise ValueError("evidence must be a string or null")


class _EvidenceValidatorBase(BaseModel):
    """Base mixin enforcing evidence coercion and `value is None => evidence is None`."""

    model_config = ConfigDict(extra="forbid")

    @field_validator("evidence", mode="before", check_fields=False)
    @classmethod
    def _clean_evidence(cls, v: Any) -> str | None:
        return _coerce_evidence(v)

    @model_validator(mode="after")
    def _enforce_null_evidence_invariant(self) -> "_EvidenceValidatorBase":
        if getattr(self, "value", None) is None:
            self.evidence = None  # type: ignore[attr-defined]
        return self


class StringField(_EvidenceValidatorBase):
    """Shallow string field where 'none' coerces to null."""

    value: str | None
    evidence: str | None = Field(description=EVIDENCE_DESC)

    @field_validator("value", mode="before")
    @classmethod
    def _clean_value(cls, v: Any) -> str | None:
        v = _coerce_missing_str(v)
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("string field cannot be a boolean")
        if isinstance(v, str):
            if _normalize_token(v) in NONE_TOKENS:
                return None
            return v
        raise ValueError(f"Expected string or null, got {type(v).__name__}")


class TumorSizeField(_EvidenceValidatorBase):
    """Shallow tumor size field; cm is converted to mm in post-processing."""

    value: float | None = Field(gt=0)
    unit: TumorSizeUnit | None
    evidence: str | None = Field(description=EVIDENCE_DESC)

    @field_validator("value", mode="before")
    @classmethod
    def _clean_value(cls, v: Any) -> float | None:
        v = _coerce_missing_str(v)
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("tumor_size.value cannot be a boolean")
        if isinstance(v, str):
            norm = _normalize_token(v)
            if norm in NONE_TOKENS:
                return None
            try:
                return float(v)
            except ValueError as exc:
                raise ValueError(f"Invalid numeric tumor_size.value: {v!r}") from exc
        if isinstance(v, (int, float)):
            return float(v)
        raise ValueError(f"Expected float or null for tumor_size.value, got {type(v).__name__}")

    @field_validator("unit", mode="before")
    @classmethod
    def _clean_unit(cls, v: Any) -> str | None:
        v = _coerce_missing_str(v)
        if v is None:
            return None
        if isinstance(v, str):
            norm = _normalize_token(v)
            if norm in NONE_TOKENS:
                return None
            if norm in {"mm", "millimeter", "millimeters"}:
                return "mm"
            if norm in {"cm", "centimeter", "centimeters"}:
                return "cm"
            return norm
        raise ValueError(f"Invalid tumor_size.unit: {v!r}")

    @model_validator(mode="after")
    def _check_value_unit_coupling(self) -> "TumorSizeField":
        if self.value is None:
            self.unit = None
            self.evidence = None
        elif self.unit is None:
            raise ValueError(
                "tumor_size.unit ('mm' or 'cm') is required when tumor_size.value is not null"
            )
        return self


class GradeField(_EvidenceValidatorBase):
    """Histologic grade field with strict canonical enum; 'none' coerces to null."""

    value: HistologicGrade | None
    evidence: str | None = Field(description=EVIDENCE_DESC)

    @field_validator("value", mode="before")
    @classmethod
    def _clean_value(cls, v: Any) -> str | None:
        v = _coerce_missing_str(v)
        if v is None:
            return None
        if isinstance(v, str):
            norm = _normalize_token(v)
            if norm in NONE_TOKENS:
                return None
            return GRADE_CANONICAL_MAP.get(norm, v.strip())
        raise ValueError(f"Expected histologic_grade enum string or null, got {type(v).__name__}")


class MarginField(_EvidenceValidatorBase):
    """Margin status field; 'none' (no margin involvement) coerces to 'negative'."""

    value: MarginStatus | None
    evidence: str | None = Field(description=EVIDENCE_DESC)

    @field_validator("value", mode="before")
    @classmethod
    def _clean_value(cls, v: Any) -> str | None:
        v = _coerce_missing_str(v)
        if v is None:
            return None
        if isinstance(v, str):
            norm = _normalize_token(v)
            if norm in NONE_TOKENS:
                return "negative"
            return norm
        raise ValueError(f"Expected margin_status enum string or null, got {type(v).__name__}")


class LymphNodeStatusField(_EvidenceValidatorBase):
    """Lymph node status field; 'none' (no nodal metastasis) coerces to 'negative'."""

    value: LymphNodeStatus | None
    evidence: str | None = Field(description=EVIDENCE_DESC)

    @field_validator("value", mode="before")
    @classmethod
    def _clean_value(cls, v: Any) -> str | None:
        v = _coerce_missing_str(v)
        if v is None:
            return None
        if isinstance(v, str):
            norm = _normalize_token(v)
            if norm in NONE_TOKENS:
                return "negative"
            return norm
        raise ValueError(f"Expected lymph_node_status enum string or null, got {type(v).__name__}")


class PositiveNodesField(_EvidenceValidatorBase):
    """Positive lymph node count; 'none' coerces to integer 0."""

    value: int | None = Field(ge=0)
    evidence: str | None = Field(description=EVIDENCE_DESC)

    @field_validator("value", mode="before")
    @classmethod
    def _clean_value(cls, v: Any) -> int | None:
        v = _coerce_missing_str(v)
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("positive_lymph_nodes.value cannot be a boolean")
        if isinstance(v, str):
            norm = _normalize_token(v)
            if norm in NONE_TOKENS:
                return 0
            if re.fullmatch(r"-?\d+", norm):
                return int(norm)
            raise ValueError(f"Expected integer for positive_lymph_nodes.value, got {v!r}")
        if isinstance(v, int):
            return v
        if isinstance(v, float) and v.is_integer():
            return int(v)
        raise ValueError(f"Expected integer or null for positive_lymph_nodes.value, got {v!r}")


class ExaminedNodesField(_EvidenceValidatorBase):
    """Examined lymph node count; 'none' coerces to null (ambiguous vs 0)."""

    value: int | None = Field(ge=0)
    evidence: str | None = Field(description=EVIDENCE_DESC)

    @field_validator("value", mode="before")
    @classmethod
    def _clean_value(cls, v: Any) -> int | None:
        v = _coerce_missing_str(v)
        if v is None:
            return None
        if isinstance(v, bool):
            raise ValueError("examined_lymph_nodes.value cannot be a boolean")
        if isinstance(v, str):
            norm = _normalize_token(v)
            if norm in NONE_TOKENS:
                return None
            if re.fullmatch(r"-?\d+", norm):
                return int(norm)
            raise ValueError(f"Expected integer for examined_lymph_nodes.value, got {v!r}")
        if isinstance(v, int):
            return v
        if isinstance(v, float) and v.is_integer():
            return int(v)
        raise ValueError(f"Expected integer or null for examined_lymph_nodes.value, got {v!r}")


class InvasionField(_EvidenceValidatorBase):
    """Lymphovascular / perineural invasion field; 'none' coerces to 'absent'."""

    value: InvasionStatus | None
    evidence: str | None = Field(description=EVIDENCE_DESC)

    @field_validator("value", mode="before")
    @classmethod
    def _clean_value(cls, v: Any) -> str | None:
        v = _coerce_missing_str(v)
        if v is None:
            return None
        if isinstance(v, str):
            norm = _normalize_token(v)
            if norm in NONE_TOKENS:
                return "absent"
            return norm
        raise ValueError(f"Expected invasion enum string or null, got {type(v).__name__}")


FIELD_MODELS: dict[str, type[_EvidenceValidatorBase]] = {
    "tumor_type": StringField,
    "tumor_site": StringField,
    "tumor_size": TumorSizeField,
    "histologic_grade": GradeField,
    "histologic_subtype": StringField,
    "margin_status": MarginField,
    "lymph_node_status": LymphNodeStatusField,
    "positive_lymph_nodes": PositiveNodesField,
    "examined_lymph_nodes": ExaminedNodesField,
    "lymphovascular_invasion": InvasionField,
    "perineural_invasion": InvasionField,
    "pathologic_stage": StringField,
}


class PathologyExtraction(BaseModel):
    """Top-level 12-field shallow extraction schema passed to Ollama constrained decoding.

    All 12 keys and their inner `value`/`evidence` (`unit` for tumor_size) keys are required
    in JSON Schema so Ollama's GBNF grammar always emits every field and evidence slot
    (with `null` allowed for unreported values).
    """

    model_config = ConfigDict(extra="forbid")

    tumor_type: StringField
    tumor_site: StringField
    tumor_size: TumorSizeField
    histologic_grade: GradeField
    histologic_subtype: StringField
    margin_status: MarginField
    lymph_node_status: LymphNodeStatusField
    positive_lymph_nodes: PositiveNodesField
    examined_lymph_nodes: ExaminedNodesField
    lymphovascular_invasion: InvasionField
    perineural_invasion: InvasionField
    pathologic_stage: StringField


def build_repair_schema(fields: Sequence[str]) -> type[BaseModel]:
    """Build a dynamic shallow Pydantic v2 model containing ONLY the targeted repair field(s)."""
    invalid = [f for f in fields if f not in FIELD_MODELS]
    if invalid:
        raise ValueError(f"Unknown field(s) requested for repair schema: {invalid}")
    field_defs: dict[str, Any] = {name: (FIELD_MODELS[name], ...) for name in fields}
    model_name = "Repair_" + "_".join(fields)
    return create_model(
        model_name,
        __config__=ConfigDict(extra="forbid"),
        **field_defs,
    )


def get_ollama_json_schema(model_cls: type[BaseModel] = PathologyExtraction) -> dict[str, Any]:
    """Return the Pydantic v2 JSON schema dict for Ollama's `format=` parameter."""
    return model_cls.model_json_schema()


def postprocess_tumor_size(field_data: Any) -> dict[str, Any]:
    """Convert tumor_size from cm to mm in post-processing while preserving raw value/unit."""
    if not isinstance(field_data, dict):
        return {
            "value": None,
            "unit": None,
            "evidence": None,
            "raw_value": field_data,
            "raw_unit": None,
        }
    val = field_data.get("value")
    unit = field_data.get("unit")
    evidence = field_data.get("evidence")
    if val is None:
        return {
            "value": None,
            "unit": None,
            "evidence": None,
            "raw_value": None,
            "raw_unit": None,
        }
    try:
        raw_val = float(val)
    except (TypeError, ValueError):
        return {
            "value": None,
            "unit": None,
            "evidence": evidence if isinstance(evidence, str) else None,
            "raw_value": val,
            "raw_unit": unit,
        }
    raw_unit = unit
    if raw_unit == "cm":
        value_mm = round(raw_val * 10.0, 4)
    elif raw_unit == "mm":
        value_mm = round(raw_val, 4)
    else:
        return {
            "value": raw_val,
            "unit": raw_unit,
            "evidence": evidence,
            "raw_value": raw_val,
            "raw_unit": raw_unit,
        }
    return {
        "value": value_mm,
        "unit": "mm",
        "evidence": evidence,
        "raw_value": raw_val,
        "raw_unit": raw_unit,
    }


def postprocess_extraction_dict(fields_dict: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Return a copy of all 12 fields with tumor_size normalized to mm (safe on malformed baseline entries)."""
    out: dict[str, dict[str, Any]] = {}
    for name in FIELD_NAMES:
        raw = fields_dict.get(name)
        if name == "tumor_size":
            out[name] = postprocess_tumor_size(raw)
        elif isinstance(raw, dict):
            out[name] = dict(raw)
        elif raw is None:
            out[name] = {"value": None, "evidence": None}
        else:
            out[name] = {"value": None, "evidence": None, "raw_malformed": raw}
    return out


def empty_field_dict(field_name: str) -> dict[str, Any]:
    """Return a null-initialized shallow field dict."""
    if field_name == "tumor_size":
        return {"value": None, "unit": None, "evidence": None}
    return {"value": None, "evidence": None}

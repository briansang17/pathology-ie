"""Configuration loading and local-only / no-cloud guardrails."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


class ConfigurationError(ValueError):
    """Raised when configuration violates local-only or schema invariants."""


class CloudModelForbiddenError(ConfigurationError):
    """Raised when a `:cloud` model tag or non-local endpoint is requested."""


def validate_local_model_tag(model_tag: str) -> str:
    """Reject empty tags or Ollama `:cloud` tags loudly."""
    tag = (model_tag or "").strip()
    if not tag:
        raise ConfigurationError("Model tag must be a non-empty string.")
    lowered = tag.lower()
    if ":cloud" in lowered or lowered.endswith("-cloud") or "/cloud" in lowered:
        raise CloudModelForbiddenError(
            f"Cloud model tag '{tag}' is forbidden; only local Ollama models are allowed."
        )
    return tag


def validate_local_ollama_url(base_url: str) -> str:
    """Ensure the Ollama endpoint points strictly to localhost."""
    parsed = urlparse(base_url)
    if parsed.scheme not in {"http", "https"}:
        raise ConfigurationError(f"Invalid Ollama base_url scheme: {base_url!r}")
    host = (parsed.hostname or "").lower()
    if host not in LOCAL_HOSTS:
        raise CloudModelForbiddenError(
            f"Non-local Ollama host '{host}' in '{base_url}' is forbidden; "
            "only local inference (localhost / 127.0.0.1 / ::1) is allowed."
        )
    return base_url.rstrip("/")


DEFAULT_BOILERPLATE_PATTERNS: list[str] = [
    r"\brecommended\s+for\b",
    r"\bcomplete\s+excision\s+recommended\b",
    r"\badditional\s+excision\s+recommended\b",
    r"\bpending\b",
    r"\belectronically\s+signed\b",
    r"\belectronically\s+authenticated\b",
    r"\bnot\s+stated\s+on\s+this\s+limited\b",
    r"\bfor\s+complete\s+(?:margin|staging|lymph\s+node)\b",
]


class ProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = "pathology-ie-slice1"
    config_version: str = "1.0.0"


class InferenceConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    temperature: float = 0.0
    seed: int = 42
    num_ctx: int = 4096
    expected_output_tokens_extraction: int = 1024
    expected_output_tokens_repair: int = 384
    chars_per_token_estimate: float = 3.0
    disable_thinking: bool = True

    @field_validator("temperature")
    @classmethod
    def _check_temp(cls, v: float) -> float:
        if v < 0.0:
            raise ValueError("temperature must be >= 0.0")
        return float(v)

    @field_validator("num_ctx")
    @classmethod
    def _check_num_ctx(cls, v: int) -> int:
        if v < 512:
            raise ValueError("num_ctx must be >= 512")
        return int(v)


class OllamaConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "http://127.0.0.1:11434"
    request_timeout_seconds: int = 180
    keep_alive: str = "10m"
    inference: InferenceConfig = Field(default_factory=InferenceConfig)

    @field_validator("base_url")
    @classmethod
    def _check_local_url(cls, v: str) -> str:
        return validate_local_ollama_url(v)


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tier: str
    tag: str
    approx_size_gb: float
    supports_thinking: bool = False
    notes: str = ""

    @field_validator("tag")
    @classmethod
    def _check_tag(cls, v: str) -> str:
        return validate_local_model_tag(v)


class ModelsConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    default_model: str
    registry: dict[str, ModelSpec]

    @field_validator("default_model")
    @classmethod
    def _check_default_tag(cls, v: str) -> str:
        return validate_local_model_tag(v)

    @model_validator(mode="after")
    def _check_default_in_registry(self) -> "ModelsConfig":
        if self.default_model not in self.registry:
            raise ConfigurationError(
                f"default_model '{self.default_model}' is not present in models.registry."
            )
        return self

    def get_model_spec(self, model_key_or_tag: str) -> ModelSpec:
        validate_local_model_tag(model_key_or_tag)
        if model_key_or_tag in self.registry:
            return self.registry[model_key_or_tag]
        for spec in self.registry.values():
            if spec.tag == model_key_or_tag:
                return spec
        raise ConfigurationError(
            f"Model '{model_key_or_tag}' is not configured in configs/config.yaml "
            f"(available: {sorted(self.registry.keys())})."
        )


class VerificationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    fuzzy_threshold: float = 90.0
    min_evidence_chars: int = 2
    size_tolerance_mm: float = 0.5


class AgentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_repair_attempts_per_field: int = 2
    coupled_field_groups: dict[str, list[str]] = Field(default_factory=dict)


class V2Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snap_threshold: float = 94.0
    boilerplate_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_BOILERPLATE_PATTERNS)
    )


class V3Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    snap_threshold: float = 94.0
    adaptive_num_ctx_tiers: list[int] = Field(default_factory=lambda: [4096, 8192])
    num_predict_extraction: int = 768
    num_predict_repair_single: int = 224
    num_predict_repair_batch: int = 384
    max_batch_repair_fields: int = 3
    single_pass_missed_finding: bool = True
    enable_grade_canonicalization: bool = True
    enable_missing_evidence_grounding: bool = True
    boilerplate_patterns: list[str] = Field(
        default_factory=lambda: list(DEFAULT_BOILERPLATE_PATTERNS)
    )


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    level: str = "INFO"
    json_format: bool = True


class AppConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project: ProjectConfig = Field(default_factory=ProjectConfig)
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    models: ModelsConfig
    verification: VerificationConfig = Field(default_factory=VerificationConfig)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    v2: V2Config = Field(default_factory=V2Config)
    v3: V3Config = Field(default_factory=V3Config)
    field_keywords: dict[str, list[str]]
    logging: LoggingConfig = Field(default_factory=LoggingConfig)


def default_config_path() -> Path:
    """Locate configs/config.yaml relative to the repository root."""
    return Path(__file__).resolve().parents[2] / "configs" / "config.yaml"


def load_config(path: str | Path | None = None) -> AppConfig:
    """Load and validate YAML configuration."""
    cfg_path = Path(path) if path is not None else default_config_path()
    if not cfg_path.exists():
        raise ConfigurationError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}
    return AppConfig.model_validate(raw)

"""Local Ollama inference client with strict context-window, think=False, and lifecycle guardrails."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Mapping, Protocol, Sequence

import httpx
import ollama

from .config import AppConfig, ModelSpec, validate_local_model_tag, validate_local_ollama_url

logger = logging.getLogger("pathology_ie.ollama")


class OllamaRuntimeError(RuntimeError):
    """Base error for local Ollama runtime failures."""


class OutputTruncatedError(OllamaRuntimeError):
    """Raised loudly when Ollama stops due to `num_predict` cap before finishing valid output."""

    def __init__(
        self,
        message: str,
        *,
        eval_count: int | None,
        num_predict: int,
        num_ctx: int,
    ) -> None:
        super().__init__(message)
        self.eval_count = eval_count
        self.num_predict = num_predict
        self.num_ctx = num_ctx


class ContextLengthExceededError(OllamaRuntimeError):
    """Raised loudly when prompt + expected output exceeds num_ctx (never truncate silently)."""

    def __init__(
        self,
        message: str,
        *,
        estimated_prompt_tokens: int,
        expected_output_tokens: int,
        num_ctx: int,
    ) -> None:
        super().__init__(message)
        self.estimated_prompt_tokens = estimated_prompt_tokens
        self.expected_output_tokens = expected_output_tokens
        self.num_ctx = num_ctx


@dataclass(frozen=True)
class RuntimeMetadata:
    """Reproducibility metadata attached to every extraction output."""

    ollama_version: str
    model_tag: str
    model_digest: str
    temperature: float
    seed: int
    num_ctx: int
    think_disabled: bool
    config_version: str
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "ollama_version": self.ollama_version,
            "model_tag": self.model_tag,
            "model_digest": self.model_digest,
            "temperature": self.temperature,
            "seed": self.seed,
            "num_ctx": self.num_ctx,
            "think_disabled": self.think_disabled,
            "config_version": self.config_version,
            "timestamp_utc": self.timestamp_utc,
        }


@dataclass(frozen=True)
class LLMCallResult:
    """Structured result from a single local Ollama chat call."""

    content: str
    model_tag: str
    model_digest: str
    ollama_version: str
    think_disabled: bool
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    done_reason: str | None = None
    latency_ms: float = 0.0
    estimated_prompt_tokens: int = 0


class LLMClientProtocol(Protocol):
    """Interface implemented by LocalOllamaClient and test doubles."""

    def get_runtime_metadata(self, model_key_or_tag: str) -> RuntimeMetadata: ...

    def chat(
        self,
        *,
        model_key_or_tag: str,
        messages: Sequence[Mapping[str, str]],
        response_schema: dict[str, Any] | None = None,
        expected_output_tokens: int | None = None,
    ) -> LLMCallResult: ...

    def unload_model(self, model_tag: str | None = None) -> None: ...


def estimate_prompt_tokens(
    messages: Sequence[Mapping[str, str]],
    *,
    chars_per_token: float = 3.0,
) -> int:
    """Conservative upper-bound token estimate for chat messages before sending to Ollama."""
    total_chars = 0
    total_words = 0
    for msg in messages:
        content = msg.get("content", "")
        total_chars += len(content)
        total_words += len(content.split())
    # Include chat-template framing overhead (~16 tokens per message + 32 base tokens)
    framing = 32 + 16 * len(messages)
    by_chars = math.ceil(total_chars / max(chars_per_token, 1.0))
    by_words = math.ceil(total_words * 1.35)
    return max(by_chars, by_words) + framing


class LocalOllamaClient:
    """Sequential, local-only Ollama client enforcing Slice 1 hardware & runtime rules."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.base_url = validate_local_ollama_url(config.ollama.base_url)
        self._client = ollama.Client(
            host=self.base_url,
            timeout=config.ollama.request_timeout_seconds,
        )
        self._http = httpx.Client(
            base_url=self.base_url,
            timeout=min(config.ollama.request_timeout_seconds, 30),
        )
        self._active_model: str | None = None
        self._ollama_version: str | None = None
        self._model_digests: dict[str, str] = {}
        self._thinking_capabilities: dict[str, bool] = {}

    @property
    def active_model(self) -> str | None:
        return self._active_model

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> "LocalOllamaClient":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def get_ollama_version(self) -> str:
        """Query local Ollama server version via /api/version."""
        if self._ollama_version is not None:
            return self._ollama_version
        try:
            resp = self._http.get("/api/version")
            resp.raise_for_status()
            data = resp.json()
            version = str(data.get("version") or "unknown")
            self._ollama_version = version
            return version
        except Exception as exc:
            raise OllamaRuntimeError(
                f"Could not connect to local Ollama at {self.base_url}: {exc}"
            ) from exc

    def _resolve_model_spec(self, model_key_or_tag: str) -> ModelSpec:
        validate_local_model_tag(model_key_or_tag)
        return self.config.models.get_model_spec(model_key_or_tag)

    def get_model_digest(self, model_key_or_tag: str) -> str:
        """Retrieve and cache the installed model digest from local Ollama."""
        spec = self._resolve_model_spec(model_key_or_tag)
        tag = spec.tag
        if tag in self._model_digests:
            return self._model_digests[tag]

        try:
            listed = self._client.list()
        except Exception as exc:
            raise OllamaRuntimeError(
                f"Failed to list local Ollama models at {self.base_url}: {exc}"
            ) from exc

        target_names = {tag, f"{tag}:latest"} if ":" not in tag else {tag}
        for model_info in getattr(listed, "models", []):
            name = getattr(model_info, "model", None) or getattr(model_info, "name", "")
            if name in target_names:
                digest = str(getattr(model_info, "digest", "") or "")
                if digest:
                    self._model_digests[tag] = digest
                    return digest

        # Fallback to /api/show if present locally under an alias
        try:
            shown = self._client.show(tag)
            digest = str(getattr(shown, "digest", "") or "")
            if not digest and isinstance(shown, Mapping):
                digest = str(shown.get("digest") or "")
            if digest:
                self._model_digests[tag] = digest
                return digest
        except Exception as exc:
            raise OllamaRuntimeError(
                f"Model '{tag}' is not available locally in Ollama. "
                f"Pull it first with `ollama pull {tag}`. Detail: {exc}"
            ) from exc

        raise OllamaRuntimeError(
            f"Model '{tag}' was not found in local Ollama tags. Pull it first with `ollama pull {tag}`."
        )

    def _supports_thinking(self, spec: ModelSpec) -> bool:
        """Determine whether a model supports Ollama's top-level `think` parameter."""
        tag = spec.tag
        if tag in self._thinking_capabilities:
            return self._thinking_capabilities[tag]
        supports = spec.supports_thinking
        try:
            shown = self._client.show(tag)
            caps = getattr(shown, "capabilities", None)
            if isinstance(caps, (list, tuple, set)):
                supports = "thinking" in {str(c).lower() for c in caps}
        except Exception:
            # Fall back to config flag if /api/show lacks capabilities field
            pass
        self._thinking_capabilities[tag] = supports
        return supports

    def get_runtime_metadata(self, model_key_or_tag: str) -> RuntimeMetadata:
        """Build complete RuntimeMetadata with live Ollama version and model digest."""
        spec = self._resolve_model_spec(model_key_or_tag)
        version = self.get_ollama_version()
        digest = self.get_model_digest(spec.tag)
        inf = self.config.ollama.inference
        think_disabled = bool(inf.disable_thinking and self._supports_thinking(spec))
        return RuntimeMetadata(
            ollama_version=version,
            model_tag=spec.tag,
            model_digest=digest,
            temperature=inf.temperature,
            seed=inf.seed,
            num_ctx=inf.num_ctx,
            think_disabled=think_disabled,
            config_version=self.config.project.config_version,
        )

    def unload_model(self, model_tag: str | None = None) -> None:
        """Explicitly unload a loaded model from Apple Silicon unified memory (keep_alive=0)."""
        target = model_tag or self._active_model
        if not target:
            return
        validate_local_model_tag(target)
        logger.info("Unloading Ollama model", extra={"event": "model_unload", "model_tag": target})
        try:
            self._client.generate(model=target, prompt="", keep_alive=0)
        except Exception as exc:
            logger.warning(
                "Ollama unload call returned warning",
                extra={"event": "model_unload_warning", "model_tag": target, "error": str(exc)},
            )
        finally:
            if self._active_model == target:
                self._active_model = None

    def _ensure_single_model_loaded(self, next_tag: str) -> None:
        """Keep the current model loaded across documents; explicitly unload before switching."""
        if self._active_model is not None and self._active_model != next_tag:
            logger.info(
                "Switching Ollama model; unloading previous model first",
                extra={
                    "event": "model_switch",
                    "previous_model": self._active_model,
                    "next_model": next_tag,
                },
            )
            self.unload_model(self._active_model)

    def chat(
        self,
        *,
        model_key_or_tag: str,
        messages: Sequence[Mapping[str, str]],
        response_schema: dict[str, Any] | None = None,
        expected_output_tokens: int | None = None,
    ) -> LLMCallResult:
        """Execute one synchronous local Ollama call via /api/generate with strict guardrails.

        Uses Ollama's `/api/generate` with explicit `system=` and `prompt=` plus top-level
        `think=False` and `format=Schema.model_json_schema()`. On Ollama 0.30.7 (`llamacpp`
        runner for `qwen3.5`), `/api/generate` reliably activates the GBNF grammar sampler
        alongside `think=False`, whereas `/api/chat` drops the grammar sampler.
        """
        spec = self._resolve_model_spec(model_key_or_tag)
        inf = self.config.ollama.inference
        out_budget = (
            expected_output_tokens
            if expected_output_tokens is not None
            else inf.expected_output_tokens_extraction
        )

        # 1. Pre-flight context-length guard: fail loudly, never truncate silently
        est_prompt = estimate_prompt_tokens(
            messages, chars_per_token=inf.chars_per_token_estimate
        )
        if est_prompt + out_budget > inf.num_ctx:
            raise ContextLengthExceededError(
                f"Prompt (~{est_prompt} tokens) + expected output ({out_budget} tokens) = "
                f"{est_prompt + out_budget} exceeds num_ctx={inf.num_ctx} for model '{spec.tag}'. "
                "Failing document loudly without silent truncation.",
                estimated_prompt_tokens=est_prompt,
                expected_output_tokens=out_budget,
                num_ctx=inf.num_ctx,
            )

        # 2. Record version & digest and enforce single-model memory lifecycle
        version = self.get_ollama_version()
        digest = self.get_model_digest(spec.tag)
        self._ensure_single_model_loaded(spec.tag)

        # 3. Build options (NEVER place `think` inside options)
        options: dict[str, Any] = {
            "temperature": inf.temperature,
            "seed": inf.seed,
            "num_ctx": inf.num_ctx,
        }
        assert "think" not in options, "think must NEVER be passed inside options={}"

        # 4. Split system + user prompt cleanly for /api/generate
        system_parts = [m.get("content", "") for m in messages if m.get("role") == "system"]
        user_parts = [m.get("content", "") for m in messages if m.get("role") != "system"]
        system_text = "\n\n".join(p for p in system_parts if p)
        prompt_text = "\n\n".join(p for p in user_parts if p)

        # 5. Build top-level kwargs with top-level think=False for thinking-capable models
        use_think_false = bool(inf.disable_thinking and self._supports_thinking(spec))
        gen_kwargs: dict[str, Any] = {
            "model": spec.tag,
            "prompt": prompt_text,
            "stream": False,
            "options": options,
            "keep_alive": self.config.ollama.keep_alive,
        }
        if system_text:
            gen_kwargs["system"] = system_text
        if use_think_false:
            gen_kwargs["think"] = False
        if response_schema is not None:
            gen_kwargs["format"] = response_schema

        t0 = time.perf_counter()
        try:
            response = self._client.generate(**gen_kwargs)
        except Exception as exc:
            raise OllamaRuntimeError(
                f"Ollama generate call failed for model '{spec.tag}': {exc}"
            ) from exc
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self._active_model = spec.tag

        content = getattr(response, "response", None)
        if content is None and isinstance(response, Mapping):
            content = response.get("response", "")
        content = str(content or "")

        prompt_eval_count = getattr(response, "prompt_eval_count", None)
        eval_count = getattr(response, "eval_count", None)
        done_reason = getattr(response, "done_reason", None)

        # 5. Post-flight context-length / truncation guard
        if prompt_eval_count is not None:
            if int(prompt_eval_count) + out_budget > inf.num_ctx:
                raise ContextLengthExceededError(
                    f"Actual prompt_eval_count ({prompt_eval_count}) + expected output "
                    f"({out_budget}) exceeds num_ctx={inf.num_ctx} for model '{spec.tag}'.",
                    estimated_prompt_tokens=int(prompt_eval_count),
                    expected_output_tokens=out_budget,
                    num_ctx=inf.num_ctx,
                )
            if eval_count is not None and int(prompt_eval_count) + int(eval_count) >= inf.num_ctx:
                raise ContextLengthExceededError(
                    f"Actual total tokens ({prompt_eval_count} + {eval_count}) reached/exceeded "
                    f"num_ctx={inf.num_ctx} for model '{spec.tag}'.",
                    estimated_prompt_tokens=int(prompt_eval_count),
                    expected_output_tokens=int(eval_count),
                    num_ctx=inf.num_ctx,
                )
        if done_reason == "length":
            raise ContextLengthExceededError(
                f"Ollama stopped with done_reason='length' (output truncated at num_ctx={inf.num_ctx}).",
                estimated_prompt_tokens=int(prompt_eval_count or est_prompt),
                expected_output_tokens=int(eval_count or out_budget),
                num_ctx=inf.num_ctx,
            )

        logger.info(
            "Completed Ollama chat call",
            extra={
                "event": "ollama_chat",
                "model_tag": spec.tag,
                "structured": response_schema is not None,
                "think_disabled": use_think_false,
                "prompt_eval_count": prompt_eval_count,
                "eval_count": eval_count,
                "latency_ms": latency_ms,
            },
        )
        return LLMCallResult(
            content=content,
            model_tag=spec.tag,
            model_digest=digest,
            ollama_version=version,
            think_disabled=use_think_false,
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
            done_reason=done_reason,
            latency_ms=latency_ms,
            estimated_prompt_tokens=est_prompt,
        )

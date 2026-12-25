"""v3 Adaptive Ollama Client: extends LocalOllamaClient (without modifying v1) to support:
- Adaptive `num_ctx` override (4096 fast M1 Metal KV cache by default, 8192 only for long docs)
- Explicit `num_predict` output token caps (prevents runaway small-model loops)
- Same strict local-only, top-level `think=False`, `/api/generate` + GBNF JSON Schema, and unload lifecycle.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Mapping, Sequence

from ..config import AppConfig
from ..ollama_client import (
    ContextLengthExceededError,
    LLMCallResult,
    LocalOllamaClient,
    OllamaRuntimeError,
    OutputTruncatedError,
    estimate_prompt_tokens,
)

logger = logging.getLogger("pathology_ie.v3.ollama")


class V3OllamaClient(LocalOllamaClient):
    """Local Ollama client with per-call adaptive `num_ctx` and `num_predict` caps."""

    def __init__(self, config: AppConfig) -> None:
        super().__init__(config)
        self._active_num_ctx: int | None = None

    def chat_v3(
        self,
        *,
        model_key_or_tag: str,
        messages: Sequence[Mapping[str, str]],
        response_schema: dict[str, Any] | None = None,
        expected_output_tokens: int | None = None,
        num_ctx_override: int | None = None,
        num_predict: int | None = None,
    ) -> LLMCallResult:
        """Execute one local Ollama `/api/generate` call with adaptive `num_ctx` and `num_predict`."""
        spec = self._resolve_model_spec(model_key_or_tag)
        inf = self.config.ollama.inference
        effective_ctx = int(num_ctx_override) if num_ctx_override is not None else int(inf.num_ctx)
        out_budget = (
            expected_output_tokens
            if expected_output_tokens is not None
            else inf.expected_output_tokens_extraction
        )

        # 1. Pre-flight context-length guard: fail loudly, never truncate silently
        est_prompt = estimate_prompt_tokens(
            messages, chars_per_token=inf.chars_per_token_estimate
        )
        if est_prompt + out_budget > effective_ctx:
            raise ContextLengthExceededError(
                f"Prompt (~{est_prompt} tokens) + expected output ({out_budget} tokens) = "
                f"{est_prompt + out_budget} exceeds num_ctx={effective_ctx} for model '{spec.tag}'. "
                "Failing loudly without silent truncation.",
                estimated_prompt_tokens=est_prompt,
                expected_output_tokens=out_budget,
                num_ctx=effective_ctx,
            )

        # 2. Record version & digest and enforce single-model memory lifecycle
        version = self.get_ollama_version()
        digest = self.get_model_digest(spec.tag)
        self._ensure_single_model_loaded(spec.tag)
        self._active_num_ctx = effective_ctx

        # 3. Build options (NEVER place `think` inside options)
        options: dict[str, Any] = {
            "temperature": inf.temperature,
            "seed": inf.seed,
            "num_ctx": effective_ctx,
        }
        if num_predict is not None and num_predict > 0:
            options["num_predict"] = int(num_predict)
        assert "think" not in options, "think must NEVER be passed inside options={}"

        # 4. Split system + user prompt cleanly for /api/generate
        system_parts = [m.get("content", "") for m in messages if m.get("role") == "system"]
        user_parts = [m.get("content", "") for m in messages if m.get("role") != "system"]
        system_text = "\n\n".join(p for p in system_parts if p)
        prompt_text = "\n\n".join(p for p in user_parts if p)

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
                f"Ollama v3 generate call failed for model '{spec.tag}': {exc}"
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

        # 5. Post-flight context-length guard
        if prompt_eval_count is not None:
            if int(prompt_eval_count) + out_budget > effective_ctx:
                raise ContextLengthExceededError(
                    f"Actual prompt_eval_count ({prompt_eval_count}) + expected output "
                    f"({out_budget}) exceeds num_ctx={effective_ctx} for model '{spec.tag}'.",
                    estimated_prompt_tokens=int(prompt_eval_count),
                    expected_output_tokens=out_budget,
                    num_ctx=effective_ctx,
                )
            if eval_count is not None and int(prompt_eval_count) + int(eval_count) >= effective_ctx:
                raise ContextLengthExceededError(
                    f"Actual total tokens ({prompt_eval_count} + {eval_count}) reached/exceeded "
                    f"num_ctx={effective_ctx} for model '{spec.tag}'.",
                    estimated_prompt_tokens=int(prompt_eval_count),
                    expected_output_tokens=int(eval_count),
                    num_ctx=effective_ctx,
                )
        if done_reason == "length":
            if num_predict is not None and (eval_count is None or int(eval_count) >= int(num_predict)):
                raise OutputTruncatedError(
                    f"Ollama stopped with done_reason='length' at num_predict={num_predict} "
                    f"(eval_count={eval_count}, num_ctx={effective_ctx}). Refusing silently truncated JSON.",
                    eval_count=int(eval_count) if eval_count is not None else None,
                    num_predict=int(num_predict),
                    num_ctx=effective_ctx,
                )
            raise ContextLengthExceededError(
                f"Ollama stopped with done_reason='length' at num_ctx={effective_ctx}.",
                estimated_prompt_tokens=int(prompt_eval_count or est_prompt),
                expected_output_tokens=int(eval_count or out_budget),
                num_ctx=effective_ctx,
            )

        logger.info(
            "Completed Ollama v3 call",
            extra={
                "event": "ollama_v3_chat",
                "model_tag": spec.tag,
                "num_ctx": effective_ctx,
                "num_predict": num_predict,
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

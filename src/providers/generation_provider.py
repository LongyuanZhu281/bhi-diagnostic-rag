"""Generation provider protocol and local/SiliconFlow implementations."""

from __future__ import annotations

import os
import time
import json
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from dotenv import load_dotenv

from .errors import ProviderConfigurationError, ProviderResponseError
from .siliconflow_client import SiliconFlowClient


class GenerationResponseError(ProviderResponseError):
    """Generation response failure carrying only allow-listed safe diagnostics."""

    def __init__(self, message: str, diagnostics: dict[str, Any] | None = None) -> None:
        self.diagnostics = dict(diagnostics or {})
        suffix = (
            f" safe_diagnostics={json.dumps(self.diagnostics, ensure_ascii=False, sort_keys=True)}"
            if self.diagnostics else ""
        )
        super().__init__(message + suffix)


@dataclass(frozen=True)
class GenerationResult:
    content: str
    model_name: str
    backend_name: str
    finish_reason: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    retry_count: int = 0
    request_count: int = 1
    thinking_mode_requested: bool | None = None
    thinking_control_method: str | None = None

    def observability(self) -> dict[str, Any]:
        return {
            "generation_backend": self.backend_name,
            "generation_model": self.model_name,
            "generation_finish_reason": self.finish_reason,
            "generation_api_latency_ms": round(self.latency_ms, 3),
            "generation_api_request_count": self.request_count if self.backend_name == "siliconflow" else 0,
            "generation_retry_count": self.retry_count,
            "generation_input_tokens": self.input_tokens,
            "generation_output_tokens": self.output_tokens,
            "generation_total_tokens": self.total_tokens,
            "thinking_mode_requested": self.thinking_mode_requested,
            "thinking_control_method": self.thinking_control_method,
        }


@runtime_checkable
class GenerationProvider(Protocol):
    backend_name: str
    model_name: str

    def generate(
        self, messages: list[dict[str, str]], generation_config: dict[str, Any]
    ) -> GenerationResult: ...


def _validate_messages(messages: list[dict[str, str]]) -> None:
    if not messages:
        raise ValueError("At least one generation message is required.")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"Generation message {index} must be an object.")
        if message.get("role") not in {"system", "user", "assistant"}:
            raise ValueError(f"Generation message {index} has an invalid role.")
        if not isinstance(message.get("content"), str) or not message["content"].strip():
            raise ValueError(f"Generation message {index} has empty content.")


class LocalHFGenerationProvider:
    """Existing deterministic local causal-LM generation behind a provider interface."""

    backend_name = "local_hf"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen2.5-1.5B-Instruct",
        device: str = "cpu",
        *,
        tokenizer: Any | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        if tokenizer is None or model is None:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            if tokenizer.pad_token_id is None:
                tokenizer.pad_token = tokenizer.eos_token
            kwargs: dict[str, Any] = {"torch_dtype": torch.float16} if device == "cuda" else {}
            model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
            model.to(device)
            model.eval()
        self._tokenizer = tokenizer
        self._model = model

    def _max_prompt_tokens(self, max_tokens: int) -> int:
        maximum = getattr(getattr(self._model, "config", None), "max_position_embeddings", None)
        if maximum is None:
            maximum = getattr(self._tokenizer, "model_max_length", None)
        if not isinstance(maximum, int) or maximum >= 1_000_000:
            maximum = 24576
        return max(1024, min(24576, maximum - max_tokens - 32))

    def generate(
        self, messages: list[dict[str, str]], generation_config: dict[str, Any]
    ) -> GenerationResult:
        import torch

        _validate_messages(messages)
        max_tokens = int(generation_config.get("max_tokens", 900))
        if getattr(self._tokenizer, "chat_template", None):
            input_text = self._tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        else:
            input_text = "\n\n".join(message["content"] for message in messages)
        encoded = self._tokenizer(
            input_text,
            return_tensors="pt",
            truncation=True,
            max_length=self._max_prompt_tokens(max_tokens),
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        input_length = int(encoded["input_ids"].shape[1])
        started = time.perf_counter()
        with torch.no_grad():
            output_ids = self._model.generate(
                **encoded,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self._tokenizer.pad_token_id,
                eos_token_id=self._tokenizer.eos_token_id,
            )
        latency_ms = (time.perf_counter() - started) * 1000.0
        generated_ids = output_ids[0, input_length:]
        content = self._tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        if not content:
            raise ProviderResponseError("Local generation returned empty content.")
        output_tokens = int(generated_ids.shape[0])
        finish_reason = "length" if output_tokens >= max_tokens else "stop"
        return GenerationResult(
            content=content,
            model_name=self.model_name,
            backend_name=self.backend_name,
            finish_reason=finish_reason,
            latency_ms=latency_ms,
            input_tokens=input_length,
            output_tokens=output_tokens,
            total_tokens=input_length + output_tokens,
            request_count=0,
        )


class SiliconFlowGenerationProvider:
    """Strict SiliconFlow Chat Completions adapter."""

    backend_name = "siliconflow"
    _finish_reasons = {"stop", "length", "content_filter", "tool_calls"}

    def __init__(self, client: SiliconFlowClient, model_name: str) -> None:
        self.client = client
        self.model_name = model_name

    @staticmethod
    def _optional_nonnegative_int(value: Any, name: str) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ProviderResponseError(f"Generation usage field {name} must be a non-negative integer.")
        return value

    @staticmethod
    def _safe_optional_int(value: Any) -> int | None:
        """Return safe usage metadata without masking the primary empty-content error."""
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            return value
        return None

    @staticmethod
    def _thinking_request_metadata(config: dict[str, Any]) -> tuple[bool | None, str | None]:
        if isinstance(config.get("enable_thinking"), bool):
            return config["enable_thinking"], "enable_thinking"
        chat_template_kwargs = config.get("chat_template_kwargs")
        if isinstance(chat_template_kwargs, dict) and isinstance(
            chat_template_kwargs.get("enable_thinking"), bool
        ):
            return chat_template_kwargs["enable_thinking"], "chat_template_kwargs"
        return None, None

    @classmethod
    def _empty_content_diagnostics(
        cls,
        *,
        configured_model: str,
        payload: dict[str, Any],
        choice: dict[str, Any],
        message: dict[str, Any],
        config: dict[str, Any],
        retry_count: int,
        latency_ms: float,
    ) -> dict[str, Any]:
        content = message.get("content")
        reasoning_content = message.get("reasoning_content")
        content_text = content if isinstance(content, str) else ""
        reasoning_text = reasoning_content if isinstance(reasoning_content, str) else ""
        usage = payload.get("usage") if isinstance(payload.get("usage"), dict) else {}
        completion_details = usage.get("completion_tokens_details")
        if not isinstance(completion_details, dict):
            completion_details = {}
        reasoning_tokens = usage.get("reasoning_tokens")
        if reasoning_tokens is None:
            reasoning_tokens = completion_details.get("reasoning_tokens")
        thinking_mode_requested, thinking_control_method = cls._thinking_request_metadata(config)
        return {
            "model": str(payload.get("model") or configured_model),
            "thinking_mode_requested": thinking_mode_requested,
            "thinking_control_method": thinking_control_method,
            "finish_reason": choice.get("finish_reason"),
            "content_present": bool(content_text.strip()),
            "content_length": len(content_text),
            "reasoning_content_present": bool(reasoning_text.strip()),
            "reasoning_content_length": len(reasoning_text),
            "prompt_tokens": cls._safe_optional_int(usage.get("prompt_tokens")),
            "completion_tokens": cls._safe_optional_int(usage.get("completion_tokens")),
            "total_tokens": cls._safe_optional_int(usage.get("total_tokens")),
            "reasoning_tokens": cls._safe_optional_int(reasoning_tokens),
            "max_tokens_sent": cls._safe_optional_int(config.get("max_tokens")),
            "response_format_sent": config.get("response_format"),
            "retry_count": int(retry_count),
            "latency_ms": round(float(latency_ms), 3),
        }

    def generate(
        self, messages: list[dict[str, str]], generation_config: dict[str, Any]
    ) -> GenerationResult:
        _validate_messages(messages)
        config = dict(generation_config)
        config["stream"] = False
        before_requests = self.client.stats.request_count
        before_retries = self.client.stats.retry_count
        before_latency = self.client.stats.latency_ms
        payload = self.client.create_chat_completion(self.model_name, messages, config)
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderResponseError("Generation response is missing choices[0].")
        choice = choices[0]
        message = choice.get("message")
        if not isinstance(message, dict):
            raise ProviderResponseError("Generation response is missing choices[0].message.")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            diagnostics = self._empty_content_diagnostics(
                configured_model=self.model_name,
                payload=payload,
                choice=choice,
                message=message,
                config=config,
                retry_count=self.client.stats.retry_count - before_retries,
                latency_ms=self.client.stats.latency_ms - before_latency,
            )
            # reasoning_content is deliberately represented only by presence
            # and length. It is never used as answer content or exposed here.
            raise GenerationResponseError(
                "Generation response content is empty.", diagnostics
            )
        finish_reason = choice.get("finish_reason")
        if not isinstance(finish_reason, str) or finish_reason not in self._finish_reasons:
            raise ProviderResponseError("Generation response has an invalid finish_reason.")
        usage = payload.get("usage", {})
        if not isinstance(usage, dict):
            raise ProviderResponseError("Generation response usage must be an object.")
        input_tokens = self._optional_nonnegative_int(usage.get("prompt_tokens"), "prompt_tokens")
        output_tokens = self._optional_nonnegative_int(usage.get("completion_tokens"), "completion_tokens")
        total_tokens = self._optional_nonnegative_int(usage.get("total_tokens"), "total_tokens")
        thinking_mode_requested, thinking_control_method = self._thinking_request_metadata(config)
        return GenerationResult(
            content=content.strip(),
            model_name=str(payload.get("model") or self.model_name),
            backend_name=self.backend_name,
            finish_reason=finish_reason,
            latency_ms=self.client.stats.latency_ms - before_latency,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            retry_count=self.client.stats.retry_count - before_retries,
            request_count=self.client.stats.request_count - before_requests,
            thinking_mode_requested=thinking_mode_requested,
            thinking_control_method=thinking_control_method,
        )


def build_generation_request_config(
    config: dict[str, Any], *, max_tokens: int,
    generation_backend: str | None = None,
    request_enable_thinking: bool | None = None,
) -> dict[str, Any]:
    generation = config.get("generation", {})
    section = generation if isinstance(generation, dict) else {}
    request: dict[str, Any] = {
        "max_tokens": int(max_tokens),
        "temperature": float(section.get("temperature", 0.0)),
        "top_p": float(section.get("top_p", 0.8)),
        "stream": False,
    }
    if section.get("response_format") == "json_object":
        request["response_format"] = {"type": "json_object"}
    backend = str(generation_backend or section.get("backend") or "local_hf").strip().lower()
    if backend == "siliconflow" and request_enable_thinking is not None:
        request["enable_thinking"] = bool(request_enable_thinking)
    elif backend == "siliconflow" and section.get("send_enable_thinking", False):
        request["enable_thinking"] = bool(section.get("enable_thinking", False))
    if section.get("thinking_budget") is not None and request.get("enable_thinking"):
        request["thinking_budget"] = int(section["thinking_budget"])
    return request


def resolve_generation_provider(
    config: dict[str, Any],
    *,
    device: str = "cpu",
    explicit_backend: str | None = None,
    explicit_model_name: str | None = None,
    client: SiliconFlowClient | None = None,
) -> GenerationProvider:
    section = config.get("generation", {})
    generation = section if isinstance(section, dict) else {}
    backend = str(explicit_backend or generation.get("backend") or "local_hf").strip().lower()
    configured_backend = str(generation.get("backend") or "local_hf").strip().lower()
    defaults = {
        "local_hf": "Qwen/Qwen2.5-1.5B-Instruct",
        "siliconflow": "Qwen/Qwen3.6-27B",
    }
    if backend not in defaults:
        raise ProviderConfigurationError(
            f"Unsupported generation backend: {backend}. Use local_hf or siliconflow."
        )
    if explicit_model_name:
        model_name = explicit_model_name
    elif backend == "local_hf":
        model_name = str(
            generation.get("local_model_name")
            or (generation.get("model_name") if configured_backend == "local_hf" else None)
            or defaults[backend]
        )
    else:
        model_name = str(
            os.getenv("SILICONFLOW_GENERATION_MODEL")
            or generation.get("remote_model_name")
            or (generation.get("model_name") if configured_backend == "siliconflow" else None)
            or defaults[backend]
        )
    if backend == "local_hf":
        return LocalHFGenerationProvider(model_name=model_name, device=device)
    if client is None:
        load_dotenv()
    sf_client = client or SiliconFlowClient(
        base_url=generation.get("base_url"),
        connect_timeout=float(generation.get("connect_timeout", 10)),
        read_timeout=float(generation.get("read_timeout", 180)),
        max_retries=int(generation.get("max_retries", 3)),
        backoff_base_seconds=float(generation.get("backoff_base_seconds", 1)),
        max_backoff_seconds=float(generation.get("max_backoff_seconds", 8)),
    )
    return SiliconFlowGenerationProvider(sf_client, model_name=model_name)

"""Reranker provider protocol and local/SiliconFlow implementations."""

from __future__ import annotations

import math
import os
import threading
from dataclasses import dataclass
from typing import Any, Protocol, Sequence, runtime_checkable

from dotenv import load_dotenv

from .errors import ProviderConfigurationError, ProviderResponseError
from .siliconflow_client import SiliconFlowClient


@dataclass(frozen=True)
class RerankScore:
    """A score tied to the candidate's original zero-based position."""

    original_index: int
    score: float


@runtime_checkable
class RerankerProvider(Protocol):
    backend_name: str
    model_name: str

    def rerank(
        self, query: str, documents: Sequence[str], top_n: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankScore]: ...
    def observability(self) -> dict[str, Any]: ...


def truncate_document(text: str, max_chars: int | None, policy: str) -> tuple[str, bool]:
    """Apply explicit, deterministic character truncation for remote reranking."""
    if max_chars is None or len(text) <= max_chars:
        return text, False
    if max_chars <= 0:
        raise ProviderConfigurationError("reranker.max_document_chars must be positive.")
    if policy != "head_tail":
        raise ProviderConfigurationError(
            f"Unsupported reranker truncation policy: {policy}. Use head_tail."
        )
    marker = "\n...[TRUNCATED FOR RERANK]...\n"
    if max_chars <= len(marker) + 2:
        return text[:max_chars], True
    remaining = max_chars - len(marker)
    head = (remaining + 1) // 2
    tail = remaining - head
    return text[:head] + marker + text[-tail:], True


def _validate_scores(
    scores: list[RerankScore], candidate_count: int, expected_count: int,
    *, require_complete: bool,
) -> None:
    if len(scores) != expected_count:
        raise ProviderResponseError(
            f"Reranker candidate-count mismatch: expected {expected_count}, got {len(scores)}."
        )
    indexes = [item.original_index for item in scores]
    invalid_index = any(index < 0 or index >= candidate_count for index in indexes)
    duplicate_index = len(indexes) != len(set(indexes))
    incomplete = require_complete and set(indexes) != set(range(candidate_count))
    if invalid_index or duplicate_index or incomplete:
        raise ProviderResponseError(
            "Reranker response indexes are invalid, duplicated, or incomplete."
        )
    if any(not math.isfinite(item.score) for item in scores):
        raise ProviderResponseError("Reranker response contains NaN or Inf scores.")


class LocalHFRerankerProvider:
    """Existing local cross-encoder behavior behind the provider boundary."""

    backend_name = "local_hf"

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-base",
        device: str = "cpu",
        batch_size: int = 8,
        max_length: int = 512,
        *,
        tokenizer: Any | None = None,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self.batch_size = max(1, int(batch_size))
        self.max_length = max(1, int(max_length))
        self._inference_lock = threading.Lock()
        self._observability_state = threading.local()
        if tokenizer is None or model is None:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSequenceClassification.from_pretrained(model_name)
            model.to(device)
            model.eval()
        self._tokenizer = tokenizer
        self._model = model

    @staticmethod
    def _extract_scores(logits: Any) -> Any:
        if logits.ndim == 1:
            return logits
        if logits.ndim == 2 and logits.shape[1] == 1:
            return logits[:, 0]
        if logits.ndim == 2 and logits.shape[1] >= 2:
            return logits[:, 1]
        raise ValueError(f"Unsupported reranker logits shape: {tuple(logits.shape)}")

    def rerank(
        self, query: str, documents: Sequence[str], top_n: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankScore]:
        import torch

        if instruction:
            query = f"{instruction}\nQuery: {query}"
        texts = list(documents)
        requested = len(texts) if top_n is None else int(top_n)
        if requested < 1 or requested > len(texts):
            raise ValueError(f"top_n must be between 1 and {len(texts)}.")
        with self._inference_lock:
            scores: list[float] = []
            for start in range(0, len(texts), self.batch_size):
                batch = texts[start : start + self.batch_size]
                encoded = self._tokenizer(
                    [query] * len(batch),
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                encoded = {key: value.to(self.device) for key, value in encoded.items()}
                with torch.no_grad():
                    output = self._model(**encoded)
                    batch_scores = self._extract_scores(output.logits)
                scores.extend(batch_scores.detach().cpu().float().tolist())
            all_results = [
                RerankScore(index, float(score)) for index, score in enumerate(scores)
            ]
            result = sorted(
                all_results, key=lambda item: (-item.score, item.original_index)
            )[:requested]
            _validate_scores(
                result, len(texts), requested, require_complete=(requested == len(texts))
            )
        self._observability_state.candidate_count = len(texts)
        self._observability_state.returned_count = len(result)
        return result

    def observability(self) -> dict[str, Any]:
        return {
            "reranker_backend": self.backend_name,
            "reranker_model": self.model_name,
            "reranker_candidate_count": getattr(
                self._observability_state, "candidate_count", 0
            ),
            "reranker_returned_count": getattr(
                self._observability_state, "returned_count", 0
            ),
            "reranker_api_request_count": 0,
            "reranker_retry_count": 0,
            "reranker_api_latency_ms": 0.0,
            "reranker_truncated_document_count": 0,
            "reranker_truncation_policy": "tokenizer",
            "reranker_max_document_chars": None,
            "reranker_instruction_strategy": "none",
        }


_LOCAL_RERANKER_CACHE: dict[
    tuple[str, str, int, int], LocalHFRerankerProvider
] = {}
_LOCAL_RERANKER_CACHE_LOCK = threading.Lock()


def _get_cached_local_reranker(
    *, model_name: str, device: str, batch_size: int, max_length: int
) -> LocalHFRerankerProvider:
    """Return one process-local provider for an immutable local configuration."""
    key = (str(model_name), str(device), int(batch_size), int(max_length))
    with _LOCAL_RERANKER_CACHE_LOCK:
        provider = _LOCAL_RERANKER_CACHE.get(key)
        if provider is None:
            provider = LocalHFRerankerProvider(
                model_name=key[0],
                device=key[1],
                batch_size=key[2],
                max_length=key[3],
            )
            _LOCAL_RERANKER_CACHE[key] = provider
        return provider


def reset_local_reranker_cache() -> None:
    """Clear process-local reranker references for isolated zero-cost tests."""
    with _LOCAL_RERANKER_CACHE_LOCK:
        _LOCAL_RERANKER_CACHE.clear()


class SiliconFlowRerankerProvider:
    """Strict adapter for SiliconFlow's Qwen rerank endpoint."""

    backend_name = "siliconflow"

    def __init__(
        self,
        client: SiliconFlowClient,
        model_name: str = "Qwen/Qwen3-Reranker-8B",
        *,
        max_document_chars: int | None = 12000,
        truncation_policy: str = "head_tail",
        instruction_strategy: str = "none",
        instruction: str | None = None,
    ) -> None:
        self.client = client
        self.model_name = model_name
        self.max_document_chars = int(max_document_chars) if max_document_chars else None
        self.truncation_policy = str(truncation_policy).strip().lower()
        self.instruction_strategy = str(instruction_strategy).strip().lower()
        self.instruction = str(instruction).strip() if instruction else ""
        if self.instruction_strategy not in {"none", "query_prefix"}:
            raise ProviderConfigurationError(
                "reranker.instruction_strategy must be none or query_prefix."
            )
        if self.instruction_strategy == "query_prefix" and not self.instruction:
            raise ProviderConfigurationError(
                "reranker.instruction is required when instruction_strategy=query_prefix."
            )
        self._last_candidate_count = 0
        self._last_returned_count = 0
        self._last_truncated_count = 0
        self._last_token_usage: dict[str, Any] = {}

    def _effective_query(self, query: str, instruction: str | None = None) -> str:
        # SiliconFlow's documented rerank schema has no separate instruction field.
        effective_instruction = instruction if instruction is not None else self.instruction
        if instruction is not None or self.instruction_strategy == "query_prefix":
            return f"{effective_instruction}\nQuery: {query}"
        return query

    def rerank(
        self, query: str, documents: Sequence[str], top_n: int | None = None,
        instruction: str | None = None,
    ) -> list[RerankScore]:
        texts = list(documents)
        if not texts:
            return []
        requested = len(texts) if top_n is None else int(top_n)
        if requested < 1 or requested > len(texts):
            raise ValueError(f"top_n must be between 1 and {len(texts)}.")
        prepared: list[str] = []
        truncated_count = 0
        for index, document in enumerate(texts):
            if not isinstance(document, str):
                raise ValueError(f"Reranker document at index {index} must be a string.")
            value, truncated = truncate_document(
                document, self.max_document_chars, self.truncation_policy
            )
            prepared.append(value)
            truncated_count += int(truncated)

        payload = self.client.create_rerank(
            self.model_name,
            self._effective_query(query, instruction),
            prepared,
            requested,
            return_documents=False,
        )
        raw_results = payload.get("results")
        if not isinstance(raw_results, list):
            raise ProviderResponseError("Reranker response is missing the results list.")
        scores: list[RerankScore] = []
        for item in raw_results:
            if not isinstance(item, dict):
                raise ProviderResponseError("Reranker response contains an invalid result row.")
            index = item.get("index")
            score = item.get("relevance_score")
            if not isinstance(index, int) or isinstance(index, bool) or isinstance(score, bool):
                raise ProviderResponseError("Reranker result requires integer index and numeric relevance_score.")
            try:
                numeric_score = float(score)
            except (TypeError, ValueError) as exc:
                raise ProviderResponseError("Reranker relevance_score is not numeric.") from exc
            scores.append(RerankScore(index, numeric_score))
        _validate_scores(
            scores, len(prepared), requested, require_complete=(requested == len(prepared))
        )
        self._last_candidate_count = len(prepared)
        self._last_returned_count = len(scores)
        self._last_truncated_count = truncated_count
        tokens = payload.get("tokens")
        self._last_token_usage = dict(tokens) if isinstance(tokens, dict) else {}
        return scores

    def observability(self) -> dict[str, Any]:
        stats = self.client.stats
        return {
            "reranker_backend": self.backend_name,
            "reranker_model": self.model_name,
            "reranker_candidate_count": self._last_candidate_count,
            "reranker_returned_count": self._last_returned_count,
            "reranker_api_request_count": stats.request_count,
            "reranker_retry_count": stats.retry_count,
            "reranker_api_latency_ms": round(stats.latency_ms, 3),
            "reranker_truncated_document_count": self._last_truncated_count,
            "reranker_truncation_policy": self.truncation_policy,
            "reranker_max_document_chars": self.max_document_chars,
            "reranker_instruction_strategy": self.instruction_strategy,
            "reranker_token_usage": self._last_token_usage,
        }


def resolve_reranker_provider(
    config: dict[str, Any],
    *,
    device: str = "cpu",
    explicit_backend: str | None = None,
    explicit_model_name: str | None = None,
    explicit_batch_size: int | None = None,
    explicit_max_length: int | None = None,
    client: SiliconFlowClient | None = None,
) -> RerankerProvider:
    section = config.get("reranker", {})
    reranker = section if isinstance(section, dict) else {}
    backend = str(explicit_backend or reranker.get("backend") or "local_hf").strip().lower()
    defaults = {
        "local_hf": "BAAI/bge-reranker-base",
        "siliconflow": "Qwen/Qwen3-Reranker-8B",
    }
    if backend not in defaults:
        raise ProviderConfigurationError(
            f"Unsupported reranker backend: {backend}. Use local_hf or siliconflow."
        )
    configured_backend = str(reranker.get("backend") or "local_hf").strip().lower()
    if explicit_model_name:
        model_name = str(explicit_model_name)
    elif backend == "local_hf":
        model_name = str(
            reranker.get("local_model_name")
            or (reranker.get("model_name") if configured_backend == "local_hf" else None)
            or defaults[backend]
        )
    else:
        model_name = str(
            reranker.get("remote_model_name")
            or (reranker.get("model_name") if configured_backend == "siliconflow" else None)
            or defaults[backend]
        )
    if backend == "local_hf":
        return _get_cached_local_reranker(
            model_name=model_name,
            device=device,
            batch_size=int(explicit_batch_size or reranker.get("batch_size", 8)),
            max_length=int(explicit_max_length or reranker.get("max_length", 512)),
        )
    if client is None:
        load_dotenv()
    effective_model = os.getenv("SILICONFLOW_RERANKER_MODEL") or model_name
    sf_client = client or SiliconFlowClient(
        base_url=reranker.get("base_url"),
        connect_timeout=float(reranker.get("connect_timeout", 10)),
        read_timeout=float(reranker.get("read_timeout", 90)),
        max_retries=int(reranker.get("max_retries", 3)),
        backoff_base_seconds=float(reranker.get("backoff_base_seconds", 1)),
        max_backoff_seconds=float(reranker.get("max_backoff_seconds", 8)),
    )
    return SiliconFlowRerankerProvider(
        sf_client,
        model_name=effective_model,
        max_document_chars=reranker.get("max_document_chars", 12000),
        truncation_policy=str(reranker.get("truncation_policy", "head_tail")),
        instruction_strategy=str(reranker.get("instruction_strategy", "none")),
        instruction=reranker.get("instruction"),
    )


def prewarm_local_reranker(
    config: dict[str, Any], *, device: str = "cpu"
) -> LocalHFRerankerProvider:
    """Load the configured local reranker without touching any network provider."""
    section = config.get("reranker", {})
    reranker = section if isinstance(section, dict) else {}
    backend = str(reranker.get("backend") or "local_hf").strip().lower()
    if backend != "local_hf":
        raise ProviderConfigurationError(
            "FastAPI reranker prewarm requires reranker.backend=local_hf."
        )
    provider = resolve_reranker_provider(
        config,
        device=device,
        explicit_backend="local_hf",
    )
    if not isinstance(provider, LocalHFRerankerProvider):
        raise ProviderConfigurationError("Configured reranker did not resolve to local_hf.")
    return provider

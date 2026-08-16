"""Embedding provider protocol and local/SiliconFlow implementations."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
from dotenv import load_dotenv

from .errors import ProviderConfigurationError, ProviderResponseError
from .siliconflow_client import SiliconFlowClient


@runtime_checkable
class EmbeddingProvider(Protocol):
    backend_name: str
    model_name: str
    dimension: int

    def embed_query(self, text: str) -> np.ndarray: ...
    def embed_documents(self, texts: list[str]) -> np.ndarray: ...
    def observability(self) -> dict[str, Any]: ...


def _validate_inputs(texts: list[str]) -> None:
    if not texts:
        raise ValueError("At least one embedding input is required.")
    for index, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Embedding input at index {index} is empty.")


def _validate_matrix(vectors: Any, expected_rows: int, dimension: int) -> np.ndarray:
    try:
        matrix = np.asarray(vectors, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ProviderResponseError("Embedding vectors are not a valid numeric matrix.") from exc
    if matrix.ndim != 2 or matrix.shape[0] != expected_rows:
        raise ProviderResponseError(
            f"Embedding row-count mismatch: expected {expected_rows}, got shape {matrix.shape}."
        )
    if matrix.shape[1] != dimension:
        raise ProviderResponseError(
            f"Embedding dimension mismatch: expected {dimension}, got {matrix.shape[1]}."
        )
    if not np.isfinite(matrix).all():
        raise ProviderResponseError("Embedding response contains NaN or Inf values.")
    return matrix


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ProviderResponseError("Embedding response contains a zero-length vector.")
    return (matrix / norms).astype(np.float32)


@dataclass
class LocalHFEmbeddingProvider:
    """Existing local Hugging Face representation behind the provider protocol."""

    model_name: str = "intfloat/multilingual-e5-small"
    device: str = "cpu"
    max_length: int = 512
    normalize: bool = True
    backend_name: str = "local_hf"

    def __post_init__(self) -> None:
        from transformers import AutoModel, AutoTokenizer
        import torch

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModel.from_pretrained(self.model_name).to(self.device)
        self._model.eval()
        hidden_size = getattr(self._model.config, "hidden_size", None)
        if hidden_size is None:
            raise ProviderConfigurationError("Local embedding model has no hidden_size.")
        self.dimension = int(hidden_size)

    def _embed(self, texts: list[str], prefix: str) -> np.ndarray:
        _validate_inputs(texts)
        formatted = [f"{prefix}: {text}" if "e5" in self.model_name.lower() else text for text in texts]
        encoded = self._tokenizer(
            formatted, padding=True, truncation=True, max_length=self.max_length, return_tensors="pt"
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self._torch.no_grad():
            output = self._model(**encoded).last_hidden_state
        mask = encoded["attention_mask"].unsqueeze(-1).float()
        pooled = (output * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
        matrix = pooled.detach().cpu().float().numpy()
        return _l2_normalize(matrix) if self.normalize else matrix.astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed([text], "query")[0]

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return self._embed(texts, "passage")

    def observability(self) -> dict[str, Any]:
        return {
            "embedding_backend": self.backend_name,
            "embedding_model": self.model_name,
            "embedding_dimension": self.dimension,
            "embedding_api_latency_ms": 0.0,
            "embedding_api_request_count": 0,
            "embedding_retry_count": 0,
        }


class SiliconFlowEmbeddingProvider:
    """Qwen embedding adapter for SiliconFlow's OpenAI-compatible endpoint."""

    backend_name = "siliconflow"

    def __init__(
        self,
        client: SiliconFlowClient,
        model_name: str = "Qwen/Qwen3-Embedding-8B",
        dimension: int = 4096,
        batch_size: int = 16,
        normalize: bool = True,
        max_input_chars: int | None = None,
    ) -> None:
        self.client = client
        self.model_name = model_name
        self.dimension = int(dimension)
        self.batch_size = max(1, int(batch_size))
        self.normalize = bool(normalize)
        self.max_input_chars = int(max_input_chars) if max_input_chars else None

    def _validate_lengths(self, texts: list[str]) -> None:
        if self.max_input_chars is None:
            return
        for index, text in enumerate(texts):
            if len(text) > self.max_input_chars:
                raise ValueError(
                    f"Embedding input at index {index} exceeds configured max_input_chars={self.max_input_chars}; no truncation was applied."
                )

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        _validate_inputs(texts)
        self._validate_lengths(texts)
        output_batches: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            payload = self.client.create_embeddings(self.model_name, batch, self.dimension)
            data = payload.get("data")
            if not isinstance(data, list):
                raise ProviderResponseError("Embedding response is missing the data list.")
            ordered: list[Any] = [None] * len(batch)
            for fallback_index, item in enumerate(data):
                if not isinstance(item, dict) or "embedding" not in item:
                    raise ProviderResponseError("Embedding response row is invalid.")
                index = item.get("index", fallback_index)
                if not isinstance(index, int) or index < 0 or index >= len(batch) or ordered[index] is not None:
                    raise ProviderResponseError("Embedding response contains an invalid/duplicate row index.")
                ordered[index] = item["embedding"]
            if any(item is None for item in ordered):
                raise ProviderResponseError("Embedding response row-count mismatch.")
            matrix = _validate_matrix(ordered, len(batch), self.dimension)
            output_batches.append(_l2_normalize(matrix) if self.normalize else matrix)
        return np.concatenate(output_batches, axis=0).astype(np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        # Qwen receives the explicit query text without legacy E5 query:/passage: prefixes.
        return self.embed_documents([text])[0]

    def observability(self) -> dict[str, Any]:
        stats = self.client.stats
        return {
            "embedding_backend": self.backend_name,
            "embedding_model": self.model_name,
            "embedding_dimension": self.dimension,
            "embedding_api_latency_ms": round(stats.latency_ms, 3),
            "embedding_api_request_count": stats.request_count,
            "embedding_retry_count": stats.retry_count,
        }


def resolve_embedding_provider(
    config: dict[str, Any],
    *,
    device: str = "cpu",
    client: SiliconFlowClient | None = None,
) -> EmbeddingProvider:
    embedding = config.get("embedding", {}) if isinstance(config.get("embedding", {}), dict) else {}
    backend = str(embedding.get("backend") or "local_hf").strip().lower()
    model_name = str(embedding.get("model_name") or "intfloat/multilingual-e5-small")
    if backend == "local_hf":
        return LocalHFEmbeddingProvider(
            model_name=model_name,
            device=device,
            max_length=int(embedding.get("max_length", 512)),
            normalize=bool(embedding.get("normalize", True)),
        )
    if backend == "siliconflow":
        if client is None:
            load_dotenv()
        dimension = int(os.getenv("SILICONFLOW_EMBEDDING_DIM") or embedding.get("dimension", 4096))
        effective_model = os.getenv("SILICONFLOW_EMBEDDING_MODEL") or model_name
        sf_client = client or SiliconFlowClient(
            base_url=embedding.get("base_url"),
            connect_timeout=float(embedding.get("connect_timeout", 10)),
            read_timeout=float(embedding.get("read_timeout", 90)),
            max_retries=int(embedding.get("max_retries", 3)),
            backoff_base_seconds=float(embedding.get("backoff_base_seconds", 1)),
            max_backoff_seconds=float(embedding.get("max_backoff_seconds", 8)),
        )
        return SiliconFlowEmbeddingProvider(
            client=sf_client,
            model_name=effective_model,
            dimension=dimension,
            batch_size=int(embedding.get("batch_size", 16)),
            normalize=bool(embedding.get("normalize", True)),
            max_input_chars=embedding.get("max_input_chars"),
        )
    raise ProviderConfigurationError(
        f"Unsupported embedding backend: {backend}. Use local_hf or siliconflow."
    )

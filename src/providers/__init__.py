"""Embedding and future model-provider integrations."""

from .embedding_provider import (
    EmbeddingProvider,
    LocalHFEmbeddingProvider,
    SiliconFlowEmbeddingProvider,
    resolve_embedding_provider,
)
from .reranker_provider import (
    LocalHFRerankerProvider,
    RerankerProvider,
    RerankScore,
    SiliconFlowRerankerProvider,
    prewarm_local_reranker,
    reset_local_reranker_cache,
    resolve_reranker_provider,
)
from .generation_provider import (
    GenerationProvider,
    GenerationResponseError,
    GenerationResult,
    LocalHFGenerationProvider,
    SiliconFlowGenerationProvider,
    build_generation_request_config,
    resolve_generation_provider,
)

__all__ = [
    "EmbeddingProvider",
    "LocalHFEmbeddingProvider",
    "SiliconFlowEmbeddingProvider",
    "resolve_embedding_provider",
    "RerankerProvider",
    "RerankScore",
    "LocalHFRerankerProvider",
    "SiliconFlowRerankerProvider",
    "prewarm_local_reranker",
    "reset_local_reranker_cache",
    "resolve_reranker_provider",
    "GenerationProvider",
    "GenerationResponseError",
    "GenerationResult",
    "LocalHFGenerationProvider",
    "SiliconFlowGenerationProvider",
    "build_generation_request_config",
    "resolve_generation_provider",
]

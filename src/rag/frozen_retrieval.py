"""Strict loading and fingerprinting for generation-only frozen retrieval artifacts."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any


def retrieval_fingerprint(payload: dict[str, Any]) -> str:
    rows = []
    for item in payload.get("results", []):
        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        rows.append({
            "rank": item.get("rank"),
            "chunk_id": item.get("chunk_id") or metadata.get("chunk_id"),
            "benchmark_name": item.get("benchmark_name") or metadata.get("benchmark_name"),
            "content_category": item.get("content_category") or metadata.get("content_category"),
            "doc_type": item.get("doc_type") or metadata.get("doc_type"),
            "source_url": item.get("source_url") or metadata.get("source_url"),
            "text_sha256": hashlib.sha256(str(item.get("text", "")).encode("utf-8")).hexdigest(),
        })
    canonical = json.dumps(
        {"query": payload.get("query"), "results": rows},
        sort_keys=True, ensure_ascii=False, separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_frozen_retrieval(
    path: str | Path,
    *,
    expected_query: str | None = None,
    expected_top_k: int = 8,
) -> dict[str, Any]:
    artifact_path = Path(path).resolve()
    payload = json.loads(artifact_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Frozen retrieval artifact must be a JSON object: {artifact_path}")
    query = payload.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Frozen retrieval artifact has no valid query.")
    if expected_query is not None and query.strip() != expected_query.strip():
        raise ValueError(
            f"Frozen retrieval query mismatch: expected {expected_query!r}, got {query!r}."
        )
    results = payload.get("results")
    if not isinstance(results, list) or len(results) != expected_top_k:
        raise ValueError(
            f"Frozen retrieval must contain exactly {expected_top_k} results; got "
            f"{len(results) if isinstance(results, list) else 'invalid'}."
        )
    seen: set[str] = set()
    for index, item in enumerate(results, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Frozen retrieval result {index} is not an object.")
        metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        chunk_id = str(item.get("chunk_id") or metadata.get("chunk_id") or "").strip()
        if not chunk_id or chunk_id in seen:
            raise ValueError("Frozen retrieval has a missing or duplicate canonical chunk_id.")
        seen.add(chunk_id)
        if not isinstance(item.get("text"), str) or not item["text"].strip():
            raise ValueError(f"Frozen retrieval result {index} has empty text.")
    if payload.get("dense_backend") != "milvus":
        raise ValueError("Frozen demo retrieval must use the Milvus dense backend.")
    if payload.get("embedding_model_name") != "Qwen/Qwen3-Embedding-8B":
        raise ValueError("Frozen demo retrieval uses an unexpected embedding model.")
    if int(payload.get("embedding_dimension") or 0) != 4096:
        raise ValueError("Frozen demo retrieval uses an unexpected embedding dimension.")
    if payload.get("reranker_model_name") != "BAAI/bge-reranker-base":
        raise ValueError("Frozen B3 retrieval must use the local BGE baseline reranker.")
    expected_suffixes = {
        "chunk_index_path": "data/demo/index/qwen3_chunk_index.jsonl",
        "chunk_embeddings_path": "data/demo/index/qwen3_chunk_embeddings.npy",
        "embedding_config_path": "data/demo/index/qwen3_embedding_build_report.json",
    }
    for key, suffix in expected_suffixes.items():
        normalized = str(payload.get(key) or "").replace("\\", "/").lower()
        if not normalized.endswith(suffix):
            raise ValueError(f"Frozen retrieval has unexpected {key}: {payload.get(key)!r}.")
    payload = dict(payload)
    payload["frozen_retrieval"] = True
    payload["frozen_retrieval_path"] = str(artifact_path)
    payload["retrieval_fingerprint"] = retrieval_fingerprint(payload)
    return payload

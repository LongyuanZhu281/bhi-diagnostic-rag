"""Strict canonical chunk/index alignment checks for dense retrieval artifacts."""

from __future__ import annotations

import re
from typing import Any


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "none", ""}
    return bool(value)


def normalized_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def unique_chunk_map(rows: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    duplicates: set[str] = set()
    for row in rows:
        chunk_id = str(row.get("chunk_id") or row.get("metadata", {}).get("chunk_id") or "").strip()
        if not chunk_id:
            raise ValueError(f"{label} contains a row without chunk_id.")
        if chunk_id in mapping:
            duplicates.add(chunk_id)
        mapping[chunk_id] = row
    if duplicates:
        raise ValueError(f"{label} contains duplicate chunk IDs: {sorted(duplicates)[:10]}")
    return mapping


def validate_canonical_embedding_coverage(
    canonical_chunks: list[dict[str, Any]],
    embedded_chunks: list[dict[str, Any]],
) -> dict[str, int]:
    """Require every and only retrievable canonical chunk in the embedding index."""
    retrievable = [
        row for row in canonical_chunks
        if normalize_bool(row.get("retrievable", row.get("metadata", {}).get("retrievable", True)))
    ]
    canonical = unique_chunk_map(retrievable, "canonical retrievable corpus")
    embedded = unique_chunk_map(embedded_chunks, "embedding chunk index")
    missing = sorted(set(canonical) - set(embedded))
    stale = sorted(set(embedded) - set(canonical))
    if missing:
        raise ValueError(f"Canonical retrievable chunks are not embedded: {missing[:10]}")
    if stale:
        raise ValueError(f"Embedding index contains stale/non-retrievable chunks: {stale[:10]}")
    for chunk_id, canonical_row in canonical.items():
        embedded_row = embedded[chunk_id]
        if normalized_text(canonical_row.get("text")) != normalized_text(embedded_row.get("text")):
            raise ValueError(f"Text mismatch for embedded chunk_id={chunk_id}")
        if canonical_row.get("benchmark_name") != embedded_row.get("benchmark_name"):
            raise ValueError(f"Benchmark metadata mismatch for embedded chunk_id={chunk_id}")
    return {
        "canonical_total": len(canonical_chunks),
        "canonical_retrievable": len(retrievable),
        "embedded_rows": len(embedded_chunks),
    }

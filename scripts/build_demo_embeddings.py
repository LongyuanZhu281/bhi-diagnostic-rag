"""LIVE SiliconFlow smoke tests and resumable Phase B1 corpus embedding build."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_rag_config
from src.providers import resolve_embedding_provider


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "none", ""}
    return bool(value)


def filter_retrievable(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        chunk for chunk in chunks
        if normalize_bool(chunk.get("retrievable", chunk.get("metadata", {}).get("retrievable", True)))
    ]


def build_embedding_text(chunk: dict[str, Any]) -> str:
    metadata = chunk.get("metadata", {})
    # Metadata enrichment is retained from the baseline design. Qwen receives
    # this text directly, with no legacy E5 query:/passage: prefix.
    return (
        f"Benchmark: {chunk.get('benchmark_name', '')}\n"
        f"Chunk type: {chunk.get('chunk_type', '')}\n"
        f"Document type: {chunk.get('doc_type', '')}\n"
        f"Content category: {chunk.get('content_category', metadata.get('content_category', 'general'))}\n"
        f"Source: {chunk.get('source_title', '')}\n"
        f"Section: {chunk.get('section_title', '')}\n\n"
        f"{chunk.get('text', '')}"
    ).strip()


def build_index_rows(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for index, chunk in enumerate(chunks):
        row = dict(chunk)
        row["embedding_index"] = index
        row["retrievable"] = True
        rows.append(row)
    return rows


def corpus_fingerprint(chunks: list[dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(str(chunk.get("chunk_id", "")).encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(chunk.get("text", "")).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def validate_unique_chunk_ids(chunks: list[dict[str, Any]]) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for chunk in chunks:
        chunk_id = str(chunk.get("chunk_id", "")).strip()
        if not chunk_id:
            raise ValueError("Every retrievable chunk must have a non-empty chunk_id.")
        if chunk_id in seen:
            duplicates.add(chunk_id)
        seen.add(chunk_id)
    if duplicates:
        raise ValueError(f"Duplicate retrievable chunk IDs: {sorted(duplicates)[:10]}")


def require_demo_paths(paths: dict[str, Any]) -> None:
    protected = {
        (PROJECT_ROOT / "data/index/chunk_embeddings.npy").resolve(),
        (PROJECT_ROOT / "data/index/chunk_index.jsonl").resolve(),
    }
    for key in [
        "embeddings_path", "chunk_index_path", "embedding_config_path",
        "embedding_checkpoint_path", "embedding_progress_path",
    ]:
        path = Path(paths[key]).resolve()
        if path in protected or PROJECT_ROOT / "data/demo" not in path.parents:
            raise ValueError(f"Demo {key} is not isolated under data/demo: {path}")


def smoke(provider: Any, texts: list[str]) -> None:
    started = time.perf_counter()
    matrix = provider.embed_documents(texts)
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    if matrix.shape != (len(texts), provider.dimension):
        raise RuntimeError(f"Unexpected smoke-test shape: {matrix.shape}")
    print("LIVE PAID API CALL completed")
    print(f"model={provider.model_name}")
    print(f"dimension={provider.dimension}")
    print(f"rows={matrix.shape[0]}")
    print(f"latency_ms={elapsed_ms:.3f}")


def close_memmap(matrix: np.memmap) -> None:
    """Flush and close a NumPy memmap so Windows can unlink its backing file."""
    matrix.flush()
    mmap_handle = getattr(matrix, "_mmap", None)
    if mmap_handle is not None:
        mmap_handle.close()


def full_build(config: dict[str, Any], provider: Any, overwrite: bool) -> None:
    paths = config["paths"]
    require_demo_paths(paths)
    chunks_path = Path(paths["chunks_path"])
    embeddings_path = Path(paths["embeddings_path"])
    index_path = Path(paths["chunk_index_path"])
    report_path = Path(paths["embedding_config_path"])
    partial_path = Path(paths["embedding_checkpoint_path"])
    progress_path = Path(paths["embedding_progress_path"])

    raw_chunks = read_jsonl(chunks_path)
    chunks = filter_retrievable(raw_chunks)
    validate_unique_chunk_ids(chunks)
    fingerprint = corpus_fingerprint(chunks)
    dimension = int(provider.dimension)
    batch_size = int(config["embedding"].get("batch_size", 16))

    if embeddings_path.exists() and not overwrite:
        completed = np.load(embeddings_path, mmap_mode="r")
        if completed.shape == (len(chunks), dimension) and np.isfinite(completed).all():
            raise FileExistsError(
                f"Valid completed embedding artifact already exists: {embeddings_path}. Use --overwrite explicitly."
            )
        raise FileExistsError(f"Embedding artifact exists but is incompatible: {embeddings_path}")

    if overwrite:
        for path in [embeddings_path, index_path, report_path, partial_path, progress_path]:
            if path.exists():
                path.unlink()

    next_index = 0
    if partial_path.exists() or progress_path.exists():
        if not (partial_path.exists() and progress_path.exists()):
            raise RuntimeError("Incomplete checkpoint pair; use --overwrite to restart safely.")
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        expected = (fingerprint, provider.model_name, dimension, len(chunks))
        actual = (
            progress.get("corpus_fingerprint"), progress.get("model_name"),
            progress.get("dimension"), progress.get("retrievable_chunks"),
        )
        if actual != expected:
            raise RuntimeError("Checkpoint does not match current corpus/model/dimension; use --overwrite.")
        next_index = int(progress.get("next_index", 0))
        matrix = np.lib.format.open_memmap(partial_path, mode="r+", dtype=np.float32)
        if matrix.shape != (len(chunks), dimension):
            raise RuntimeError("Checkpoint matrix shape is incompatible.")
    else:
        partial_path.parent.mkdir(parents=True, exist_ok=True)
        matrix = np.lib.format.open_memmap(
            partial_path, mode="w+", dtype=np.float32, shape=(len(chunks), dimension)
        )
        matrix[:] = np.nan
        matrix.flush()

    started = time.perf_counter()
    for start in range(next_index, len(chunks), batch_size):
        end = min(start + batch_size, len(chunks))
        texts = [build_embedding_text(chunk) for chunk in chunks[start:end]]
        vectors = provider.embed_documents(texts)
        if vectors.shape != (end - start, dimension):
            raise RuntimeError(f"Batch shape mismatch at rows {start}:{end}: {vectors.shape}")
        matrix[start:end] = vectors
        matrix.flush()
        write_json(progress_path, {
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "corpus_fingerprint": fingerprint,
            "model_name": provider.model_name,
            "dimension": dimension,
            "retrievable_chunks": len(chunks),
            "next_index": end,
        })
        print(f"embedded_rows={end}/{len(chunks)}")

    if not np.isfinite(matrix).all():
        raise RuntimeError("Completed checkpoint contains NaN/Inf.")
    # Copy out of the memory mapping, then release every live Windows file
    # handle before attempting to delete the partial checkpoint.
    final_matrix = np.array(matrix, dtype=np.float32, copy=True)
    close_memmap(matrix)
    del matrix
    gc.collect()
    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, final_matrix)
    index_rows = build_index_rows(chunks)
    write_jsonl(index_path, index_rows)
    stats = provider.observability()
    elapsed = time.perf_counter() - started
    report = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "embedding_backend": provider.backend_name,
        "model_name": provider.model_name,
        "dimension": dimension,
        "normalized_embeddings": bool(config["embedding"].get("normalize", True)),
        "instruction_strategy": config["embedding"].get("instruction_strategy", "none"),
        "total_source_chunks": len(raw_chunks),
        "retrievable_chunks": len(chunks),
        "embedded_rows": len(index_rows),
        "api_request_count": stats["embedding_api_request_count"],
        "batch_size": batch_size,
        "retry_count": stats["embedding_retry_count"],
        "embedding_api_latency_ms": stats["embedding_api_latency_ms"],
        "elapsed_seconds": round(elapsed, 3),
        "npy_shape": list(final_matrix.shape),
        "nan_inf_validation_passed": True,
        "corpus_fingerprint": fingerprint,
        "config_path": str(config["_metadata"]["config_path"]),
        "chunks_path": str(chunks_path),
        "embeddings_path": str(embeddings_path),
        "chunk_index_path": str(index_path),
    }
    write_json(report_path, report)
    partial_path.unlink(missing_ok=True)
    progress_path.unlink(missing_ok=True)
    print(f"completed_shape={final_matrix.shape}")
    print(f"report={report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/rag_demo_config.yaml")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke-text")
    mode.add_argument("--smoke-batch", type=int)
    mode.add_argument("--full-corpus", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_rag_config(args.config)
    provider = resolve_embedding_provider(config)
    if args.smoke_text is not None:
        smoke(provider, [args.smoke_text])
    elif args.smoke_batch is not None:
        count = int(args.smoke_batch)
        if count < 1 or count > 20:
            raise ValueError("--smoke-batch must be between 1 and 20.")
        chunks = filter_retrievable(read_jsonl(Path(config["paths"]["chunks_path"])))[:count]
        smoke(provider, [build_embedding_text(chunk) for chunk in chunks])
    else:
        full_build(config, provider, args.overwrite)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from pymilvus import DataType, MilvusClient

from src.config_loader import load_rag_config
from src.retrieval.chunk_mapping import validate_canonical_embedding_coverage
from src.retrieval.milvus_search import extract_collection_vector_dimension


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CHUNK_INDEX_PATH = PROJECT_ROOT / "data" / "index" / "chunk_index.jsonl"
DEFAULT_EMBEDDINGS_PATH = PROJECT_ROOT / "data" / "index" / "chunk_embeddings.npy"
DEFAULT_BUILD_REPORT_PATH = PROJECT_ROOT / "data" / "vector_store" / "milvus" / "build_report.json"

DEFAULT_COLLECTION_NAME = "bhi_chunks"
DEFAULT_MILVUS_URI = "http://localhost:19530"
DEFAULT_METRIC_TYPE = "COSINE"
DEFAULT_INDEX_TYPE = "FLAT"
DEFAULT_BATCH_SIZE = 128
DEFAULT_MAX_TEXT_CHARS = 12000

PRIMARY_FIELD = "id"
VECTOR_FIELD = "vector"

# Milvus VARCHAR field max_length should be declared in schema.
# We keep these conservative for stable local development.
FIELD_MAX_LENGTHS = {
    "id": 512,
    "text": 65535,
    "chunk_id": 1024,
    "benchmark_name": 512,
    "doc_type": 128,
    "source_title": 2048,
    "source_url": 4096,
    "local_path": 2048,
    "content_category": 256,
    "chunk_type": 256,
    "page_number": 128,
    "metadata_json": 65535,
}


# ============================================================
# Basic IO
# ============================================================

def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """
    Read a JSONL file into a list of dictionaries.
    """
    path = Path(path)
    records: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at line {line_number}: {path}") from exc

            if not isinstance(record, dict):
                raise ValueError(f"JSONL line {line_number} is not an object: {path}")

            records.append(record)

    return records


def write_json(record: dict[str, Any], path: str | Path) -> None:
    """
    Write a dictionary to a JSON file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)


def load_embeddings(path: str | Path) -> np.ndarray:
    """
    Load embeddings from a .npy file and ensure float32 dtype.
    """
    path = Path(path)
    embeddings = np.load(path)

    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected a 2D embeddings array, got shape={embeddings.shape}"
        )

    return embeddings.astype(np.float32)


# ============================================================
# Config helpers
# ============================================================

def safe_get_section(config: dict[str, Any], section_name: str) -> dict[str, Any]:
    """
    Safely get a dictionary section from config.
    """
    section = config.get(section_name, {})

    if isinstance(section, dict):
        return section

    return {}


def get_vector_store_config(rag_config: dict[str, Any]) -> dict[str, Any]:
    """
    Read vector_store.milvus config with fallback compatibility.
    """
    vector_store_config = safe_get_section(rag_config, "vector_store")
    milvus_config = safe_get_section(vector_store_config, "milvus")

    # 兼容两种写法：
    # vector_store:
    #   uri: ...
    # 或
    # vector_store:
    #   milvus:
    #     uri: ...
    merged = {
        **vector_store_config,
        **milvus_config,
    }

    return merged


def resolve_path(
    cli_value: str | None,
    config_value: Any,
    default_path: Path,
) -> Path:
    """
    Resolve path from CLI, config, or default.
    """
    if cli_value:
        return Path(cli_value)

    if config_value:
        return Path(str(config_value))

    return default_path


def resolve_milvus_uri(
    cli_uri: str | None,
    milvus_config: dict[str, Any],
) -> str:
    """
    Resolve Milvus URI from CLI or config.
    """
    if cli_uri:
        return cli_uri

    return str(milvus_config.get("uri") or DEFAULT_MILVUS_URI)


def resolve_optional_token(
    cli_token: str | None,
    milvus_config: dict[str, Any],
) -> str | None:
    """
    Resolve optional Milvus token.
    """
    if cli_token:
        return cli_token

    token = milvus_config.get("token")

    if token in {None, "", "null", "None"}:
        return None

    return str(token)


def resolve_collection_name(
    cli_collection_name: str | None,
    milvus_config: dict[str, Any],
) -> str:
    """
    Resolve Milvus collection name.
    """
    if cli_collection_name:
        return cli_collection_name

    return str(milvus_config.get("collection_name") or DEFAULT_COLLECTION_NAME)


def resolve_int_config(
    cli_value: int | None,
    config_value: Any,
    default_value: int,
) -> int:
    """
    Resolve integer value from CLI, config, or default.
    """
    if cli_value is not None:
        return int(cli_value)

    if config_value is not None:
        return int(config_value)

    return int(default_value)


def ensure_local_uri_parent_exists(uri: str) -> None:
    """
    Create parent directory if Milvus URI is a local db path.
    """
    if uri.startswith("http://") or uri.startswith("https://") or uri.startswith("tcp://"):
        return

    uri_path = Path(uri)

    if uri_path.suffix:
        uri_path.parent.mkdir(parents=True, exist_ok=True)


# ============================================================
# Chunk normalization
# ============================================================

def safe_text(value: Any, max_chars: int | None = None) -> str:
    """
    Convert a value to safe text for Milvus VARCHAR fields.
    """
    if value is None:
        text = ""
    elif isinstance(value, str):
        text = value
    else:
        text = str(value)

    text = text.replace("\x00", " ")
    text = re.sub(r"\s+", " ", text).strip()

    if max_chars is not None and max_chars > 0:
        text = text[:max_chars]

    return text


def get_nested_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    """
    Get metadata dictionary from a chunk record.
    """
    metadata = chunk.get("metadata", {})

    if isinstance(metadata, dict):
        return metadata

    return {}


def get_first_available(
    chunk: dict[str, Any],
    metadata: dict[str, Any],
    keys: list[str],
    default: Any = "",
) -> Any:
    """
    Read a value from chunk first, then metadata, using multiple candidate keys.
    """
    for key in keys:
        if key in chunk and chunk[key] not in {None, ""}:
            return chunk[key]

        if key in metadata and metadata[key] not in {None, ""}:
            return metadata[key]

    return default


def get_chunk_text(chunk: dict[str, Any]) -> str:
    """
    Get chunk text from flexible field names.
    """
    for key in ["text", "chunk_text", "content", "document", "page_content"]:
        value = chunk.get(key)

        if isinstance(value, str) and value.strip():
            return value

    metadata = get_nested_metadata(chunk)

    for key in ["text", "chunk_text", "content", "document", "page_content"]:
        value = metadata.get(key)

        if isinstance(value, str) and value.strip():
            return value

    return ""


def stable_hash(text: str, length: int = 12) -> str:
    """
    Build a short stable hash string.
    """
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()

    return digest[:length]


def build_primary_id(
    chunk: dict[str, Any],
    row_index: int,
) -> str:
    """
    Build a stable Milvus primary id.
    """
    metadata = get_nested_metadata(chunk)

    raw_id = get_first_available(
        chunk=chunk,
        metadata=metadata,
        keys=["chunk_id", "id", "source_id", "doc_id"],
        default=f"row_{row_index}",
    )

    raw_id_text = safe_text(raw_id, max_chars=300)

    # 用 row index + hash，避免原始 chunk_id 太长或包含奇怪字符。
    return f"chunk_{row_index:06d}_{stable_hash(raw_id_text)}"


def build_metadata_json(
    chunk: dict[str, Any],
    max_chars: int = 60000,
) -> str:
    """
    Store original metadata and selected raw chunk fields as a JSON string.
    """
    metadata = get_nested_metadata(chunk)

    record = {
        "metadata": metadata,
        "raw_top_level_keys": sorted(chunk.keys()),
    }

    json_text = json.dumps(record, ensure_ascii=False, default=str)

    return safe_text(json_text, max_chars=max_chars)


def build_milvus_entity(
    chunk: dict[str, Any],
    vector: np.ndarray,
    row_index: int,
    max_text_chars: int,
) -> dict[str, Any]:
    """
    Convert one chunk record and one vector into one Milvus entity.
    """
    metadata = get_nested_metadata(chunk)

    raw_chunk_id = get_first_available(
        chunk=chunk,
        metadata=metadata,
        keys=["chunk_id", "id", "source_id", "doc_id"],
        default=f"row_{row_index}",
    )

    entity = {
        "id": build_primary_id(chunk=chunk, row_index=row_index),
        "vector": vector.astype(np.float32).tolist(),
        "text": safe_text(get_chunk_text(chunk), max_chars=max_text_chars),
        "chunk_id": safe_text(raw_chunk_id, max_chars=FIELD_MAX_LENGTHS["chunk_id"]),
        "benchmark_name": safe_text(
            get_first_available(
                chunk=chunk,
                metadata=metadata,
                keys=["benchmark_name", "benchmark", "dataset_name"],
            ),
            max_chars=FIELD_MAX_LENGTHS["benchmark_name"],
        ),
        "doc_type": safe_text(
            get_first_available(
                chunk=chunk,
                metadata=metadata,
                keys=["doc_type", "document_type", "source_type"],
            ),
            max_chars=FIELD_MAX_LENGTHS["doc_type"],
        ),
        "source_title": safe_text(
            get_first_available(
                chunk=chunk,
                metadata=metadata,
                keys=["source_title", "title", "document_title"],
            ),
            max_chars=FIELD_MAX_LENGTHS["source_title"],
        ),
        "source_url": safe_text(
            get_first_available(
                chunk=chunk,
                metadata=metadata,
                keys=["source_url", "url"],
            ),
            max_chars=FIELD_MAX_LENGTHS["source_url"],
        ),
        "local_path": safe_text(
            get_first_available(
                chunk=chunk,
                metadata=metadata,
                keys=["local_path", "path", "file_path"],
            ),
            max_chars=FIELD_MAX_LENGTHS["local_path"],
        ),
        "content_category": safe_text(
            get_first_available(
                chunk=chunk,
                metadata=metadata,
                keys=["content_category", "category", "evidence_category"],
            ),
            max_chars=FIELD_MAX_LENGTHS["content_category"],
        ),
        "chunk_type": safe_text(
            get_first_available(
                chunk=chunk,
                metadata=metadata,
                keys=["chunk_type", "section_type"],
            ),
            max_chars=FIELD_MAX_LENGTHS["chunk_type"],
        ),
        "page_number": safe_text(
            get_first_available(
                chunk=chunk,
                metadata=metadata,
                keys=["page_number", "page", "page_index"],
            ),
            max_chars=FIELD_MAX_LENGTHS["page_number"],
        ),
        "metadata_json": build_metadata_json(
            chunk=chunk,
            max_chars=FIELD_MAX_LENGTHS["metadata_json"],
        ),
    }

    return entity


def build_milvus_entities(
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    max_text_chars: int,
) -> list[dict[str, Any]]:
    """
    Build all Milvus entities from chunk records and embeddings.
    """
    if len(chunks) != embeddings.shape[0]:
        raise ValueError(
            "Chunk count and embedding count do not match: "
            f"chunks={len(chunks)}, embeddings={embeddings.shape[0]}"
        )

    entities = []

    for row_index, chunk in enumerate(chunks):
        entity = build_milvus_entity(
            chunk=chunk,
            vector=embeddings[row_index],
            row_index=row_index,
            max_text_chars=max_text_chars,
        )
        entities.append(entity)

    return entities


# ============================================================
# Milvus collection
# ============================================================

def connect_milvus(
    uri: str,
    token: str | None = None,
) -> MilvusClient:
    """
    Connect to Milvus using MilvusClient.
    """
    ensure_local_uri_parent_exists(uri)

    if token:
        return MilvusClient(
            uri=uri,
            token=token,
        )

    return MilvusClient(uri=uri)


def create_bhi_collection(
    client: MilvusClient,
    collection_name: str,
    vector_dim: int,
    metric_type: str,
    index_type: str,
    reset: bool,
) -> None:
    """
    Create Milvus collection for BHI chunks.
    """
    if client.has_collection(collection_name=collection_name):
        if not reset:
            raise RuntimeError(
                f"Milvus collection already exists: {collection_name}. "
                "Use --reset to drop and rebuild it."
            )

        print(f"Dropping existing collection: {collection_name}")
        client.drop_collection(collection_name=collection_name)

    schema = MilvusClient.create_schema(
        auto_id=False,
        enable_dynamic_field=False,
    )

    schema.add_field(
        field_name="id",
        datatype=DataType.VARCHAR,
        is_primary=True,
        max_length=FIELD_MAX_LENGTHS["id"],
    )
    schema.add_field(
        field_name="vector",
        datatype=DataType.FLOAT_VECTOR,
        dim=vector_dim,
    )
    schema.add_field(
        field_name="text",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["text"],
    )
    schema.add_field(
        field_name="chunk_id",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["chunk_id"],
    )
    schema.add_field(
        field_name="benchmark_name",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["benchmark_name"],
    )
    schema.add_field(
        field_name="doc_type",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["doc_type"],
    )
    schema.add_field(
        field_name="source_title",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["source_title"],
    )
    schema.add_field(
        field_name="source_url",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["source_url"],
    )
    schema.add_field(
        field_name="local_path",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["local_path"],
    )
    schema.add_field(
        field_name="content_category",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["content_category"],
    )
    schema.add_field(
        field_name="chunk_type",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["chunk_type"],
    )
    schema.add_field(
        field_name="page_number",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["page_number"],
    )
    schema.add_field(
        field_name="metadata_json",
        datatype=DataType.VARCHAR,
        max_length=FIELD_MAX_LENGTHS["metadata_json"],
    )

    index_params = client.prepare_index_params()
    index_params.add_index(
        field_name="vector",
        index_type=index_type,
        metric_type=metric_type,
        params={},
    )

    print(f"Creating collection: {collection_name}")
    print(f"Vector dim: {vector_dim}")
    print(f"Metric type: {metric_type}")
    print(f"Index type: {index_type}")

    client.create_collection(
        collection_name=collection_name,
        schema=schema,
        index_params=index_params,
    )


def insert_entities_in_batches(
    client: MilvusClient,
    collection_name: str,
    entities: list[dict[str, Any]],
    batch_size: int,
) -> int:
    """
    Insert entities into Milvus in batches.
    """
    inserted_count = 0
    total = len(entities)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        batch = entities[start:end]

        result = client.insert(
            collection_name=collection_name,
            data=batch,
        )

        inserted_count += len(batch)

        print(
            f"Inserted batch {start // batch_size + 1}: "
            f"{start}-{end - 1} / {total} | result={result}"
        )

    return inserted_count


def load_collection_for_search(
    client: MilvusClient,
    collection_name: str,
) -> None:
    """
    Load collection into memory for search when supported by the backend.
    """
    try:
        client.load_collection(collection_name=collection_name)
        print(f"Collection loaded: {collection_name}")
    except Exception as exc:
        print(
            "Warning: collection load skipped or failed. "
            f"This may be acceptable for some Milvus modes. Details: {exc}"
        )


def validate_demo_isolation(
    rag_config: dict[str, Any],
    collection_name: str,
    chunk_index_path: Path,
    embeddings_path: Path,
    vector_dim: int,
) -> None:
    """Prevent SiliconFlow demo builds from touching baseline artifacts/collection."""
    embedding_config = safe_get_section(rag_config, "embedding")
    if str(embedding_config.get("backend", "local_hf")).lower() != "siliconflow":
        return
    if collection_name == DEFAULT_COLLECTION_NAME:
        raise ValueError("SiliconFlow demo build refuses to use protected baseline collection 'bhi_chunks'.")
    demo_root = (PROJECT_ROOT / "data" / "demo").resolve()
    for label, path in [("chunk index", chunk_index_path), ("embeddings", embeddings_path)]:
        if demo_root not in path.resolve().parents:
            raise ValueError(f"SiliconFlow demo {label} must be isolated under data/demo: {path}")
    configured_dim = int(embedding_config.get("dimension", vector_dim))
    if configured_dim != vector_dim:
        raise ValueError(
            f"Embedding artifact dimension {vector_dim} does not match configured dimension {configured_dim}."
        )


def verify_built_collection(
    client: MilvusClient,
    collection_name: str,
    vector_field: str,
    expected_dimension: int,
    expected_entities: int,
    probe_vector: np.ndarray,
) -> dict[str, Any]:
    """Verify entity count, schema dimension, and one saved-vector direct search."""
    description = client.describe_collection(collection_name=collection_name)
    actual_dimension = extract_collection_vector_dimension(description, vector_field)
    if actual_dimension != expected_dimension:
        raise RuntimeError(
            f"Built collection dimension mismatch: expected={expected_dimension}, actual={actual_dimension}."
        )
    stats = client.get_collection_stats(collection_name=collection_name)
    raw_count = stats.get("row_count") if isinstance(stats, dict) else None
    actual_entities = int(raw_count) if raw_count is not None else -1
    if actual_entities != expected_entities:
        raise RuntimeError(
            f"Built collection entity count mismatch: expected={expected_entities}, actual={actual_entities}."
        )
    raw_results = client.search(
        collection_name=collection_name,
        data=[probe_vector.astype(np.float32).tolist()],
        anns_field=vector_field,
        search_params={"metric_type": "COSINE", "params": {}},
        limit=1,
        output_fields=["chunk_id", "benchmark_name"],
    )
    if not raw_results or not raw_results[0]:
        raise RuntimeError("Direct post-build Milvus search returned no result.")
    return {
        "verified_entity_count": actual_entities,
        "verified_vector_dimension": actual_dimension,
        "direct_search_passed": True,
    }


# ============================================================
# Report
# ============================================================

def build_report(
    *,
    uri: str,
    collection_name: str,
    chunk_index_path: Path,
    embeddings_path: Path,
    build_report_path: Path,
    vector_dim: int,
    chunk_count: int,
    inserted_count: int,
    metric_type: str,
    index_type: str,
    batch_size: int,
    max_text_chars: int,
    verification: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build a Milvus index build report.
    """
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "backend": "milvus",
        "uri": uri,
        "collection_name": collection_name,
        "chunk_index_path": str(chunk_index_path),
        "embeddings_path": str(embeddings_path),
        "build_report_path": str(build_report_path),
        "vector_dim": vector_dim,
        "chunk_count": chunk_count,
        "inserted_count": inserted_count,
        "metric_type": metric_type,
        "index_type": index_type,
        "batch_size": batch_size,
        "max_text_chars": max_text_chars,
        "primary_field": PRIMARY_FIELD,
        "vector_field": VECTOR_FIELD,
        "status": "success" if inserted_count == chunk_count else "partial",
        **(verification or {}),
    }


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config/rag_config.yaml.",
    )

    parser.add_argument(
        "--chunk-index",
        type=str,
        default=None,
        help="Path to chunk_index.jsonl.",
    )

    parser.add_argument(
        "--embeddings",
        type=str,
        default=None,
        help="Path to chunk_embeddings.npy.",
    )

    parser.add_argument(
        "--uri",
        type=str,
        default=None,
        help="Milvus URI. Example: http://localhost:19530 or data/vector_store/milvus/bhi_milvus.db.",
    )

    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Optional Milvus token. Example for secured server: username:password.",
    )

    parser.add_argument(
        "--collection-name",
        type=str,
        default=None,
        help="Milvus collection name.",
    )

    parser.add_argument(
        "--metric-type",
        type=str,
        default=None,
        choices=["COSINE", "IP", "L2"],
        help="Milvus vector metric type.",
    )

    parser.add_argument(
        "--index-type",
        type=str,
        default=None,
        help="Milvus vector index type. For first local migration, FLAT is safest.",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Insert batch size.",
    )

    parser.add_argument(
        "--max-text-chars",
        type=int,
        default=None,
        help="Max text chars stored per chunk.",
    )

    parser.add_argument(
        "--build-report-path",
        type=str,
        default=None,
        help="Path to save Milvus build report JSON.",
    )

    parser.add_argument(
        "--reset",
        action="store_true",
        help="Drop existing Milvus collection and rebuild it.",
    )

    return parser.parse_args()


def main() -> None:
    """
    Build a Milvus vector collection from local chunk index and embeddings.
    """
    args = parse_args()
    rag_config = load_rag_config(args.config)

    paths_config = safe_get_section(rag_config, "paths")
    milvus_config = get_vector_store_config(rag_config)

    chunk_index_path = resolve_path(
        cli_value=args.chunk_index,
        config_value=paths_config.get("chunk_index_path"),
        default_path=DEFAULT_CHUNK_INDEX_PATH,
    )

    embeddings_path = resolve_path(
        cli_value=args.embeddings,
        config_value=(paths_config.get("chunk_embeddings_path") or paths_config.get("embeddings_path")),
        default_path=DEFAULT_EMBEDDINGS_PATH,
    )

    build_report_path = resolve_path(
        cli_value=args.build_report_path,
        config_value=milvus_config.get("build_report_path"),
        default_path=DEFAULT_BUILD_REPORT_PATH,
    )

    uri = resolve_milvus_uri(
        cli_uri=args.uri,
        milvus_config=milvus_config,
    )

    token = resolve_optional_token(
        cli_token=args.token,
        milvus_config=milvus_config,
    )

    collection_name = resolve_collection_name(
        cli_collection_name=args.collection_name,
        milvus_config=milvus_config,
    )

    metric_type = str(
        args.metric_type
        or milvus_config.get("metric_type")
        or DEFAULT_METRIC_TYPE
    ).upper()

    index_type = str(
        args.index_type
        or milvus_config.get("index_type")
        or DEFAULT_INDEX_TYPE
    ).upper()

    batch_size = resolve_int_config(
        cli_value=args.batch_size,
        config_value=milvus_config.get("batch_size"),
        default_value=DEFAULT_BATCH_SIZE,
    )

    max_text_chars = resolve_int_config(
        cli_value=args.max_text_chars,
        config_value=milvus_config.get("max_text_chars"),
        default_value=DEFAULT_MAX_TEXT_CHARS,
    )

    print("=" * 100)
    print("Build Milvus Vector Store")
    print("=" * 100)
    print(f"Config path: {args.config}")
    print(f"Chunk index path: {chunk_index_path}")
    print(f"Embeddings path: {embeddings_path}")
    print(f"Milvus URI: {uri}")
    print(f"Collection name: {collection_name}")
    print(f"Metric type: {metric_type}")
    print(f"Index type: {index_type}")
    print(f"Batch size: {batch_size}")
    print(f"Max text chars: {max_text_chars}")
    print(f"Reset collection: {args.reset}")
    print(f"Build report path: {build_report_path}")

    chunks = read_jsonl(chunk_index_path)
    embeddings = load_embeddings(embeddings_path)

    vector_dim = int(embeddings.shape[1])

    validate_demo_isolation(
        rag_config=rag_config,
        collection_name=collection_name,
        chunk_index_path=chunk_index_path,
        embeddings_path=embeddings_path,
        vector_dim=vector_dim,
    )

    embedding_config = safe_get_section(rag_config, "embedding")
    if str(embedding_config.get("backend", "local_hf")).lower() == "siliconflow":
        canonical_path = paths_config.get("chunks_path")
        if not canonical_path:
            raise ValueError("Demo config must define paths.chunks_path for canonical coverage validation.")
        canonical_chunks = read_jsonl(canonical_path)
        coverage = validate_canonical_embedding_coverage(canonical_chunks, chunks)
        print(f"Canonical coverage validation: {coverage}")

    print("\nLoaded local dense index:")
    print(f"Chunk count: {len(chunks)}")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Vector dim: {vector_dim}")

    entities = build_milvus_entities(
        chunks=chunks,
        embeddings=embeddings,
        max_text_chars=max_text_chars,
    )

    client = connect_milvus(
        uri=uri,
        token=token,
    )

    create_bhi_collection(
        client=client,
        collection_name=collection_name,
        vector_dim=vector_dim,
        metric_type=metric_type,
        index_type=index_type,
        reset=args.reset,
    )

    inserted_count = insert_entities_in_batches(
        client=client,
        collection_name=collection_name,
        entities=entities,
        batch_size=batch_size,
    )

    print(f"Flushing collection: {collection_name}")
    client.flush(collection_name=collection_name)
    print(f"Collection flushed: {collection_name}")

    load_collection_for_search(
        client=client,
        collection_name=collection_name,
    )

    verification = verify_built_collection(
        client=client,
        collection_name=collection_name,
        vector_field=str(milvus_config.get("vector_field") or VECTOR_FIELD),
        expected_dimension=vector_dim,
        expected_entities=len(chunks),
        probe_vector=embeddings[0],
    )

    report = build_report(
        uri=uri,
        collection_name=collection_name,
        chunk_index_path=chunk_index_path,
        embeddings_path=embeddings_path,
        build_report_path=build_report_path,
        vector_dim=vector_dim,
        chunk_count=len(chunks),
        inserted_count=inserted_count,
        metric_type=metric_type,
        index_type=index_type,
        batch_size=batch_size,
        max_text_chars=max_text_chars,
        verification=verification,
    )

    write_json(report, build_report_path)

    print("\nMilvus build finished.")
    print(f"Inserted count: {inserted_count}")
    print(f"Report saved to: {build_report_path}")

    if inserted_count != len(chunks):
        raise RuntimeError(
            f"Inserted count mismatch: inserted={inserted_count}, chunks={len(chunks)}"
        )


if __name__ == "__main__":
    main()

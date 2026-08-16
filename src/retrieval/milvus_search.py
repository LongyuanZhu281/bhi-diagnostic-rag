from __future__ import annotations

import argparse
import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from pymilvus import MilvusClient
from transformers import AutoModel, AutoTokenizer

from src.config_loader import load_rag_config
from src.providers import resolve_embedding_provider


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_MILVUS_URI = "http://localhost:19530"
DEFAULT_COLLECTION_NAME = "bhi_chunks"
DEFAULT_METRIC_TYPE = "COSINE"
DEFAULT_VECTOR_FIELD = "vector"
DEFAULT_TOP_K = 8

DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "rag_outputs" / "latest_milvus_retrieval.json"

DEFAULT_EMBEDDING_MODEL_NAME = "intfloat/multilingual-e5-small"
DEFAULT_MAX_LENGTH = 512

OUTPUT_FIELDS = [
    "id",
    "text",
    "chunk_id",
    "benchmark_name",
    "doc_type",
    "source_title",
    "source_url",
    "local_path",
    "content_category",
    "chunk_type",
    "page_number",
    "metadata_json",
]

_OBSERVABILITY = threading.local()


def get_last_embedding_observability() -> dict[str, Any]:
    """Return secret-free metadata for the latest query embedding in this thread."""
    value = getattr(_OBSERVABILITY, "embedding", {})
    return dict(value) if isinstance(value, dict) else {}


def get_last_dense_stage_timings() -> dict[str, float]:
    """Return wall-clock embedding and Milvus timings for the current thread."""
    value = getattr(_OBSERVABILITY, "stage_timings", {})
    return dict(value) if isinstance(value, dict) else {}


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

    return {
        **vector_store_config,
        **milvus_config,
    }


def get_embedding_config(rag_config: dict[str, Any]) -> dict[str, Any]:
    """
    Read embedding config from common config sections.
    """
    for section_name in ["embedding", "embeddings", "retrieval"]:
        section = safe_get_section(rag_config, section_name)

        if section:
            return section

    return {}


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


def resolve_metric_type(
    cli_metric_type: str | None,
    milvus_config: dict[str, Any],
) -> str:
    """
    Resolve vector metric type.
    """
    metric_type = cli_metric_type or milvus_config.get("metric_type") or DEFAULT_METRIC_TYPE

    return str(metric_type).upper()


def resolve_vector_field(
    cli_vector_field: str | None,
    milvus_config: dict[str, Any],
) -> str:
    """
    Resolve vector field name.
    """
    return str(cli_vector_field or milvus_config.get("vector_field") or DEFAULT_VECTOR_FIELD)


def resolve_embedding_model_name(
    cli_model_name: str | None,
    rag_config: dict[str, Any],
) -> str:
    """
    Resolve embedding model name from CLI or config.
    """
    if cli_model_name:
        return cli_model_name

    embedding_config = get_embedding_config(rag_config)

    for key in ["model_name", "embedding_model_name", "dense_model_name"]:
        value = embedding_config.get(key)

        if value:
            return str(value)

    model_config = safe_get_section(rag_config, "model")

    for key in ["embedding_model_name", "dense_model_name"]:
        value = model_config.get(key)

        if value:
            return str(value)

    return DEFAULT_EMBEDDING_MODEL_NAME


def resolve_max_length(
    cli_max_length: int | None,
    rag_config: dict[str, Any],
) -> int:
    """
    Resolve tokenizer max length.
    """
    if cli_max_length is not None:
        return int(cli_max_length)

    embedding_config = get_embedding_config(rag_config)

    for key in ["max_length", "max_seq_length", "tokenizer_max_length"]:
        value = embedding_config.get(key)

        if value is not None:
            return int(value)

    return DEFAULT_MAX_LENGTH


def resolve_device(device_arg: str) -> str:
    """
    Resolve torch device.
    """
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    return device_arg


def resolve_output_path(
    cli_output_path: str | None,
    rag_config: dict[str, Any],
) -> Path:
    """
    Resolve output path for latest Milvus retrieval result.
    """
    if cli_output_path:
        return Path(cli_output_path)

    paths_config = safe_get_section(rag_config, "paths")

    value = (
        paths_config.get("latest_milvus_retrieval_path")
        or paths_config.get("latest_retrieval_path")
    )

    if value:
        return Path(str(value))

    return DEFAULT_OUTPUT_PATH


# ============================================================
# Embedding
# ============================================================

def mean_pool(
    last_hidden_state: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Mean-pool token embeddings using attention mask.
    """
    mask = attention_mask.unsqueeze(-1).float()
    summed = (last_hidden_state * mask).sum(dim=1)
    counts = mask.sum(dim=1).clamp(min=1e-9)

    return summed / counts


def format_e5_query(query: str, model_name: str) -> str:
    """
    Add E5 query prefix when using E5-style embedding models.
    """
    model_name_lower = model_name.lower()

    if "e5" in model_name_lower:
        return f"query: {query}"

    return query


def load_embedding_model(
    model_name: str,
    device: str,
) -> tuple[AutoTokenizer, AutoModel]:
    """
    Load embedding tokenizer and model.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    model.to(device)
    model.eval()

    return tokenizer, model


def encode_query(
    query: str,
    tokenizer: AutoTokenizer,
    model: AutoModel,
    model_name: str,
    device: str,
    max_length: int,
    normalize: bool = True,
) -> list[float]:
    """
    Encode user query into a normalized embedding vector.
    """
    formatted_query = format_e5_query(
        query=query,
        model_name=model_name,
    )

    encoded = tokenizer(
        [formatted_query],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    encoded = {key: value.to(device) for key, value in encoded.items()}

    with torch.no_grad():
        outputs = model(**encoded)

    pooled = mean_pool(
        last_hidden_state=outputs.last_hidden_state,
        attention_mask=encoded["attention_mask"],
    )

    if normalize:
        pooled = F.normalize(pooled, p=2, dim=1)

    query_vector = pooled[0].detach().cpu().float().numpy().tolist()

    return query_vector


# ============================================================
# Milvus filter expression
# ============================================================

def quote_milvus_string(value: str) -> str:
    """
    Quote a string value for Milvus filter expression.
    """
    value = str(value)
    value = value.replace("\\", "\\\\").replace('"', '\\"')

    return f'"{value}"'


def build_equality_expr(field_name: str, value: str | None) -> str | None:
    """
    Build one equality expression for Milvus filter.
    """
    if value is None or str(value).strip() == "":
        return None

    return f"{field_name} == {quote_milvus_string(str(value).strip())}"


def build_in_expr(field_name: str, values: list[str] | None) -> str | None:
    """
    Build one IN expression for Milvus filter.
    """
    if not values:
        return None

    clean_values = [str(item).strip() for item in values if str(item).strip()]

    if not clean_values:
        return None

    quoted = ", ".join(quote_milvus_string(item) for item in clean_values)

    return f"{field_name} in [{quoted}]"


def split_csv_values(value: str | None) -> list[str] | None:
    """
    Split comma-separated CLI value.
    """
    if value is None:
        return None

    items = [item.strip() for item in value.split(",") if item.strip()]

    return items or None


def build_filter_expr(
    raw_filter_expr: str | None,
    benchmark_name: str | None,
    doc_type: str | None,
    content_category: str | None,
    chunk_type: str | None,
) -> str:
    """
    Build Milvus scalar filter expression.
    """
    expressions = []

    if raw_filter_expr:
        expressions.append(f"({raw_filter_expr})")

    benchmark_expr = build_equality_expr("benchmark_name", benchmark_name)

    if benchmark_expr:
        expressions.append(benchmark_expr)

    doc_type_expr = build_in_expr("doc_type", split_csv_values(doc_type))

    if doc_type_expr:
        expressions.append(doc_type_expr)

    content_category_expr = build_in_expr(
        "content_category",
        split_csv_values(content_category),
    )

    if content_category_expr:
        expressions.append(content_category_expr)

    chunk_type_expr = build_in_expr("chunk_type", split_csv_values(chunk_type))

    if chunk_type_expr:
        expressions.append(chunk_type_expr)

    return " and ".join(expressions)


# ============================================================
# Milvus search
# ============================================================

def connect_milvus(
    uri: str,
    token: str | None = None,
) -> MilvusClient:
    """
    Connect to Milvus.
    """
    if token:
        return MilvusClient(
            uri=uri,
            token=token,
        )

    return MilvusClient(uri=uri)


def ensure_collection_ready(
    client: MilvusClient,
    collection_name: str,
) -> None:
    """
    Check and load collection before search.
    """
    if not client.has_collection(collection_name=collection_name):
        raise RuntimeError(
            f"Milvus collection does not exist: {collection_name}. "
            "Run python -m src.vector_store.build_milvus first."
        )

    try:
        client.load_collection(collection_name=collection_name)
    except Exception:
        # Collection may already be loaded. Milvus can also handle this differently by mode/version.
        pass


def extract_collection_vector_dimension(description: dict[str, Any], vector_field: str) -> int | None:
    """Extract a vector dimension from common PyMilvus describe formats."""
    fields = description.get("fields", []) if isinstance(description, dict) else []
    for field in fields:
        if not isinstance(field, dict) or field.get("name") != vector_field:
            continue
        for container in [field, field.get("params", {}), field.get("type_params", {})]:
            if isinstance(container, dict) and container.get("dim") is not None:
                return int(container["dim"])
    return None


def validate_collection_dimension(
    client: MilvusClient,
    collection_name: str,
    vector_field: str,
    expected_dimension: int,
) -> None:
    """Fail before search when the selected collection has an incompatible vector field."""
    description = client.describe_collection(collection_name=collection_name)
    actual = extract_collection_vector_dimension(description, vector_field)
    if actual is None:
        raise RuntimeError(
            f"Could not verify vector dimension for collection {collection_name!r}."
        )
    if actual != int(expected_dimension):
        raise RuntimeError(
            f"Milvus vector dimension mismatch for {collection_name!r}: "
            f"expected {expected_dimension}, found {actual}."
        )


def parse_metadata_json(value: Any) -> dict[str, Any]:
    """
    Parse metadata_json field back into a dictionary.
    """
    if not value:
        return {}

    if isinstance(value, dict):
        return value

    try:
        parsed = json.loads(str(value))
    except json.JSONDecodeError:
        return {}

    if isinstance(parsed, dict):
        return parsed

    return {}


def safe_text(value: Any) -> str:
    """
    Convert a value to safe text.
    """
    if value is None:
        return ""

    return str(value)


def get_entity_from_hit(hit: dict[str, Any]) -> dict[str, Any]:
    """
    Extract returned entity fields from a Milvus search hit.
    """
    entity = hit.get("entity")

    if isinstance(entity, dict):
        return entity

    # Some PyMilvus versions flatten output fields directly in the hit.
    return {
        key: value
        for key, value in hit.items()
        if key not in {"id", "distance", "score"}
    }


def get_hit_id(hit: dict[str, Any], entity: dict[str, Any]) -> str:
    """
    Get primary id from Milvus hit.
    """
    for key in ["id", "pk", "primary_key"]:
        value = hit.get(key)

        if value is not None:
            return str(value)

    value = entity.get("id")

    if value is not None:
        return str(value)

    return ""


def get_hit_score(hit: dict[str, Any]) -> float:
    """
    Get score or distance from Milvus hit.
    """
    if hit.get("distance") is not None:
        return float(hit["distance"])

    if hit.get("score") is not None:
        return float(hit["score"])

    return 0.0


def normalize_milvus_hit(
    hit: dict[str, Any],
    rank: int,
) -> dict[str, Any]:
    """
    Normalize one Milvus search hit to the project retrieval result format.
    """
    entity = get_entity_from_hit(hit)
    metadata_json = parse_metadata_json(entity.get("metadata_json"))

    original_metadata = metadata_json.get("metadata", {})

    if not isinstance(original_metadata, dict):
        original_metadata = {}

    result = {
        "rank": rank,
        "retrieval_mode": "milvus_dense",
        "id": get_hit_id(hit, entity),
        "chunk_id": safe_text(entity.get("chunk_id")),
        "text": safe_text(entity.get("text")),
        "score": get_hit_score(hit),
        "dense_score": get_hit_score(hit),
        "benchmark_name": safe_text(entity.get("benchmark_name")),
        "doc_type": safe_text(entity.get("doc_type")),
        "source_title": safe_text(entity.get("source_title")),
        "source_url": safe_text(entity.get("source_url")),
        "local_path": safe_text(entity.get("local_path")),
        "content_category": safe_text(entity.get("content_category")),
        "chunk_type": safe_text(entity.get("chunk_type")),
        "page_number": safe_text(entity.get("page_number")),
        "metadata": {
            **original_metadata,
            "milvus_id": get_hit_id(hit, entity),
            "chunk_id": safe_text(entity.get("chunk_id")),
            "benchmark_name": safe_text(entity.get("benchmark_name")),
            "doc_type": safe_text(entity.get("doc_type")),
            "source_title": safe_text(entity.get("source_title")),
            "source_url": safe_text(entity.get("source_url")),
            "local_path": safe_text(entity.get("local_path")),
            "content_category": safe_text(entity.get("content_category")),
            "chunk_type": safe_text(entity.get("chunk_type")),
            "page_number": safe_text(entity.get("page_number")),
        },
    }

    return result


def milvus_dense_search(
    query: str,
    client: MilvusClient,
    collection_name: str,
    vector_field: str,
    metric_type: str,
    tokenizer: AutoTokenizer,
    model: AutoModel,
    model_name: str,
    device: str,
    max_length: int,
    top_k: int,
    filter_expr: str = "",
) -> list[dict[str, Any]]:
    """
    Run dense vector search against Milvus and return normalized retrieval results.
    """
    query_vector = encode_query(
        query=query,
        tokenizer=tokenizer,
        model=model,
        model_name=model_name,
        device=device,
        max_length=max_length,
        normalize=True,
    )

    search_params = {
        "metric_type": metric_type,
        "params": {},
    }

    raw_results = client.search(
        collection_name=collection_name,
        data=[query_vector],
        anns_field=vector_field,
        search_params=search_params,
        limit=top_k,
        filter=filter_expr or "",
        output_fields=OUTPUT_FIELDS,
    )

    if not raw_results:
        return []

    first_query_hits = raw_results[0]

    results = []

    for rank, hit in enumerate(first_query_hits, start=1):
        if not isinstance(hit, dict):
            hit = dict(hit)

        results.append(
            normalize_milvus_hit(
                hit=hit,
                rank=rank,
            )
        )

    return results


def milvus_vector_search(
    query_vector: list[float] | Any,
    client: MilvusClient,
    collection_name: str,
    vector_field: str,
    metric_type: str,
    top_k: int,
    filter_expr: str = "",
) -> list[dict[str, Any]]:
    """Search Milvus using an already-created provider vector."""
    raw_results = client.search(
        collection_name=collection_name,
        data=[list(query_vector)],
        anns_field=vector_field,
        search_params={"metric_type": metric_type, "params": {}},
        limit=top_k,
        filter=filter_expr or "",
        output_fields=OUTPUT_FIELDS,
    )
    if not raw_results:
        return []
    results: list[dict[str, Any]] = []
    for rank, hit in enumerate(raw_results[0], start=1):
        if not isinstance(hit, dict):
            hit = dict(hit)
        results.append(normalize_milvus_hit(hit, rank))
    return results


# ============================================================
# Output
# ============================================================

def build_retrieval_package(
    query: str,
    results: list[dict[str, Any]],
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """
    Build a retrieval package for debugging and later integration.
    """
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "query": query,
        "retrieval_mode": "milvus_dense",
        "metadata": metadata,
        "result_count": len(results),
        "results": results,
    }


def write_json(record: dict[str, Any], path: str | Path) -> None:
    """
    Write JSON to file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)


def print_search_results(results: list[dict[str, Any]]) -> None:
    """
    Print concise search results.
    """
    print("\nTop Milvus dense results:")

    if not results:
        print("(no results)")
        return

    for result in results:
        text_preview = result.get("text", "")
        text_preview = re.sub(r"\s+", " ", text_preview).strip()

        if len(text_preview) > 220:
            text_preview = text_preview[:220].rstrip() + "..."

        print("-" * 100)
        print(f"Rank: {result.get('rank')}")
        print(f"Score: {result.get('score')}")
        print(f"Benchmark: {result.get('benchmark_name')}")
        print(f"Doc type: {result.get('doc_type')}")
        print(f"Category: {result.get('content_category')}")
        print(f"Source: {result.get('source_title')}")
        print(f"Page: {result.get('page_number')}")
        print(f"Text: {text_preview}")


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="User query.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to config/rag_config.yaml.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help="Number of dense retrieval results.",
    )

    parser.add_argument(
        "--uri",
        type=str,
        default=None,
        help="Milvus URI.",
    )

    parser.add_argument(
        "--token",
        type=str,
        default=None,
        help="Optional Milvus token.",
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
        help="Milvus metric type.",
    )

    parser.add_argument(
        "--vector-field",
        type=str,
        default=None,
        help="Milvus vector field name.",
    )

    parser.add_argument(
        "--embedding-model-name",
        type=str,
        default=None,
        help="Embedding model name.",
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=None,
        help="Tokenizer max length.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto, cuda, or cpu.",
    )

    parser.add_argument(
        "--filter-expr",
        type=str,
        default=None,
        help='Raw Milvus filter expression, e.g. benchmark_name == "Humanity\'s Last Exam".',
    )

    parser.add_argument(
        "--benchmark-name",
        type=str,
        default=None,
        help="Optional benchmark_name filter.",
    )

    parser.add_argument(
        "--doc-type",
        type=str,
        default=None,
        help="Optional comma-separated doc_type filter, e.g. paper,github_readme.",
    )

    parser.add_argument(
        "--content-category",
        type=str,
        default=None,
        help="Optional comma-separated content_category filter.",
    )

    parser.add_argument(
        "--chunk-type",
        type=str,
        default=None,
        help="Optional comma-separated chunk_type filter.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path.",
    )

    return parser.parse_args()

def retrieve_milvus_dense_from_config(
    query: str,
    rag_config: dict[str, Any],
    top_k: int,
    filter_expr: str = "",
    device_arg: str = "auto",
    cli_uri: str | None = None,
    cli_token: str | None = None,
    cli_collection_name: str | None = None,
    cli_metric_type: str | None = None,
    cli_vector_field: str | None = None,
    cli_embedding_model_name: str | None = None,
    cli_max_length: int | None = None,
) -> list[dict[str, Any]]:
    """
    Retrieve dense candidates from Milvus using project config.

    This function is designed for hybrid_search.py / rerank_search.py integration.
    It keeps Milvus-specific connection, embedding, search, and result normalization
    inside milvus_search.py, so upper-level retrieval modules only consume a normal
    list of dense retrieval results.
    """
    milvus_config = get_vector_store_config(rag_config)

    uri = resolve_milvus_uri(
        cli_uri=cli_uri,
        milvus_config=milvus_config,
    )

    token = resolve_optional_token(
        cli_token=cli_token,
        milvus_config=milvus_config,
    )

    collection_name = resolve_collection_name(
        cli_collection_name=cli_collection_name,
        milvus_config=milvus_config,
    )

    metric_type = resolve_metric_type(
        cli_metric_type=cli_metric_type,
        milvus_config=milvus_config,
    )

    vector_field = resolve_vector_field(
        cli_vector_field=cli_vector_field,
        milvus_config=milvus_config,
    )

    device = resolve_device(device_arg)
    embedding_config = safe_get_section(rag_config, "embedding")
    if cli_embedding_model_name:
        rag_config = dict(rag_config)
        embedding_config = dict(embedding_config)
        embedding_config["model_name"] = cli_embedding_model_name
        rag_config["embedding"] = embedding_config
    if cli_max_length is not None:
        rag_config = dict(rag_config)
        embedding_config = dict(embedding_config)
        embedding_config["max_length"] = cli_max_length
        rag_config["embedding"] = embedding_config
    _OBSERVABILITY.stage_timings = {}
    embedding_started = time.perf_counter()
    provider = resolve_embedding_provider(rag_config, device=device)
    query_vector = provider.embed_query(query)
    query_embedding_ms = (time.perf_counter() - embedding_started) * 1000.0
    if len(query_vector) != provider.dimension:
        raise RuntimeError(
            f"Query embedding dimension mismatch: expected {provider.dimension}, got {len(query_vector)}."
        )
    _OBSERVABILITY.embedding = provider.observability()

    dense_started = time.perf_counter()
    client = connect_milvus(
        uri=uri,
        token=token,
    )

    ensure_collection_ready(
        client=client,
        collection_name=collection_name,
    )
    expected_dimension = int(milvus_config.get("expected_dimension") or provider.dimension)
    if expected_dimension != provider.dimension:
        raise RuntimeError(
            f"Config dimension mismatch: provider={provider.dimension}, Milvus expected={expected_dimension}."
        )
    validate_collection_dimension(
        client=client,
        collection_name=collection_name,
        vector_field=vector_field,
        expected_dimension=expected_dimension,
    )

    results = milvus_vector_search(
        query_vector=query_vector,
        client=client,
        collection_name=collection_name,
        vector_field=vector_field,
        metric_type=metric_type,
        top_k=top_k,
        filter_expr=filter_expr,
    )

    _OBSERVABILITY.stage_timings = {
        "query_embedding_ms": round(query_embedding_ms, 3),
        "dense_retrieval_ms": round((time.perf_counter() - dense_started) * 1000.0, 3),
    }

    return results


def main() -> None:
    """
    Run Milvus dense search from CLI.
    """
    args = parse_args()
    rag_config = load_rag_config(args.config)

    milvus_config = get_vector_store_config(rag_config)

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
    metric_type = resolve_metric_type(
        cli_metric_type=args.metric_type,
        milvus_config=milvus_config,
    )
    vector_field = resolve_vector_field(
        cli_vector_field=args.vector_field,
        milvus_config=milvus_config,
    )

    device = resolve_device(args.device)
    output_path = resolve_output_path(
        cli_output_path=args.output,
        rag_config=rag_config,
    )

    filter_expr = build_filter_expr(
        raw_filter_expr=args.filter_expr,
        benchmark_name=args.benchmark_name,
        doc_type=args.doc_type,
        content_category=args.content_category,
        chunk_type=args.chunk_type,
    )

    print("=" * 100)
    print("Milvus Dense Search")
    print("=" * 100)
    print(f"Query: {args.query}")
    print(f"Config path: {args.config}")
    print(f"Milvus URI: {uri}")
    print(f"Collection name: {collection_name}")
    print(f"Metric type: {metric_type}")
    print(f"Vector field: {vector_field}")
    embedding_config = safe_get_section(rag_config, "embedding")
    print(f"Embedding backend: {embedding_config.get('backend', 'local_hf')}")
    print(f"Embedding model: {args.embedding_model_name or embedding_config.get('model_name')}")
    print(f"Device: {device}")
    print(f"Top k: {args.top_k}")
    print(f"Filter expression: {filter_expr or '(none)'}")
    print(f"Output path: {output_path}")

    results = retrieve_milvus_dense_from_config(
        query=args.query,
        rag_config=rag_config,
        top_k=args.top_k,
        filter_expr=filter_expr,
        device_arg=args.device,
        cli_uri=args.uri,
        cli_token=args.token,
        cli_collection_name=args.collection_name,
        cli_metric_type=args.metric_type,
        cli_vector_field=args.vector_field,
        cli_embedding_model_name=args.embedding_model_name,
        cli_max_length=args.max_length,
    )

    metadata = {
        "backend": "milvus",
        "retrieval_mode": "milvus_dense",
        "uri": uri,
        "collection_name": collection_name,
        "metric_type": metric_type,
        "vector_field": vector_field,
        **get_last_embedding_observability(),
        "device": device,
        "top_k": args.top_k,
        "filter_expr": filter_expr,
    }

    package = build_retrieval_package(
        query=args.query,
        results=results,
        metadata=metadata,
    )

    write_json(package, output_path)
    print_search_results(results)

    print("\nMilvus dense search finished.")
    print(f"Result count: {len(results)}")
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()

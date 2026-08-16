from pathlib import Path
import argparse
import json
import re
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.config_loader import load_rag_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]

INDEX_DIR = PROJECT_ROOT / "data" / "index"

EMBEDDINGS_PATH = INDEX_DIR / "chunk_embeddings.npy"
CHUNK_INDEX_PATH = INDEX_DIR / "chunk_index.jsonl"
CONFIG_PATH = INDEX_DIR / "embedding_config.json"

DEFAULT_TOP_K = 5
DEFAULT_SHOW_CHARS = 900

BENCHMARK_ALIAS_MAP = {
    "hle": "Humanity's Last Exam",
    "humanitys last exam": "Humanity's Last Exam",
    "humanity's last exam": "Humanity's Last Exam",
    "humanity’s last exam": "Humanity's Last Exam",
    "humanity s last exam": "Humanity's Last Exam",
    "gsm8k": "GSM8K",
    "gsm 8k": "GSM8K",
    "gsm-8k": "GSM8K",
    "grade school math": "GSM8K",
    "mmlu": "MMLU",
}

BHI_INTENT_KEYWORDS = {
    "bhi",
    "benchmark health",
    "health",
    "healthy",
    "healthier",
    "score",
    "scoring",
    "rank",
    "ranking",
    "得分",
    "分数",
    "排名",
    "健康",
    "健康度",
    "为什么高",
    "为什么低",
    "饱和",
    "区分度",
    "影响力",
    "saturation",
    "anti-saturation",
    "discrimination",
    "impact",
}


# 新增：作者/机构 intent，用于只在用户明确询问作者、贡献者、机构时放开 authors_affiliations chunk。
AUTHOR_INTENT_KEYWORDS = {
    "author",
    "authors",
    "contributor",
    "contributors",
    "created",
    "developed",
    "institution",
    "institutions",
    "affiliation",
    "affiliations",
    "who made",
    "who built",
    "who developed",
    "作者",
    "贡献者",
    "谁做的",
    "谁开发",
    "谁研发",
    "机构",
    "单位",
    "学校",
    "从属机构",
}


# 新增：引用 intent，用于只在用户明确询问 citation 时放开 citation chunk。
CITATION_INTENT_KEYWORDS = {
    "cite",
    "citation",
    "bibtex",
    "reference",
    "引用",
    "怎么引用",
    "参考文献",
    "bib",
}


# 新增：dataset usage intent，用于只在用户问如何加载/使用数据集时放开 dataset_usage chunk。
USAGE_INTENT_KEYWORDS = {
    "load",
    "loading",
    "use",
    "usage",
    "dataset",
    "huggingface",
    "install",
    "code",
    "example",
    "怎么加载",
    "如何加载",
    "怎么使用",
    "如何使用",
    "数据集",
    "代码",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """
    Read a JSONL file.

    Args:
        path: The JSONL file path.

    Returns:
        list[dict]: Loaded records.
    """
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            records.append(json.loads(line))

    return records


def read_json(path: Path) -> dict[str, Any]:
    """
    Read a JSON file.

    Args:
        path: The JSON file path.

    Returns:
        dict: Loaded JSON object.
    """
    if not path.exists():
        raise FileNotFoundError(f"JSON file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def get_device() -> str:
    """
    Select the best available device.

    Returns:
        str: The device name.
    """
    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


def load_vector_index(
    config_path: str | Path | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """
    Load embeddings, chunk index records, and embedding config.

    Returns:
        tuple: Embedding matrix, chunk index records, and config.
    """
    rag_config = load_rag_config(config_path)
    paths_config = rag_config["paths"]

    embeddings_path = paths_config.get("embeddings_path", EMBEDDINGS_PATH)
    chunk_index_path = paths_config.get("chunk_index_path", CHUNK_INDEX_PATH)
    embedding_config_path = paths_config.get("embedding_config_path", CONFIG_PATH)

    if not embeddings_path.exists():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_path}")

    embeddings = np.load(embeddings_path)
    chunk_index = read_jsonl(chunk_index_path)
    config = read_json(embedding_config_path)
    config.setdefault("model_name", rag_config["embedding"].get("model_name"))

    if len(chunk_index) != embeddings.shape[0]:
        raise ValueError(
            f"Index size mismatch: embeddings rows={embeddings.shape[0]}, "
            f"chunk index rows={len(chunk_index)}"
        )

    return embeddings, chunk_index, config


def normalize_for_match(value: str) -> str:
    """
    Normalize text for simple alias matching.

    Args:
        value: Raw text.

    Returns:
        str: Normalized text.
    """
    value = value.lower()
    value = value.replace("’", "'")
    value = re.sub(r"[^a-z0-9]+", "", value)

    return value


def detect_benchmarks(query: str, chunk_index: list[dict[str, Any]]) -> list[str]:
    """
    Detect benchmark names mentioned in the user query.

    Args:
        query: Raw user query.
        chunk_index: Chunk index records.

    Returns:
        list[str]: Detected canonical benchmark names.
    """
    detected = []
    query_norm = normalize_for_match(query)

    for alias, canonical_name in BENCHMARK_ALIAS_MAP.items():
        alias_norm = normalize_for_match(alias)

        if alias_norm and alias_norm in query_norm and canonical_name not in detected:
            detected.append(canonical_name)

    known_benchmarks = sorted(
        {
            record["benchmark_name"]
            for record in chunk_index
            if record.get("benchmark_name")
        },
        key=len,
        reverse=True,
    )

    for benchmark_name in known_benchmarks:
        benchmark_norm = normalize_for_match(benchmark_name)

        if benchmark_norm and benchmark_norm in query_norm and benchmark_name not in detected:
            detected.append(benchmark_name)

    return detected


def has_keyword_intent(query: str, keywords: set[str]) -> bool:
    """
    Detect whether query contains any keyword from a set.

    Args:
        query: Raw user query.
        keywords: Keyword set.

    Returns:
        bool: Whether any keyword is found.
    """
    query_lower = query.lower()

    for keyword in keywords:
        if keyword.lower() in query_lower:
            return True

    return False


def has_bhi_intent(query: str) -> bool:
    """
    Detect whether the query is asking about BHI, health, score, or ranking.

    Args:
        query: Raw user query.

    Returns:
        bool: Whether the query has BHI-related intent.
    """
    return has_keyword_intent(query, BHI_INTENT_KEYWORDS)


# 新增：识别 query 是否在问作者/机构/citation，解决默认检索时作者页和 citation 页被误召回的问题。
# 加入 usage_intent，解决 dataset loading chunk 在健康度诊断问题里误召回的问题。
def detect_query_intents(query: str) -> dict[str, bool]:
    """
    Detect retrieval-related query intents.

    Args:
        query: Raw user query.

    Returns:
        dict: Query intent flags.
    """
    return {
        "bhi_intent": has_bhi_intent(query),
        "author_intent": has_keyword_intent(query, AUTHOR_INTENT_KEYWORDS),
        "citation_intent": has_keyword_intent(query, CITATION_INTENT_KEYWORDS),
        "usage_intent": has_keyword_intent(query, USAGE_INTENT_KEYWORDS),
    }


def expand_query(query: str, detected_benchmarks: list[str], bhi_intent: bool) -> str:
    """
    Expand the user query with canonical benchmark names and BHI-related terms.

    Args:
        query: Raw user query.
        detected_benchmarks: Detected canonical benchmark names.
        bhi_intent: Whether the query has BHI-related intent.

    Returns:
        str: Expanded query.
    """
    parts = [query.strip()]

    for benchmark_name in detected_benchmarks:
        if benchmark_name.lower() not in query.lower():
            parts.append(benchmark_name)

    if bhi_intent:
        parts.append(
            "Benchmark Health Index BHI score capability discrimination "
            "anti-saturation impact benchmark health"
        )

    return "\n".join(parts).strip()


def build_query_text(query: str) -> str:
    """
    Build the query string for E5-style embedding models.

    Args:
        query: The expanded user query.

    Returns:
        str: Query string for embedding.
    """
    query = query.strip()

    return f"query: {query}"


def encode_query(
    model: SentenceTransformer,
    query: str,
) -> np.ndarray:
    """
    Encode the user query into one dense vector.

    Args:
        model: SentenceTransformer model.
        query: Expanded user query.

    Returns:
        np.ndarray: Query embedding with shape [D].
    """
    query_text = build_query_text(query)

    query_embedding = model.encode(
        [query_text],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return query_embedding.astype("float32")[0]


def compute_scores(query_embedding: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """
    Compute dot-product similarity scores.

    Args:
        query_embedding: Query embedding with shape [D].
        embeddings: Chunk embedding matrix with shape [N, D].

    Returns:
        np.ndarray: Similarity scores with shape [N].
    """
    if query_embedding.ndim != 1:
        raise ValueError(f"query_embedding must be 1D, got shape={query_embedding.shape}")

    if embeddings.ndim != 2:
        raise ValueError(f"embeddings must be 2D, got shape={embeddings.shape}")

    if embeddings.shape[1] != query_embedding.shape[0]:
        raise ValueError(
            f"Dimension mismatch: query dim={query_embedding.shape[0]}, "
            f"embedding dim={embeddings.shape[1]}"
        )

    return embeddings @ query_embedding


def normalize_bool(value) -> bool:
    """
    Convert a value to a boolean.

    Args:
        value: Raw value.

    Returns:
        bool: Boolean value.
    """
    if isinstance(value, bool):
        return value

    if value is None:
        return True

    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "none", ""}

    return bool(value)


def get_content_category(record: dict[str, Any]) -> str:
    """
    Get content category from a chunk index record.

    Args:
        record: Chunk index record.

    Returns:
        str: Content category.
    """
    metadata = record.get("metadata", {})

    return record.get("content_category", metadata.get("content_category", "general"))


def get_retrievable(record: dict[str, Any]) -> bool:
    """
    Get retrievable flag from a chunk index record.

    Args:
        record: Chunk index record.

    Returns:
        bool: Whether the record is retrievable.
    """
    metadata = record.get("metadata", {})

    return normalize_bool(record.get("retrievable", metadata.get("retrievable", True)))


# 新增：根据 content_category 和 query intent 过滤候选 chunk，解决作者页、citation 页默认混入诊断答案的问题。
def should_allow_candidate(
    record: dict[str, Any],
    detected_benchmarks: list[str],
    query_intents: dict[str, bool],
    is_forced: bool = False,
) -> bool:
    """
    Decide whether a chunk can be returned for the current query.

    Args:
        record: Chunk index record.
        detected_benchmarks: Detected benchmark names.
        query_intents: Query intent flags.
        is_forced: Whether the chunk is force-included.

    Returns:
        bool: Whether the chunk is allowed.
    """
    if is_forced:
        return True

    if not get_retrievable(record):
        return False

    content_category = get_content_category(record)

    # 新增：默认过滤 noise / references，避免 PDF 乱码和参考文献页进入诊断类结果。
    if content_category in {"noise_artifact", "references"}:
        return False

    if content_category == "authors_affiliations" and not query_intents["author_intent"]:
        return False

    if content_category == "citation" and not query_intents["citation_intent"]:
        return False

    # 新增：只有用户问加载/使用方式时，才允许 dataset_usage 进入结果。
    if content_category == "dataset_usage" and not query_intents["usage_intent"]:
        return False

    if (
        record.get("chunk_type") == "benchmark_card"
        and detected_benchmarks
        and record.get("benchmark_name") not in set(detected_benchmarks)
    ):
        return False

    return True


def find_bhi_card_indices(
    chunk_index: list[dict[str, Any]],
    detected_benchmarks: list[str],
) -> list[int]:
    """
    Find BHI card chunk indices for detected benchmarks.

    Args:
        chunk_index: Chunk index records.
        detected_benchmarks: Detected canonical benchmark names.

    Returns:
        list[int]: Embedding indices of matching BHI card chunks.
    """
    target_set = set(detected_benchmarks)
    indices = []

    if not target_set:
        return indices

    for row_idx, record in enumerate(chunk_index):
        if record.get("chunk_type") != "benchmark_card":
            continue

        if record.get("benchmark_name") in target_set:
            indices.append(row_idx)

    return indices


def build_result(
    rank: int,
    embedding_index: int,
    score: float,
    record: dict[str, Any],
    retrieval_mode: str,
) -> dict[str, Any]:
    """
    Build one retrieval result record.

    Args:
        rank: Final display rank.
        embedding_index: Embedding matrix row index.
        score: Similarity score.
        record: Chunk index record.
        retrieval_mode: Retrieval mode label.

    Returns:
        dict: Retrieval result.
    """
    return {
        "rank": rank,
        "score": float(score),
        "embedding_index": int(embedding_index),
        "retrieval_mode": retrieval_mode,
        "chunk_id": record["chunk_id"],
        "chunk_type": record["chunk_type"],
        "benchmark_name": record["benchmark_name"],
        "doc_type": record["doc_type"],
        "source_title": record["source_title"],
        "source_url": record["source_url"],
        "page_number": record.get("page_number"),
        "section_title": record.get("section_title"),
        "content_category": get_content_category(record),
        "retrievable": get_retrievable(record),
        "text": record["text"],
        "metadata": record.get("metadata", {}),
    }


def search_top_k(
    scores: np.ndarray,
    chunk_index: list[dict[str, Any]],
    top_k: int,
    detected_benchmarks: list[str],
    query_intents: dict[str, bool],
    forced_indices: list[int] | None = None,
) -> list[dict[str, Any]]:
    """
    Search top-k chunks and optionally force selected chunks into the results.

    Args:
        scores: Similarity scores with shape [N].
        chunk_index: Chunk index records aligned with embeddings.
        top_k: Number of chunks to return.
        detected_benchmarks: Detected benchmark names.
        query_intents: Query intent flags.
        forced_indices: Embedding indices that should be included first.

    Returns:
        list[dict]: Ranked retrieval results.
    """
    forced_indices = forced_indices or []
    top_k = min(top_k, len(scores))

    selected_indices = []
    selected_modes = {}

    for idx in forced_indices:
        if idx not in selected_indices and should_allow_candidate(
            record=chunk_index[idx],
            detected_benchmarks=detected_benchmarks,
            query_intents=query_intents,
            is_forced=True,
        ):
            selected_indices.append(idx)
            selected_modes[idx] = "forced_bhi_card"

    vector_ranked_indices = np.argsort(scores)[::-1]

    for idx in vector_ranked_indices:
        idx = int(idx)

        if idx in selected_indices:
            continue

        record = chunk_index[idx]

        if not should_allow_candidate(
            record=record,
            detected_benchmarks=detected_benchmarks,
            query_intents=query_intents,
            is_forced=False,
        ):
            continue

        selected_indices.append(idx)
        selected_modes[idx] = "vector_search"

        if len(selected_indices) >= top_k:
            break

    results = []

    for rank, embedding_index in enumerate(selected_indices[:top_k], start=1):
        record = chunk_index[int(embedding_index)]

        result = build_result(
            rank=rank,
            embedding_index=int(embedding_index),
            score=float(scores[embedding_index]),
            record=record,
            retrieval_mode=selected_modes[embedding_index],
        )

        results.append(result)

    return results


def print_results(results: list[dict[str, Any]], show_chars: int) -> None:
    """
    Print retrieval results in a readable format.

    Args:
        results: Ranked retrieval results.
        show_chars: Number of text characters to show per result.
    """
    for result in results:
        print("\n" + "=" * 100)
        print(f"Rank: {result['rank']}")
        print(f"Score: {result['score']:.4f}")
        print(f"Retrieval mode: {result['retrieval_mode']}")
        print(f"Embedding index: {result['embedding_index']}")
        print(f"Chunk ID: {result['chunk_id']}")
        print(f"Chunk type: {result['chunk_type']}")
        print(f"Content category: {result['content_category']}")
        print(f"Retrievable: {result['retrievable']}")
        print(f"Benchmark: {result['benchmark_name']}")
        print(f"Doc type: {result['doc_type']}")
        print(f"Source title: {result['source_title']}")
        print(f"Page number: {result['page_number']}")
        print(f"Section title: {result['section_title']}")
        print("-" * 100)
        print(result["text"][:show_chars])


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.

    Returns:
        argparse.Namespace: Parsed arguments.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="User query for vector search.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Number of top chunks to return.",
    )

    parser.add_argument(
        "--show-chars",
        type=int,
        default=None,
        help="Number of characters to print for each retrieved chunk.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to rag_config.yaml.",
    )

    return parser.parse_args()


def main() -> None:
    """
    Run the vector search pipeline with query expansion and category filtering.
    """
    args = parse_args()
    rag_config = load_rag_config(args.config)
    paths_config = rag_config["paths"]
    retrieval_config = rag_config["retrieval"]

    embeddings_path = paths_config.get("embeddings_path", EMBEDDINGS_PATH)
    chunk_index_path = paths_config.get("chunk_index_path", CHUNK_INDEX_PATH)
    embedding_config_path = paths_config.get("embedding_config_path", CONFIG_PATH)
    top_k = (
        args.top_k
        if args.top_k is not None
        else int(retrieval_config.get("default_top_k_vector", DEFAULT_TOP_K))
    )
    show_chars = (
        args.show_chars
        if args.show_chars is not None
        else int(retrieval_config.get("default_show_chars", DEFAULT_SHOW_CHARS))
    )
    force_bhi_card = normalize_bool(retrieval_config.get("force_bhi_card", True))

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Config path: {rag_config['_metadata']['config_path']}")
    print(f"Embeddings path: {embeddings_path}")
    print(f"Chunk index path: {chunk_index_path}")
    print(f"Embedding config path: {embedding_config_path}")

    embeddings, chunk_index, config = load_vector_index(config_path=args.config)

    model_name = config["model_name"]
    device = get_device()

    detected_benchmarks = detect_benchmarks(args.query, chunk_index)
    query_intents = detect_query_intents(args.query)
    expanded_query = expand_query(
        query=args.query,
        detected_benchmarks=detected_benchmarks,
        bhi_intent=query_intents["bhi_intent"],
    )

    print(f"Loaded embeddings shape: {embeddings.shape}")
    print(f"Loaded chunk index rows: {len(chunk_index)}")
    print(f"Model name: {model_name}")
    print(f"Using device: {device}")
    print(f"Original query: {args.query}")
    print(f"Detected benchmarks: {detected_benchmarks}")
    print(f"Query intents: {query_intents}")
    print(f"Expanded query: {expanded_query}")
    print(f"Top k: {top_k}")

    model = SentenceTransformer(model_name, device=device)

    query_embedding = encode_query(
        model=model,
        query=expanded_query,
    )

    print(f"Query embedding shape: {query_embedding.shape}")

    scores = compute_scores(
        query_embedding=query_embedding,
        embeddings=embeddings,
    )

    forced_indices = []

    if force_bhi_card and query_intents["bhi_intent"] and detected_benchmarks:
        forced_indices = find_bhi_card_indices(
            chunk_index=chunk_index,
            detected_benchmarks=detected_benchmarks,
        )

    print(f"Forced BHI card indices: {forced_indices}")

    results = search_top_k(
        scores=scores,
        chunk_index=chunk_index,
        top_k=top_k,
        detected_benchmarks=detected_benchmarks,
        query_intents=query_intents,
        forced_indices=forced_indices,
    )

    print_results(
        results=results,
        show_chars=show_chars,
    )


if __name__ == "__main__":
    main()

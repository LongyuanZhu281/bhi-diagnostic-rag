from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import threading
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from src.retrieval.milvus_search import (
    get_last_dense_stage_timings,
    retrieve_milvus_dense_from_config,
)
from src.retrieval.chunk_mapping import normalized_text


# =========================
# Data structures
# =========================

@dataclass
class ChunkRecord:
    """
    One retrievable chunk.

    index:
        Integer position in chunk_index.jsonl and chunk_embeddings.npy.

    text:
        Chunk text used for BM25 and output preview.

    metadata:
        Metadata used by evaluation and downstream RAG.
    """
    index: int
    text: str
    metadata: Dict[str, Any]
    raw: Dict[str, Any]


@dataclass
class SearchHit:
    """
    One retrieval hit from dense, BM25, or hybrid fusion.
    """
    index: int
    score: float
    dense_score: Optional[float] = None
    bm25_score: Optional[float] = None
    dense_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    hybrid_rank: Optional[int] = None
    final_score: Optional[float] = None
    boost_reasons: List[str] = field(default_factory=list)


@dataclass
class QueryProfile:
    """
    Project-aware interpretation of user query.

    intents:
        Query intent labels such as citation, authors, bhi_metrics, etc.

    target_benchmarks:
        Explicitly mentioned benchmark names detected from query.
    """
    original_query: str
    expanded_query: str
    intents: Set[str]
    target_benchmarks: List[str]
    stage_timings: Dict[str, float] = field(default_factory=dict)


# =========================
# File utilities
# =========================

def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e

    return rows


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# =========================
# Config and path resolution
# =========================

def load_yaml_config(config_path: Optional[Path]) -> Dict[str, Any]:
    """
    Load YAML config if available.

    This script still works without YAML because it can also auto-discover
    chunk_index.jsonl, chunk_embeddings.npy, and embedding_config.json.
    """
    if config_path is None or not config_path.exists():
        return {}

    try:
        import yaml  # type: ignore
    except Exception:
        return {}

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    return data if isinstance(data, dict) else {}


def recursive_find_values_by_key(
    obj: Any,
    key_patterns: Iterable[str],
) -> List[str]:
    """
    Search nested config dict for string values whose key contains one of
    the given patterns.
    """
    patterns = [x.lower() for x in key_patterns]
    found: List[str] = []

    if isinstance(obj, dict):
        for k, v in obj.items():
            k_lower = str(k).lower()

            if any(pattern in k_lower for pattern in patterns):
                if isinstance(v, str):
                    found.append(v)

            found.extend(recursive_find_values_by_key(v, patterns))

    elif isinstance(obj, list):
        for item in obj:
            found.extend(recursive_find_values_by_key(item, patterns))

    return found


def get_nested_config_value(
    config: Dict[str, Any],
    path: List[str],
    default: Any = None,
) -> Any:
    """
    Read nested config value by path.
    """
    current: Any = config

    for key in path:
        if not isinstance(current, dict):
            return default

        if key not in current:
            return default

        current = current[key]

    return current


def resolve_dense_backend(
    config: Dict[str, Any],
    explicit_dense_backend: Optional[str],
) -> str:
    """
    Resolve dense retrieval backend.

    Priority:
    1. CLI --dense-backend
    2. retrieval.dense_backend
    3. vector_store.backend
    4. local_numpy
    """
    backend = (
        explicit_dense_backend
        or get_nested_config_value(config, ["retrieval", "dense_backend"])
        or get_nested_config_value(config, ["vector_store", "backend"])
        or "local_numpy"
    )

    backend = str(backend).strip().lower()

    alias_map = {
        "numpy": "local_numpy",
        "local": "local_numpy",
        "local_dense": "local_numpy",
        "local-numpy": "local_numpy",
    }

    backend = alias_map.get(backend, backend)

    if backend not in {"local_numpy", "milvus"}:
        raise ValueError(
            f"Unsupported dense backend: {backend}. "
            "Use local_numpy or milvus."
        )

    return backend


def resolve_path(path_str: str, project_root: Path, config_path: Optional[Path]) -> Path:
    """
    Resolve relative paths from project root first, then from config directory.
    """
    p = Path(path_str)

    if p.is_absolute():
        return p

    from_root = project_root / p
    if from_root.exists():
        return from_root

    if config_path is not None:
        from_config_dir = config_path.parent / p
        if from_config_dir.exists():
            return from_config_dir

    return from_root


def find_first_existing(
    project_root: Path,
    config: Dict[str, Any],
    config_path: Optional[Path],
    explicit_path: Optional[str],
    config_key_patterns: List[str],
    filename_patterns: List[str],
) -> Path:
    """
    Find an input file from:
    1. explicit CLI path
    2. config values
    3. recursive filename search
    """
    candidates: List[Path] = []

    if explicit_path:
        candidates.append(resolve_path(explicit_path, project_root, config_path))

    for raw_path in recursive_find_values_by_key(config, config_key_patterns):
        candidates.append(resolve_path(raw_path, project_root, config_path))

    configured_candidate_count = len(candidates)

    # A configured/explicit artifact path is authoritative. Falling back to a
    # recursively discovered baseline index would silently mix corpora/models.
    if configured_candidate_count == 0:
        for filename_pattern in filename_patterns:
            candidates.extend(project_root.rglob(filename_pattern))

    seen = set()
    unique: List[Path] = []

    for p in candidates:
        try:
            rp = p.resolve()
        except Exception:
            rp = p

        if str(rp) not in seen:
            seen.add(str(rp))
            unique.append(p)

    for p in unique:
        if p.exists() and p.is_file():
            return p

    if configured_candidate_count:
        raise FileNotFoundError(
            "Configured artifact path does not exist; refusing recursive fallback: "
            + ", ".join(str(path) for path in unique)
        )

    searched = ", ".join(filename_patterns)
    raise FileNotFoundError(
        f"Could not find required file. Tried explicit path, config keys "
        f"{config_key_patterns}, and recursive patterns: {searched}"
    )


def find_chunk_index_path(
    project_root: Path,
    config: Dict[str, Any],
    config_path: Optional[Path],
    explicit_path: Optional[str],
) -> Path:
    return find_first_existing(
        project_root=project_root,
        config=config,
        config_path=config_path,
        explicit_path=explicit_path,
        config_key_patterns=[
            "chunk_index",
            "chunk_index_path",
            "chunks_index",
            "chunk_metadata",
        ],
        filename_patterns=[
            "chunk_index.jsonl",
            "*chunk_index*.jsonl",
        ],
    )


def find_embeddings_path(
    project_root: Path,
    config: Dict[str, Any],
    config_path: Optional[Path],
    explicit_path: Optional[str],
) -> Path:
    return find_first_existing(
        project_root=project_root,
        config=config,
        config_path=config_path,
        explicit_path=explicit_path,
        config_key_patterns=[
            "chunk_embeddings",
            "embeddings_path",
            "embedding_matrix",
            "vector_path",
        ],
        filename_patterns=[
            "chunk_embeddings.npy",
            "*embeddings*.npy",
        ],
    )


def find_embedding_config_path(
    project_root: Path,
    config: Dict[str, Any],
    config_path: Optional[Path],
    explicit_path: Optional[str],
) -> Optional[Path]:
    try:
        return find_first_existing(
            project_root=project_root,
            config=config,
            config_path=config_path,
            explicit_path=explicit_path,
            config_key_patterns=[
                "embedding_config",
                "embedding_config_path",
            ],
            filename_patterns=[
                "embedding_config.json",
                "*embedding_config*.json",
            ],
        )
    except FileNotFoundError:
        return None


def find_model_name(
    config: Dict[str, Any],
    embedding_config: Dict[str, Any],
    explicit_model_name: Optional[str],
) -> str:
    """
    Resolve embedding model name.

    Priority:
    1. CLI --model-name
    2. embedding_config.json
    3. config/rag_config.yaml
    4. project default
    """
    if explicit_model_name:
        return explicit_model_name

    for key in ["model_name", "embedding_model", "model"]:
        value = embedding_config.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    value = get_nested_config_value(config, ["embedding", "model_name"])

    if isinstance(value, str) and value.strip():
        return value.strip()

    values = recursive_find_values_by_key(
        config,
        ["embedding_model", "model_name", "embedding_model_name"],
    )

    for value in values:
        if isinstance(value, str) and value.strip():
            return value.strip()

    return "intfloat/multilingual-e5-small"


# =========================
# Chunk loading and normalization
# =========================

TEXT_KEYS = [
    "text",
    "chunk_text",
    "content",
    "page_content",
    "body",
    "snippet",
    "document",
]


def extract_text(row: Dict[str, Any]) -> str:
    """
    Extract chunk text from common possible fields.
    """
    for key in TEXT_KEYS:
        value = row.get(key)

        if isinstance(value, str) and value.strip():
            return value.strip()

    for nested_key in ["chunk", "document", "node"]:
        nested = row.get(nested_key)

        if isinstance(nested, dict):
            for key in TEXT_KEYS:
                value = nested.get(key)

                if isinstance(value, str) and value.strip():
                    return value.strip()

    return json.dumps(row, ensure_ascii=False)


def extract_metadata(row: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge metadata from nested and top-level fields.
    """
    metadata: Dict[str, Any] = {}

    for key in ["metadata", "meta", "payload"]:
        value = row.get(key)

        if isinstance(value, dict):
            metadata.update(value)

    for nested_key in ["chunk", "document", "node"]:
        nested = row.get(nested_key)

        if isinstance(nested, dict):
            nested_metadata = nested.get("metadata")

            if isinstance(nested_metadata, dict):
                metadata.update(nested_metadata)

    for k, v in row.items():
        if k in TEXT_KEYS or k in {"metadata", "meta", "payload", "chunk", "document", "node"}:
            continue

        if isinstance(v, (str, int, float, bool)) or v is None:
            metadata.setdefault(k, v)

    return metadata


def load_chunks(chunk_index_path: Path) -> List[ChunkRecord]:
    """
    Load chunk_index.jsonl and normalize each row into ChunkRecord.
    """
    rows = read_jsonl(chunk_index_path)
    chunks: List[ChunkRecord] = []

    for idx, row in enumerate(rows):
        text = extract_text(row)
        metadata = extract_metadata(row)

        chunks.append(
            ChunkRecord(
                index=idx,
                text=text,
                metadata=metadata,
                raw=row,
            )
        )

    return chunks


def load_embedding_matrix(embeddings_path: Path, expected_rows: int) -> np.ndarray:
    """
    Load chunk_embeddings.npy and validate row count.
    """
    embeddings = np.load(embeddings_path)

    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding matrix, got shape {embeddings.shape}"
        )

    if embeddings.shape[0] != expected_rows:
        raise ValueError(
            f"Embedding row count mismatch: embeddings has {embeddings.shape[0]} rows, "
            f"chunk index has {expected_rows} rows."
        )

    return embeddings.astype("float32")


# =========================
# Benchmark alias and query expansion
# =========================

DEMO_BENCHMARK_ALIASES: Dict[str, Tuple[str, ...]] = {
    "Humanity's Last Exam": ("HLE", "Humanitys Last Exam"),
    "SimpleQA": ("Simple QA",),
    "BrowseComp": ("Browse Comp",),
    "ARC-AGI-2": ("ARC AGI 2", "ARC-AGI2"),
    "LiveCodeBench-V6": ("LiveCodeBench", "LiveCodeBench V6", "LCB"),
    "ZeroBench": ("Zero Bench",),
    "SWE-Bench": ("SWE Bench",),
    "GPQA-Diamond": ("GPQA", "GPQA Diamond"),
    "MMLU-Pro": ("MMLU Pro", "MMLUPro"),
    "HealthBench": ("Health Bench",),
    "MathVista": ("Math Vista",),
    "LongBench-v2": ("LongBench v2",),
    "IFEval": ("IF Eval",),
    "HumanEval": ("Human Eval",),
    "MBPP": ("Mostly Basic Python Problems",),
    "GSM8K": ("GSM 8K", "GSM-8K"),
    "MMLU": ("Massive Multitask Language Understanding",),
    "HellaSwag": ("Hella Swag",),
    "C-Eval": ("C Eval", "CEval"),
    "ARC-Challenge": ("ARC Challenge",),
}


def normalize_benchmark_match_text(value: str) -> str:
    """Normalize harmless Latin punctuation variants without rewriting queries."""
    normalized = value.casefold().replace("’", "'").replace("'", "")
    normalized = re.sub(r"[\s_-]+", " ", normalized)
    return normalized.strip()

def build_benchmark_aliases(chunks: List[ChunkRecord]) -> Dict[str, str]:
    """
    Build abbreviation aliases from benchmark names.

    Example:
    Humanity's Last Exam -> HLE

    The returned dict maps lower-case alias/name to canonical benchmark name.
    """
    aliases: Dict[str, str] = {}

    for canonical_name, configured_aliases in DEMO_BENCHMARK_ALIASES.items():
        for alias in (canonical_name, *configured_aliases):
            aliases.setdefault(normalize_benchmark_match_text(alias), canonical_name)

    for chunk in chunks:
        name = chunk.metadata.get("benchmark_name")

        if not isinstance(name, str) or not name.strip():
            continue

        name = name.strip()
        aliases.setdefault(normalize_benchmark_match_text(name), name)

        words = re.findall(r"[A-Za-z0-9]+", name)

        if len(words) >= 2:
            acronym = "".join(word[0] for word in words if word).upper()

            if len(acronym) >= 2:
                aliases.setdefault(normalize_benchmark_match_text(acronym), name)

    return aliases


def query_contains_alias(query_lower: str, alias_lower: str) -> bool:
    """
    Detect whether query contains an alias.

    For short English aliases like HLE, use word boundary.
    For full names, use substring matching.
    """
    query_normalized = normalize_benchmark_match_text(query_lower)
    alias_normalized = normalize_benchmark_match_text(alias_lower)
    pattern = rf"(?<![a-z0-9]){re.escape(alias_normalized)}(?![a-z0-9])"
    return re.search(pattern, query_normalized) is not None


def find_benchmark_alias_matches(
    query: str, aliases: Dict[str, str]
) -> List[Tuple[int, int, str]]:
    """Find non-overlapping aliases in query order, preferring longer matches."""
    query_normalized = normalize_benchmark_match_text(query)
    candidates: List[Tuple[int, int, str, int]] = []
    for alias, canonical_name in aliases.items():
        alias_normalized = normalize_benchmark_match_text(alias)
        pattern = rf"(?<![a-z0-9]){re.escape(alias_normalized)}(?![a-z0-9])"
        for match in re.finditer(pattern, query_normalized):
            candidates.append(
                (match.start(), match.end(), canonical_name, len(alias_normalized))
            )

    selected: List[Tuple[int, int, str]] = []
    for start, end, canonical_name, _length in sorted(
        candidates, key=lambda item: (item[0], -item[3], item[1])
    ):
        if any(start < kept_end and end > kept_start for kept_start, kept_end, _ in selected):
            continue
        selected.append((start, end, canonical_name))
    return selected


def detect_target_benchmarks(
    query: str,
    aliases: Dict[str, str],
) -> List[str]:
    """
    Detect benchmark names explicitly mentioned in query.
    """
    targets: List[str] = []
    for _start, _end, canonical_name in find_benchmark_alias_matches(query, aliases):
        if canonical_name not in targets:
            targets.append(canonical_name)
    return targets


def expand_query(query: str, aliases: Dict[str, str]) -> str:
    """
    Add benchmark full names when user uses an abbreviation.

    Example:
    HLE 为什么 BHI 高？
    ->
    HLE 为什么 BHI 高？
    Humanity's Last Exam
    """
    additions: List[str] = []
    query_normalized = normalize_benchmark_match_text(query)

    for full_name in detect_target_benchmarks(query, aliases):
        canonical_normalized = normalize_benchmark_match_text(full_name)
        pattern = rf"(?<![a-z0-9]){re.escape(canonical_normalized)}(?![a-z0-9])"
        if re.search(pattern, query_normalized) is None:
            additions.append(full_name)

    if not additions:
        return query

    return query + "\n" + "\n".join(dict.fromkeys(additions))


# =========================
# Project-aware query intent detection
# =========================

def contains_any(text_lower: str, keywords: Iterable[str]) -> bool:
    """
    Check whether any keyword appears in lower-case text.
    """
    return any(keyword.lower() in text_lower for keyword in keywords)


CHINESE_BHI_HIGH_PHRASES = (
    "涓轰粈涔堝緱鍒嗚繖涔堥珮",
    "涓轰粈涔堝垎杩欎箞楂",
    "BHI涓轰粈涔堣繖涔堥珮",
    "鍋ュ悍搴︿负浠€涔堥珮",
    "为什么得分这么高",
    "为什么分这么高",
    "bhi为什么这么高",
    "健康度为什么高",
)
CHINESE_BHI_LOW_PHRASES = (
    "涓轰粈涔堝緱鍒嗚繖涔堜綆",
    "涓轰粈涔堝垎杩欎箞浣",
    "BHI涓轰粈涔堣繖涔堜綆",
    "鍋ュ悍搴︿负浠€涔堜綆",
    "为什么得分这么低",
    "为什么分这么低",
    "bhi为什么这么低",
    "健康度为什么低",
)
CHINESE_EXPLICIT_BHI_MARKERS = ("bhi", "鍋ュ悍搴", "健康度")
MODEL_PERFORMANCE_MARKERS = (" model", "model ", "accuracy", "performance", "妯″瀷", "模型")


def detect_chinese_bhi_score_polarity(
    query: str, *, has_benchmark_target: bool
) -> Optional[str]:
    """Recognize only the small Chinese/mojibake BHI phrase set used by the demo."""
    q = query.casefold()
    high = contains_any(q, CHINESE_BHI_HIGH_PHRASES)
    low = contains_any(q, CHINESE_BHI_LOW_PHRASES)
    if not high and not low:
        return None
    explicit_bhi = contains_any(q, CHINESE_EXPLICIT_BHI_MARKERS)
    explicit_model_performance = contains_any(q, MODEL_PERFORMANCE_MARKERS)
    if not explicit_bhi and (not has_benchmark_target or explicit_model_performance):
        return None
    return "low" if low else "high"


def detect_query_intents(
    query: str, *, has_benchmark_target: bool = False
) -> Set[str]:
    """
    Detect query intents used for project-aware retrieval.

    These intents control category boosting, category penalty, and BHI card injection.
    """
    q = query.lower()
    intents: Set[str] = set()
    chinese_bhi_polarity = detect_chinese_bhi_score_polarity(
        query, has_benchmark_target=has_benchmark_target
    )
    if chinese_bhi_polarity is not None:
        intents.update({"bhi_metrics", "bhi_explain", f"bhi_{chinese_bhi_polarity}"})

    if contains_any(
        q,
        [
            "citation",
            "cite",
            "bibtex",
            "引用",
            "引文",
            "怎么引",
            "如何引",
        ],
    ):
        intents.add("citation")

    if contains_any(
        q,
        [
            "作者",
            "机构",
            "单位",
            "author",
            "authors",
            "affiliation",
            "affiliations",
        ],
    ):
        intents.add("authors")

    if contains_any(
        q,
        [
            "dataset usage",
            "data usage",
            "dataset",
            "数据集",
            "数据使用",
            "数据集使用",
            "huggingface",
            "load_dataset",
            "cais/hle",
            "download",
        ],
    ):
        intents.add("dataset_usage")

    if contains_any(
        q,
        [
            "bhi",
            "s_disc",
            "s_sat",
            "s_imp",
            "edr",
            "robust_cv",
            "s_static",
            "s_dynamic",
            "指标",
            "得分",
            "分数",
            "分别是多少",
        ],
    ):
        intents.add("bhi_metrics")

    if "benchmark" in q and contains_any(q, ["saturation", "saturated", "outdated", "healthiest", "unhealthy"]):
        intents.add("bhi_metrics")

    # Health/saturation language is a BHI request even when the user does not
    # know or spell out the project acronym.
    if contains_any(
        q,
        [
            "benchmark health",
            "benchmark saturation",
            "benchmarks are saturated",
            "benchmarks look saturated",
            "benchmarks look outdated",
            "benchmarks are outdated",
            "benchmarks are healthiest",
            "benchmarks look the healthiest",
            "widely used benchmark still be unhealthy",
        ],
    ):
        intents.add("bhi_metrics")

    if contains_any(
        q,
        [
            "为什么",
            "why",
            "high bhi",
            "low bhi",
            "得分高",
            "得分低",
            "高分",
            "低分",
            "诊断",
        ],
    ) and ("bhi_metrics" in intents or "bhi" in q):
        intents.add("bhi_explain")

    chinese_score_phrase = contains_any(
        q, (*CHINESE_BHI_HIGH_PHRASES, *CHINESE_BHI_LOW_PHRASES)
    )
    if (
        chinese_score_phrase
        and contains_any(q, MODEL_PERFORMANCE_MARKERS)
        and not contains_any(q, CHINESE_EXPLICIT_BHI_MARKERS)
    ):
        intents.difference_update({"bhi_metrics", "bhi_explain", "bhi_high", "bhi_low"})

    if contains_any(
        q,
        [
            "methodology",
            "method",
            "方法",
            "设计",
            "benchmark methodology",
            "collection",
            "review process",
            "评测方法",
            "构建方法",
        ],
    ):
        intents.add("methodology")

    if contains_any(
        q,
        [
            "results",
            "result",
            "实验结果",
            "结果",
            "evaluation results",
            "accuracy",
            "performance",
            "表现",
            "说明了什么",
        ],
    ):
        intents.add("results")

    if contains_any(
        q,
        [
            "是什么",
            "what is",
            "介绍",
            "定义",
        ],
    ):
        intents.add("identity")

    if not intents:
        intents.add("general")

    return intents


def build_query_profile(query: str, chunks: List[ChunkRecord]) -> QueryProfile:
    """
    Build query profile: expanded query + intents + target benchmarks.
    """
    aliases = build_benchmark_aliases(chunks)
    expanded_query = expand_query(query, aliases)
    target_benchmarks = detect_target_benchmarks(query, aliases)
    intents = detect_query_intents(query, has_benchmark_target=bool(target_benchmarks))

    return QueryProfile(
        original_query=query,
        expanded_query=expanded_query,
        intents=intents,
        target_benchmarks=target_benchmarks,
    )


# =========================
# Metadata helpers
# =========================

def normalize_label(value: Any) -> str:
    """
    Normalize metadata label to lower-case string.
    """
    if value is None:
        return ""

    return str(value).strip().lower()


def get_content_category(chunk: ChunkRecord) -> str:
    """
    Get content_category from chunk metadata.
    """
    return normalize_label(chunk.metadata.get("content_category"))


def get_chunk_type(chunk: ChunkRecord) -> str:
    """
    Get chunk_type from chunk metadata.
    """
    return normalize_label(chunk.metadata.get("chunk_type"))


def get_doc_type(chunk: ChunkRecord) -> str:
    """
    Get doc_type from chunk metadata.
    """
    return normalize_label(chunk.metadata.get("doc_type"))


def get_benchmark_name(chunk: ChunkRecord) -> str:
    """
    Get benchmark_name from chunk metadata.
    """
    value = chunk.metadata.get("benchmark_name")

    if isinstance(value, str):
        return value.strip()

    return ""


def is_benchmark_card(chunk: ChunkRecord) -> bool:
    """
    Detect structured BHI benchmark card chunks.
    """
    category = get_content_category(chunk)
    chunk_type = get_chunk_type(chunk)
    doc_type = get_doc_type(chunk)

    return (
        category in {"bhi_metrics", "benchmark_card"}
        or chunk_type == "benchmark_card"
        or doc_type == "bhi_structured_card"
    )


def benchmark_matches_target(
    benchmark_name: str,
    target_benchmarks: Iterable[str],
) -> bool:
    """
    Check whether a benchmark name matches one of the target benchmarks.
    """
    if not target_benchmarks:
        return True

    benchmark_lower = benchmark_name.lower()

    for target in target_benchmarks:
        target_lower = target.lower()

        if benchmark_lower == target_lower:
            return True

        if benchmark_lower in target_lower or target_lower in benchmark_lower:
            return True

    return False


def hit_matches_target_benchmark(
    hit: SearchHit,
    chunks: List[ChunkRecord],
    target_benchmarks: Iterable[str],
) -> bool:
    """
    Check whether a hit belongs to the target benchmark.
    """
    if not target_benchmarks:
        return True

    chunk = chunks[hit.index]
    benchmark_name = get_benchmark_name(chunk)

    return benchmark_matches_target(benchmark_name, target_benchmarks)


# =========================
# BM25 sparse retrieval
# =========================

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> List[str]:
    """
    Simple tokenizer for BM25.

    - English / metric names: keeps words, numbers, underscores.
    - Chinese: keeps individual Chinese characters.
    """
    return [m.group(0).lower() for m in TOKEN_PATTERN.finditer(text)]


class BM25Index:
    """
    Minimal BM25 implementation with no extra dependency.

    It stores tokenized documents, document frequencies, and IDF values.
    """

    def __init__(
        self,
        documents: List[str],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        self.documents = documents
        self.k1 = k1
        self.b = b

        self.tokenized_docs = [tokenize(doc) for doc in documents]
        self.doc_lens = [len(tokens) for tokens in self.tokenized_docs]
        self.avgdl = sum(self.doc_lens) / max(len(self.doc_lens), 1)

        self.doc_freq: Dict[str, int] = defaultdict(int)
        self.term_freqs: List[Counter[str]] = []

        for tokens in self.tokenized_docs:
            tf = Counter(tokens)
            self.term_freqs.append(tf)

            for term in tf.keys():
                self.doc_freq[term] += 1

        self.num_docs = len(self.documents)
        self.idf = {
            term: math.log(1 + (self.num_docs - df + 0.5) / (df + 0.5))
            for term, df in self.doc_freq.items()
        }

    def score_document(self, query_tokens: List[str], doc_idx: int) -> float:
        """
        Compute BM25 score for one document.
        """
        score = 0.0
        doc_len = self.doc_lens[doc_idx]
        tf = self.term_freqs[doc_idx]

        for term in query_tokens:
            if term not in tf:
                continue

            term_freq = tf[term]
            idf = self.idf.get(term, 0.0)

            numerator = term_freq * (self.k1 + 1)
            denominator = term_freq + self.k1 * (
                1 - self.b + self.b * doc_len / max(self.avgdl, 1e-9)
            )

            score += idf * numerator / max(denominator, 1e-9)

        return float(score)

    def search(self, query: str, top_k: int) -> List[SearchHit]:
        """
        Search top_k documents by BM25 score.
        """
        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = np.array(
            [
                self.score_document(query_tokens, doc_idx)
                for doc_idx in range(self.num_docs)
            ],
            dtype="float32",
        )

        if scores.size == 0:
            return []

        top_k = min(top_k, len(scores))
        top_indices = np.argsort(-scores)[:top_k]

        hits: List[SearchHit] = []

        for rank, idx in enumerate(top_indices, start=1):
            score = float(scores[idx])

            if score <= 0:
                continue

            hits.append(
                SearchHit(
                    index=int(idx),
                    score=score,
                    bm25_score=score,
                    bm25_rank=rank,
                )
            )

        return hits


_BM25_INDEX_CACHE: Dict[Tuple[str, int, int, str], BM25Index] = {}
_BM25_INDEX_CACHE_LOCK = threading.Lock()


def bm25_corpus_identity(
    documents: List[str], artifact_path: Optional[Path] = None
) -> Tuple[str, int, int, str]:
    """Identify the exact BM25 text corpus plus its source artifact."""
    resolved_path = ""
    artifact_size = 0
    artifact_mtime_ns = 0
    if artifact_path is not None:
        resolved = artifact_path.resolve()
        resolved_path = str(resolved)
        stat = resolved.stat()
        artifact_size = int(stat.st_size)
        artifact_mtime_ns = int(stat.st_mtime_ns)

    digest = hashlib.sha256()
    for document in documents:
        encoded = document.encode("utf-8")
        digest.update(len(encoded).to_bytes(8, byteorder="big", signed=False))
        digest.update(encoded)
    return resolved_path, artifact_size, artifact_mtime_ns, digest.hexdigest()


def get_cached_bm25_index(
    documents: List[str], artifact_path: Optional[Path] = None
) -> Tuple[BM25Index, bool, float]:
    """Return an immutable process-local BM25 index and its actual build time."""
    identity = bm25_corpus_identity(documents, artifact_path)
    with _BM25_INDEX_CACHE_LOCK:
        cached = _BM25_INDEX_CACHE.get(identity)
        if cached is not None:
            return cached, True, 0.0
        build_started = time.perf_counter()
        index = BM25Index(documents)
        build_ms = (time.perf_counter() - build_started) * 1000.0
        _BM25_INDEX_CACHE[identity] = index
        return index, False, build_ms


def reset_bm25_index_cache() -> None:
    """Clear process-local BM25 indexes for isolated zero-cost tests."""
    with _BM25_INDEX_CACHE_LOCK:
        _BM25_INDEX_CACHE.clear()


# =========================
# Local dense retrieval
# =========================

def mean_pooling(
    model_output: Any,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Mean pooling for transformer embeddings.

    It averages token embeddings while ignoring padding tokens.
    """
    token_embeddings = model_output.last_hidden_state
    input_mask_expanded = (
        attention_mask.unsqueeze(-1)
        .expand(token_embeddings.size())
        .float()
    )

    pooled = torch.sum(token_embeddings * input_mask_expanded, dim=1)
    denom = torch.clamp(input_mask_expanded.sum(dim=1), min=1e-9)

    return pooled / denom


def prepare_query_for_embedding(query: str, model_name: str) -> str:
    """
    E5-style embedding models expect query prefix.
    """
    if "e5" in model_name.lower():
        return f"query: {query}"

    return query


def load_embedding_model(
    model_name: str,
    device: str,
) -> Tuple[AutoTokenizer, AutoModel]:
    """
    Load tokenizer and embedding model.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    model.to(device)
    model.eval()

    return tokenizer, model


def embed_query(
    query: str,
    model_name: str,
    tokenizer: AutoTokenizer,
    model: AutoModel,
    device: str,
    max_length: int = 512,
) -> np.ndarray:
    """
    Embed one query into a normalized vector.
    """
    prepared_query = prepare_query_for_embedding(query, model_name)

    encoded = tokenizer(
        [prepared_query],
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        model_output = model(**encoded)
        pooled = mean_pooling(model_output, encoded["attention_mask"])
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)

    return pooled[0].detach().cpu().numpy().astype("float32")


def normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    """
    L2-normalize embedding matrix row-wise.

    If your saved chunk embeddings are already normalized, this keeps them stable.
    If not, this makes dot product equivalent to cosine similarity.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-9)

    return matrix / norms


def dense_search(
    query_embedding: np.ndarray,
    chunk_embeddings: np.ndarray,
    top_k: int,
) -> List[SearchHit]:
    """
    Dense vector search using dot product over normalized embeddings.
    """
    normalized_chunks = normalize_matrix(chunk_embeddings)
    query_embedding = query_embedding / max(float(np.linalg.norm(query_embedding)), 1e-9)

    scores = normalized_chunks @ query_embedding

    top_k = min(top_k, len(scores))
    top_indices = np.argsort(-scores)[:top_k]

    hits: List[SearchHit] = []

    for rank, idx in enumerate(top_indices, start=1):
        score = float(scores[idx])

        hits.append(
            SearchHit(
                index=int(idx),
                score=score,
                dense_score=score,
                dense_rank=rank,
            )
        )

    return hits


# =========================
# Milvus dense retrieval adapter
# =========================

def quote_milvus_string(value: str) -> str:
    """
    Quote string for Milvus filter expression.
    """
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')

    return f'"{escaped}"'


def build_milvus_filter_expr_from_profile(
    profile: QueryProfile,
    explicit_filter_expr: str,
    auto_filter: bool,
) -> str:
    """
    Build Milvus filter expression from explicit filter and query profile.

    We only add automatic hard benchmark filter when exactly one benchmark
    is confidently detected.
    """
    expressions: List[str] = []

    if explicit_filter_expr.strip():
        expressions.append(f"({explicit_filter_expr.strip()})")

    if auto_filter and len(profile.target_benchmarks) == 1:
        benchmark_name = next(iter(profile.target_benchmarks))
        expressions.append(f"benchmark_name == {quote_milvus_string(benchmark_name)}")

    return " and ".join(expressions)


def parse_row_index_from_milvus_id(value: Any) -> Optional[int]:
    """
    Parse row index from Milvus primary id.

    build_milvus.py creates ids like:
    chunk_000123_abcdef123456
    """
    if value is None:
        return None

    match = re.match(r"^chunk_(\d+)_", str(value))

    if not match:
        return None

    return int(match.group(1))


def collect_chunk_identity_values(chunk: ChunkRecord) -> Set[str]:
    """
    Collect possible identity values from a local ChunkRecord.
    """
    values: Set[str] = set()

    for container in [chunk.metadata, chunk.raw]:
        for key in ["chunk_id", "id", "source_id", "doc_id"]:
            value = container.get(key)

            if value is not None and str(value).strip():
                values.add(str(value).strip())

    values.add(str(chunk.index))

    return values


def build_chunk_identity_index(chunks: List[ChunkRecord]) -> Dict[str, int]:
    """
    Build a map from chunk identity value to local row index.
    """
    identity_index: Dict[str, int] = {}

    for chunk in chunks:
        chunk_id = str(chunk.metadata.get("chunk_id") or chunk.raw.get("chunk_id") or "").strip()
        if not chunk_id:
            raise ValueError(f"Canonical chunk row {chunk.index} has no chunk_id.")
        if chunk_id in identity_index:
            raise ValueError(f"Duplicate canonical chunk_id: {chunk_id}")
        identity_index[chunk_id] = chunk.index

    return identity_index


def get_milvus_result_identity_values(result: Dict[str, Any]) -> Set[str]:
    """
    Collect possible identity values from Milvus result.
    """
    values: Set[str] = set()

    for key in ["chunk_id", "id"]:
        value = result.get(key)

        if value is not None and str(value).strip():
            values.add(str(value).strip())

    metadata = result.get("metadata", {})

    if isinstance(metadata, dict):
        for key in ["chunk_id", "id", "source_id", "doc_id", "milvus_id"]:
            value = metadata.get(key)

            if value is not None and str(value).strip():
                values.add(str(value).strip())

    return values


def map_milvus_result_to_chunk_index(
    result: Dict[str, Any],
    chunks: List[ChunkRecord],
    identity_index: Dict[str, int],
) -> Optional[int]:
    """
    Map Milvus retrieval result back to local chunk row index.

    Mapping is chunk_id-first. Encoded row numbers are checked only as an
    additional stale-index guard and are never trusted as the identity.
    """
    metadata = result.get("metadata", {})
    result_chunk_id = str(
        result.get("chunk_id")
        or (metadata.get("chunk_id") if isinstance(metadata, dict) else "")
        or ""
    ).strip()
    if not result_chunk_id:
        raise ValueError("Milvus hit is missing canonical chunk_id.")
    if result_chunk_id not in identity_index:
        raise ValueError(f"Milvus chunk_id is absent from canonical corpus: {result_chunk_id}")
    local_index = identity_index[result_chunk_id]
    encoded_index = parse_row_index_from_milvus_id(result.get("id"))
    if encoded_index is not None and encoded_index != local_index:
        raise ValueError(
            f"Stale Milvus row mapping for chunk_id={result_chunk_id}: "
            f"primary-id row={encoded_index}, canonical row={local_index}."
        )
    canonical = chunks[local_index]
    result_benchmark = str(result.get("benchmark_name") or "").strip()
    canonical_benchmark = str(canonical.metadata.get("benchmark_name") or "").strip()
    if result_benchmark != canonical_benchmark:
        raise ValueError(
            f"Milvus benchmark mismatch for chunk_id={result_chunk_id}: "
            f"Milvus={result_benchmark!r}, canonical={canonical_benchmark!r}."
        )
    if normalized_text(result.get("text")) != normalized_text(canonical.text):
        raise ValueError(f"Milvus text mismatch for chunk_id={result_chunk_id}.")
    return local_index


def milvus_results_to_search_hits(
    milvus_results: List[Dict[str, Any]],
    chunks: List[ChunkRecord],
) -> List[SearchHit]:
    """
    Convert normalized Milvus results into local SearchHit objects.

    This keeps downstream project-aware post-processing unchanged.
    """
    identity_index = build_chunk_identity_index(chunks)
    hits: List[SearchHit] = []

    for rank, result in enumerate(milvus_results, start=1):
        local_index = map_milvus_result_to_chunk_index(
            result=result,
            chunks=chunks,
            identity_index=identity_index,
        )

        score = float(
            result.get("dense_score")
            if result.get("dense_score") is not None
            else result.get("score", 0.0)
        )

        hits.append(
            SearchHit(
                index=local_index,
                score=score,
                dense_score=score,
                dense_rank=rank,
            )
        )

    return hits


def milvus_dense_search_hits(
    query: str,
    config: Dict[str, Any],
    chunks: List[ChunkRecord],
    top_k: int,
    filter_expr: str,
    device: str,
) -> List[SearchHit]:
    """
    Retrieve dense hits from Milvus and convert them to SearchHit.
    """
    milvus_results = retrieve_milvus_dense_from_config(
        query=query,
        rag_config=config,
        top_k=top_k,
        filter_expr=filter_expr,
        device_arg=device,
    )

    return milvus_results_to_search_hits(
        milvus_results=milvus_results,
        chunks=chunks,
    )


# =========================
# Fusion
# =========================

def reciprocal_rank_fusion(
    dense_hits: List[SearchHit],
    bm25_hits: List[SearchHit],
    top_k: int,
    rrf_k: int = 60,
) -> List[SearchHit]:
    """
    Fuse dense and BM25 results with Reciprocal Rank Fusion.

    Formula:
    final_score += 1 / (rrf_k + rank)

    This avoids comparing dense similarity and BM25 score directly.
    """
    fused: Dict[int, SearchHit] = {}

    for hit in dense_hits:
        rank = hit.dense_rank or 10**9
        contribution = 1.0 / (rrf_k + rank)

        existing = fused.get(hit.index)

        if existing is None:
            fused[hit.index] = SearchHit(
                index=hit.index,
                score=contribution,
                dense_score=hit.dense_score,
                bm25_score=None,
                dense_rank=hit.dense_rank,
                bm25_rank=None,
            )
        else:
            existing.score += contribution
            existing.dense_score = hit.dense_score
            existing.dense_rank = hit.dense_rank

    for hit in bm25_hits:
        rank = hit.bm25_rank or 10**9
        contribution = 1.0 / (rrf_k + rank)

        existing = fused.get(hit.index)

        if existing is None:
            fused[hit.index] = SearchHit(
                index=hit.index,
                score=contribution,
                dense_score=None,
                bm25_score=hit.bm25_score,
                dense_rank=None,
                bm25_rank=hit.bm25_rank,
            )
        else:
            existing.score += contribution
            existing.bm25_score = hit.bm25_score
            existing.bm25_rank = hit.bm25_rank

    ranked = sorted(fused.values(), key=lambda x: x.score, reverse=True)

    for rank, hit in enumerate(ranked, start=1):
        hit.hybrid_rank = rank

    return ranked[:top_k]


def deduplicate_hits_by_index(hits: List[SearchHit]) -> List[SearchHit]:
    """
    Deduplicate hits by chunk index while keeping the highest score version.
    """
    best: Dict[int, SearchHit] = {}

    for hit in hits:
        existing = best.get(hit.index)

        if existing is None:
            best[hit.index] = hit
            continue

        existing_score = existing.final_score if existing.final_score is not None else existing.score
        new_score = hit.final_score if hit.final_score is not None else hit.score

        if new_score > existing_score:
            best[hit.index] = hit

    return list(best.values())


# =========================
# Project-aware post-processing
# =========================

def category_boost_for_intents(
    category: str,
    chunk_type: str,
    doc_type: str,
    intents: Set[str],
) -> Tuple[float, List[str]]:
    """
    Return score adjustment based on query intent and chunk category.

    This is the core project-aware ranking rule.
    """
    boost = 0.0
    reasons: List[str] = []

    labels = {category, chunk_type, doc_type}

    def has(label: str) -> bool:
        return label in labels

    if "citation" in intents:
        if has("citation"):
            boost += 0.080
            reasons.append("boost:citation_intent->citation")
        if has("dataset_usage"):
            boost -= 0.080
            reasons.append("penalty:citation_intent->dataset_usage")
        if has("authors_affiliations"):
            boost -= 0.040
            reasons.append("penalty:citation_intent->authors")
        if has("noise_artifact"):
            boost -= 0.100
            reasons.append("penalty:citation_intent->noise")

    if "authors" in intents:
        if has("authors_affiliations"):
            boost += 0.090
            reasons.append("boost:authors_intent->authors")
        if has("dataset_usage"):
            boost -= 0.080
            reasons.append("penalty:authors_intent->dataset_usage")
        if has("results"):
            boost -= 0.030
            reasons.append("penalty:authors_intent->results")
        if has("noise_artifact"):
            boost -= 0.100
            reasons.append("penalty:authors_intent->noise")

    if "dataset_usage" in intents:
        if has("dataset_usage"):
            boost += 0.090
            reasons.append("boost:dataset_intent->dataset_usage")
        if has("citation"):
            boost -= 0.050
            reasons.append("penalty:dataset_intent->citation")
        if has("authors_affiliations"):
            boost -= 0.050
            reasons.append("penalty:dataset_intent->authors")
        if has("noise_artifact"):
            boost -= 0.100
            reasons.append("penalty:dataset_intent->noise")

    if "bhi_metrics" in intents:
        if has("bhi_metrics") or has("benchmark_card") or has("bhi_structured_card"):
            boost += 0.120
            reasons.append("boost:bhi_metrics_intent->benchmark_card")
        if has("citation"):
            boost -= 0.090
            reasons.append("penalty:bhi_metrics_intent->citation")
        if has("authors_affiliations"):
            boost -= 0.080
            reasons.append("penalty:bhi_metrics_intent->authors")
        if has("references"):
            boost -= 0.080
            reasons.append("penalty:bhi_metrics_intent->references")
        if has("noise_artifact"):
            boost -= 0.120
            reasons.append("penalty:bhi_metrics_intent->noise")

    if "bhi_explain" in intents:
        if has("bhi_metrics") or has("benchmark_card") or has("bhi_structured_card"):
            boost += 0.110
            reasons.append("boost:bhi_explain_intent->benchmark_card")
        if has("methodology"):
            boost += 0.060
            reasons.append("boost:bhi_explain_intent->methodology")
        if has("core_design"):
            boost += 0.055
            reasons.append("boost:bhi_explain_intent->core_design")
        if has("evaluation_protocol"):
            boost += 0.050
            reasons.append("boost:bhi_explain_intent->evaluation_protocol")
        if has("results"):
            boost += 0.035
            reasons.append("boost:bhi_explain_intent->results")
        if has("dataset_usage"):
            boost -= 0.050
            reasons.append("penalty:bhi_explain_intent->dataset_usage")
        if has("citation"):
            boost -= 0.080
            reasons.append("penalty:bhi_explain_intent->citation")
        if has("authors_affiliations"):
            boost -= 0.080
            reasons.append("penalty:bhi_explain_intent->authors")
        if has("noise_artifact"):
            boost -= 0.120
            reasons.append("penalty:bhi_explain_intent->noise")

    if "methodology" in intents:
        if has("methodology"):
            boost += 0.080
            reasons.append("boost:methodology_intent->methodology")
        if has("core_design"):
            boost += 0.045
            reasons.append("boost:methodology_intent->core_design")
        if has("evaluation_protocol"):
            boost += 0.045
            reasons.append("boost:methodology_intent->evaluation_protocol")
        if has("dataset_usage"):
            boost -= 0.040
            reasons.append("penalty:methodology_intent->dataset_usage")
        if has("citation"):
            boost -= 0.050
            reasons.append("penalty:methodology_intent->citation")
        if has("authors_affiliations"):
            boost -= 0.050
            reasons.append("penalty:methodology_intent->authors")
        if has("noise_artifact"):
            boost -= 0.100
            reasons.append("penalty:methodology_intent->noise")

    if "results" in intents:
        if has("results"):
            boost += 0.090
            reasons.append("boost:results_intent->results")
        if has("evaluation_protocol"):
            boost += 0.035
            reasons.append("boost:results_intent->evaluation_protocol")
        if has("methodology"):
            boost += 0.020
            reasons.append("boost:results_intent->methodology")
        if has("dataset_usage"):
            boost -= 0.040
            reasons.append("penalty:results_intent->dataset_usage")
        if has("citation"):
            boost -= 0.050
            reasons.append("penalty:results_intent->citation")
        if has("authors_affiliations"):
            boost -= 0.050
            reasons.append("penalty:results_intent->authors")
        if has("noise_artifact"):
            boost -= 0.100
            reasons.append("penalty:results_intent->noise")

    if "identity" in intents:
        if has("methodology"):
            boost += 0.035
            reasons.append("boost:identity_intent->methodology")
        if has("core_design"):
            boost += 0.035
            reasons.append("boost:identity_intent->core_design")
        if has("evaluation_protocol"):
            boost += 0.030
            reasons.append("boost:identity_intent->evaluation_protocol")
        if has("noise_artifact"):
            boost -= 0.100
            reasons.append("penalty:identity_intent->noise")

    return boost, reasons


def apply_target_benchmark_adjustment(
    hit: SearchHit,
    chunk: ChunkRecord,
    profile: QueryProfile,
) -> Tuple[float, List[str]]:
    """
    Boost target benchmark chunks and penalize non-target benchmark chunks.
    """
    if not profile.target_benchmarks:
        return 0.0, []

    benchmark_name = get_benchmark_name(chunk)

    if benchmark_matches_target(benchmark_name, profile.target_benchmarks):
        return 0.025, ["boost:target_benchmark"]

    return -0.120, ["penalty:non_target_benchmark"]


def apply_project_aware_scoring(
    hits: List[SearchHit],
    chunks: List[ChunkRecord],
    profile: QueryProfile,
) -> List[SearchHit]:
    """
    Apply project-aware score adjustments to retrieval hits.
    """
    adjusted: List[SearchHit] = []

    for hit in hits:
        chunk = chunks[hit.index]
        category = get_content_category(chunk)
        chunk_type = get_chunk_type(chunk)
        doc_type = get_doc_type(chunk)

        category_delta, category_reasons = category_boost_for_intents(
            category=category,
            chunk_type=chunk_type,
            doc_type=doc_type,
            intents=profile.intents,
        )

        benchmark_delta, benchmark_reasons = apply_target_benchmark_adjustment(
            hit=hit,
            chunk=chunk,
            profile=profile,
        )

        hit.final_score = hit.score + category_delta + benchmark_delta
        hit.boost_reasons = category_reasons + benchmark_reasons

        adjusted.append(hit)

    return adjusted


def find_bhi_card_chunks(
    chunks: List[ChunkRecord],
    target_benchmarks: Iterable[str],
) -> List[ChunkRecord]:
    """
    Find BHI benchmark_card chunks for target benchmarks.
    """
    cards: List[ChunkRecord] = []

    for chunk in chunks:
        if not is_benchmark_card(chunk):
            continue

        benchmark_name = get_benchmark_name(chunk)

        if benchmark_matches_target(benchmark_name, target_benchmarks):
            cards.append(chunk)

    return cards


def inject_bhi_cards_if_needed(
    hits: List[SearchHit],
    chunks: List[ChunkRecord],
    profile: QueryProfile,
) -> List[SearchHit]:
    """
    Force BHI card retrieval for BHI-related queries.

    This restores the project-specific behavior:
    BHI diagnostic queries must include structured BHI metric cards.
    """
    if not ({"bhi_metrics", "bhi_explain"} & profile.intents):
        return hits

    if not profile.target_benchmarks:
        return hits

    existing_indices = {hit.index for hit in hits}
    cards = find_bhi_card_chunks(
        chunks=chunks,
        target_benchmarks=profile.target_benchmarks,
    )

    if not cards:
        return hits

    current_best = max(
        [
            hit.final_score if hit.final_score is not None else hit.score
            for hit in hits
        ],
        default=0.0,
    )

    injected_hits: List[SearchHit] = list(hits)

    for card in cards:
        if card.index in existing_indices:
            for hit in injected_hits:
                if hit.index == card.index:
                    hit.final_score = max(
                        hit.final_score if hit.final_score is not None else hit.score,
                        current_best + 0.180,
                    )
                    hit.boost_reasons.append("force:bhi_card_existing")
            continue

        injected_hits.append(
            SearchHit(
                index=card.index,
                score=current_best + 0.180,
                dense_score=None,
                bm25_score=None,
                dense_rank=None,
                bm25_rank=None,
                hybrid_rank=None,
                final_score=current_best + 0.180,
                boost_reasons=["force:bhi_card_injected"],
            )
        )

    return injected_hits


def filter_non_target_benchmark_if_safe(
    hits: List[SearchHit],
    chunks: List[ChunkRecord],
    profile: QueryProfile,
    min_keep: int,
) -> List[SearchHit]:
    """
    Remove non-target benchmark chunks when the query clearly names a benchmark.
    """
    if not profile.target_benchmarks:
        return hits

    target_hits = [
        hit
        for hit in hits
        if hit_matches_target_benchmark(hit, chunks, profile.target_benchmarks)
    ]

    if len(target_hits) >= min_keep:
        return target_hits

    return hits


def rerank_project_aware_hits(
    hits: List[SearchHit],
    chunks: List[ChunkRecord],
    profile: QueryProfile,
    top_k: int,
) -> List[SearchHit]:
    """
    Full project-aware post-processing.

    Steps:
    1. Deduplicate.
    2. Apply intent-aware category boost/penalty.
    3. Inject BHI benchmark card for BHI queries.
    4. Filter non-target benchmark chunks if safe.
    5. Sort by final_score and return top_k.
    """
    hits = deduplicate_hits_by_index(hits)

    hits = apply_project_aware_scoring(
        hits=hits,
        chunks=chunks,
        profile=profile,
    )

    hits = inject_bhi_cards_if_needed(
        hits=hits,
        chunks=chunks,
        profile=profile,
    )

    hits = filter_non_target_benchmark_if_safe(
        hits=hits,
        chunks=chunks,
        profile=profile,
        min_keep=max(top_k, 4),
    )

    ranked = sorted(
        hits,
        key=lambda x: x.final_score if x.final_score is not None else x.score,
        reverse=True,
    )

    ranked = ranked[:top_k]

    for rank, hit in enumerate(ranked, start=1):
        hit.hybrid_rank = rank

    return ranked


# =========================
# Result formatting
# =========================

def build_labels_from_metadata(metadata: Dict[str, Any]) -> List[str]:
    """
    Build simple label list for evaluation compatibility.
    """
    labels: Set[str] = set()

    for key in ["content_category", "chunk_type", "doc_type"]:
        value = metadata.get(key)

        if value is not None and str(value).strip():
            labels.add(str(value).strip())

    raw_labels = metadata.get("labels")

    if isinstance(raw_labels, list):
        labels.update(str(item).strip() for item in raw_labels if str(item).strip())

    return sorted(labels)


def build_result_record(
    hit: SearchHit,
    chunk: ChunkRecord,
    retrieval_mode: str,
    profile: QueryProfile,
    project_rules_enabled: bool,
) -> Dict[str, Any]:
    """
    Convert internal SearchHit into JSON result compatible with evaluator.
    """
    metadata = dict(chunk.metadata)
    metadata.setdefault("retrieval_mode", retrieval_mode)
    metadata.setdefault("project_rules_enabled", project_rules_enabled)

    labels = build_labels_from_metadata(metadata)
    metadata.setdefault("labels", labels)

    return {
        "rank": hit.hybrid_rank or hit.dense_rank or hit.bm25_rank,
        "score": hit.final_score if hit.final_score is not None else hit.score,
        "raw_score": hit.score,
        "dense_score": hit.dense_score,
        "bm25_score": hit.bm25_score,
        "dense_rank": hit.dense_rank,
        "bm25_rank": hit.bm25_rank,
        "hybrid_rank": hit.hybrid_rank,
        "boost_reasons": hit.boost_reasons,
        "query_intents": sorted(profile.intents),
        "target_benchmarks": list(profile.target_benchmarks),
        "text": chunk.text,
        "metadata": metadata,

        # Top-level convenience fields for downstream compatibility.
        "chunk_id": metadata.get("chunk_id") or metadata.get("id") or str(chunk.index),
        "benchmark_name": metadata.get("benchmark_name"),
        "doc_type": metadata.get("doc_type"),
        "source_title": metadata.get("source_title"),
        "source_url": metadata.get("source_url"),
        "local_path": metadata.get("local_path"),
        "content_category": metadata.get("content_category"),
        "chunk_type": metadata.get("chunk_type"),
        "page_number": metadata.get("page_number"),
        "labels": labels,
    }


def summarize_results_for_console(results: List[Dict[str, Any]]) -> None:
    """
    Print compact retrieval results for developer inspection.
    """
    for item in results:
        metadata = item.get("metadata", {})
        preview = str(item.get("text", "")).replace("\n", " ")[:160]
        reasons = item.get("boost_reasons", [])

        print(
            f"{item.get('rank')}. "
            f"score={item.get('score'):.6f} "
            f"raw={item.get('raw_score'):.6f} "
            f"dense_rank={item.get('dense_rank')} "
            f"bm25_rank={item.get('bm25_rank')} "
            f"benchmark={metadata.get('benchmark_name')} "
            f"category={metadata.get('content_category')} "
            f"doc_type={metadata.get('doc_type')}"
        )

        if reasons:
            print(f"   reasons={reasons}")

        print(f"   {preview}")


# =========================
# Main retrieval function
# =========================

def hybrid_retrieve(
    query: str,
    chunks: List[ChunkRecord],
    chunk_embeddings: np.ndarray,
    bm25_index: BM25Index,
    model_name: str,
    tokenizer: Optional[AutoTokenizer],
    model: Optional[AutoModel],
    device: str,
    top_k: int,
    dense_candidates: int,
    bm25_candidates: int,
    rrf_k: int,
    mode: str,
    enable_project_rules: bool,
    config: Optional[Dict[str, Any]] = None,
    dense_backend: str = "local_numpy",
    milvus_filter_expr: str = "",
    auto_filter: bool = False,
) -> Tuple[QueryProfile, List[Dict[str, Any]]]:
    """
    Run dense-only, BM25-only, or hybrid retrieval.

    mode:
        dense:
            only dense vector search.

        bm25:
            only keyword BM25 search.

        hybrid:
            dense candidates + BM25 candidates + RRF fusion.

    dense_backend:
        local_numpy:
            Use local chunk_embeddings.npy and compute similarity in Python.

        milvus:
            Use Milvus vector database for dense candidate retrieval.
    """
    first_stage_started = time.perf_counter()
    profile_started = time.perf_counter()
    profile = build_query_profile(query, chunks)
    profile.stage_timings["query_profile_ms"] = round(
        (time.perf_counter() - profile_started) * 1000.0, 3
    )

    if mode not in {"dense", "bm25", "hybrid"}:
        raise ValueError(f"Unsupported mode: {mode}")

    if dense_backend not in {"local_numpy", "milvus"}:
        raise ValueError(f"Unsupported dense_backend: {dense_backend}")

    dense_hits: List[SearchHit] = []
    bm25_hits: List[SearchHit] = []

    dense_pool_size = max(dense_candidates, top_k)
    bm25_pool_size = max(bm25_candidates, top_k)
    fusion_pool_size = max(top_k * 5, dense_pool_size, bm25_pool_size)

    if mode in {"dense", "hybrid"}:
        if dense_backend == "milvus":
            if config is None:
                raise ValueError("Milvus dense backend requires config.")

            filter_expr = build_milvus_filter_expr_from_profile(
                profile=profile,
                explicit_filter_expr=milvus_filter_expr,
                auto_filter=auto_filter,
            )

            dense_hits = milvus_dense_search_hits(
                query=profile.expanded_query,
                config=config,
                chunks=chunks,
                top_k=dense_pool_size if mode == "hybrid" else fusion_pool_size,
                filter_expr=filter_expr,
                device=device,
            )
            profile.stage_timings.update(get_last_dense_stage_timings())
        else:
            if tokenizer is None or model is None:
                raise ValueError("Local dense or hybrid mode requires tokenizer and model.")

            embedding_started = time.perf_counter()
            query_embedding = embed_query(
                query=profile.expanded_query,
                model_name=model_name,
                tokenizer=tokenizer,
                model=model,
                device=device,
            )
            profile.stage_timings["query_embedding_ms"] = round(
                (time.perf_counter() - embedding_started) * 1000.0, 3
            )

            dense_started = time.perf_counter()
            dense_hits = dense_search(
                query_embedding=query_embedding,
                chunk_embeddings=chunk_embeddings,
                top_k=dense_pool_size if mode == "hybrid" else fusion_pool_size,
            )
            profile.stage_timings["dense_retrieval_ms"] = round(
                (time.perf_counter() - dense_started) * 1000.0, 3
            )

    if mode in {"bm25", "hybrid"}:
        sparse_started = time.perf_counter()
        bm25_hits = bm25_index.search(
            query=profile.expanded_query,
            top_k=bm25_pool_size if mode == "hybrid" else fusion_pool_size,
        )
        profile.stage_timings["sparse_bm25_ms"] = round(
            (time.perf_counter() - sparse_started) * 1000.0, 3
        )

    if mode == "dense":
        candidate_hits = dense_hits[:fusion_pool_size]

        for rank, hit in enumerate(candidate_hits, start=1):
            hit.hybrid_rank = rank

    elif mode == "bm25":
        candidate_hits = bm25_hits[:fusion_pool_size]

        for rank, hit in enumerate(candidate_hits, start=1):
            hit.hybrid_rank = rank

    else:
        fusion_started = time.perf_counter()
        candidate_hits = reciprocal_rank_fusion(
            dense_hits=dense_hits,
            bm25_hits=bm25_hits,
            top_k=fusion_pool_size,
            rrf_k=rrf_k,
        )
        profile.stage_timings["hybrid_fusion_ms"] = round(
            (time.perf_counter() - fusion_started) * 1000.0, 3
        )

    project_rules_started = time.perf_counter()
    if enable_project_rules:
        final_hits = rerank_project_aware_hits(
            hits=candidate_hits,
            chunks=chunks,
            profile=profile,
            top_k=top_k,
        )
    else:
        final_hits = candidate_hits[:top_k]

        for rank, hit in enumerate(final_hits, start=1):
            hit.hybrid_rank = rank
    profile.stage_timings["project_rules_ms"] = round(
        (time.perf_counter() - project_rules_started) * 1000.0, 3
    )
    profile.stage_timings["first_stage_retrieval_ms"] = round(
        (time.perf_counter() - first_stage_started) * 1000.0, 3
    )

    results = [
        build_result_record(
            hit=hit,
            chunk=chunks[hit.index],
            retrieval_mode=mode,
            profile=profile,
            project_rules_enabled=enable_project_rules,
        )
        for hit in final_hits
    ]

    return profile, results


def retrieve_hybrid_candidates(
    query: str,
    rag_config: Dict[str, Any],
    candidate_k: int = 40,
    mode: str = "hybrid",
    dense_backend: Optional[str] = None,
    milvus_filter_expr: str = "",
    auto_filter: bool = False,
    device: str = "auto",
) -> List[Dict[str, Any]]:
    """
    Programmatic wrapper for upper-level modules such as rerank_search.py.

    It returns only candidate results.
    """
    project_root = Path.cwd()

    chunk_index_path = find_chunk_index_path(
        project_root=project_root,
        config=rag_config,
        config_path=Path("config/rag_config.yaml"),
        explicit_path=None,
    )

    embeddings_path = find_embeddings_path(
        project_root=project_root,
        config=rag_config,
        config_path=Path("config/rag_config.yaml"),
        explicit_path=None,
    )

    embedding_config_path = find_embedding_config_path(
        project_root=project_root,
        config=rag_config,
        config_path=Path("config/rag_config.yaml"),
        explicit_path=None,
    )

    embedding_config: Dict[str, Any] = {}

    if embedding_config_path is not None and embedding_config_path.exists():
        embedding_config = read_json(embedding_config_path)

    model_name = find_model_name(
        config=rag_config,
        embedding_config=embedding_config,
        explicit_model_name=None,
    )

    resolved_device = "cuda" if device == "auto" and torch.cuda.is_available() else device

    chunks = load_chunks(chunk_index_path)

    chunk_embeddings = load_embedding_matrix(
        embeddings_path=embeddings_path,
        expected_rows=len(chunks),
    )

    documents_for_bm25 = [
        chunk.text + "\n" + json.dumps(chunk.metadata, ensure_ascii=False)
        for chunk in chunks
    ]
    bm25_index = BM25Index(documents_for_bm25)

    resolved_dense_backend = resolve_dense_backend(
        config=rag_config,
        explicit_dense_backend=dense_backend,
    )

    tokenizer: Optional[AutoTokenizer] = None
    model: Optional[AutoModel] = None

    if mode in {"dense", "hybrid"} and resolved_dense_backend == "local_numpy":
        tokenizer, model = load_embedding_model(
            model_name=model_name,
            device=resolved_device,
        )

    _, results = hybrid_retrieve(
        query=query,
        chunks=chunks,
        chunk_embeddings=chunk_embeddings,
        bm25_index=bm25_index,
        model_name=model_name,
        tokenizer=tokenizer,
        model=model,
        device=resolved_device,
        top_k=candidate_k,
        dense_candidates=candidate_k,
        bm25_candidates=candidate_k,
        rrf_k=60,
        mode=mode,
        enable_project_rules=True,
        config=rag_config,
        dense_backend=resolved_dense_backend,
        milvus_filter_expr=milvus_filter_expr,
        auto_filter=auto_filter,
    )

    return results


# =========================
# CLI
# =========================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid retrieval: dense vector search + BM25 + RRF fusion + project-aware rules."
    )

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="User query.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/rag_config.yaml",
        help="Path to rag_config.yaml.",
    )

    parser.add_argument(
        "--chunk-index",
        type=str,
        default=None,
        help="Optional explicit path to chunk_index.jsonl.",
    )

    parser.add_argument(
        "--chunk-embeddings",
        type=str,
        default=None,
        help="Optional explicit path to chunk_embeddings.npy.",
    )

    parser.add_argument(
        "--embedding-config",
        type=str,
        default=None,
        help="Optional explicit path to embedding_config.json.",
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Optional embedding model name override.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto, cuda, or cpu.",
    )

    parser.add_argument(
        "--mode",
        type=str,
        default="hybrid",
        choices=["dense", "bm25", "hybrid"],
        help="Retrieval mode.",
    )

    parser.add_argument(
        "--dense-backend",
        type=str,
        default=None,
        choices=["local_numpy", "milvus"],
        help="Dense backend. local_numpy computes dense similarity in Python; milvus uses Milvus vector database.",
    )

    parser.add_argument(
        "--milvus-filter-expr",
        type=str,
        default="",
        help='Optional Milvus filter expression, e.g. benchmark_name == "Humanity\'s Last Exam".',
    )

    parser.add_argument(
        "--auto-filter",
        action="store_true",
        help="Automatically add benchmark_name filter when exactly one benchmark is detected.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Final number of retrieval results.",
    )

    parser.add_argument(
        "--dense-candidates",
        type=int,
        default=40,
        help="Dense candidate count before fusion.",
    )

    parser.add_argument(
        "--bm25-candidates",
        type=int,
        default=40,
        help="BM25 candidate count before fusion.",
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF smoothing constant.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/rag_outputs/latest_retrieval.json",
        help="Path to save retrieval output JSON.",
    )

    parser.add_argument(
        "--disable-project-rules",
        action="store_true",
        help="Disable intent-aware category control and BHI card injection.",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print top results to console.",
    )

    args = parser.parse_args()

    project_root = Path.cwd()
    config_path = Path(args.config) if args.config else None
    config = load_yaml_config(config_path)

    dense_backend = resolve_dense_backend(
        config=config,
        explicit_dense_backend=args.dense_backend,
    )

    chunk_index_path = find_chunk_index_path(
        project_root=project_root,
        config=config,
        config_path=config_path,
        explicit_path=args.chunk_index,
    )

    embeddings_path = find_embeddings_path(
        project_root=project_root,
        config=config,
        config_path=config_path,
        explicit_path=args.chunk_embeddings,
    )

    embedding_config_path = find_embedding_config_path(
        project_root=project_root,
        config=config,
        config_path=config_path,
        explicit_path=args.embedding_config,
    )

    embedding_config: Dict[str, Any] = {}

    if embedding_config_path is not None and embedding_config_path.exists():
        embedding_config = read_json(embedding_config_path)

    model_name = find_model_name(
        config=config,
        embedding_config=embedding_config,
        explicit_model_name=args.model_name,
    )

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    print(f"[INFO] chunk_index: {chunk_index_path}")
    print(f"[INFO] chunk_embeddings: {embeddings_path}")
    print(f"[INFO] embedding_config: {embedding_config_path}")
    print(f"[INFO] model_name: {model_name}")
    print(f"[INFO] device: {device}")
    print(f"[INFO] mode: {args.mode}")
    print(f"[INFO] dense_backend: {dense_backend}")
    print(f"[INFO] milvus_filter_expr: {args.milvus_filter_expr or '(none)'}")
    print(f"[INFO] auto_filter: {args.auto_filter}")
    print(f"[INFO] project_rules_enabled: {not args.disable_project_rules}")

    chunks = load_chunks(chunk_index_path)

    chunk_embeddings = load_embedding_matrix(
        embeddings_path=embeddings_path,
        expected_rows=len(chunks),
    )

    documents_for_bm25 = [
        chunk.text + "\n" + json.dumps(chunk.metadata, ensure_ascii=False)
        for chunk in chunks
    ]

    bm25_index = BM25Index(documents_for_bm25)

    tokenizer: Optional[AutoTokenizer] = None
    model: Optional[AutoModel] = None

    if args.mode in {"dense", "hybrid"} and dense_backend == "local_numpy":
        tokenizer, model = load_embedding_model(
            model_name=model_name,
            device=device,
        )

    profile, results = hybrid_retrieve(
        query=args.query,
        chunks=chunks,
        chunk_embeddings=chunk_embeddings,
        bm25_index=bm25_index,
        model_name=model_name,
        tokenizer=tokenizer,
        model=model,
        device=device,
        top_k=args.top_k,
        dense_candidates=args.dense_candidates,
        bm25_candidates=args.bm25_candidates,
        rrf_k=args.rrf_k,
        mode=args.mode,
        enable_project_rules=not args.disable_project_rules,
        config=config,
        dense_backend=dense_backend,
        milvus_filter_expr=args.milvus_filter_expr,
        auto_filter=args.auto_filter,
    )

    output_payload = {
        "query": args.query,
        "expanded_query": profile.expanded_query,
        "query_intents": sorted(profile.intents),
        "raw_query_intents": sorted(profile.intents),
        "target_benchmarks": list(profile.target_benchmarks),
        "detected_benchmarks": list(profile.target_benchmarks),
        "retrieval_mode": args.mode,
        "mode": args.mode,
        "dense_backend": dense_backend,
        "milvus_filter_expr": args.milvus_filter_expr,
        "auto_filter": args.auto_filter,
        "project_rules_enabled": not args.disable_project_rules,
        "top_k": args.top_k,
        "dense_candidates": args.dense_candidates,
        "bm25_candidates": args.bm25_candidates,
        "rrf_k": args.rrf_k,
        "model_name": model_name,
        "device": device,
        "chunk_index_path": str(chunk_index_path),
        "chunk_embeddings_path": str(embeddings_path),
        "results": results,
    }

    output_path = Path(args.output)
    write_json(output_path, output_payload)

    print(f"[INFO] Saved retrieval output to: {output_path}")
    print(f"[INFO] query_intents: {sorted(profile.intents)}")
    print(f"[INFO] target_benchmarks: {list(profile.target_benchmarks)}")

    if not args.quiet:
        summarize_results_for_console(results)


if __name__ == "__main__":
    main()

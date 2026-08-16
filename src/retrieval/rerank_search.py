from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.retrieval.hybrid_search import (
    ChunkRecord,
    find_chunk_index_path,
    find_embedding_config_path,
    find_embeddings_path,
    find_model_name,
    get_cached_bm25_index,
    hybrid_retrieve,
    load_chunks,
    load_embedding_matrix,
    load_embedding_model,
    load_yaml_config,
    read_json,
    resolve_dense_backend,
    write_json,
)
from src.retrieval.milvus_search import get_last_embedding_observability
from src.providers.reranker_provider import (
    LocalHFRerankerProvider,
    RerankerProvider,
    resolve_reranker_provider,
)


# ============================================================
# Config helpers
# ============================================================

def resolve_dense_backend_for_log(
    config: Dict[str, Any],
    explicit_dense_backend: Optional[str] = None,
) -> str:
    """
    Resolve dense backend for rerank logging and first-stage hybrid retrieval.

    Priority:
        1. CLI --dense-backend
        2. retrieval.dense_backend
        3. vector_store.backend
        4. local_numpy
    """
    try:
        return resolve_dense_backend(
            config=config,
            explicit_dense_backend=explicit_dense_backend,
        )
    except TypeError:
        # Fallback for older hybrid_search.py signature.
        retrieval_config = config.get("retrieval", {})
        vector_store_config = config.get("vector_store", {})

        if not isinstance(retrieval_config, dict):
            retrieval_config = {}

        if not isinstance(vector_store_config, dict):
            vector_store_config = {}

        backend = (
            explicit_dense_backend
            or retrieval_config.get("dense_backend")
            or vector_store_config.get("backend")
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


# ============================================================
# Metadata helpers
# ============================================================

def normalize_label(value: Any) -> str:
    """
    Normalize metadata labels for robust rule matching.
    """
    if value is None:
        return ""

    return str(value).strip().lower()


def get_metadata(item: Dict[str, Any]) -> Dict[str, Any]:
    """
    Safely get result metadata.
    """
    metadata = item.get("metadata", {})

    if isinstance(metadata, dict):
        return metadata

    return {}


def get_content_category(item: Dict[str, Any]) -> str:
    """
    Return normalized content_category from a retrieval result.
    """
    return normalize_label(get_metadata(item).get("content_category"))


def get_chunk_type(item: Dict[str, Any]) -> str:
    """
    Return normalized chunk_type from a retrieval result.
    """
    return normalize_label(get_metadata(item).get("chunk_type"))


def get_doc_type(item: Dict[str, Any]) -> str:
    """
    Return normalized doc_type from a retrieval result.
    """
    return normalize_label(get_metadata(item).get("doc_type"))


def get_benchmark_name(item: Dict[str, Any]) -> str:
    """
    Return normalized benchmark_name from a retrieval result.
    """
    return normalize_label(get_metadata(item).get("benchmark_name"))


def is_benchmark_card(item: Dict[str, Any]) -> bool:
    """
    Check whether a result is a structured BHI benchmark card.
    """
    content_category = get_content_category(item)
    chunk_type = get_chunk_type(item)
    doc_type = get_doc_type(item)

    return (
        content_category in {"benchmark_card", "bhi_metrics"}
        or chunk_type == "benchmark_card"
        or doc_type == "bhi_structured_card"
    )


def item_has_any_category(item: Dict[str, Any], categories: Set[str]) -> bool:
    """
    Check whether a result belongs to any expected category.
    """
    content_category = get_content_category(item)
    chunk_type = get_chunk_type(item)
    doc_type = get_doc_type(item)

    labels = {content_category, chunk_type, doc_type}

    return bool(labels & categories)


def item_text_contains_any(item: Dict[str, Any], keywords: Set[str]) -> bool:
    """
    Check whether result text contains any keyword.
    """
    text = normalize_label(item.get("text", ""))

    return any(keyword in text for keyword in keywords)


# ============================================================
# Intent helpers
# ============================================================

def normalize_intents(intents: Optional[List[str]]) -> Set[str]:
    """
    Normalize query intent labels produced by hybrid_search.
    """
    if not intents:
        return set()

    return {normalize_label(intent) for intent in intents if normalize_label(intent)}


def query_text_has_any(query: str, keywords: Set[str]) -> bool:
    """
    Simple lexical fallback when intent names differ across versions.
    """
    query_norm = normalize_label(query)

    return any(keyword in query_norm for keyword in keywords)


def is_bhi_query(query: str, intents: Set[str]) -> bool:
    """
    Detect BHI diagnosis / BHI score queries.
    """
    return (
        bool(intents & {"bhi", "bhi_diagnosis", "bhi_metrics", "metric_diagnosis"})
        or query_text_has_any(
            query,
            {
                "bhi",
                "s_disc",
                "s_sat",
                "s_imp",
                "score",
                "得分",
                "为什么",
                "高",
                "低",
            },
        )
    )


def is_bhi_metrics_query(query: str, intents: Set[str]) -> bool:
    """
    Detect direct BHI metric value queries.
    """
    return (
        bool(intents & {"bhi_metrics", "metric_diagnosis"})
        or query_text_has_any(
            query,
            {
                "s_disc",
                "s_sat",
                "s_imp",
                "分别是多少",
                "metrics",
                "metric",
            },
        )
    )


def is_methodology_query(query: str, intents: Set[str]) -> bool:
    """
    Detect methodology / design queries.
    """
    return (
        bool(intents & {"methodology", "core_design", "evaluation_protocol"})
        or query_text_has_any(
            query,
            {
                "methodology",
                "方法",
                "设计",
                "怎么构建",
                "如何构建",
                "evaluation protocol",
                "benchmark methodology",
            },
        )
    )


def is_results_query(query: str, intents: Set[str]) -> bool:
    """
    Detect results / evaluation results queries.
    """
    return (
        bool(intents & {"results", "evaluation_results"})
        or query_text_has_any(
            query,
            {
                "result",
                "results",
                "实验结果",
                "evaluation results",
                "accuracy",
                "performance",
                "说明了什么",
            },
        )
    )


def is_authors_query(query: str, intents: Set[str]) -> bool:
    """
    Detect authors / affiliations queries.
    """
    return (
        bool(intents & {"authors", "authors_affiliations"})
        or query_text_has_any(
            query,
            {
                "作者",
                "机构",
                "affiliation",
                "affiliations",
                "author",
                "authors",
            },
        )
    )


def is_citation_query(query: str, intents: Set[str]) -> bool:
    """
    Detect citation queries.
    """
    return (
        bool(intents & {"citation"})
        or query_text_has_any(
            query,
            {
                "citation",
                "cite",
                "引用",
                "怎么引用",
                "bibtex",
            },
        )
    )


def is_dataset_usage_query(query: str, intents: Set[str]) -> bool:
    """
    Detect dataset usage / data access queries.
    """
    return (
        bool(intents & {"dataset_usage", "dataset"})
        or query_text_has_any(
            query,
            {
                "dataset",
                "data usage",
                "dataset usage",
                "数据集",
                "数据使用",
                "huggingface",
                "cais/hle",
            },
        )
    )


# ============================================================
# Project-aware rerank scoring
# ============================================================

def project_rule_score(
    query: str,
    intents: Set[str],
    item: Dict[str, Any],
    target_benchmarks: Optional[Set[str]] = None,
) -> Tuple[float, List[str]]:
    """
    Add project-aware score after reranker scoring.

    The reranker is a general semantic model.
    This function restores BHI-specific evidence constraints.

    Returns:
        score_delta:
            Additional score added to reranker_score.

        reasons:
            Human-readable rule names for debugging.
    """
    score_delta = 0.0
    reasons: List[str] = []

    content_category = get_content_category(item)
    chunk_type = get_chunk_type(item)
    doc_type = get_doc_type(item)

    labels = {content_category, chunk_type, doc_type}
    targets = {normalize_label(value) for value in (target_benchmarks or set()) if normalize_label(value)}
    item_is_target = not targets or get_benchmark_name(item) in targets

    if targets:
        if item_is_target:
            score_delta += 12.0
            reasons.append("boost:explicit_target_benchmark")
        else:
            score_delta -= 4.0
            reasons.append("penalty:unrelated_benchmark")

    # -------------------------
    # BHI score / diagnosis queries
    # -------------------------
    if is_bhi_query(query, intents):
        if item_is_target and is_benchmark_card(item):
            score_delta += 8.0
            reasons.append("boost:bhi_query->benchmark_card")

        if item_is_target and content_category == "bhi_metrics":
            score_delta += 7.0
            reasons.append("boost:bhi_query->bhi_metrics")

        if item_is_target and content_category in {"methodology", "core_design", "evaluation_protocol", "results"}:
            score_delta += 1.5
            reasons.append("boost:bhi_query->supporting_evidence")

        if content_category in {"authors_affiliations", "citation", "references", "noise_artifact"}:
            score_delta -= 6.0
            reasons.append("penalty:bhi_query->forbidden_category")

    # -------------------------
    # Direct BHI metric value queries
    # -------------------------
    if is_bhi_metrics_query(query, intents):
        if item_is_target and is_benchmark_card(item):
            score_delta += 9.0
            reasons.append("boost:bhi_metrics_query->benchmark_card")

        if item_is_target and content_category == "bhi_metrics":
            score_delta += 9.0
            reasons.append("boost:bhi_metrics_query->bhi_metrics")

        if content_category in {"authors_affiliations", "citation", "references", "noise_artifact"}:
            score_delta -= 7.0
            reasons.append("penalty:bhi_metrics_query->forbidden_category")

    # -------------------------
    # Methodology queries
    # -------------------------
    if is_methodology_query(query, intents):
        if content_category in {"methodology", "core_design", "evaluation_protocol"}:
            score_delta += 5.0
            reasons.append("boost:methodology_query->methodology_or_protocol")

        if content_category in {"authors_affiliations", "citation", "references", "noise_artifact"}:
            score_delta -= 4.0
            reasons.append("penalty:methodology_query->forbidden_category")

    # -------------------------
    # Results queries
    # -------------------------
    if is_results_query(query, intents):
        if content_category == "results":
            score_delta += 7.0
            reasons.append("boost:results_query->results")

        if content_category == "evaluation_protocol":
            score_delta += 3.0
            reasons.append("boost:results_query->evaluation_protocol")

        # Some chunks may be tagged as methodology but contain a results section.
        if content_category == "methodology" and item_text_contains_any(
            item,
            {
                "quantitative results",
                "accuracy",
                "performance",
                "frontier models",
                "result",
                "results",
            },
        ):
            score_delta += 4.0
            reasons.append("boost:results_query->methodology_contains_results")

        if content_category in {"authors_affiliations", "citation", "references", "noise_artifact"}:
            score_delta -= 8.0
            reasons.append("penalty:results_query->forbidden_category")

    # -------------------------
    # Authors queries
    # -------------------------
    if is_authors_query(query, intents):
        if content_category == "authors_affiliations":
            score_delta += 8.0
            reasons.append("boost:authors_query->authors_affiliations")

        if content_category in {"citation", "references", "noise_artifact"}:
            score_delta -= 4.0
            reasons.append("penalty:authors_query->forbidden_category")

    # -------------------------
    # Citation queries
    # -------------------------
    if is_citation_query(query, intents):
        if content_category == "citation":
            score_delta += 8.0
            reasons.append("boost:citation_query->citation")

        if item_text_contains_any(item, {"citation.txt", "bibtex", "please cite"}):
            score_delta += 3.0
            reasons.append("boost:citation_query->citation_keywords")

        if content_category in {"authors_affiliations", "references", "noise_artifact"}:
            score_delta -= 5.0
            reasons.append("penalty:citation_query->forbidden_category")

    # -------------------------
    # Dataset usage queries
    # -------------------------
    if is_dataset_usage_query(query, intents):
        if content_category == "dataset_usage":
            score_delta += 8.0
            reasons.append("boost:dataset_query->dataset_usage")

        if item_text_contains_any(item, {"huggingface", "cais/hle", "dataset is available", "dataset"}):
            score_delta += 2.5
            reasons.append("boost:dataset_query->dataset_keywords")

        if content_category in {"authors_affiliations", "citation", "references", "noise_artifact"}:
            score_delta -= 8.0
            reasons.append("penalty:dataset_query->forbidden_category")

    # -------------------------
    # Generic noise control
    # -------------------------
    if "noise_artifact" in labels:
        score_delta -= 10.0
        reasons.append("penalty:generic_noise_artifact")

    return score_delta, reasons


def apply_project_aware_rerank_scores(
    query: str,
    intents: Set[str],
    candidate_results: List[Dict[str, Any]],
    reranker_scores: List[float],
    hybrid_score_weight: float,
    target_benchmarks: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Combine reranker scores, hybrid scores, and project-aware rule scores.

    Final formula:
        final_score = reranker_score
                      + project_rule_score
                      + hybrid_score_weight * hybrid_score
    """
    if len(candidate_results) != len(reranker_scores):
        raise ValueError(
            "Reranker score count must exactly match the hybrid candidate count: "
            f"{len(reranker_scores)} != {len(candidate_results)}."
        )

    reranked: List[Dict[str, Any]] = []

    for original_index, (item, reranker_score) in enumerate(zip(candidate_results, reranker_scores)):
        new_item = dict(item)

        hybrid_score = float(new_item.get("score", 0.0))
        rule_score, rule_reasons = project_rule_score(
            query=query,
            intents=intents,
            item=new_item,
            target_benchmarks=target_benchmarks,
        )

        final_score = (
            float(reranker_score)
            + float(rule_score)
            + float(hybrid_score_weight) * hybrid_score
        )

        previous_boost_reasons = new_item.get("boost_reasons", [])
        if not isinstance(previous_boost_reasons, list):
            previous_boost_reasons = [str(previous_boost_reasons)]

        new_item["hybrid_score"] = hybrid_score
        new_item["reranker_score"] = float(reranker_score)
        new_item["reranker_original_index"] = original_index
        new_item["project_rule_score"] = float(rule_score)
        new_item["score"] = float(final_score)
        new_item["rerank_score_formula"] = (
            f"reranker_score + project_rule_score + "
            f"{hybrid_score_weight} * hybrid_score"
        )
        new_item["rerank_rule_reasons"] = rule_reasons
        new_item["boost_reasons"] = previous_boost_reasons + rule_reasons

        metadata = get_metadata(new_item)
        metadata["retrieval_mode"] = "project_aware_rerank"
        metadata["reranker_enabled"] = True
        metadata["project_aware_rerank_enabled"] = True
        new_item["metadata"] = metadata

        reranked.append(new_item)

    # Higher reranker/final scores are better. Original hybrid order is the
    # deterministic tie-breaker and remains traceable in every result.
    reranked.sort(
        key=lambda x: (
            -float(x.get("score", 0.0)),
            int(x.get("reranker_original_index", 0)),
        )
    )

    return reranked


# ============================================================
# Post-rerank guardrails
# ============================================================

def find_first_matching_index(
    results: List[Dict[str, Any]],
    predicate,
) -> Optional[int]:
    """
    Find the first index whose item satisfies predicate.
    """
    for index, item in enumerate(results):
        if predicate(item):
            return index

    return None


def move_item_to_position(
    results: List[Dict[str, Any]],
    source_index: int,
    target_index: int,
) -> List[Dict[str, Any]]:
    """
    Move one result item to a target position.
    """
    if source_index < 0 or source_index >= len(results):
        return results

    target_index = max(0, min(target_index, len(results) - 1))

    new_results = list(results)
    item = new_results.pop(source_index)
    new_results.insert(target_index, item)

    return new_results


def ensure_required_category_position(
    results: List[Dict[str, Any]],
    predicate,
    max_rank: int,
) -> List[Dict[str, Any]]:
    """
    Ensure at least one required category appears within max_rank.

    Example:
        BHI query should keep benchmark_card in top 3.
    """
    if not results:
        return results

    max_index = max_rank - 1

    existing_index = find_first_matching_index(results, predicate)

    if existing_index is None:
        return results

    if existing_index <= max_index:
        return results

    return move_item_to_position(
        results=results,
        source_index=existing_index,
        target_index=max_index,
    )


def demote_forbidden_categories_from_top_n(
    results: List[Dict[str, Any]],
    forbidden_categories: Set[str],
    top_n: int,
) -> List[Dict[str, Any]]:
    """
    Move forbidden categories out of the first top_n results when possible.

    This is a guardrail for evaluation cases where categories such as
    authors_affiliations should not appear in top 3 for dataset/results queries.
    """
    if len(results) <= top_n:
        return results

    safe_items: List[Dict[str, Any]] = []
    forbidden_items: List[Dict[str, Any]] = []

    for item in results:
        if get_content_category(item) in forbidden_categories:
            forbidden_items.append(item)
        else:
            safe_items.append(item)

    if len(safe_items) >= top_n:
        return safe_items + forbidden_items

    return results


def apply_post_rerank_guardrails(
    query: str,
    intents: Set[str],
    reranked_results: List[Dict[str, Any]],
    target_benchmarks: Optional[Set[str]] = None,
    top_k: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """
    Apply hard project guardrails after score-based reranking.

    This step is intentionally small and interpretable.
    It protects key BHI evidence categories from being lost.
    """
    results = list(reranked_results)
    targets = {normalize_label(value) for value in (target_benchmarks or set()) if normalize_label(value)}

    def matches_target(item: Dict[str, Any]) -> bool:
        return not targets or get_benchmark_name(item) in targets

    query_lower = query.lower()
    is_global_bhi = (
        not targets
        and (is_bhi_query(query, intents) or is_bhi_metrics_query(query, intents))
        and any(term in query_lower for term in (
            "which benchmarks", "healthiest", "saturated", "outdated",
            "weakest", "strongest", "highest bhi", "lowest bhi",
        ))
    )

    # Global health/ranking questions are comparisons over the configured card
    # candidates. Descriptive documents remain available after those measured
    # profiles instead of introducing incidental benchmark mentions at the top.
    if is_global_bhi:
        results = (
            [item for item in results if is_benchmark_card(item)]
            + [item for item in results if not is_benchmark_card(item)]
        )

    # BHI diagnosis / metric queries must keep benchmark_card in top 3.
    if is_bhi_query(query, intents) or is_bhi_metrics_query(query, intents):
        results = ensure_required_category_position(
            results=results,
            predicate=lambda item: matches_target(item) and is_benchmark_card(item),
            max_rank=3,
        )

    # Direct metric queries should put benchmark_card / bhi_metrics at rank 1 if available.
    if is_bhi_metrics_query(query, intents):
        results = ensure_required_category_position(
            results=results,
            predicate=lambda item: matches_target(item) and is_benchmark_card(item),
            max_rank=1,
        )

    # Single-target BHI + identity answers need both metrics and descriptive
    # primary/official evidence when the latter exists in the candidates.
    if (
        len(targets) == 1
        and "identity" in intents
        and (is_bhi_query(query, intents) or is_bhi_metrics_query(query, intents))
        and top_k
    ):
        results = ensure_required_category_position(
            results=results,
            predicate=lambda item: (
                matches_target(item)
                and get_doc_type(item) in {"paper", "github_readme", "project_page"}
            ),
            max_rank=min(int(top_k), 3),
        )

    # Citation query should keep citation in top 1 if available.
    if is_citation_query(query, intents):
        results = ensure_required_category_position(
            results=results,
            predicate=lambda item: get_content_category(item) == "citation",
            max_rank=1,
        )

    # Authors query should keep authors_affiliations in top 1 if available.
    if is_authors_query(query, intents):
        results = ensure_required_category_position(
            results=results,
            predicate=lambda item: get_content_category(item) == "authors_affiliations",
            max_rank=1,
        )

    # Dataset query should keep dataset_usage in top 2 if available.
    if is_dataset_usage_query(query, intents):
        results = ensure_required_category_position(
            results=results,
            predicate=lambda item: get_content_category(item) == "dataset_usage",
            max_rank=2,
        )

        results = demote_forbidden_categories_from_top_n(
            results=results,
            forbidden_categories={"authors_affiliations", "citation", "references", "noise_artifact"},
            top_n=3,
        )

    # Results query should keep results-like chunks in top 5 if available.
    if is_results_query(query, intents):
        results = ensure_required_category_position(
            results=results,
            predicate=lambda item: (
                get_content_category(item) == "results"
                or (
                    get_content_category(item) == "methodology"
                    and item_text_contains_any(
                        item,
                        {
                            "quantitative results",
                            "accuracy",
                            "performance",
                            "frontier models",
                            "result",
                            "results",
                        },
                    )
                )
            ),
            max_rank=5,
        )

        results = demote_forbidden_categories_from_top_n(
            results=results,
            forbidden_categories={"authors_affiliations", "citation", "references", "noise_artifact"},
            top_n=3,
        )

    return results


def finalize_ranks(
    results: List[Dict[str, Any]],
    top_k: int,
) -> List[Dict[str, Any]]:
    """
    Truncate final results and rewrite rank fields.
    """
    final_results = results[:top_k]

    for rank, item in enumerate(final_results, start=1):
        item["rank"] = rank
        item["rerank_rank"] = rank

    return final_results


def select_with_target_coverage(
    results: List[Dict[str, Any]],
    top_k: int,
    target_benchmarks: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """Select final evidence while preserving deterministic multi-target coverage.

    The selector never creates candidates and keeps the existing ranked order for
    both reserved and fill slots. A single target deliberately keeps the historic
    behavior; two targets reserve up to two chunks each, and three or more reserve
    one chunk each when those candidates exist.
    """
    targets = sorted({normalize_label(value) for value in (target_benchmarks or set()) if normalize_label(value)})
    quota = 2 if len(targets) == 2 else (1 if len(targets) >= 3 else 0)

    def chunk_identity(item: Dict[str, Any], index: int) -> str:
        metadata = get_metadata(item)
        chunk_id = item.get("chunk_id") or metadata.get("chunk_id")
        return str(chunk_id) if chunk_id else f"__candidate_{index}"

    deduplicated: List[tuple[int, Dict[str, Any], str]] = []
    seen_chunk_ids: Set[str] = set()
    for index, item in enumerate(results):
        identity = chunk_identity(item, index)
        if identity in seen_chunk_ids:
            continue
        seen_chunk_ids.add(identity)
        deduplicated.append((index, item, identity))

    if quota == 0:
        return [item for _, item, _ in deduplicated[:top_k]]

    reserved: Set[str] = set()
    remaining_slots = max(0, int(top_k))
    for target in targets:
        if remaining_slots <= 0:
            break
        target_rows = [row for row in deduplicated if get_benchmark_name(row[1]) == target]
        for _, _, identity in target_rows[: min(quota, remaining_slots)]:
            reserved.add(identity)
            remaining_slots -= 1

    selected = list(reserved)
    for _, _, identity in deduplicated:
        if len(selected) >= top_k:
            break
        if identity not in reserved:
            selected.append(identity)

    selected_ids = set(selected)
    return [item for _, item, identity in deduplicated if identity in selected_ids][:top_k]


# ============================================================
# Reranker loading
# ============================================================

def load_reranker_model(
    model_name: str,
    device: str,
) -> Tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    """
    Load a cross-encoder reranker model.

    The reranker receives query-chunk pairs and outputs relevance scores.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name)

    model.to(device)
    model.eval()

    return tokenizer, model


# ============================================================
# Reranker scoring
# ============================================================

def extract_reranker_scores(logits: torch.Tensor) -> torch.Tensor:
    """
    Convert model logits into one relevance score per query-chunk pair.

    Supported cases:
    1. logits shape [B, 1]
       Use logits[:, 0].

    2. logits shape [B, 2]
       Use logits[:, 1] as the relevance-class score.

    3. logits shape [B]
       Use directly.
    """
    if logits.ndim == 1:
        return logits

    if logits.ndim == 2 and logits.shape[1] == 1:
        return logits[:, 0]

    if logits.ndim == 2 and logits.shape[1] >= 2:
        return logits[:, 1]

    raise ValueError(f"Unsupported reranker logits shape: {tuple(logits.shape)}")


def score_query_chunk_pairs(
    query: str,
    chunks: List[str],
    tokenizer: AutoTokenizer,
    model: AutoModelForSequenceClassification,
    device: str,
    batch_size: int = 8,
    max_length: int = 512,
) -> List[float]:
    """
    Score query-chunk pairs with a cross-encoder reranker.

    For each candidate chunk, the reranker sees:
        query + chunk

    It returns one relevance score per candidate chunk.
    """
    all_scores: List[float] = []

    for start in range(0, len(chunks), batch_size):
        batch_chunks = chunks[start:start + batch_size]

        encoded = tokenizer(
            [query] * len(batch_chunks),
            batch_chunks,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )

        encoded = {key: value.to(device) for key, value in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded)
            scores = extract_reranker_scores(outputs.logits)

        all_scores.extend(scores.detach().cpu().float().tolist())

    return all_scores


# ============================================================
# Rerank result construction
# ============================================================

def rerank_candidate_results(
    query: str,
    query_intents: List[str],
    candidate_results: List[Dict[str, Any]],
    reranker_tokenizer: AutoTokenizer,
    reranker_model: AutoModelForSequenceClassification,
    device: str,
    top_k: int,
    batch_size: int,
    max_length: int,
    hybrid_score_weight: float = 0.05,
    disable_project_guardrails: bool = False,
) -> List[Dict[str, Any]]:
    """
    Rerank hybrid candidate results using:
        1. cross-encoder reranker score
        2. project-aware rule score
        3. optional small hybrid score

    This avoids pure reranker overwriting BHI-specific evidence constraints.
    """
    provider = LocalHFRerankerProvider(
        model_name=str(getattr(reranker_model, "name_or_path", "BAAI/bge-reranker-base")),
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        tokenizer=reranker_tokenizer,
        model=reranker_model,
    )
    results, _ = rerank_candidate_results_with_provider(
        query=query,
        query_intents=query_intents,
        candidate_results=candidate_results,
        reranker_provider=provider,
        top_k=top_k,
        hybrid_score_weight=hybrid_score_weight,
        disable_project_guardrails=disable_project_guardrails,
    )
    return results


def _candidate_identity(item: Dict[str, Any]) -> tuple[str, str, str]:
    metadata = item.get("metadata")
    metadata_dict = metadata if isinstance(metadata, dict) else {}
    chunk_id = item.get("chunk_id") or metadata_dict.get("chunk_id") or ""
    return (
        str(chunk_id),
        str(item.get("text", "")),
        json.dumps(metadata_dict, sort_keys=True, ensure_ascii=False, default=str),
    )


def rerank_candidate_results_with_provider(
    query: str,
    query_intents: List[str],
    candidate_results: List[Dict[str, Any]],
    reranker_provider: RerankerProvider,
    top_k: int,
    hybrid_score_weight: float = 0.05,
    disable_project_guardrails: bool = False,
    target_benchmarks: Optional[List[str]] = None,
) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Rerank candidates through a provider without changing candidate identity."""
    identities_before = [_candidate_identity(item) for item in candidate_results]
    candidate_texts = [identity[1] for identity in identities_before]
    scored = reranker_provider.rerank(query, candidate_texts)
    identities_after = [_candidate_identity(item) for item in candidate_results]
    if identities_after != identities_before:
        raise RuntimeError("Reranker provider mutated hybrid candidate identity or metadata.")
    if len(scored) != len(candidate_results):
        raise ValueError(
            "Reranker provider did not return exactly one score per hybrid candidate."
        )
    aligned_scores: List[Optional[float]] = [None] * len(candidate_results)
    for row in scored:
        index = int(row.original_index)
        if index < 0 or index >= len(aligned_scores) or aligned_scores[index] is not None:
            raise ValueError("Reranker provider returned an invalid or duplicate candidate index.")
        aligned_scores[index] = float(row.score)
    if any(score is None for score in aligned_scores):
        raise ValueError("Reranker provider omitted one or more candidate indexes.")

    reranker_scores = [float(score) for score in aligned_scores if score is not None]

    intents = normalize_intents(query_intents)
    targets = {normalize_label(value) for value in (target_benchmarks or []) if normalize_label(value)}

    reranked = apply_project_aware_rerank_scores(
        query=query,
        intents=intents,
        candidate_results=candidate_results,
        reranker_scores=reranker_scores,
        hybrid_score_weight=hybrid_score_weight,
        target_benchmarks=targets,
    )

    if not disable_project_guardrails:
        reranked = apply_post_rerank_guardrails(
            query=query,
            intents=intents,
            reranked_results=reranked,
            target_benchmarks=targets,
            top_k=top_k,
        )

    covered_results = select_with_target_coverage(
        results=reranked,
        top_k=top_k,
        target_benchmarks=targets,
    )

    final_results = finalize_ranks(
        results=covered_results,
        top_k=top_k,
    )

    return final_results, reranker_provider.observability()


def summarize_reranked_results_for_console(results: List[Dict[str, Any]]) -> None:
    """
    Print compact reranked results for inspection.
    """
    for item in results:
        metadata = get_metadata(item)
        preview = str(item.get("text", "")).replace("\n", " ")[:160]

        print(
            f"{item.get('rank')}. "
            f"score={float(item.get('score', 0.0)):.6f} "
            f"reranker_score={float(item.get('reranker_score', 0.0)):.6f} "
            f"project_rule_score={float(item.get('project_rule_score', 0.0)):.6f} "
            f"hybrid_score={float(item.get('hybrid_score', 0.0)):.6f} "
            f"benchmark={metadata.get('benchmark_name')} "
            f"category={metadata.get('content_category')} "
            f"doc_type={metadata.get('doc_type')}"
        )

        rerank_rule_reasons = item.get("rerank_rule_reasons", [])
        if rerank_rule_reasons:
            print(f"   rerank_rule_reasons={rerank_rule_reasons}")

        hybrid_boost_reasons = item.get("boost_reasons", [])
        if hybrid_boost_reasons:
            print(f"   all_boost_reasons={hybrid_boost_reasons}")

        print(f"   {preview}")


# ============================================================
# Candidate retrieval
# ============================================================

def retrieve_hybrid_candidates(
    query: str,
    config_path: Optional[Path],
    chunk_index_path: Optional[str],
    chunk_embeddings_path: Optional[str],
    embedding_config_path: Optional[str],
    embedding_model_name: Optional[str],
    device: str,
    candidate_k: int,
    dense_candidates: int,
    bm25_candidates: int,
    rrf_k: int,
    disable_project_rules: bool,
    explicit_dense_backend: Optional[str] = None,
    milvus_filter_expr: str = "",
    auto_filter: bool = False,
) -> Tuple[
    List[ChunkRecord],
    Dict[str, Any],
    List[Dict[str, Any]],
    Dict[str, Any],
]:
    """
    Run project-aware hybrid retrieval to get candidate chunks for reranking.

    Returns:
        chunks:
            Loaded chunk records.

        profile_dict:
            Query profile information.

        candidate_results:
            Hybrid candidate results.

        path_info:
            Resolved file/model/backend info for output logging.
    """
    setup_started = time.perf_counter()
    project_root = Path.cwd()
    config = load_yaml_config(config_path)

    dense_backend = resolve_dense_backend_for_log(
        config=config,
        explicit_dense_backend=explicit_dense_backend,
    )

    resolved_chunk_index_path = find_chunk_index_path(
        project_root=project_root,
        config=config,
        config_path=config_path,
        explicit_path=chunk_index_path,
    )

    resolved_embeddings_path = find_embeddings_path(
        project_root=project_root,
        config=config,
        config_path=config_path,
        explicit_path=chunk_embeddings_path,
    )

    resolved_embedding_config_path = find_embedding_config_path(
        project_root=project_root,
        config=config,
        config_path=config_path,
        explicit_path=embedding_config_path,
    )

    embedding_config: Dict[str, Any] = {}

    if resolved_embedding_config_path is not None and resolved_embedding_config_path.exists():
        embedding_config = read_json(resolved_embedding_config_path)

    resolved_embedding_model_name = find_model_name(
        config=config,
        embedding_config=embedding_config,
        explicit_model_name=embedding_model_name,
    )

    chunks = load_chunks(resolved_chunk_index_path)

    chunk_embeddings = load_embedding_matrix(
        embeddings_path=resolved_embeddings_path,
        expected_rows=len(chunks),
    )

    documents_for_bm25 = [
        chunk.text + "\n" + json.dumps(chunk.metadata, ensure_ascii=False)
        for chunk in chunks
    ]

    bm25_index, bm25_cache_hit, bm25_index_build_ms = get_cached_bm25_index(
        documents_for_bm25,
        resolved_chunk_index_path,
    )

    embedding_tokenizer: Optional[Any] = None
    embedding_model: Optional[Any] = None

    # Only local_numpy needs to load the embedding model inside rerank_search.
    # If dense_backend == milvus, query embedding is computed inside milvus_search.py,
    # and similarity search is executed by Milvus.
    if dense_backend == "local_numpy":
        local_embedding_load_started = time.perf_counter()
        embedding_tokenizer, embedding_model = load_embedding_model(
            model_name=resolved_embedding_model_name,
            device=device,
        )
        local_embedding_model_load_ms = (
            time.perf_counter() - local_embedding_load_started
        ) * 1000.0
    else:
        local_embedding_model_load_ms = 0.0

    retrieval_setup_ms = (time.perf_counter() - setup_started) * 1000.0

    profile, candidate_results = hybrid_retrieve(
        query=query,
        chunks=chunks,
        chunk_embeddings=chunk_embeddings,
        bm25_index=bm25_index,
        model_name=resolved_embedding_model_name,
        tokenizer=embedding_tokenizer,
        model=embedding_model,
        device=device,
        top_k=candidate_k,
        dense_candidates=max(dense_candidates, candidate_k),
        bm25_candidates=max(bm25_candidates, candidate_k),
        rrf_k=rrf_k,
        mode="hybrid",
        enable_project_rules=not disable_project_rules,
        config=config,
        dense_backend=dense_backend,
        milvus_filter_expr=milvus_filter_expr,
        auto_filter=auto_filter,
    )

    # Free first-stage embedding model before loading reranker to reduce GPU memory pressure.
    if embedding_model is not None:
        del embedding_model

    if device == "cuda":
        torch.cuda.empty_cache()

    profile_dict = {
        "expanded_query": profile.expanded_query,
        "query_intents": sorted(profile.intents),
        "target_benchmarks": list(profile.target_benchmarks),
    }

    path_info = {
        "chunk_index_path": str(resolved_chunk_index_path),
        "chunk_embeddings_path": str(resolved_embeddings_path),
        "embedding_config_path": (
            str(resolved_embedding_config_path)
            if resolved_embedding_config_path is not None
            else None
        ),
        "embedding_model_name": resolved_embedding_model_name,
        "dense_backend": dense_backend,
        "milvus_filter_expr": milvus_filter_expr,
        "auto_filter": auto_filter,
        "stage_timings": {
            "retrieval_setup_ms": round(retrieval_setup_ms, 3),
            "bm25_index_build_ms": round(bm25_index_build_ms, 3),
            "local_embedding_model_load_ms": round(local_embedding_model_load_ms, 3),
            **profile.stage_timings,
        },
        "bm25_cache_hit": bm25_cache_hit,
    }
    if dense_backend == "milvus":
        path_info.update(get_last_embedding_observability())

    return chunks, profile_dict, candidate_results, path_info


# ============================================================
# CLI
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Project-aware rerank search: project-aware hybrid retrieval candidates "
            "+ cross-encoder reranker + BHI-specific guardrails."
        )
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
        "--embedding-model-name",
        type=str,
        default=None,
        help="Optional embedding model name override.",
    )

    parser.add_argument(
        "--reranker-backend",
        type=str,
        default=None,
        choices=["local_hf", "siliconflow"],
        help="Reranker backend override; otherwise uses reranker.backend from config.",
    )

    parser.add_argument(
        "--reranker-model-name",
        type=str,
        default=None,
        help="Reranker model override; otherwise uses reranker.model_name from config.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto, cuda, or cpu.",
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=30,
        help="Number of hybrid candidates to send to reranker.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Final number of reranked results.",
    )

    parser.add_argument(
        "--dense-candidates",
        type=int,
        default=50,
        help="Dense candidate count before hybrid fusion.",
    )

    parser.add_argument(
        "--bm25-candidates",
        type=int,
        default=50,
        help="BM25 candidate count before hybrid fusion.",
    )

    parser.add_argument(
        "--rrf-k",
        type=int,
        default=60,
        help="RRF smoothing constant used in hybrid retrieval.",
    )

    parser.add_argument(
        "--dense-backend",
        type=str,
        default=None,
        choices=["local_numpy", "milvus"],
        help=(
            "Dense backend for first-stage hybrid retrieval. "
            "If omitted, reads retrieval.dense_backend or vector_store.backend from config."
        ),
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
        "--reranker-batch-size",
        type=int,
        default=None,
        help="Batch size for reranker scoring.",
    )

    parser.add_argument(
        "--reranker-max-length",
        type=int,
        default=None,
        help="Max token length for query-chunk pair.",
    )

    parser.add_argument(
        "--hybrid-score-weight",
        type=float,
        default=0.05,
        help=(
            "Small weight for hybrid score in final rerank score. "
            "Default 0.05 keeps a weak first-stage retrieval signal."
        ),
    )

    parser.add_argument(
        "--disable-project-rules",
        action="store_true",
        help="Disable project-aware rules in the first-stage hybrid candidate retriever.",
    )

    parser.add_argument(
        "--disable-project-guardrails",
        action="store_true",
        help="Disable project-aware post-rerank guardrails.",
    )

    parser.add_argument(
        "--output",
        type=str,
        default="data/rag_outputs/latest_retrieval.json",
        help="Path to save reranked retrieval output JSON.",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Do not print top results to console.",
    )

    args = parser.parse_args()

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    config_path = Path(args.config) if args.config else None
    config = load_yaml_config(config_path)

    dense_backend = resolve_dense_backend_for_log(
        config=config,
        explicit_dense_backend=args.dense_backend,
    )

    print("[INFO] mode: project_aware_rerank")
    print(f"[INFO] device: {device}")
    print(f"[INFO] candidate_k: {args.candidate_k}")
    print(f"[INFO] top_k: {args.top_k}")
    print(f"[INFO] dense_backend: {dense_backend}")
    print(f"[INFO] milvus_filter_expr: {args.milvus_filter_expr or '(none)'}")
    print(f"[INFO] auto_filter: {args.auto_filter}")
    print(f"[INFO] hybrid_score_weight: {args.hybrid_score_weight}")
    print(f"[INFO] project_rules_enabled_in_hybrid: {not args.disable_project_rules}")
    print(f"[INFO] project_guardrails_enabled_after_rerank: {not args.disable_project_guardrails}")

    _, profile_dict, candidate_results, path_info = retrieve_hybrid_candidates(
        query=args.query,
        config_path=config_path,
        chunk_index_path=args.chunk_index,
        chunk_embeddings_path=args.chunk_embeddings,
        embedding_config_path=args.embedding_config,
        embedding_model_name=args.embedding_model_name,
        device=device,
        candidate_k=args.candidate_k,
        dense_candidates=args.dense_candidates,
        bm25_candidates=args.bm25_candidates,
        rrf_k=args.rrf_k,
        disable_project_rules=args.disable_project_rules,
        explicit_dense_backend=args.dense_backend,
        milvus_filter_expr=args.milvus_filter_expr,
        auto_filter=args.auto_filter,
    )

    print(f"[INFO] Hybrid candidates retrieved: {len(candidate_results)}")
    print(f"[INFO] query_intents: {profile_dict.get('query_intents')}")
    print(f"[INFO] target_benchmarks: {profile_dict.get('target_benchmarks')}")

    reranker_provider = resolve_reranker_provider(
        config,
        device=device,
        explicit_backend=args.reranker_backend,
        explicit_model_name=args.reranker_model_name,
        explicit_batch_size=args.reranker_batch_size,
        explicit_max_length=args.reranker_max_length,
    )
    print(f"[INFO] reranker_backend: {reranker_provider.backend_name}")
    print(f"[INFO] reranker_model_name: {reranker_provider.model_name}")

    final_results, reranker_observability = rerank_candidate_results_with_provider(
        query=args.query,
        query_intents=profile_dict.get("query_intents", []),
        candidate_results=candidate_results,
        reranker_provider=reranker_provider,
        top_k=args.top_k,
        hybrid_score_weight=args.hybrid_score_weight,
        disable_project_guardrails=args.disable_project_guardrails,
        target_benchmarks=profile_dict.get("target_benchmarks", []),
    )

    output_payload = {
        "query": args.query,
        "expanded_query": profile_dict.get("expanded_query"),
        "query_intents": profile_dict.get("query_intents"),
        "target_benchmarks": profile_dict.get("target_benchmarks"),
        "retrieval_mode": "project_aware_rerank",
        "first_stage_retrieval_mode": "project_aware_hybrid",
        "dense_backend": dense_backend,
        "milvus_filter_expr": args.milvus_filter_expr,
        "auto_filter": args.auto_filter,
        "top_k": args.top_k,
        "reranker_top_k": args.top_k,
        "candidate_k": args.candidate_k,
        "dense_candidates": args.dense_candidates,
        "bm25_candidates": args.bm25_candidates,
        "rrf_k": args.rrf_k,
        "reranker_backend": reranker_provider.backend_name,
        "reranker_model_name": reranker_provider.model_name,
        "hybrid_score_weight": args.hybrid_score_weight,
        "project_rules_enabled_in_hybrid": not args.disable_project_rules,
        "project_guardrails_enabled_after_rerank": not args.disable_project_guardrails,
        "device": device,
        **reranker_observability,
        **path_info,
        "results": final_results,
    }

    output_path = Path(args.output)
    write_json(output_path, output_payload)

    print(f"[INFO] Saved project-aware reranked retrieval output to: {output_path}")

    if not args.quiet:
        summarize_reranked_results_for_console(final_results)


if __name__ == "__main__":
    main()

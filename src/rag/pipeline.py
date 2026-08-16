from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch

from src.config_loader import load_rag_config
from src.retrieval.rerank_search import (
    rerank_candidate_results_with_provider,
    retrieve_hybrid_candidates,
    resolve_dense_backend_for_log,
)
from src.providers.reranker_provider import resolve_reranker_provider
from src.providers.generation_provider import (
    build_generation_request_config,
    resolve_generation_provider,
)
from src.rag.frozen_retrieval import load_frozen_retrieval
from src.rag.generate_answer import (
    DEFAULT_ANSWER_PATH,
    DEFAULT_GENERATION_LOG_PATH,
    DEFAULT_MODEL_NAME,
    DEFAULT_PROMPT_PATH,
    DEFAULT_REPAIR_MAX_NEW_TOKENS,
    DEFAULT_RETRIEVAL_PATH,
    build_answer_markdown,
    generate_grounded_answer,
    get_device,
    load_generation_model,
    resolve_max_new_tokens,
    resolve_model_name,
    write_json,
    write_text,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_DIR = PROJECT_ROOT / "data" / "rag_outputs" / "runs"

MAJOR_PIPELINE_TIMING_FIELDS = (
    "query_embedding_ms",
    "dense_retrieval_ms",
    "sparse_bm25_ms",
    "hybrid_fusion_ms",
    "reranker_ms",
    "generation_ms",
    "validation_and_postprocess_ms",
    "total_pipeline_ms",
)


# ============================================================
# Data structures
# ============================================================

@dataclass
class RagPipelineResult:
    """
    Structured return object for CLI and API callers.
    """
    query: str
    retrieval_package: dict[str, Any]
    prompt: str
    answer: str
    answer_markdown: str
    generation_log: dict[str, Any]
    paths: dict[str, str]


# ============================================================
# Basic helpers
# ============================================================

def safe_get_section(config: dict[str, Any], section_name: str) -> dict[str, Any]:
    """
    Safely read a config section.
    """
    section = config.get(section_name, {})

    if isinstance(section, dict):
        return section

    return {}


def normalize_pipeline_stage_timings(
    *timing_groups: Any,
    total_pipeline_ms: float,
) -> dict[str, float]:
    """Merge internal timing groups and guarantee non-negative major fields."""
    merged: dict[str, float] = {}
    for group in timing_groups:
        if not isinstance(group, dict):
            continue
        for key, value in group.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                merged[str(key)] = round(max(0.0, float(value)), 3)

    merged["total_pipeline_ms"] = round(max(0.0, float(total_pipeline_ms)), 3)
    for field_name in MAJOR_PIPELINE_TIMING_FIELDS:
        merged.setdefault(field_name, 0.0)
    return merged


def resolve_project_path(value: Any, default_path: Path) -> Path:
    """
    Resolve config path or default path.

    Relative config paths are resolved from PROJECT_ROOT.
    """
    if value is None or value == "":
        return default_path

    path = Path(str(value))

    if path.is_absolute():
        return path

    return PROJECT_ROOT / path


def slugify_query(query: str, max_length: int = 48) -> str:
    """
    Convert a query into a safe short slug for history folder names.
    """
    slug = query.lower()
    slug = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "_", slug)
    slug = slug.strip("_")

    if not slug:
        slug = "query"

    return slug[:max_length]


def create_run_dir(query: str, runs_dir: Path) -> Path:
    """
    Create a timestamped run directory.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    query_slug = slugify_query(query)

    run_dir = runs_dir / f"{timestamp}_{query_slug}"
    run_dir.mkdir(parents=True, exist_ok=True)

    return run_dir


def normalize_evidence_id(value: Any) -> str:
    """
    Normalize evidence id to E1 / E2 format.
    """
    if value is None:
        return ""

    text = str(value).strip().upper()
    text = text.replace("[", "").replace("]", "")

    match = re.search(r"E\d+", text)

    if not match:
        return ""

    return match.group(0)


def get_result_value(item: dict[str, Any], key: str, default: Any = None) -> Any:
    """
    Read a value from top-level result first, then metadata.
    """
    if key in item:
        return item.get(key)

    metadata = item.get("metadata", {})

    if isinstance(metadata, dict):
        return metadata.get(key, default)

    return default


def normalize_result_for_generation(
    item: dict[str, Any],
    evidence_id: str,
) -> dict[str, Any]:
    """
    Normalize one reranked result into the evidence format expected by generation.
    """
    metadata = item.get("metadata", {})

    if not isinstance(metadata, dict):
        metadata = {}

    normalized = dict(item)

    normalized["evidence_id"] = evidence_id
    normalized["text"] = str(item.get("text", ""))

    for key in [
        "chunk_id",
        "benchmark_name",
        "doc_type",
        "source_title",
        "source_url",
        "local_path",
        "content_category",
        "chunk_type",
        "page_number",
    ]:
        normalized[key] = get_result_value(item, key)

    labels = item.get("labels") or metadata.get("labels")

    if not isinstance(labels, list):
        labels = []

    core_labels = [
        normalized.get("content_category"),
        normalized.get("chunk_type"),
        normalized.get("doc_type"),
    ]

    for label in core_labels:
        if label and label not in labels:
            labels.append(label)

    normalized["labels"] = labels

    metadata = dict(metadata)
    metadata["evidence_id"] = evidence_id
    metadata["labels"] = labels
    metadata["content_category"] = normalized.get("content_category")
    metadata["chunk_type"] = normalized.get("chunk_type")
    metadata["doc_type"] = normalized.get("doc_type")
    metadata["benchmark_name"] = normalized.get("benchmark_name")
    normalized["metadata"] = metadata

    return normalized


def add_evidence_ids_to_results(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Add evidence ids E1, E2, ... to final reranked results.
    """
    normalized_results: list[dict[str, Any]] = []

    for index, item in enumerate(results, start=1):
        evidence_id = normalize_evidence_id(item.get("evidence_id"))

        if not evidence_id:
            evidence_id = f"E{index}"

        normalized_results.append(
            normalize_result_for_generation(
                item=item,
                evidence_id=evidence_id,
            )
        )

    return normalized_results


# ============================================================
# Query / generation policy helpers
# ============================================================

def build_query_intent_summary(raw_intents: list[str]) -> dict[str, Any]:
    """
    Convert raw intent list into a stable dict for prompt/generation logic.
    """
    intent_set = {str(intent).lower() for intent in raw_intents}

    return {
        "bhi_intent": bool(intent_set & {"bhi", "bhi_explain", "bhi_metrics", "metric_diagnosis"}),
        "methodology_intent": bool(intent_set & {"methodology", "core_design", "evaluation_protocol"}),
        "results_intent": bool(intent_set & {"results", "evaluation_results"}),
        "authors_intent": bool(intent_set & {"authors", "authors_affiliations"}),
        "citation_intent": "citation" in intent_set,
        "dataset_usage_intent": bool(intent_set & {"dataset", "dataset_usage"}),
        "raw_intents": raw_intents,
    }


def infer_preliminary_question_type(
    query: str,
    raw_intents: list[str],
    detected_benchmarks: list[str] | None = None,
) -> str:
    """
    Infer a coarse question type for answer quality control.
    """
    query_lower = query.lower()
    intent_set = {str(intent).lower() for intent in raw_intents}
    target_count = len(detected_benchmarks or [])
    bhi_query = (
        bool(intent_set & {"bhi", "bhi_explain", "bhi_metrics", "metric_diagnosis"})
        or "bhi" in query_lower
        or any(term in query_lower for term in (
            "benchmark health", "benchmark saturation", "benchmarks are saturated",
            "benchmarks look saturated", "benchmarks look outdated",
            "benchmarks are outdated", "healthiest", "benchmark still be unhealthy",
        ))
        or ("benchmark" in query_lower and any(term in query_lower for term in (
            "saturation", "saturated", "outdated", "healthiest", "unhealthy"
        )))
    )
    global_bhi_terms = (
        "which benchmarks", "healthiest", "saturated", "outdated", "weakest",
        "strongest", "highest bhi", "lowest bhi",
    )

    if "citation" in intent_set or "citation" in query_lower or "引用" in query:
        return "citation_question"

    if bool(intent_set & {"authors", "authors_affiliations"}) or "作者" in query or "机构" in query:
        return "authors_question"

    if bool(intent_set & {"dataset", "dataset_usage"}) or "dataset" in query_lower or "数据集" in query:
        return "dataset_usage_question"

    if bool(intent_set & {"results", "evaluation_results"}) or "结果" in query or "results" in query_lower:
        return "evaluation_results_question"

    if target_count >= 2 and bhi_query:
        return "benchmark_comparison"

    if target_count == 0 and bhi_query:
        if any(term in query_lower for term in global_bhi_terms):
            return "global_bhi_query"
        return "general_bhi_concept"

    if target_count == 1 and "bhi_explain" in intent_set:
        negative_polarity = (
            "weak bhi", "low bhi", "poor bhi", "weak profile", "unhealthy",
            "saturated", "outdated", "low score",
        )
        if "bhi_low" in intent_set or any(term in query_lower for term in negative_polarity):
            return "single_benchmark_low_score"
        if "低" in query or "low" in query_lower:
            return "single_benchmark_low_score"

        if "compare" in query_lower or "比较" in query or "对比" in query:
            return "benchmark_comparison"

        return "single_benchmark_high_score"

    if target_count == 1 and "bhi_metrics" in intent_set:
        return "single_benchmark_metric_values"

    if bool(intent_set & {"methodology", "core_design", "evaluation_protocol"}):
        return "methodology_question"

    return "general_evidence_question"


def should_show_exact_values(query: str, raw_intents: list[str]) -> bool:
    """
    Decide whether exact BHI values should be shown.
    """
    query_lower = query.lower()
    intent_set = {str(intent).lower() for intent in raw_intents}

    if (
        "bhi" not in query_lower
        and not any(metric in query_lower for metric in ("s_disc", "s_sat", "s_imp", "edr", "robust_cv"))
        and any(term in query_lower for term in ("saturation", "saturated", "outdated", "healthiest", "unhealthy"))
    ):
        return False

    if "bhi_metrics" in intent_set:
        return True

    exact_keywords = [
        "分别是多少",
        "是多少",
        "exact",
        "value",
        "values",
        "score value",
        "数值",
    ]

    return any(keyword in query_lower or keyword in query for keyword in exact_keywords)


def resolve_global_bhi_sort(query: str) -> tuple[str, bool]:
    """Resolve the existing BHI-card metric and direction requested globally."""
    query_lower = query.lower()
    if any(term in query_lower for term in ("strongest discrimination", "best discrimination")):
        return "final_bhi_rankings.S_Disc", True
    if any(term in query_lower for term in ("most saturated", "saturated", "outdated", "becoming saturated")):
        return "final_bhi_rankings.S_Sat", False
    if any(term in query_lower for term in ("weakest bhi", "lowest bhi", "least healthy")):
        return "final_bhi_rankings.BHI", False
    return "final_bhi_rankings.BHI", True


def rank_configured_bhi_cards(
    query: str,
    cards: list[dict[str, Any]],
    configured_benchmarks: list[str],
    top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Rank the complete configured BHI-card universe without semantic scores."""
    configured = {str(name).strip() for name in configured_benchmarks if str(name).strip()}
    cards_by_name: dict[str, dict[str, Any]] = {}
    for card in cards:
        name = str(get_result_value(card, "benchmark_name", "")).strip()
        doc_type = str(get_result_value(card, "doc_type", ""))
        if name in configured and doc_type == "bhi_structured_card":
            cards_by_name.setdefault(name, card)

    missing = sorted(configured - set(cards_by_name), key=str.casefold)
    if missing:
        raise ValueError(f"Configured demo benchmarks missing BHI structured cards: {missing}")

    metric_key, descending = resolve_global_bhi_sort(query)
    ranked: list[tuple[float, str, dict[str, Any]]] = []
    for name in configured:
        card = cards_by_name[name]
        metadata = card.get("metadata") if isinstance(card.get("metadata"), dict) else {}
        metrics = metadata.get("metrics") if isinstance(metadata.get("metrics"), dict) else {}
        raw_value = metrics.get(metric_key)
        if raw_value is None:
            raise ValueError(f"BHI card for {name} is missing configured metric {metric_key}")
        ranked.append((float(raw_value), name, card))

    ranked.sort(key=lambda row: ((-row[0]) if descending else row[0], row[1].casefold()))
    selected: list[dict[str, Any]] = []
    ranking_manifest: list[dict[str, Any]] = []
    for rank, (value, name, card) in enumerate(ranked, start=1):
        ranking_manifest.append({"rank": rank, "benchmark_name": name, "metric_value": value})
        if rank <= top_k:
            item = dict(card)
            item["rank"] = rank
            item["rerank_rank"] = rank
            item["global_bhi_metric"] = metric_key
            item["global_bhi_value"] = value
            selected.append(item)

    return selected, {
        "scope": "configured_demo_benchmarks",
        "universe_size": len(ranked),
        "metric": metric_key,
        "direction": "descending" if descending else "ascending",
        "ranked_universe": ranking_manifest,
        "selected_card_count": len(selected),
    }


def load_and_rank_configured_bhi_cards(
    query: str,
    rag_config: dict[str, Any],
    top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load configured benchmark identities and their local structured cards."""
    import yaml

    paths = safe_get_section(rag_config, "paths")
    benchmark_path = resolve_project_path(
        paths.get("demo_benchmarks_path"), PROJECT_ROOT / "config" / "demo_benchmarks.yaml"
    )
    chunks_path = resolve_project_path(
        paths.get("chunks_path"), PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
    )
    with benchmark_path.open("r", encoding="utf-8") as handle:
        benchmark_config = yaml.safe_load(handle) or {}
    configured_benchmarks = [
        str(item.get("benchmark_name", "")).strip()
        for item in benchmark_config.get("benchmarks", [])
        if isinstance(item, dict) and str(item.get("benchmark_name", "")).strip()
    ]
    cards: list[dict[str, Any]] = []
    with chunks_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            item = json.loads(line)
            if str(get_result_value(item, "doc_type", "")) == "bhi_structured_card":
                cards.append(item)
    return rank_configured_bhi_cards(query, cards, configured_benchmarks, top_k)


def build_metric_glossary() -> dict[str, dict[str, str]]:
    """
    Build compact metric glossary used by generation prompts.
    """
    return {
        "BHI": {
            "full_name": "Benchmark Health Index",
            "meaning": "The overall benchmark health score summarizing capability discrimination, anti-saturation, and impact.",
        },
        "S_Imp": {
            "full_name": "Impact Score",
            "meaning": "A BHI sub-score measuring benchmark adoption, coverage, or practical influence.",
        },
        "S_Disc": {
            "full_name": "Capability Discrimination Score",
            "meaning": "A BHI sub-score measuring whether a benchmark can separate model capabilities.",
        },
        "S_Sat": {
            "full_name": "Anti-Saturation Score",
            "meaning": "A BHI sub-score measuring whether a benchmark remains challenging and avoids saturation.",
        },
        "EDR": {
            "full_name": "Effective Discrimination Rate",
            "meaning": "A capability-discrimination sub-metric in the BHI framework. Do not expand EDR as anything else.",
        },
        "Robust_CV": {
            "full_name": "Robust Coefficient of Variation",
            "meaning": "A robust variation-based sub-metric used to reflect score dispersion across models.",
        },
        "S_Static": {
            "full_name": "Static Anti-Saturation Component",
            "meaning": "A component of anti-saturation that reflects the static saturation condition of a benchmark.",
        },
        "S_Dynamic": {
            "full_name": "Dynamic Anti-Saturation Component",
            "meaning": "A component of anti-saturation that reflects dynamic change or continued benchmark usefulness over time.",
        },
    }


def build_internal_bhi_signal(
    query: str,
    detected_benchmarks: list[str],
    raw_intents: list[str],
    question_type: str,
) -> dict[str, Any]:
    """
    Build a compact BHI diagnostic signal for grounded generation.
    """
    benchmark_name = detected_benchmarks[0] if detected_benchmarks else "the benchmark"

    if question_type == "single_benchmark_high_score":
        main_message = (
            f"{benchmark_name}'s BHI pattern should be explained through both "
            "the structured BHI metrics and concrete paper/README evidence."
        )
        diagnosis_type = "single_benchmark_high_score"
    elif question_type == "single_benchmark_low_score":
        main_message = (
            f"{benchmark_name}'s lower BHI pattern should be explained through "
            "the structured BHI metrics and concrete design/evaluation evidence."
        )
        diagnosis_type = "single_benchmark_low_score"
    elif question_type == "benchmark_comparison":
        main_message = (
            "This comparison should use BHI card evidence for metric direction and "
            "paper/README evidence for benchmark-design explanations."
        )
        diagnosis_type = "benchmark_comparison"
    else:
        main_message = "Use retrieved evidence conservatively and do not invent unsupported claims."
        diagnosis_type = question_type

    return {
        "purpose": (
            "This is an internal diagnostic signal derived from query intent and retrieved evidence. "
            "Use it to guide answer focus, not as a standalone source."
        ),
        "question_type": question_type,
        "diagnosis_type": diagnosis_type,
        "main_message": main_message,
        "metric_usage_rule": (
            "Do not recite exact BHI or sub-metric values unless the user explicitly asks for exact scores."
        ),
        "raw_query_intents": raw_intents,
        "query": query,
    }


def build_answer_focus_policy(
    question_type: str,
    show_exact_values: bool,
) -> dict[str, Any]:
    """
    Build answer focus policy for generation.
    """
    rules = [
        "Use retrieved evidence only.",
        "Every factual claim should cite evidence ids such as [E1].",
        "Do not invent benchmark details.",
        "Do not mention exact BHI values unless show_exact_values is true.",
    ]
    if question_type in {
        "single_benchmark_high_score", "single_benchmark_low_score", "benchmark_comparison"
    }:
        rules.append(
            "For BHI diagnosis, use BHI cards for measured health and official documents only for design context."
        )
    elif question_type == "global_bhi_query":
        rules.append(
            "For global BHI comparisons, retrieved BHI cards are sufficient primary evidence; paper or README evidence is not required."
        )

    return {
        "question_type": question_type,
        "show_exact_values": show_exact_values,
        "must_cite_evidence": True,
        "same_language_as_query": True,
        "prefer_concise_answer": True,
        "rules": rules,
    }


def build_generation_config_for_retrieval_package(
    rag_config: dict[str, Any],
    question_type: str,
) -> dict[str, Any]:
    """
    Build generation config included in retrieval package.
    """
    generation_config = safe_get_section(rag_config, "generation")

    default_max_new_tokens = int(
        generation_config.get("default_max_new_tokens", generation_config.get("max_new_tokens", 900))
    )

    comparison_max_new_tokens = int(
        generation_config.get("comparison_max_new_tokens", max(default_max_new_tokens, 1100))
    )

    if question_type == "benchmark_comparison":
        recommended = comparison_max_new_tokens
    else:
        recommended = default_max_new_tokens

    return {
        "recommended_max_new_tokens": recommended,
        "default_max_new_tokens": default_max_new_tokens,
        "question_type": question_type,
    }


# ============================================================
# Evidence manifest / prompt construction
# ============================================================

def build_evidence_manifest(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Build compact evidence manifest for grounding.
    """
    manifest: list[dict[str, Any]] = []

    for item in results:
        manifest.append(
            {
                "evidence_id": item.get("evidence_id"),
                "rank": item.get("rank"),
                "benchmark_name": item.get("benchmark_name"),
                "content_category": item.get("content_category"),
                "chunk_type": item.get("chunk_type"),
                "doc_type": item.get("doc_type"),
                "source_title": item.get("source_title"),
                "source_url": item.get("source_url"),
                "local_path": item.get("local_path"),
                "page_number": item.get("page_number"),
                "score": item.get("score"),
                "reranker_score": item.get("reranker_score"),
                "hybrid_score": item.get("hybrid_score"),
            }
        )

    return manifest


def build_grounding_policy(results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Build grounding policy for citation validation.
    """
    available_evidence_ids = [
        str(item.get("evidence_id"))
        for item in results
        if item.get("evidence_id")
    ]

    return {
        "available_evidence_ids": available_evidence_ids,
        "citation_format": "[E1]",
        "must_use_available_evidence_only": True,
        "must_cite_factual_claims": True,
        "do_not_invent_evidence_ids": True,
    }


def build_evidence_highlights(results: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Build simple evidence highlights from top retrieved results.

    This keeps generation robust even when the older build_rag_prompt-specific
    highlight builder is not used.
    """
    highlights = []

    for item in results[:5]:
        text = str(item.get("text", "")).replace("\n", " ").strip()
        snippet = text[:500]

        highlights.append(
            {
                "evidence_id": item.get("evidence_id"),
                "content_category": item.get("content_category"),
                "doc_type": item.get("doc_type"),
                "source_title": item.get("source_title"),
                "snippet": snippet,
            }
        )

    return {
        "purpose": "Evidence highlights summarize top retrieved evidence for grounded answer generation.",
        "highlights": highlights,
        "highlight_groups": [],
    }


def build_prompt_markdown(retrieval_package: dict[str, Any]) -> str:
    """
    Build a human-readable prompt artifact for inspection.

    The current structured generator mainly uses retrieval JSON directly,
    but saving a prompt file is still useful for debugging and project demo.
    """
    lines: list[str] = []

    lines.append("# RAG Prompt")
    lines.append("")
    lines.append("## User Query")
    lines.append("")
    lines.append(str(retrieval_package.get("query", "")))
    lines.append("")
    lines.append("## Retrieval Metadata")
    lines.append("")
    lines.append(f"- retrieval_mode: `{retrieval_package.get('retrieval_mode')}`")
    lines.append(f"- first_stage_retrieval_mode: `{retrieval_package.get('first_stage_retrieval_mode')}`")
    lines.append(f"- dense_backend: `{retrieval_package.get('dense_backend')}`")
    lines.append(f"- reranker_model_name: `{retrieval_package.get('reranker_model_name')}`")
    lines.append(f"- detected_benchmarks: `{retrieval_package.get('detected_benchmarks')}`")
    lines.append(f"- raw_query_intents: `{retrieval_package.get('raw_query_intents')}`")
    lines.append(f"- preliminary_question_type: `{retrieval_package.get('preliminary_question_type')}`")
    lines.append("")
    lines.append("## Grounding Policy")
    lines.append("")
    lines.append("```json")
    lines.append(json.dumps(retrieval_package.get("grounding_policy", {}), ensure_ascii=False, indent=2))
    lines.append("```")
    lines.append("")
    lines.append("## Evidence")
    lines.append("")

    for item in retrieval_package.get("results", []):
        evidence_id = item.get("evidence_id")
        text = str(item.get("text", "")).strip()
        preview = text[:1200]

        lines.append(f"### [{evidence_id}] {item.get('source_title')}")
        lines.append("")
        lines.append(f"- benchmark_name: `{item.get('benchmark_name')}`")
        lines.append(f"- content_category: `{item.get('content_category')}`")
        lines.append(f"- chunk_type: `{item.get('chunk_type')}`")
        lines.append(f"- doc_type: `{item.get('doc_type')}`")
        lines.append(f"- page_number: `{item.get('page_number')}`")
        lines.append("")
        lines.append(preview)
        lines.append("")

    return "\n".join(lines).strip() + "\n"


# ============================================================
# Retrieval stage
# ============================================================

def run_retrieval_stage(
    query: str,
    rag_config: dict[str, Any],
    config_path: Optional[str],
    top_k: int,
    candidate_k: int,
    dense_candidates: int,
    bm25_candidates: int,
    rrf_k: int,
    dense_backend: Optional[str],
    milvus_filter_expr: str,
    auto_filter: bool,
    reranker_backend: Optional[str],
    reranker_model_name: Optional[str],
    reranker_batch_size: Optional[int],
    reranker_max_length: Optional[int],
    hybrid_score_weight: float,
    device: str,
    disable_project_rules: bool,
    disable_project_guardrails: bool,
) -> dict[str, Any]:
    """
    Run Milvus-backed hybrid retrieval and project-aware reranking.
    """
    retrieval_stage_started = time.perf_counter()
    config_path_obj = Path(config_path) if config_path else None

    resolved_dense_backend = resolve_dense_backend_for_log(
        config=rag_config,
        explicit_dense_backend=dense_backend,
    )

    _, profile_dict, candidate_results, path_info = retrieve_hybrid_candidates(
        query=query,
        config_path=config_path_obj,
        chunk_index_path=None,
        chunk_embeddings_path=None,
        embedding_config_path=None,
        embedding_model_name=None,
        device=device,
        candidate_k=candidate_k,
        dense_candidates=dense_candidates,
        bm25_candidates=bm25_candidates,
        rrf_k=rrf_k,
        disable_project_rules=disable_project_rules,
        explicit_dense_backend=resolved_dense_backend,
        milvus_filter_expr=milvus_filter_expr,
        auto_filter=auto_filter,
    )

    reranker_stage_started = time.perf_counter()
    reranker_load_started = time.perf_counter()
    reranker_provider = resolve_reranker_provider(
        rag_config,
        device=device,
        explicit_backend=reranker_backend,
        explicit_model_name=reranker_model_name,
        explicit_batch_size=reranker_batch_size,
        explicit_max_length=reranker_max_length,
    )
    reranker_model_load_ms = (time.perf_counter() - reranker_load_started) * 1000.0

    raw_query_intents = list(profile_dict.get("query_intents", []))
    target_benchmarks = list(profile_dict.get("target_benchmarks", []))

    reranker_inference_started = time.perf_counter()
    final_results, reranker_observability = rerank_candidate_results_with_provider(
        query=query,
        query_intents=raw_query_intents,
        candidate_results=candidate_results,
        reranker_provider=reranker_provider,
        top_k=top_k,
        hybrid_score_weight=hybrid_score_weight,
        disable_project_guardrails=disable_project_guardrails,
        target_benchmarks=target_benchmarks,
    )
    reranker_inference_ms = (time.perf_counter() - reranker_inference_started) * 1000.0
    reranker_ms = (time.perf_counter() - reranker_stage_started) * 1000.0

    # Free a local provider/model before generation; remote providers are tiny.
    resolved_reranker_backend = reranker_provider.backend_name
    resolved_reranker_model = reranker_provider.model_name
    del reranker_provider

    if device == "cuda":
        torch.cuda.empty_cache()

    question_type = infer_preliminary_question_type(query, raw_query_intents, target_benchmarks)
    global_bhi_comparison: dict[str, Any] | None = None
    if question_type == "global_bhi_query":
        final_results, global_bhi_comparison = load_and_rank_configured_bhi_cards(
            query=query,
            rag_config=rag_config,
            top_k=top_k,
        )
    final_results = add_evidence_ids_to_results(final_results)
    show_exact_values = should_show_exact_values(query, raw_query_intents)

    stage_timings = path_info.get("stage_timings", {})
    if not isinstance(stage_timings, dict):
        stage_timings = {}
    path_info["stage_timings"] = {
        **stage_timings,
        "reranker_model_load_ms": round(reranker_model_load_ms, 3),
        "reranker_inference_ms": round(reranker_inference_ms, 3),
        "reranker_ms": round(reranker_ms, 3),
        "retrieval_total_ms": round(
            (time.perf_counter() - retrieval_stage_started) * 1000.0, 3
        ),
    }

    retrieval_package = {
        "query": query,
        "expanded_query": profile_dict.get("expanded_query", query),
        "query_intents": build_query_intent_summary(raw_query_intents),
        "raw_query_intents": raw_query_intents,
        "target_benchmarks": target_benchmarks,
        "detected_benchmarks": target_benchmarks,
        "retrieval_mode": "project_aware_rerank",
        "first_stage_retrieval_mode": "project_aware_hybrid",
        "dense_backend": resolved_dense_backend,
        "milvus_filter_expr": milvus_filter_expr,
        "auto_filter": auto_filter,
        "top_k": top_k,
        "reranker_top_k": top_k,
        "top_k_mode": "manual",
        "candidate_k": candidate_k,
        "dense_candidates": dense_candidates,
        "bm25_candidates": bm25_candidates,
        "rrf_k": rrf_k,
        "reranker_backend": resolved_reranker_backend,
        "reranker_model_name": resolved_reranker_model,
        "hybrid_score_weight": hybrid_score_weight,
        "project_rules_enabled_in_hybrid": not disable_project_rules,
        "project_guardrails_enabled_after_rerank": not disable_project_guardrails,
        "device": device,
        **reranker_observability,
        "preliminary_question_type": question_type,
        "show_exact_values": show_exact_values,
        "metric_diagnosis": {
            "question_type": question_type,
            "diagnosis_type": question_type,
            "benchmark_name": target_benchmarks[0] if target_benchmarks else None,
        },
        "relevant_metric_glossary": build_metric_glossary(),
        "internal_bhi_signal": build_internal_bhi_signal(
            query=query,
            detected_benchmarks=target_benchmarks,
            raw_intents=raw_query_intents,
            question_type=question_type,
        ),
        "answer_focus_policy": build_answer_focus_policy(
            question_type=question_type,
            show_exact_values=show_exact_values,
        ),
        "generation_config": build_generation_config_for_retrieval_package(
            rag_config=rag_config,
            question_type=question_type,
        ),
        "results": final_results,
        "global_bhi_comparison": global_bhi_comparison,
        "evidence_manifest": build_evidence_manifest(final_results),
        "grounding_policy": build_grounding_policy(final_results),
        "evidence_highlights": build_evidence_highlights(final_results),
        **path_info,
    }

    return retrieval_package


# ============================================================
# Generation stage
# ============================================================

def run_generation_stage(
    retrieval_package: dict[str, Any],
    rag_config: dict[str, Any],
    model_name: Optional[str],
    generation_backend: Optional[str],
    max_new_tokens: Optional[int],
    repair_max_new_tokens: int,
    repair_attempts: int,
    disable_citation_repair: bool,
    device: str,
    prompt_path: Path,
    retrieval_path: Path,
    answer_path: Path,
    generation_log_path: Path,
    config_path: Optional[str],
) -> tuple[str, str, dict[str, Any]]:
    """
    Run structured grounded generation with citation validation.
    """
    resolved_model_name = resolve_model_name(
        cli_model_name=model_name,
        rag_config=rag_config,
    )

    resolved_max_new_tokens, max_new_tokens_source = resolve_max_new_tokens(
        cli_max_new_tokens=max_new_tokens,
        retrieval_package=retrieval_package,
        rag_config=rag_config,
        generation_backend=generation_backend,
    )

    provider = resolve_generation_provider(
        rag_config,
        device=device,
        explicit_backend=generation_backend,
        explicit_model_name=model_name,
    )

    generation_request_config = build_generation_request_config(
        rag_config,
        max_tokens=resolved_max_new_tokens,
        generation_backend=provider.backend_name,
    )
    repair_request_config = build_generation_request_config(
        rag_config,
        max_tokens=repair_max_new_tokens,
        generation_backend=provider.backend_name,
    )

    generation_result = generate_grounded_answer(
        retrieval_package=retrieval_package,
        provider=provider,
        generation_config=generation_request_config,
        repair_generation_config=repair_request_config,
        repair_max_new_tokens=repair_max_new_tokens,
        repair_attempts=repair_attempts,
        disable_citation_repair=disable_citation_repair,
    )

    metadata = {
        "model_name": provider.model_name,
        "generation_backend": provider.backend_name,
        "device": device,
        "prompt_path": str(prompt_path),
        "retrieval_path": str(retrieval_path),
        "answer_path": str(answer_path),
        "generation_log_path": str(generation_log_path),
        "max_new_tokens": resolved_max_new_tokens,
        "max_new_tokens_source": max_new_tokens_source,
        "repair_used": generation_result["repair_used"],
        "fallback_used": generation_result["fallback_used"],
        **generation_result["generation_observability"],
    }

    answer_markdown = build_answer_markdown(
        answer=generation_result["answer"],
        metadata=metadata,
        validation=generation_result["validation"],
        structured_validation=generation_result["structured_validation"],
    )

    generation_log = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "metadata": metadata,
        "query": retrieval_package.get("query"),
        "retrieval_mode": retrieval_package.get("retrieval_mode"),
        "first_stage_retrieval_mode": retrieval_package.get("first_stage_retrieval_mode"),
        "dense_backend": retrieval_package.get("dense_backend"),
        "reranker_model_name": retrieval_package.get("reranker_model_name"),
        "top_k": retrieval_package.get("top_k"),
        "candidate_k": retrieval_package.get("candidate_k"),
        "grounding_policy": retrieval_package.get("grounding_policy"),
        "evidence_manifest": retrieval_package.get("evidence_manifest"),
        "structured_answer": generation_result["structured_answer"],
        "structured_validation": generation_result["structured_validation"],
        "final_answer": generation_result["answer"],
        "final_validation": generation_result["validation"],
        "repair_used": generation_result["repair_used"],
        "fallback_used": generation_result["fallback_used"],
        "raw_generation_pass": generation_result["raw_generation_pass"],
        "post_repair_pass": generation_result["post_repair_pass"],
        "post_fallback_pass": generation_result["post_fallback_pass"],
        **generation_result["generation_observability"],
        "attempts": generation_result["attempts"],
        "retrieval_fingerprint": retrieval_package.get("retrieval_fingerprint"),
        "rag_config_path": config_path,
    }

    del provider

    if device == "cuda":
        torch.cuda.empty_cache()

    return generation_result["answer"], answer_markdown, generation_log


# ============================================================
# Saving
# ============================================================

def save_history_outputs(
    run_dir: Path,
    prompt: str,
    retrieval_package: dict[str, Any],
    answer_markdown: Optional[str],
    generation_log: Optional[dict[str, Any]],
) -> dict[str, str]:
    """
    Save timestamped run artifacts.
    """
    prompt_path = run_dir / "prompt.md"
    retrieval_path = run_dir / "retrieval.json"

    write_text(prompt, prompt_path)
    write_json(retrieval_package, retrieval_path)

    saved = {
        "history_prompt_path": str(prompt_path),
        "history_retrieval_path": str(retrieval_path),
    }

    if answer_markdown is not None:
        answer_path = run_dir / "answer.md"
        write_text(answer_markdown, answer_path)
        saved["history_answer_path"] = str(answer_path)

    if generation_log is not None:
        generation_path = run_dir / "generation.json"
        write_json(generation_log, generation_path)
        saved["history_generation_log_path"] = str(generation_path)

    return saved


# ============================================================
# Main pipeline function
# ============================================================

def run_rag_pipeline(
    query: str,
    config_path: Optional[str] = "config/rag_config.yaml",
    top_k: int = 8,
    candidate_k: int = 40,
    dense_candidates: int = 50,
    bm25_candidates: int = 50,
    rrf_k: int = 60,
    dense_backend: Optional[str] = None,
    milvus_filter_expr: str = "",
    auto_filter: bool = False,
    reranker_backend: Optional[str] = None,
    reranker_model_name: Optional[str] = None,
    reranker_batch_size: Optional[int] = None,
    reranker_max_length: Optional[int] = None,
    hybrid_score_weight: float = 0.05,
    model_name: Optional[str] = None,
    generation_backend: Optional[str] = None,
    frozen_retrieval_path: Optional[str] = None,
    max_new_tokens: Optional[int] = None,
    repair_max_new_tokens: int = DEFAULT_REPAIR_MAX_NEW_TOKENS,
    repair_attempts: int = 1,
    disable_citation_repair: bool = False,
    device: str = "auto",
    save_latest: Optional[bool] = None,
    save_history: Optional[bool] = None,
    no_history: bool = False,
    retrieval_only: bool = False,
    disable_project_rules: bool = False,
    disable_project_guardrails: bool = False,
) -> RagPipelineResult:
    """
    Run the full BHI Diagnostic RAG pipeline.

    This is the single shared function used by:
    1. src/rag/run_rag.py CLI
    2. future FastAPI endpoints

    Pipeline:
        Milvus-backed hybrid retrieval
        -> project-aware rerank
        -> retrieval package / prompt artifact
        -> structured grounded generation
        -> citation validation / repair / fallback
        -> save artifacts
        -> return structured result
    """
    pipeline_started = time.perf_counter()
    rag_config = load_rag_config(config_path)

    project_config = safe_get_section(rag_config, "project")
    paths_config = safe_get_section(rag_config, "paths")
    outputs_config = safe_get_section(rag_config, "outputs")

    resolved_device = get_device(device)

    prompt_path = resolve_project_path(
        paths_config.get("latest_prompt_path"),
        DEFAULT_PROMPT_PATH,
    )
    retrieval_path = resolve_project_path(
        paths_config.get("latest_retrieval_path"),
        DEFAULT_RETRIEVAL_PATH,
    )
    answer_path = resolve_project_path(
        paths_config.get("latest_answer_path"),
        DEFAULT_ANSWER_PATH,
    )
    generation_log_path = resolve_project_path(
        paths_config.get("latest_generation_log_path"),
        DEFAULT_GENERATION_LOG_PATH,
    )
    runs_dir = resolve_project_path(
        project_config.get("runs_dir"),
        DEFAULT_RUNS_DIR,
    )

    if save_latest is None:
        save_latest = bool(outputs_config.get("save_latest", True))

    if save_history is None:
        save_history = bool(outputs_config.get("save_history", True))

    if no_history:
        save_history = False

    if frozen_retrieval_path:
        retrieval_package = load_frozen_retrieval(
            frozen_retrieval_path, expected_query=query, expected_top_k=top_k
        )
        raw_query_intents = list(retrieval_package.get("query_intents", []))
        target_benchmarks = list(retrieval_package.get("target_benchmarks", []))
        question_type = infer_preliminary_question_type(query, raw_query_intents, target_benchmarks)
        show_exact_values = should_show_exact_values(query, raw_query_intents)
        frozen_results = add_evidence_ids_to_results(retrieval_package["results"])
        retrieval_package.update({
            "results": frozen_results,
            "raw_query_intents": raw_query_intents,
            "detected_benchmarks": target_benchmarks,
            "preliminary_question_type": question_type,
            "show_exact_values": show_exact_values,
            "metric_diagnosis": {
                "question_type": question_type,
                "diagnosis_type": question_type,
                "benchmark_name": target_benchmarks[0] if target_benchmarks else None,
            },
            "relevant_metric_glossary": build_metric_glossary(),
            "internal_bhi_signal": build_internal_bhi_signal(
                query, target_benchmarks, raw_query_intents, question_type
            ),
            "answer_focus_policy": build_answer_focus_policy(question_type, show_exact_values),
            "generation_config": build_generation_config_for_retrieval_package(rag_config, question_type),
            "evidence_manifest": build_evidence_manifest(frozen_results),
            "grounding_policy": build_grounding_policy(frozen_results),
            "evidence_highlights": build_evidence_highlights(frozen_results),
        })
    else:
        retrieval_package = run_retrieval_stage(
        query=query,
        rag_config=rag_config,
        config_path=config_path,
        top_k=top_k,
        candidate_k=candidate_k,
        dense_candidates=dense_candidates,
        bm25_candidates=bm25_candidates,
        rrf_k=rrf_k,
        dense_backend=dense_backend,
        milvus_filter_expr=milvus_filter_expr,
        auto_filter=auto_filter,
        reranker_backend=reranker_backend,
        reranker_model_name=reranker_model_name,
        reranker_batch_size=reranker_batch_size,
        reranker_max_length=reranker_max_length,
        hybrid_score_weight=hybrid_score_weight,
        device=resolved_device,
        disable_project_rules=disable_project_rules,
        disable_project_guardrails=disable_project_guardrails,
        )

    prompt = build_prompt_markdown(retrieval_package)

    if save_latest:
        write_text(prompt, prompt_path)
        write_json(retrieval_package, retrieval_path)

    answer = ""
    answer_markdown = ""
    generation_log: dict[str, Any] = {}

    if not retrieval_only:
        answer, answer_markdown, generation_log = run_generation_stage(
            retrieval_package=retrieval_package,
            rag_config=rag_config,
            model_name=model_name,
            generation_backend=generation_backend,
            max_new_tokens=max_new_tokens,
            repair_max_new_tokens=repair_max_new_tokens,
            repair_attempts=repair_attempts,
            disable_citation_repair=disable_citation_repair,
            device=resolved_device,
            prompt_path=prompt_path,
            retrieval_path=retrieval_path,
            answer_path=answer_path,
            generation_log_path=generation_log_path,
            config_path=str(rag_config.get("_metadata", {}).get("config_path", config_path)),
        )

        total_pipeline_ms = (time.perf_counter() - pipeline_started) * 1000.0
        stage_timings = normalize_pipeline_stage_timings(
            retrieval_package.get("stage_timings"),
            generation_log.get("stage_timings"),
            total_pipeline_ms=total_pipeline_ms,
        )
        retrieval_package["stage_timings"] = stage_timings
        generation_log["stage_timings"] = stage_timings
        metadata = generation_log.get("metadata")
        if isinstance(metadata, dict):
            metadata["stage_timings"] = stage_timings

        if save_latest:
            write_text(answer_markdown, answer_path)
            write_json(generation_log, generation_log_path)
    else:
        retrieval_package["stage_timings"] = normalize_pipeline_stage_timings(
            retrieval_package.get("stage_timings"),
            total_pipeline_ms=(time.perf_counter() - pipeline_started) * 1000.0,
        )

    paths = {
        "prompt_path": str(prompt_path),
        "retrieval_path": str(retrieval_path),
        "answer_path": str(answer_path),
        "generation_log_path": str(generation_log_path),
    }

    if save_history:
        run_dir = create_run_dir(query, runs_dir=runs_dir)
        history_paths = save_history_outputs(
            run_dir=run_dir,
            prompt=prompt,
            retrieval_package=retrieval_package,
            answer_markdown=answer_markdown if not retrieval_only else None,
            generation_log=generation_log if not retrieval_only else None,
        )
        paths["run_dir"] = str(run_dir)
        paths.update(history_paths)

    return RagPipelineResult(
        query=query,
        retrieval_package=retrieval_package,
        prompt=prompt,
        answer=answer,
        answer_markdown=answer_markdown,
        generation_log=generation_log,
        paths=paths,
    )

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch

from src.config_loader import load_rag_config
from src.retrieval.rerank_search import (
    retrieve_hybrid_candidates,
    load_reranker_model,
    rerank_candidate_results,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "rag_outputs"
PROMPT_OUTPUT_PATH = OUTPUT_DIR / "latest_prompt.md"
RETRIEVAL_OUTPUT_PATH = OUTPUT_DIR / "latest_retrieval.json"

DEFAULT_TOP_K_SINGLE = 8
DEFAULT_TOP_K_COMPARISON = 12
DEFAULT_TOP_K_GENERAL = 8
DEFAULT_CANDIDATE_K = 30
DEFAULT_DENSE_CANDIDATES = 50
DEFAULT_BM25_CANDIDATES = 50
DEFAULT_RRF_K = 60
DEFAULT_RERANKER_MODEL_NAME = "BAAI/bge-reranker-base"
DEFAULT_RERANKER_BATCH_SIZE = 8
DEFAULT_RERANKER_MAX_LENGTH = 512
DEFAULT_HYBRID_SCORE_WEIGHT = 0.05


DIMENSION_KEYS = ["S_Disc", "S_Sat", "S_Imp"]

DIMENSION_LABELS = {
    "S_Disc": "capability discrimination",
    "S_Sat": "anti-saturation",
    "S_Imp": "impact",
}


METRIC_GLOSSARY = {
    "BHI": {
        "full_name": "Benchmark Health Index",
        "meaning": (
            "The overall benchmark health score summarizing capability discrimination, "
            "anti-saturation, and impact."
        ),
    },
    "S_Disc": {
        "full_name": "Capability Discrimination Score",
        "meaning": (
            "A BHI sub-score measuring whether a benchmark can separate model capabilities."
        ),
    },
    "S_Sat": {
        "full_name": "Anti-Saturation Score",
        "meaning": (
            "A BHI sub-score measuring whether a benchmark remains challenging and avoids saturation."
        ),
    },
    "S_Imp": {
        "full_name": "Impact Score",
        "meaning": (
            "A BHI sub-score measuring the benchmark's adoption, coverage, or practical influence."
        ),
    },
    "EDR": {
        "full_name": "Effective Discrimination Rate",
        "meaning": (
            "A capability-discrimination sub-metric in the BHI framework. "
            "Do not expand EDR as anything else."
        ),
    },
    "Robust_CV": {
        "full_name": "Robust Coefficient of Variation",
        "meaning": (
            "A robust variation-based sub-metric used to reflect score dispersion across models."
        ),
    },
    "S_Static": {
        "full_name": "Static Anti-Saturation Component",
        "meaning": (
            "A component of anti-saturation that reflects the static saturation condition of a benchmark."
        ),
    },
    "S_Dynamic": {
        "full_name": "Dynamic Anti-Saturation Component",
        "meaning": (
            "A component of anti-saturation that reflects dynamic change or continued benchmark usefulness over time."
        ),
    },
}


METRIC_KEY_CANDIDATES = {
    "BHI": [
        "final_bhi_rankings.BHI",
        "BHI",
    ],
    "S_Disc": [
        "final_bhi_rankings.S_Disc",
        "capability_discrimination_final.S_Disc",
        "S_Disc",
    ],
    "S_Sat": [
        "final_bhi_rankings.S_Sat",
        "anti_saturation_results.S_Sat",
        "S_Sat",
    ],
    "S_Imp": [
        "final_bhi_rankings.S_Imp",
        "impact_results.S_Imp",
        "S_Imp",
    ],
    "EDR": [
        "capability_discrimination_final.EDR",
        "EDR",
    ],
    "Robust_CV": [
        "capability_discrimination_final.Robust_CV",
        "Robust_CV",
    ],
    "S_Static": [
        "anti_saturation_results.S_Static",
        "S_Static",
    ],
    "S_Dynamic": [
        "anti_saturation_results.S_Dynamic",
        "S_Dynamic",
    ],
}


HIGH_QUERY_KEYWORDS = {
    "high",
    "higher",
    "healthy",
    "healthier",
    "strong",
    "good",
    "得分高",
    "分高",
    "为什么高",
    "高分",
    "健康",
    "健康度高",
}

LOW_QUERY_KEYWORDS = {
    "low",
    "lower",
    "weak",
    "bad",
    "poor",
    "unhealthy",
    "得分低",
    "分低",
    "为什么低",
    "低分",
    "拉低",
    "拖累",
    "不健康",
}

COMPARISON_QUERY_KEYWORDS = {
    "than",
    "compare",
    "comparison",
    "versus",
    "vs",
    "higher than",
    "lower than",
    "healthier than",
    "worse than",
    "better than",
    "比",
    "相比",
    "对比",
    "更高",
    "更低",
    "高于",
    "低于",
}

EXPLICIT_SCORE_VALUE_KEYWORDS = {
    "exact score",
    "score value",
    "what is the score",
    "what are the scores",
    "specific score",
    "specific value",
    "具体分数",
    "具体得分",
    "分数是多少",
    "得分是多少",
    "数值",
    "是多少",
}


DIMENSION_HIGHLIGHT_KEYWORDS = {
    "S_Disc": [
        "discrimination",
        "distinguish",
        "separate",
        "separates",
        "model capabilities",
        "capabilities",
        "performance spread",
        "variation",
        "accuracy",
        "low accuracy",
        "frontier models",
        "calibration",
        "different models",
        "score dispersion",
        "gap between",
    ],
    "S_Sat": [
        "saturation",
        "saturated",
        "anti-saturation",
        "challenging",
        "challenge",
        "difficult",
        "difficulty",
        "hard",
        "low accuracy",
        "frontier models",
        "resistant",
        "lookup",
        "internet lookup",
        "database retrieval",
        "memorization",
        "contamination",
        "private test",
        "overfitting",
        "dynamic",
        "live",
        "updated",
        "expert review",
        "multi-stage review",
        "review process",
        "rejected if llms can answer",
        "world-class",
        "deep reasoning",
    ],
    "S_Imp": [
        "impact",
        "reference point",
        "common reference",
        "publicly release",
        "release",
        "adoption",
        "coverage",
        "used",
        "researchers",
        "scientists",
        "policymakers",
        "governance",
        "public",
        "benchmark influence",
        "leaderboard",
        "community",
        "ecosystem",
    ],
}


DIMENSION_CATEGORY_BOOSTS = {
    "S_Disc": {
        "results": 2.0,
        "evaluation_protocol": 1.5,
        "methodology": 1.0,
        "core_design": 0.5,
    },
    "S_Sat": {
        "methodology": 2.0,
        "evaluation_protocol": 1.5,
        "results": 1.5,
        "core_design": 1.0,
    },
    "S_Imp": {
        "core_design": 1.5,
        "methodology": 1.0,
        "results": 0.5,
        "general": 0.5,
    },
}


# ============================================================
# Basic IO helpers
# ============================================================

def write_text(text: str, path: str | Path) -> None:
    """
    Write text to a file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def write_json(record: dict[str, Any], path: str | Path) -> None:
    """
    Write a JSON object to a file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)


def contains_any_keyword(text: str, keywords: set[str]) -> bool:
    """
    Check whether text contains any keyword.
    """
    text_lower = text.lower()

    return any(keyword.lower() in text_lower for keyword in keywords)


def parse_float(value: Any) -> float | None:
    """
    Parse a value into float.
    """
    if value is None:
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def format_metric_value(value: float | None) -> str:
    """
    Format metric value.
    """
    if value is None:
        return "N/A"

    return f"{value:.4f}"


# ============================================================
# Config helpers
# ============================================================

def get_best_device(device_arg: str = "auto") -> str:
    """
    Resolve device setting.
    """
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    return device_arg


def get_config_path(
    rag_config: dict[str, Any],
    config_path: str | Path | None,
) -> str | None:
    """
    Resolve config path from CLI or rag_config metadata.
    """
    if config_path is not None:
        return str(config_path)

    metadata = rag_config.get("_metadata", {})

    if isinstance(metadata, dict) and metadata.get("config_path"):
        return str(metadata["config_path"])

    return None


def get_nested_config(
    rag_config: dict[str, Any],
    section: str,
    key: str,
    default: Any,
) -> Any:
    """
    Read optional nested config values safely.
    """
    section_config = rag_config.get(section, {})

    if not isinstance(section_config, dict):
        return default

    return section_config.get(key, default)


# ============================================================
# Retrieval result normalization
# ============================================================

def safe_metadata(result: dict[str, Any]) -> dict[str, Any]:
    """
    Safely read metadata from a retrieval result.
    """
    metadata = result.get("metadata", {})

    if isinstance(metadata, dict):
        return metadata

    return {}


def get_result_value(
    result: dict[str, Any],
    key: str,
    default: Any = None,
) -> Any:
    """
    Read a field from top-level result first, then metadata.
    """
    if key in result:
        return result[key]

    metadata = safe_metadata(result)

    if key in metadata:
        return metadata[key]

    return default


def normalize_retrieval_result(
    result: dict[str, Any],
    rank: int,
) -> dict[str, Any]:
    """
    Normalize reranker / hybrid retrieval result into a prompt-friendly schema.
    """
    metadata = safe_metadata(result)
    evidence_id = f"E{rank}"

    normalized = {
        "rank": rank,
        "evidence_id": evidence_id,
        "retrieval_mode": get_result_value(result, "retrieval_mode", "project_aware_rerank"),
        "score": parse_float(result.get("score")) or 0.0,
        "hybrid_score": parse_float(result.get("hybrid_score")),
        "reranker_score": parse_float(result.get("reranker_score")),
        "project_rule_score": parse_float(result.get("project_rule_score")),
        "benchmark_name": get_result_value(result, "benchmark_name", "N/A"),
        "chunk_type": get_result_value(result, "chunk_type", "document_chunk"),
        "content_category": get_result_value(result, "content_category", "general"),
        "doc_type": get_result_value(result, "doc_type", "unknown"),
        "source_title": get_result_value(result, "source_title", "N/A"),
        "source_url": get_result_value(result, "source_url", None),
        "page_number": get_result_value(result, "page_number", None),
        "section_title": get_result_value(result, "section_title", None),
        "text": result.get("text", ""),
        "metadata": metadata,
        "rerank_rule_reasons": result.get("rerank_rule_reasons", []),
        "boost_reasons": result.get("boost_reasons", []),
    }

    return normalized


def normalize_retrieval_results(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Normalize all retrieval results and assign evidence ids E1, E2, ...
    """
    normalized_results = []

    for index, result in enumerate(results, start=1):
        normalized_results.append(
            normalize_retrieval_result(
                result=result,
                rank=index,
            )
        )

    return normalized_results


def build_evidence_manifest(
    results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Build a compact evidence manifest for JSON output and prompt display.
    """
    manifest = []

    for result in results:
        manifest.append(
            {
                "evidence_id": result["evidence_id"],
                "rank": result["rank"],
                "benchmark_name": result["benchmark_name"],
                "content_category": result["content_category"],
                "chunk_type": result["chunk_type"],
                "doc_type": result["doc_type"],
                "source_title": result["source_title"],
                "page_number": result["page_number"],
                "score": result["score"],
                "reranker_score": result.get("reranker_score"),
                "project_rule_score": result.get("project_rule_score"),
            }
        )

    return manifest


def build_grounding_policy(
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build citation grounding policy for the generation prompt.
    """
    evidence_ids = [result["evidence_id"] for result in results]

    return {
        "purpose": "Ensure final answers are grounded in retrieved evidence.",
        "available_evidence_ids": evidence_ids,
        "citation_format": "Use square-bracket evidence ids, for example [E1] or [E1][E3].",
        "required_rules": [
            "Every important factual claim must cite at least one evidence id.",
            "Only cite evidence ids listed in available_evidence_ids.",
            "Do not cite an evidence id if the cited evidence does not support the sentence.",
            "For BHI metric values, cite the BHI structured card evidence.",
            "For benchmark design, methodology, results, citation, or dataset usage claims, cite paper or README evidence.",
            "If retrieved evidence is insufficient, explicitly say what is missing instead of inventing facts.",
        ],
        "invalid_citation_examples": [
            "[E9] when only E1-E8 are available",
            "A claim about paper methodology citing only the BHI card",
            "A metric value with no evidence citation",
        ],
    }


# ============================================================
# Metric parsing and deterministic diagnosis
# ============================================================

def pick_metric(metrics: dict[str, Any], canonical_key: str) -> float | None:
    """
    Pick one canonical metric from raw BHI metrics.
    """
    candidates = METRIC_KEY_CANDIDATES.get(canonical_key, [canonical_key])

    for key in candidates:
        if key in metrics:
            value = parse_float(metrics[key])

            if value is not None:
                return value

    return None


def parse_metric_lines_from_text(text: str) -> dict[str, str]:
    """
    Parse metric lines from a BHI card text.
    """
    metrics = {}

    for line in text.splitlines():
        line = line.strip()

        if not line.startswith("- "):
            continue

        payload = line[2:]

        if ":" not in payload:
            continue

        key, value = payload.split(":", 1)
        metrics[key.strip()] = value.strip()

    return metrics


def extract_canonical_metrics(result: dict[str, Any]) -> dict[str, float | None]:
    """
    Extract canonical BHI metrics from one benchmark card result.
    """
    metadata = result.get("metadata", {})
    raw_metrics = metadata.get("metrics", {})

    if not raw_metrics:
        raw_metrics = parse_metric_lines_from_text(result.get("text", ""))

    canonical_metrics = {}

    for key in [
        "BHI",
        "S_Disc",
        "S_Sat",
        "S_Imp",
        "EDR",
        "Robust_CV",
        "S_Static",
        "S_Dynamic",
    ]:
        canonical_metrics[key] = pick_metric(raw_metrics, key)

    return canonical_metrics


def extract_bhi_metrics_by_benchmark(
    results: list[dict[str, Any]],
) -> dict[str, dict[str, float | None]]:
    """
    Extract BHI metrics from benchmark card chunks.
    """
    metrics_by_benchmark = {}

    for result in results:
        is_card = (
            result.get("chunk_type") == "benchmark_card"
            or result.get("doc_type") == "bhi_structured_card"
            or result.get("content_category") in {"bhi_metrics", "benchmark_card"}
        )

        if not is_card:
            continue

        benchmark_name = result.get("benchmark_name")

        if not benchmark_name or benchmark_name == "N/A":
            continue

        metrics_by_benchmark[benchmark_name] = extract_canonical_metrics(result)

    return metrics_by_benchmark


def sort_dimensions_by_value(
    metrics: dict[str, float | None],
    reverse: bool = True,
) -> list[tuple[str, float]]:
    """
    Sort core BHI dimensions by value.
    """
    items = []

    for key in DIMENSION_KEYS:
        value = metrics.get(key)

        if value is not None:
            items.append((key, value))

    return sorted(items, key=lambda item: item[1], reverse=reverse)


def build_driver_record(metric_key: str, value: float, role: str) -> dict[str, Any]:
    """
    Build one metric driver or weakness record.
    """
    return {
        "metric": metric_key,
        "label": DIMENSION_LABELS.get(metric_key, metric_key),
        "value": round(value, 4),
        "role": role,
    }


def diagnose_single_high(
    benchmark_name: str,
    metrics: dict[str, float | None],
) -> dict[str, Any]:
    """
    Diagnose why one benchmark has a high score.
    """
    sorted_dims = sort_dimensions_by_value(metrics, reverse=True)
    bhi = metrics.get("BHI")

    if not sorted_dims:
        return {
            "question_type": "single_benchmark_high_score",
            "benchmark_name": benchmark_name,
            "BHI": format_metric_value(bhi),
            "diagnosis_type": "insufficient_metric_data",
            "main_message": "The BHI card does not provide enough sub-metric values to identify the main high-score drivers.",
            "key_drivers": [],
        }

    values = [value for _, value in sorted_dims]
    max_value = max(values)
    min_value = min(values)
    spread = max_value - min_value

    top_metric, top_value = sorted_dims[0]
    second_metric, second_value = sorted_dims[1] if len(sorted_dims) >= 2 else (None, None)
    third_metric, third_value = sorted_dims[2] if len(sorted_dims) >= 3 else (None, None)

    strong_dims = [(key, value) for key, value in sorted_dims if value >= 0.60]
    mid_to_high_dims = [(key, value) for key, value in sorted_dims if value >= 0.45]

    if len(sorted_dims) >= 3 and len(mid_to_high_dims) == 3 and spread <= 0.22:
        diagnosis_type = "balanced_three_dimension_high_score"
        main_message = (
            f"{benchmark_name}'s BHI pattern is balanced across multiple dimensions, "
            "rather than driven by one isolated metric."
        )
        key_drivers = [
            build_driver_record(key, value, "balanced_supporting_driver")
            for key, value in sorted_dims
        ]

    elif (
        second_value is not None
        and top_value >= 0.60
        and top_value - second_value >= 0.18
    ):
        diagnosis_type = "single_strong_metric_high_score"
        main_message = (
            f"{benchmark_name}'s BHI pattern is mainly driven by one strong dimension: "
            f"{DIMENSION_LABELS.get(top_metric, top_metric)}."
        )
        key_drivers = [
            build_driver_record(top_metric, top_value, "primary_high_score_driver")
        ]

    elif (
        third_value is not None
        and top_value >= 0.55
        and second_value is not None
        and second_value >= 0.55
        and second_value - third_value >= 0.12
    ):
        diagnosis_type = "dual_strong_metric_high_score"
        main_message = (
            f"{benchmark_name}'s BHI pattern is mainly supported by two dimensions: "
            f"{DIMENSION_LABELS.get(top_metric, top_metric)} and {DIMENSION_LABELS.get(second_metric, second_metric)}."
        )
        key_drivers = [
            build_driver_record(top_metric, top_value, "primary_high_score_driver"),
            build_driver_record(second_metric, second_value, "secondary_high_score_driver"),
        ]

    elif len(strong_dims) >= 2:
        diagnosis_type = "multi_metric_high_score"
        main_message = (
            f"{benchmark_name}'s BHI pattern is supported by multiple strong sub-metrics."
        )
        key_drivers = [
            build_driver_record(key, value, "strong_supporting_driver")
            for key, value in strong_dims
        ]

    else:
        diagnosis_type = "moderate_combined_high_score"
        main_message = (
            f"{benchmark_name}'s BHI pattern is supported by several moderate dimensions."
        )
        key_drivers = [
            build_driver_record(key, value, "available_supporting_driver")
            for key, value in sorted_dims[:2]
        ]

    return {
        "question_type": "single_benchmark_high_score",
        "benchmark_name": benchmark_name,
        "BHI": format_metric_value(bhi),
        "diagnosis_type": diagnosis_type,
        "main_message": main_message,
        "key_drivers": key_drivers,
        "metric_usage_policy": (
            "Use these metrics only as diagnostic signals. Do not make the final answer a list of metric values."
        ),
    }


def diagnose_single_low(
    benchmark_name: str,
    metrics: dict[str, float | None],
) -> dict[str, Any]:
    """
    Diagnose why one benchmark has a low score.
    """
    sorted_dims = sort_dimensions_by_value(metrics, reverse=False)
    bhi = metrics.get("BHI")

    if not sorted_dims:
        return {
            "question_type": "single_benchmark_low_score",
            "benchmark_name": benchmark_name,
            "BHI": format_metric_value(bhi),
            "diagnosis_type": "insufficient_metric_data",
            "main_message": "The BHI card does not provide enough sub-metric values to identify the main low-score weaknesses.",
            "key_weaknesses": [],
        }

    values = [value for _, value in sorted_dims]
    max_value = max(values)
    min_value = min(values)
    spread = max_value - min_value

    weakest_metric, weakest_value = sorted_dims[0]
    second_metric, second_value = sorted_dims[1] if len(sorted_dims) >= 2 else (None, None)
    third_metric, third_value = sorted_dims[2] if len(sorted_dims) >= 3 else (None, None)

    weak_dims = [(key, value) for key, value in sorted_dims if value <= 0.40]

    if len(sorted_dims) >= 3 and len(weak_dims) == 3 and spread <= 0.22:
        diagnosis_type = "broad_three_dimension_low_score"
        main_message = (
            f"{benchmark_name}'s low BHI pattern appears broad-based across multiple dimensions."
        )
        key_weaknesses = [
            build_driver_record(key, value, "broad_low_score_weakness")
            for key, value in sorted_dims
        ]

    elif (
        second_value is not None
        and weakest_value <= 0.35
        and second_value - weakest_value >= 0.15
    ):
        diagnosis_type = "single_weak_metric_low_score"
        main_message = (
            f"{benchmark_name}'s low BHI pattern appears mainly dragged down by "
            f"{DIMENSION_LABELS.get(weakest_metric, weakest_metric)}."
        )
        key_weaknesses = [
            build_driver_record(weakest_metric, weakest_value, "primary_low_score_weakness")
        ]

    elif (
        third_value is not None
        and weakest_value <= 0.40
        and second_value is not None
        and second_value <= 0.40
        and third_value - second_value >= 0.12
    ):
        diagnosis_type = "dual_weak_metric_low_score"
        main_message = (
            f"{benchmark_name}'s low BHI pattern appears mainly caused by two weak dimensions: "
            f"{DIMENSION_LABELS.get(weakest_metric, weakest_metric)} and {DIMENSION_LABELS.get(second_metric, second_metric)}."
        )
        key_weaknesses = [
            build_driver_record(weakest_metric, weakest_value, "primary_low_score_weakness"),
            build_driver_record(second_metric, second_value, "secondary_low_score_weakness"),
        ]

    elif len(weak_dims) >= 2:
        diagnosis_type = "multi_metric_low_score"
        main_message = (
            f"{benchmark_name}'s low BHI pattern appears caused by multiple weak sub-metrics."
        )
        key_weaknesses = [
            build_driver_record(key, value, "weak_supporting_dimension")
            for key, value in weak_dims
        ]

    else:
        diagnosis_type = "moderate_combined_low_score"
        main_message = (
            f"{benchmark_name}'s BHI pattern appears limited by several moderate weaknesses."
        )
        key_weaknesses = [
            build_driver_record(key, value, "available_weakness")
            for key, value in sorted_dims[:2]
        ]

    return {
        "question_type": "single_benchmark_low_score",
        "benchmark_name": benchmark_name,
        "BHI": format_metric_value(bhi),
        "diagnosis_type": diagnosis_type,
        "main_message": main_message,
        "key_weaknesses": key_weaknesses,
        "metric_usage_policy": (
            "Use these metrics only as diagnostic signals. Do not make the final answer a list of metric values."
        ),
    }


def diagnose_benchmark_comparison(
    benchmark_a: str,
    benchmark_b: str,
    metrics_a: dict[str, float | None],
    metrics_b: dict[str, float | None],
) -> dict[str, Any]:
    """
    Diagnose why benchmark A is higher or lower than benchmark B.
    """
    comparisons = []

    for key in DIMENSION_KEYS:
        value_a = metrics_a.get(key)
        value_b = metrics_b.get(key)

        if value_a is None or value_b is None:
            continue

        diff = value_a - value_b

        comparisons.append(
            {
                "metric": key,
                "label": DIMENSION_LABELS.get(key, key),
                "a_value": round(value_a, 4),
                "b_value": round(value_b, 4),
                "difference_a_minus_b": round(diff, 4),
            }
        )

    if not comparisons:
        return {
            "question_type": "benchmark_comparison",
            "benchmark_a": benchmark_a,
            "benchmark_b": benchmark_b,
            "diagnosis_type": "insufficient_metric_data",
            "main_message": "The retrieved BHI cards do not provide enough comparable sub-metric values.",
            "comparisons": [],
        }

    positive = [item for item in comparisons if item["difference_a_minus_b"] > 0]
    negative = [item for item in comparisons if item["difference_a_minus_b"] < 0]
    strong_positive = [item for item in comparisons if item["difference_a_minus_b"] >= 0.10]

    sorted_by_gap = sorted(
        comparisons,
        key=lambda item: abs(item["difference_a_minus_b"]),
        reverse=True,
    )

    if len(positive) == len(comparisons):
        diagnosis_type = "a_higher_across_all_dimensions"
        main_message = (
            f"{benchmark_a} has a stronger BHI pattern than {benchmark_b} across all available core dimensions."
        )
        key_comparison_drivers = sorted_by_gap

    elif len(positive) == 2:
        diagnosis_type = "a_higher_on_two_dimensions"
        main_message = (
            f"{benchmark_a} is stronger than {benchmark_b} on two of the three core BHI dimensions."
        )
        key_comparison_drivers = sorted(
            positive,
            key=lambda item: item["difference_a_minus_b"],
            reverse=True,
        )

    elif len(strong_positive) == 1 and all(abs(item["difference_a_minus_b"]) <= 0.06 for item in negative):
        diagnosis_type = "a_higher_due_to_one_dominant_dimension"
        main_message = (
            f"{benchmark_a} appears stronger mainly because one dimension is much stronger, "
            "while the other dimensions are not meaningfully worse."
        )
        key_comparison_drivers = strong_positive

    elif len(negative) == len(comparisons):
        diagnosis_type = "a_lower_across_all_dimensions"
        main_message = (
            f"{benchmark_a} appears weaker than {benchmark_b} across all available core BHI dimensions."
        )
        key_comparison_drivers = sorted_by_gap

    else:
        diagnosis_type = "mixed_comparison"
        main_message = (
            f"The comparison between {benchmark_a} and {benchmark_b} is mixed."
        )
        key_comparison_drivers = sorted_by_gap

    return {
        "question_type": "benchmark_comparison",
        "benchmark_a": benchmark_a,
        "benchmark_b": benchmark_b,
        "BHI_a": format_metric_value(metrics_a.get("BHI")),
        "BHI_b": format_metric_value(metrics_b.get("BHI")),
        "diagnosis_type": diagnosis_type,
        "main_message": main_message,
        "key_comparison_drivers": key_comparison_drivers,
        "all_dimension_comparisons": comparisons,
        "metric_usage_policy": (
            "Use BHI card values only to understand the comparison direction. "
            "The final explanation should mainly use paper and README evidence."
        ),
    }


def normalize_query_intents(
    query: str,
    query_intents: list[str],
) -> dict[str, bool]:
    """
    Convert rerank_search intent list into the older prompt-builder intent dictionary.
    """
    intent_set = {str(intent).lower() for intent in query_intents}
    query_lower = query.lower()

    bhi_intent = (
        any("bhi" in intent for intent in intent_set)
        or "bhi" in query_lower
        or "s_disc" in query_lower
        or "s_sat" in query_lower
        or "s_imp" in query_lower
    )

    return {
        "bhi_intent": bhi_intent,
        "methodology_intent": any(intent in intent_set for intent in {"methodology", "core_design", "evaluation_protocol"}),
        "results_intent": any(intent in intent_set for intent in {"results", "evaluation_results"}),
        "authors_intent": any(intent in intent_set for intent in {"authors", "authors_affiliations"}),
        "citation_intent": "citation" in intent_set,
        "dataset_usage_intent": any(intent in intent_set for intent in {"dataset", "dataset_usage"}),
        "raw_intents": sorted(intent_set),
    }


def detect_metric_question_type(
    query: str,
    detected_benchmarks: list[str],
    query_intents: dict[str, bool],
) -> str:
    """
    Detect metric diagnosis question type.
    """
    is_comparison = (
        len(detected_benchmarks) >= 2
        and (
            contains_any_keyword(query, COMPARISON_QUERY_KEYWORDS)
            or query_intents.get("bhi_intent", False)
        )
    )

    if is_comparison:
        return "benchmark_comparison"

    if contains_any_keyword(query, LOW_QUERY_KEYWORDS):
        return "single_benchmark_low_score"

    if contains_any_keyword(query, HIGH_QUERY_KEYWORDS) or query_intents.get("bhi_intent", False):
        return "single_benchmark_high_score"

    return "general_evidence_question"


def resolve_top_k(
    requested_top_k: str,
    question_type: str,
    retrieval_config: dict[str, Any] | None = None,
) -> tuple[int, str]:
    """
    Resolve top-k from CLI argument and question type.
    """
    if requested_top_k != "auto":
        try:
            top_k = int(requested_top_k)
            return top_k, "manual"
        except ValueError as exc:
            raise ValueError("--top-k must be an integer or 'auto'.") from exc

    retrieval_config = retrieval_config or {}

    if question_type == "benchmark_comparison":
        return (
            int(retrieval_config.get("default_top_k_comparison", DEFAULT_TOP_K_COMPARISON)),
            "auto_comparison",
        )

    if question_type in {"single_benchmark_high_score", "single_benchmark_low_score"}:
        return (
            int(retrieval_config.get("default_top_k_single", DEFAULT_TOP_K_SINGLE)),
            "auto_single_metric_diagnosis",
        )

    return (
        int(retrieval_config.get("default_top_k_general", DEFAULT_TOP_K_GENERAL)),
        "auto_general",
    )


def build_generation_config(
    metric_diagnosis: dict[str, Any],
    generation_settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Build recommended generation settings.
    """
    question_type = metric_diagnosis.get("question_type")
    diagnosis_type = metric_diagnosis.get("diagnosis_type")
    generation_settings = generation_settings or {}

    if question_type == "benchmark_comparison":
        recommended_max_new_tokens = int(
            generation_settings.get("comparison_max_new_tokens", 1200)
        )
    elif diagnosis_type in {
        "balanced_three_dimension_high_score",
        "broad_three_dimension_low_score",
        "multi_metric_high_score",
        "multi_metric_low_score",
    }:
        recommended_max_new_tokens = int(
            generation_settings.get("multi_metric_max_new_tokens", 1100)
        )
    else:
        recommended_max_new_tokens = int(
            generation_settings.get("single_metric_max_new_tokens", 900)
        )

    return {
        "recommended_max_new_tokens": recommended_max_new_tokens,
        "recommended_style": "grounded_paper_evidence_first_diagnostic_answer",
        "notes": [
            "The final answer should prioritize concrete paper/README evidence.",
            "Metric values should be used only as diagnostic signals unless the user explicitly asks for exact values.",
            "Every important factual claim should cite evidence ids such as [E1].",
        ],
    }


def build_metric_diagnosis(
    query: str,
    detected_benchmarks: list[str],
    query_intents: dict[str, bool],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build deterministic metric diagnosis.
    """
    metrics_by_benchmark = extract_bhi_metrics_by_benchmark(results)

    question_type = detect_metric_question_type(
        query=query,
        detected_benchmarks=detected_benchmarks,
        query_intents=query_intents,
    )

    if question_type == "benchmark_comparison" and len(detected_benchmarks) >= 2:
        benchmark_a = detected_benchmarks[0]
        benchmark_b = detected_benchmarks[1]

        metrics_a = metrics_by_benchmark.get(benchmark_a)
        metrics_b = metrics_by_benchmark.get(benchmark_b)

        if metrics_a and metrics_b:
            return diagnose_benchmark_comparison(
                benchmark_a=benchmark_a,
                benchmark_b=benchmark_b,
                metrics_a=metrics_a,
                metrics_b=metrics_b,
            )

    if question_type == "single_benchmark_high_score" and detected_benchmarks:
        benchmark_name = detected_benchmarks[0]
        metrics = metrics_by_benchmark.get(benchmark_name)

        if metrics:
            return diagnose_single_high(
                benchmark_name=benchmark_name,
                metrics=metrics,
            )

    if question_type == "single_benchmark_low_score" and detected_benchmarks:
        benchmark_name = detected_benchmarks[0]
        metrics = metrics_by_benchmark.get(benchmark_name)

        if metrics:
            return diagnose_single_low(
                benchmark_name=benchmark_name,
                metrics=metrics,
            )

    return {
        "question_type": question_type,
        "diagnosis_type": "no_metric_diagnosis",
        "main_message": "No deterministic metric diagnosis was produced. Answer directly from retrieved evidence.",
    }


def should_show_exact_metric_values(query: str) -> bool:
    """
    Decide whether exact metric values should be shown in the generation prompt.
    """
    return contains_any_keyword(query, EXPLICIT_SCORE_VALUE_KEYWORDS)


def get_relevant_metric_keys(metric_diagnosis: dict[str, Any]) -> list[str]:
    """
    Get metric keys relevant to this query.
    """
    keys = ["BHI"]

    candidate_lists = [
        metric_diagnosis.get("key_drivers", []),
        metric_diagnosis.get("key_weaknesses", []),
        metric_diagnosis.get("key_comparison_drivers", []),
    ]

    for candidate_list in candidate_lists:
        for item in candidate_list:
            metric = item.get("metric")

            if metric and metric not in keys:
                keys.append(metric)

    for metric in list(keys):
        if metric == "S_Disc":
            for sub_metric in ["EDR", "Robust_CV"]:
                if sub_metric not in keys:
                    keys.append(sub_metric)

        if metric == "S_Sat":
            for sub_metric in ["S_Static", "S_Dynamic"]:
                if sub_metric not in keys:
                    keys.append(sub_metric)

    return keys


def build_relevant_metric_glossary(metric_diagnosis: dict[str, Any]) -> dict[str, dict[str, str]]:
    """
    Build a small glossary containing only relevant metrics.
    """
    relevant_keys = get_relevant_metric_keys(metric_diagnosis)

    return {
        key: METRIC_GLOSSARY[key]
        for key in relevant_keys
        if key in METRIC_GLOSSARY
    }


def summarize_metric_pattern(metric_diagnosis: dict[str, Any]) -> list[str]:
    """
    Summarize metric pattern without exposing exact metric values.
    """
    summary = []

    for field in ["key_drivers", "key_weaknesses", "key_comparison_drivers"]:
        for item in metric_diagnosis.get(field, []):
            metric = item.get("metric")
            label = item.get("label")

            if metric and label:
                summary.append(f"{metric}: {label}")

    return summary


def build_internal_bhi_signal(
    metric_diagnosis: dict[str, Any],
    show_exact_values: bool,
) -> dict[str, Any]:
    """
    Build a compact BHI signal for prompt use.
    """
    signal = {
        "purpose": (
            "This is an internal diagnostic signal derived from the BHI card. "
            "Use it to understand the direction of the answer, not as the main explanation."
        ),
        "question_type": metric_diagnosis.get("question_type"),
        "diagnosis_type": metric_diagnosis.get("diagnosis_type"),
        "main_message": metric_diagnosis.get("main_message"),
        "metric_usage_rule": (
            "Do not recite exact BHI or sub-metric values unless the user explicitly asks for exact scores. "
            "Use paper/README evidence as the main explanation."
        ),
    }

    if show_exact_values:
        signal["exact_metric_values"] = {
            key: value
            for key, value in metric_diagnosis.items()
            if key in {"BHI", "BHI_a", "BHI_b", "key_drivers", "key_weaknesses", "key_comparison_drivers"}
        }
    else:
        signal["qualitative_metric_pattern"] = summarize_metric_pattern(metric_diagnosis)

    return signal


# ============================================================
# Evidence highlight extraction
# ============================================================

def normalize_snippet_text(text: str) -> str:
    """
    Normalize snippet text.
    """
    text = text.replace("-\n", "")
    text = re.sub(r"\s+", " ", text)
    text = text.strip()

    return text


def split_text_into_snippets(text: str, max_chars: int = 420) -> list[str]:
    """
    Split text into candidate snippets.
    """
    text = normalize_snippet_text(text)

    if not text:
        return []

    raw_parts = re.split(r"(?<=[.!?。！？])\s+", text)

    snippets = []

    for part in raw_parts:
        part = part.strip()

        if not part:
            continue

        if len(part) <= max_chars:
            snippets.append(part)
            continue

        start = 0

        while start < len(part):
            chunk = part[start:start + max_chars].strip()

            if chunk:
                snippets.append(chunk)

            start += max_chars

    return snippets


def keyword_match_score(text: str, keywords: list[str]) -> float:
    """
    Score text by keyword matches.
    """
    text_lower = text.lower()
    score = 0.0

    for keyword in keywords:
        keyword_lower = keyword.lower()

        if keyword_lower in text_lower:
            if " " in keyword_lower or "-" in keyword_lower:
                score += 2.0
            else:
                score += 1.0

    return score


def score_snippet_for_dimension(
    snippet: str,
    dimension: str,
    result: dict[str, Any],
) -> float:
    """
    Score a snippet as evidence for one dimension.
    """
    keywords = DIMENSION_HIGHLIGHT_KEYWORDS.get(dimension, [])
    score = keyword_match_score(snippet, keywords)

    content_category = result.get("content_category", "general")
    score += DIMENSION_CATEGORY_BOOSTS.get(dimension, {}).get(content_category, 0.0)

    if result.get("doc_type") in {"paper", "github_readme"}:
        score += 0.2

    return score


def extract_highlights_for_dimension(
    dimension: str,
    results: list[dict[str, Any]],
    max_highlights: int = 3,
) -> list[dict[str, Any]]:
    """
    Extract concrete evidence highlights for one dimension.
    """
    candidates = []

    for result in results:
        if result.get("chunk_type") == "benchmark_card":
            continue

        content_category = result.get("content_category")

        if content_category in {
            "authors_affiliations",
            "citation",
            "references",
            "noise_artifact",
            "dataset_usage",
        }:
            continue

        snippets = split_text_into_snippets(result.get("text", ""))

        for snippet in snippets:
            if len(snippet) < 80:
                continue

            score = score_snippet_for_dimension(
                snippet=snippet,
                dimension=dimension,
                result=result,
            )

            if score <= 0:
                continue

            candidates.append(
                {
                    "score": score,
                    "evidence_id": result["evidence_id"],
                    "citation": f"[{result['evidence_id']}]",
                    "benchmark_name": result.get("benchmark_name"),
                    "content_category": content_category,
                    "source_title": result.get("source_title"),
                    "page_number": result.get("page_number"),
                    "snippet": snippet,
                }
            )

    candidates = sorted(
        candidates,
        key=lambda item: (-item["score"], item["evidence_id"], item["snippet"]),
    )

    selected = []
    seen_snippets = set()

    for candidate in candidates:
        normalized = candidate["snippet"].lower()[:160]

        if normalized in seen_snippets:
            continue

        seen_snippets.add(normalized)

        candidate_without_score = {
            key: value
            for key, value in candidate.items()
            if key != "score"
        }

        selected.append(candidate_without_score)

        if len(selected) >= max_highlights:
            break

    return selected


def get_driver_metrics(metric_diagnosis: dict[str, Any]) -> list[str]:
    """
    Get metric dimensions needing evidence highlights.
    """
    driver_metrics = []

    for field in ["key_drivers", "key_weaknesses", "key_comparison_drivers"]:
        for item in metric_diagnosis.get(field, []):
            metric = item.get("metric")

            if metric in DIMENSION_KEYS and metric not in driver_metrics:
                driver_metrics.append(metric)

    return driver_metrics


def build_evidence_highlights(
    metric_diagnosis: dict[str, Any],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Build evidence highlights connected to selected metric drivers.
    """
    driver_metrics = get_driver_metrics(metric_diagnosis)

    highlight_groups = []

    for metric in driver_metrics:
        highlights = extract_highlights_for_dimension(
            dimension=metric,
            results=results,
            max_highlights=3,
        )

        highlight_groups.append(
            {
                "metric": metric,
                "label": DIMENSION_LABELS.get(metric, metric),
                "highlights": highlights,
                "note": (
                    "Use these snippets only if they directly support the explanation. "
                    "If no highlight is available, do not invent a concrete reason."
                ),
            }
        )

    return {
        "purpose": (
            "Evidence highlights connect BHI diagnostic signals to concrete paper/README evidence. "
            "They should be the main source for explaining WHY the benchmark is strong or weak."
        ),
        "citation_rule": "When using a highlight, cite its evidence id, for example [E2].",
        "highlight_groups": highlight_groups,
    }


def build_answer_focus_policy(
    metric_diagnosis: dict[str, Any],
    show_exact_values: bool,
) -> dict[str, Any]:
    """
    Build answer policy that prioritizes paper/README evidence over BHI score recitation.
    """
    return {
        "primary_answer_source": "Evidence highlights and retrieved paper/README evidence",
        "bhi_card_role": (
            "BHI card is used as an internal diagnostic signal and retrieval anchor. "
            "It may be cited for BHI metric values, but it should not be the only support for benchmark-design claims."
        ),
        "score_value_policy": (
            "Exact BHI or sub-metric values may be mentioned only because the user explicitly asked for exact values."
            if show_exact_values
            else "Do not mention exact BHI or sub-metric values. Explain the reason using paper/README evidence."
        ),
        "required_answer_style": [
            "Start with a short conclusion.",
            "Then explain concrete benchmark-specific reasons from paper/README evidence.",
            "Use evidence-based headings, not metric-name headings.",
            "Connect evidence back to the BHI diagnostic signal briefly.",
            "Cite evidence ids for concrete claims, such as [E1] or [E2].",
        ],
        "avoid": [
            "Do not write one bullet per metric unless the user explicitly asks for metric details.",
            "Do not say a score is high simply because the score is high.",
            "Do not claim adoption, policy influence, or community use unless retrieved evidence supports it.",
            "Do not cite evidence ids that are not listed in Available evidence ids.",
        ],
    }


# ============================================================
# Prompt formatting
# ============================================================

def format_evidence_block(result: dict[str, Any]) -> str:
    """
    Format one retrieval result as a grounded evidence block.
    """
    page_number = result.get("page_number")
    page_text = "N/A" if page_number is None else str(page_number)

    source_url = result.get("source_url") or "N/A"
    section_title = result.get("section_title") or "N/A"

    evidence_block = f"""
[{result["evidence_id"]}]
rank: {result["rank"]}
retrieval_mode: {result["retrieval_mode"]}
score: {result["score"]:.4f}
hybrid_score: {result.get("hybrid_score")}
reranker_score: {result.get("reranker_score")}
project_rule_score: {result.get("project_rule_score")}
benchmark_name: {result["benchmark_name"]}
chunk_type: {result["chunk_type"]}
content_category: {result["content_category"]}
doc_type: {result["doc_type"]}
source_title: {result["source_title"]}
source_url: {source_url}
page_number: {page_text}
section_title: {section_title}

content:
{result["text"]}
""".strip()

    return evidence_block


def format_evidence_blocks(
    results: list[dict[str, Any]],
) -> str:
    """
    Format evidence blocks for the generation prompt.
    """
    blocks = []

    for result in results:
        blocks.append(format_evidence_block(result))

    return "\n\n---\n\n".join(blocks)


def format_json_block(record: dict[str, Any] | list[Any]) -> str:
    """
    Format dict or list as JSON text.
    """
    return json.dumps(record, ensure_ascii=False, indent=2)


def build_rag_prompt(
    user_query: str,
    expanded_query: str,
    detected_benchmarks: list[str],
    query_intents: dict[str, bool],
    relevant_metric_glossary: dict[str, Any],
    internal_bhi_signal: dict[str, Any],
    evidence_highlights: dict[str, Any],
    answer_focus_policy: dict[str, Any],
    grounding_policy: dict[str, Any],
    evidence_manifest: list[dict[str, Any]],
    generation_config: dict[str, Any],
    results: list[dict[str, Any]],
    show_exact_values: bool,
) -> str:
    """
    Build a citation-grounded RAG prompt.
    """
    evidence_text = format_evidence_blocks(results)

    prompt = f"""
You are a Benchmark Health Index diagnostic assistant.

Your task is to answer the user's question using ONLY:
1. the diagnostic direction in Internal BHI signal,
2. the definitions in Relevant metric glossary,
3. the concrete facts in Evidence highlights and Retrieved evidence.

Core principle:
- BHI metrics are diagnostic signals, not the full explanation.
- Paper and README evidence should provide the concrete benchmark-specific reasons.
- For why-high or why-low questions, do not recite BHI scores unless the user explicitly asks for exact scores.
- Every important factual claim must be grounded with evidence ids such as [E1] or [E2].

Citation grounding rules:
1. Cite evidence ids in square brackets, for example [E1] or [E1][E3].
2. Only cite evidence ids listed in Available evidence ids.
3. Do not cite an evidence block unless it directly supports the sentence.
4. For BHI metric values, cite the BHI structured card evidence.
5. For benchmark design, methodology, results, citation, or dataset usage claims, cite paper or README evidence.
6. Do not cite only the BHI card for concrete benchmark-design claims.
7. If the retrieved evidence is insufficient, say what is missing instead of filling the gap with generic claims.

Important answer rules:
1. Internal BHI signal is only a direction marker. It is not a full answer.
2. Evidence highlights are the preferred source for concrete reasons.
3. Do not answer with only metric values or metric labels.
4. Do not organize the answer as S_Disc / S_Sat / S_Imp sections unless the user explicitly asks for metric details.
5. Prefer evidence-based headings such as task difficulty, review process, model performance, benchmark design, evaluation protocol, or benchmark usage.
6. Do not mention exact BHI or sub-metric values unless Score value policy allows it.
7. If a BHI dimension is important, explain it through concrete paper/README evidence.
8. Do not invent metric meanings. Use Relevant metric glossary for acronyms such as EDR.
9. Answer in the same language as the user query.
10. Prefer a concise diagnostic explanation, usually 3-5 bullet points or one short paragraph.

User query:
{user_query}

Expanded retrieval query:
{expanded_query}

Detected benchmarks:
{format_json_block(detected_benchmarks)}

Query intents:
{format_json_block(query_intents)}

Relevant metric glossary:
{format_json_block(relevant_metric_glossary)}

Internal BHI signal:
{format_json_block(internal_bhi_signal)}

Evidence highlights:
{format_json_block(evidence_highlights)}

Answer focus policy:
{format_json_block(answer_focus_policy)}

Grounding policy:
{format_json_block(grounding_policy)}

Evidence manifest:
{format_json_block(evidence_manifest)}

Generation config:
{format_json_block(generation_config)}

Retrieved evidence:
{evidence_text}

Final answer:
""".strip()

    return prompt


# ============================================================
# Retrieval for prompt construction
# ============================================================

def retrieve_with_project_aware_rerank(
    query: str,
    top_k: int,
    config_path: str | Path | None,
    rag_config: dict[str, Any],
    device: str,
    candidate_k: int,
    dense_candidates: int,
    bm25_candidates: int,
    rrf_k: int,
    reranker_model_name: str,
    reranker_batch_size: int,
    reranker_max_length: int,
    hybrid_score_weight: float,
) -> dict[str, Any]:
    """
    Run project-aware hybrid retrieval + cross-encoder reranker.
    """
    _, profile_dict, candidate_results, path_info = retrieve_hybrid_candidates(
        query=query,
        config_path=Path(config_path) if config_path else None,
        chunk_index_path=None,
        chunk_embeddings_path=None,
        embedding_config_path=None,
        embedding_model_name=None,
        device=device,
        candidate_k=candidate_k,
        dense_candidates=dense_candidates,
        bm25_candidates=bm25_candidates,
        rrf_k=rrf_k,
        disable_project_rules=False,
    )

    reranker_tokenizer, reranker_model = load_reranker_model(
        model_name=reranker_model_name,
        device=device,
    )

    final_results = rerank_candidate_results(
        query=query,
        query_intents=profile_dict.get("query_intents", []),
        candidate_results=candidate_results,
        reranker_tokenizer=reranker_tokenizer,
        reranker_model=reranker_model,
        device=device,
        top_k=top_k,
        batch_size=reranker_batch_size,
        max_length=reranker_max_length,
        hybrid_score_weight=hybrid_score_weight,
        disable_project_guardrails=False,
    )

    if device == "cuda":
        del reranker_model
        torch.cuda.empty_cache()

    normalized_results = normalize_retrieval_results(final_results)

    return {
        "profile_dict": profile_dict,
        "path_info": path_info,
        "candidate_count": len(candidate_results),
        "results": normalized_results,
    }


def retrieve_for_prompt(
    query: str,
    top_k_arg: str,
    config_path: str | Path | None = None,
    rag_config: dict[str, Any] | None = None,
    device_arg: str = "auto",
    candidate_k_arg: int | None = None,
    reranker_model_name_arg: str | None = None,
) -> dict[str, Any]:
    """
    Run project-aware reranked retrieval and return all data needed for grounded prompt construction.
    """
    rag_config = rag_config or load_rag_config(config_path)

    retrieval_config = rag_config.get("retrieval", {})
    generation_settings = rag_config.get("generation", {})

    effective_config_path = get_config_path(
        rag_config=rag_config,
        config_path=config_path,
    )

    device = get_best_device(device_arg)

    candidate_k = int(
        candidate_k_arg
        or retrieval_config.get("rerank_candidate_k", DEFAULT_CANDIDATE_K)
    )
    dense_candidates = int(
        retrieval_config.get("dense_candidates", DEFAULT_DENSE_CANDIDATES)
    )
    bm25_candidates = int(
        retrieval_config.get("bm25_candidates", DEFAULT_BM25_CANDIDATES)
    )
    rrf_k = int(
        retrieval_config.get("rrf_k", DEFAULT_RRF_K)
    )
    reranker_model_name = str(
        reranker_model_name_arg
        or retrieval_config.get("reranker_model_name", DEFAULT_RERANKER_MODEL_NAME)
    )
    reranker_batch_size = int(
        retrieval_config.get("reranker_batch_size", DEFAULT_RERANKER_BATCH_SIZE)
    )
    reranker_max_length = int(
        retrieval_config.get("reranker_max_length", DEFAULT_RERANKER_MAX_LENGTH)
    )
    hybrid_score_weight = float(
        retrieval_config.get("hybrid_score_weight", DEFAULT_HYBRID_SCORE_WEIGHT)
    )

    # First pass retrieves candidates with candidate_k. Final top_k is resolved after intents are known.
    provisional_retrieval = retrieve_with_project_aware_rerank(
        query=query,
        top_k=max(DEFAULT_TOP_K_COMPARISON, int(top_k_arg) if top_k_arg.isdigit() else DEFAULT_TOP_K_COMPARISON),
        config_path=effective_config_path,
        rag_config=rag_config,
        device=device,
        candidate_k=candidate_k,
        dense_candidates=dense_candidates,
        bm25_candidates=bm25_candidates,
        rrf_k=rrf_k,
        reranker_model_name=reranker_model_name,
        reranker_batch_size=reranker_batch_size,
        reranker_max_length=reranker_max_length,
        hybrid_score_weight=hybrid_score_weight,
    )

    profile_dict = provisional_retrieval["profile_dict"]
    detected_benchmarks = profile_dict.get("target_benchmarks", [])
    raw_query_intents = profile_dict.get("query_intents", [])
    query_intents = normalize_query_intents(
        query=query,
        query_intents=raw_query_intents,
    )

    preliminary_question_type = detect_metric_question_type(
        query=query,
        detected_benchmarks=detected_benchmarks,
        query_intents=query_intents,
    )

    top_k, top_k_mode = resolve_top_k(
        requested_top_k=top_k_arg,
        question_type=preliminary_question_type,
        retrieval_config=retrieval_config,
    )

    results = provisional_retrieval["results"][:top_k]
    results = normalize_retrieval_results(results)

    metric_diagnosis = build_metric_diagnosis(
        query=query,
        detected_benchmarks=detected_benchmarks,
        query_intents=query_intents,
        results=results,
    )

    show_exact_values = should_show_exact_metric_values(query)

    internal_bhi_signal = build_internal_bhi_signal(
        metric_diagnosis=metric_diagnosis,
        show_exact_values=show_exact_values,
    )

    evidence_highlights = build_evidence_highlights(
        metric_diagnosis=metric_diagnosis,
        results=results,
    )

    relevant_metric_glossary = build_relevant_metric_glossary(metric_diagnosis)

    generation_config = build_generation_config(
        metric_diagnosis=metric_diagnosis,
        generation_settings=generation_settings,
    )

    answer_focus_policy = build_answer_focus_policy(
        metric_diagnosis=metric_diagnosis,
        show_exact_values=show_exact_values,
    )

    evidence_manifest = build_evidence_manifest(results)
    grounding_policy = build_grounding_policy(results)

    return {
        "query": query,
        "expanded_query": profile_dict.get("expanded_query"),
        "detected_benchmarks": detected_benchmarks,
        "query_intents": query_intents,
        "raw_query_intents": raw_query_intents,
        "preliminary_question_type": preliminary_question_type,
        "relevant_metric_glossary": relevant_metric_glossary,
        "metric_diagnosis": metric_diagnosis,
        "internal_bhi_signal": internal_bhi_signal,
        "show_exact_values": show_exact_values,
        "evidence_highlights": evidence_highlights,
        "answer_focus_policy": answer_focus_policy,
        "grounding_policy": grounding_policy,
        "evidence_manifest": evidence_manifest,
        "generation_config": generation_config,
        "retrieval_mode": "project_aware_rerank",
        "first_stage_retrieval_mode": "project_aware_hybrid",
        "reranker_model_name": reranker_model_name,
        "device": device,
        "candidate_k": candidate_k,
        "candidate_count": provisional_retrieval["candidate_count"],
        "dense_candidates": dense_candidates,
        "bm25_candidates": bm25_candidates,
        "rrf_k": rrf_k,
        "reranker_batch_size": reranker_batch_size,
        "reranker_max_length": reranker_max_length,
        "hybrid_score_weight": hybrid_score_weight,
        "top_k": top_k,
        "top_k_mode": top_k_mode,
        "rag_config_path": str(effective_config_path),
        **provisional_retrieval["path_info"],
        "results": results,
    }


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="User query for RAG prompt construction.",
    )

    parser.add_argument(
        "--top-k",
        type=str,
        default="auto",
        help="Number of reranked chunks to include, or 'auto'.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to rag_config.yaml.",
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
        default=None,
        help="Number of hybrid candidates before reranking.",
    )

    parser.add_argument(
        "--reranker-model-name",
        type=str,
        default=None,
        help="Optional reranker model override.",
    )

    return parser.parse_args()


def main() -> None:
    """
    Run project-aware reranked retrieval and build a citation-grounded RAG prompt.
    """
    args = parse_args()
    rag_config = load_rag_config(args.config)

    project_config = rag_config.get("project", {})
    paths_config = rag_config.get("paths", {})

    output_dir = project_config.get("output_dir", OUTPUT_DIR)
    prompt_output_path = paths_config.get("latest_prompt_path", PROMPT_OUTPUT_PATH)
    retrieval_output_path = paths_config.get("latest_retrieval_path", RETRIEVAL_OUTPUT_PATH)

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Config path: {get_config_path(rag_config, args.config)}")
    print(f"Output directory: {output_dir}")
    print(f"Query: {args.query}")
    print(f"Top k argument: {args.top_k}")
    print(f"Device argument: {args.device}")

    retrieval_package = retrieve_for_prompt(
        query=args.query,
        top_k_arg=args.top_k,
        config_path=args.config,
        rag_config=rag_config,
        device_arg=args.device,
        candidate_k_arg=args.candidate_k,
        reranker_model_name_arg=args.reranker_model_name,
    )

    prompt = build_rag_prompt(
        user_query=retrieval_package["query"],
        expanded_query=retrieval_package["expanded_query"],
        detected_benchmarks=retrieval_package["detected_benchmarks"],
        query_intents=retrieval_package["query_intents"],
        relevant_metric_glossary=retrieval_package["relevant_metric_glossary"],
        internal_bhi_signal=retrieval_package["internal_bhi_signal"],
        evidence_highlights=retrieval_package["evidence_highlights"],
        answer_focus_policy=retrieval_package["answer_focus_policy"],
        grounding_policy=retrieval_package["grounding_policy"],
        evidence_manifest=retrieval_package["evidence_manifest"],
        generation_config=retrieval_package["generation_config"],
        results=retrieval_package["results"],
        show_exact_values=retrieval_package["show_exact_values"],
    )

    write_text(prompt, prompt_output_path)
    write_json(retrieval_package, retrieval_output_path)

    print("\nGrounded RAG prompt building finished.")
    print(f"Retrieval mode: {retrieval_package['retrieval_mode']}")
    print(f"Reranker model: {retrieval_package['reranker_model_name']}")
    print(f"Detected benchmarks: {retrieval_package['detected_benchmarks']}")
    print(f"Raw query intents: {retrieval_package['raw_query_intents']}")
    print(f"Normalized query intents: {retrieval_package['query_intents']}")
    print(f"Preliminary question type: {retrieval_package['preliminary_question_type']}")
    print(f"Metric diagnosis type: {retrieval_package['metric_diagnosis'].get('diagnosis_type')}")
    print(f"Show exact values: {retrieval_package['show_exact_values']}")
    print(f"Candidate k: {retrieval_package['candidate_k']}")
    print(f"Candidate count: {retrieval_package['candidate_count']}")
    print(f"Top k: {retrieval_package['top_k']} ({retrieval_package['top_k_mode']})")
    print(f"Generation config: {retrieval_package['generation_config']}")
    print(f"Evidence ids: {retrieval_package['grounding_policy']['available_evidence_ids']}")
    print(f"Saved prompt to: {prompt_output_path}")
    print(f"Saved retrieval package to: {retrieval_output_path}")

    print("\nInternal BHI signal:")
    print(json.dumps(retrieval_package["internal_bhi_signal"], ensure_ascii=False, indent=2))

    print("\nEvidence highlights:")
    print(json.dumps(retrieval_package["evidence_highlights"], ensure_ascii=False, indent=2))

    print("\nGrounding policy:")
    print(json.dumps(retrieval_package["grounding_policy"], ensure_ascii=False, indent=2))

    print("\nTop grounded evidence:")
    for result in retrieval_package["results"]:
        print(
            f"{result['evidence_id']} | "
            f"Rank {result['rank']} | "
            f"{result['benchmark_name']} | "
            f"{result['content_category']} | "
            f"{result['doc_type']} | "
            f"{result['source_title']}"
        )


if __name__ == "__main__":
    main()
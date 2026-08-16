"""Ranking diagnostics used for local-vs-remote reranker comparisons."""

from __future__ import annotations

from statistics import mean
from typing import Any, Iterable


def _metadata(result: Any) -> dict[str, Any]:
    value = getattr(result, "metadata", None)
    if isinstance(value, dict):
        return value
    if isinstance(result, dict):
        nested = result.get("metadata")
        if isinstance(nested, dict):
            return {**result, **nested}
        return result
    return {}


def _expected_targets(case: dict[str, Any]) -> list[str]:
    for key in ("expected_benchmarks_all", "expected_benchmarks_any", "expected_benchmarks"):
        value = case.get(key)
        if isinstance(value, list) and value:
            return [str(item) for item in value]
    return []


def _expected_categories(case: dict[str, Any]) -> list[str]:
    categories: list[str] = []
    top_n = case.get("expected_categories_top_n")
    if isinstance(top_n, dict):
        categories.extend(str(item) for item in top_n)
    for key in ("expected_categories_any", "expected_labels_any", "expected_categories_all"):
        value = case.get(key)
        if isinstance(value, list):
            categories.extend(str(item) for item in value)
    return list(dict.fromkeys(categories))


def case_ranking_diagnostics(
    case: dict[str, Any], results: Iterable[Any], *, top_n: int = 8
) -> dict[str, Any]:
    rows = list(results)
    targets = _expected_targets(case)
    categories = _expected_categories(case)
    target_ranks: dict[str, int | None] = {}
    for target in targets:
        target_lower = target.casefold()
        target_ranks[target] = next(
            (
                rank
                for rank, row in enumerate(rows, start=1)
                if str(_metadata(row).get("benchmark_name") or "").casefold() == target_lower
            ),
            None,
        )
    first_target_rank = min((rank for rank in target_ranks.values() if rank), default=None)
    category_first_ranks: dict[str, int | None] = {}
    for category in categories:
        category_lower = category.casefold()
        category_first_ranks[category] = next(
            (
                rank
                for rank, row in enumerate(rows, start=1)
                if category_lower
                in {
                    str(_metadata(row).get("content_category") or "").casefold(),
                    str(_metadata(row).get("chunk_type") or "").casefold(),
                    str(_metadata(row).get("doc_type") or "").casefold(),
                }
            ),
            None,
        )
    top_rows = rows[:top_n]
    target_names = {target.casefold() for target in targets}
    target_count = sum(
        str(_metadata(row).get("benchmark_name") or "").casefold() in target_names
        for row in top_rows
    )
    targets_covered = sum(rank is not None and rank <= top_n for rank in target_ranks.values())
    return {
        "diagnostic_top_n": top_n,
        "first_target_benchmark_rank": first_target_rank,
        "reciprocal_rank": (1.0 / first_target_rank) if first_target_rank else 0.0,
        "target_benchmark_count_top_n": target_count,
        "target_benchmark_ranks": target_ranks,
        "required_category_first_ranks": category_first_ranks,
        "comparison_target_coverage": (
            targets_covered / len(targets) if len(targets) > 1 else None
        ),
    }


def aggregate_ranking_diagnostics(cases: list[dict[str, Any]]) -> dict[str, Any]:
    diagnostics = [case.get("ranking_diagnostics", {}) for case in cases]
    diagnostics = [item for item in diagnostics if isinstance(item, dict) and item]
    ranks = [item["first_target_benchmark_rank"] for item in diagnostics if item.get("first_target_benchmark_rank")]
    coverage = [item["comparison_target_coverage"] for item in diagnostics if item.get("comparison_target_coverage") is not None]
    category_ranks = [
        rank
        for item in diagnostics
        for rank in item.get("required_category_first_ranks", {}).values()
        if rank is not None
    ]
    return {
        "cases_with_diagnostics": len(diagnostics),
        "mean_reciprocal_rank": round(mean([item.get("reciprocal_rank", 0.0) for item in diagnostics]), 6) if diagnostics else 0.0,
        "mean_first_target_rank": round(mean(ranks), 6) if ranks else None,
        "mean_target_benchmark_count_top_n": round(mean([item.get("target_benchmark_count_top_n", 0) for item in diagnostics]), 6) if diagnostics else 0.0,
        "mean_required_category_first_rank": round(mean(category_ranks), 6) if category_ranks else None,
        "mean_comparison_target_coverage": round(mean(coverage), 6) if coverage else None,
    }

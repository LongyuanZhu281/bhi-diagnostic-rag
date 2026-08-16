from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.rag.pipeline import run_rag_pipeline


# ============================================================
# Basic IO
# ============================================================

def read_json(path: Path) -> Any:
    """
    Read JSON from a UTF-8 file.
    """
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    """
    Write JSON to a UTF-8 file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_text(path: Path, text: str) -> None:
    """
    Write text to a UTF-8 file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """
    Read JSONL eval cases.
    """
    cases: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                item = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e

            if not isinstance(item, dict):
                raise ValueError(f"Eval case at {path}:{line_no} is not a JSON object.")

            cases.append(item)

    return cases


def read_eval_cases(path: Path) -> List[Dict[str, Any]]:
    """
    Read eval cases from JSONL or JSON.

    Supported formats:
    1. JSONL
    2. JSON list
    3. JSON object with key "cases"
    """
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        return read_jsonl(path)

    payload = read_json(path)

    if isinstance(payload, list):
        cases = payload
    elif isinstance(payload, dict) and isinstance(payload.get("cases"), list):
        cases = payload["cases"]
    else:
        raise ValueError(
            f"Unsupported eval-set format: {path}. "
            "Use JSONL, JSON list, or JSON object with key 'cases'."
        )

    normalized: List[Dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise ValueError(f"Eval case #{idx} in {path} is not a JSON object.")

        normalized.append(case)

    return normalized


def resolve_eval_set_path(path_str: str, project_root: Path) -> Path:
    """
    Resolve answer eval set path with project-compatible fallbacks.
    """
    candidate = Path(path_str)

    if candidate.is_absolute() and candidate.exists():
        return candidate

    direct = project_root / candidate

    if direct.exists():
        return direct

    fallback_paths = [
        project_root / "data" / "eval" / "answer_eval_set.jsonl",
        project_root / "data" / "eval" / "answer_eval_set.json",
        project_root / "data" / "eval" / "retrieval_eval_set.jsonl",
        project_root / "data" / "eval" / "retrieval_eval_set.json",
        project_root / "src" / "evaluation" / "retrieval_eval_set.jsonl",
        project_root / "src" / "evaluation" / "retrieval_eval_set.json",
    ]

    for path in fallback_paths:
        if path.exists():
            return path

    return direct


# ============================================================
# Safe nested helpers
# ============================================================

def safe_dict(value: Any) -> Dict[str, Any]:
    """
    Return value if dict, else empty dict.
    """
    if isinstance(value, dict):
        return value

    return {}


def safe_list(value: Any) -> List[Any]:
    """
    Return value if list, else empty list.
    """
    if isinstance(value, list):
        return value

    return []


def get_nested(obj: Dict[str, Any], path: List[str], default: Any = None) -> Any:
    """
    Safely get nested dictionary value.
    """
    current: Any = obj

    for key in path:
        if not isinstance(current, dict):
            return default

        if key not in current:
            return default

        current = current[key]

    return current


def normalize_label(value: Any) -> str:
    """
    Normalize labels for rule matching.
    """
    if value is None:
        return ""

    return str(value).strip().lower()


def compact_text(value: Any, max_chars: int = 300) -> str:
    """
    Compact long text for reports.
    """
    text = str(value or "")
    text = text.replace("\n", " ").strip()

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "...[truncated]"


# ============================================================
# Generation log extraction
# ============================================================

def get_final_answer(generation_log: Dict[str, Any]) -> str:
    """
    Extract final answer text from generation log.
    """
    answer = generation_log.get("final_answer")

    if isinstance(answer, str):
        return answer.strip()

    answer = get_nested(generation_log, ["generation_result", "answer"])

    if isinstance(answer, str):
        return answer.strip()

    return ""


def get_structured_validation(generation_log: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract structured validation object.
    """
    return safe_dict(generation_log.get("structured_validation"))


def get_final_validation(generation_log: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract final grounding validation object.
    """
    return safe_dict(generation_log.get("final_validation"))


def get_quality_validation(generation_log: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract quality validation object from structured validation.
    """
    structured_validation = get_structured_validation(generation_log)

    return safe_dict(structured_validation.get("quality_validation"))


def get_answer_requirements(generation_log: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract answer quality requirements when present.
    """
    quality_validation = get_quality_validation(generation_log)
    requirements = quality_validation.get("requirements")

    if isinstance(requirements, dict):
        return requirements

    requirements = generation_log.get("answer_quality_requirements")

    if isinstance(requirements, dict):
        return requirements

    return {}


def get_citations(generation_log: Dict[str, Any]) -> List[str]:
    """
    Extract citations used in final answer.
    """
    final_validation = get_final_validation(generation_log)

    citations = final_validation.get("unique_citations")

    if isinstance(citations, list):
        return [str(x) for x in citations]

    citations = final_validation.get("citations")

    if isinstance(citations, list):
        return [str(x) for x in citations]

    return []


def get_invalid_citations(generation_log: Dict[str, Any]) -> List[str]:
    """
    Extract invalid citations.
    """
    final_validation = get_final_validation(generation_log)

    invalid = final_validation.get("invalid_citations")

    if isinstance(invalid, list):
        return [str(x) for x in invalid]

    return []


def get_used_evidence_ids(generation_log: Dict[str, Any]) -> List[str]:
    """
    Extract used evidence ids from quality validation or final validation.
    """
    quality_validation = get_quality_validation(generation_log)

    used = quality_validation.get("used_evidence_ids")

    if isinstance(used, list):
        return [str(x) for x in used]

    return get_citations(generation_log)


def get_evidence_manifest(generation_log: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Extract evidence manifest.
    """
    manifest = generation_log.get("evidence_manifest")

    if isinstance(manifest, list):
        return [item for item in manifest if isinstance(item, dict)]

    return []


def build_evidence_lookup(generation_log: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """
    Build evidence_id -> evidence item lookup from generation log.
    """
    lookup: Dict[str, Dict[str, Any]] = {}

    for item in get_evidence_manifest(generation_log):
        evidence_id = str(item.get("evidence_id", "")).strip()

        if evidence_id:
            lookup[evidence_id] = item

    return lookup


def used_evidence_categories(generation_log: Dict[str, Any]) -> List[str]:
    """
    Collect content categories used by final answer.
    """
    lookup = build_evidence_lookup(generation_log)
    used_ids = get_used_evidence_ids(generation_log)

    categories: List[str] = []

    for evidence_id in used_ids:
        item = lookup.get(evidence_id, {})
        category = item.get("content_category")

        if category:
            categories.append(str(category))

    return categories


def has_used_bhi_card(generation_log: Dict[str, Any]) -> bool:
    """
    Check whether answer used BHI structured card evidence.
    """
    quality_validation = get_quality_validation(generation_log)

    value = quality_validation.get("has_bhi_card_evidence")

    if isinstance(value, bool):
        return value

    lookup = build_evidence_lookup(generation_log)

    for evidence_id in get_used_evidence_ids(generation_log):
        item = lookup.get(evidence_id, {})
        category = normalize_label(item.get("content_category"))
        doc_type = normalize_label(item.get("doc_type"))
        chunk_type = normalize_label(item.get("chunk_type"))

        if (
            category in {"bhi_metrics", "benchmark_card"}
            or doc_type == "bhi_structured_card"
            or chunk_type == "benchmark_card"
        ):
            return True

    return False


def has_used_paper_or_readme(generation_log: Dict[str, Any]) -> bool:
    """
    Check whether answer used paper or README evidence.
    """
    quality_validation = get_quality_validation(generation_log)

    value = quality_validation.get("has_paper_or_readme_evidence")

    if isinstance(value, bool):
        return value

    lookup = build_evidence_lookup(generation_log)

    for evidence_id in get_used_evidence_ids(generation_log):
        item = lookup.get(evidence_id, {})
        doc_type = normalize_label(item.get("doc_type"))

        if doc_type in {"paper", "github_readme", "project_page"}:
            return True

    return False


# ============================================================
# Case requirement inference
# ============================================================

def infer_question_type_from_case(case: Dict[str, Any]) -> str:
    """
    Infer question type from eval case when generation log does not expose it.
    """
    query = str(case.get("query", ""))
    query_lower = query.lower()

    if "citation" in query_lower or "引用" in query or "怎么引用" in query:
        return "citation_question"

    if "作者" in query or "机构" in query or "author" in query_lower or "affiliation" in query_lower:
        return "authors_question"

    if "dataset" in query_lower or "数据集" in query or "数据使用" in query:
        return "dataset_usage_question"

    if "实验结果" in query or "evaluation results" in query_lower or "results" in query_lower:
        return "evaluation_results_question"

    if "bhi" in query_lower and ("为什么" in query or "得分高" in query or "高" in query):
        return "single_benchmark_high_score"

    if "bhi" in query_lower and ("分别是多少" in query or "是多少" in query):
        return "single_benchmark_metric_values"

    if "methodology" in query_lower or "方法" in query or "设计" in query:
        return "methodology_question"

    return "general_evidence_question"


def infer_question_type_from_log(
    generation_log: Dict[str, Any],
    case: Dict[str, Any],
) -> str:
    """
    Infer question type from generation log or case query.
    """
    requirements = get_answer_requirements(generation_log)
    question_type = requirements.get("question_type")

    if question_type:
        return str(question_type)

    retrieval_mode = generation_log.get("preliminary_question_type")

    if retrieval_mode:
        return str(retrieval_mode)

    return infer_question_type_from_case(case)


def is_bhi_diagnostic_question(question_type: str) -> bool:
    """
    Check whether this is a BHI diagnostic question.
    """
    return question_type in {
        "single_benchmark_high_score",
        "single_benchmark_low_score",
        "benchmark_comparison",
    }


def get_case_int(case: Dict[str, Any], key: str, default: int) -> int:
    """
    Read int from case with fallback.
    """
    value = case.get(key)

    if value is None:
        return default

    try:
        return int(value)
    except (TypeError, ValueError):
        return default


# ============================================================
# Evaluation logic
# ============================================================

def evaluate_generation_log(
    generation_log: Dict[str, Any],
    case: Optional[Dict[str, Any]] = None,
    min_answer_chars: int = 20,
    min_claims_default: int = 1,
    min_unique_evidence_default: int = 1,
    require_structured_validation: bool = True,
    require_grounding_validation: bool = True,
    require_citations: bool = True,
    fail_on_repair: bool = False,
    fail_on_fallback: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate one generation log with deterministic answer-quality rules.
    """
    case = case or {}

    failures: List[str] = []
    warnings: List[str] = []

    answer = get_final_answer(generation_log)
    structured_validation = get_structured_validation(generation_log)
    final_validation = get_final_validation(generation_log)
    quality_validation = get_quality_validation(generation_log)
    question_type = infer_question_type_from_log(generation_log, case)

    citations = get_citations(generation_log)
    invalid_citations = get_invalid_citations(generation_log)
    used_evidence_ids = get_used_evidence_ids(generation_log)

    structured_passed = structured_validation.get("passed")
    grounding_passed = final_validation.get("passed")

    repair_used = bool(generation_log.get("repair_used", False))
    fallback_used = bool(generation_log.get("fallback_used", False))

    answer_char_count = len(answer)

    if answer_char_count < min_answer_chars:
        failures.append(
            f"answer too short: {answer_char_count} chars < {min_answer_chars}"
        )

    if require_structured_validation and structured_passed is not True:
        failures.append(
            f"structured_validation not passed: {structured_validation.get('errors')}"
        )

    if require_grounding_validation and grounding_passed is not True:
        failures.append(
            f"grounding_validation not passed: {final_validation.get('errors')}"
        )

    if require_citations and not citations:
        failures.append("missing citations")

    if invalid_citations:
        failures.append(f"invalid citations found: {invalid_citations}")

    if repair_used:
        warnings.append("repair_used=True")

    if fallback_used:
        warnings.append("fallback_used=True")

    if fail_on_repair and repair_used:
        failures.append("repair was used and --fail-on-repair is enabled")

    if fail_on_fallback and fallback_used:
        failures.append("fallback was used and --fail-on-fallback is enabled")

    min_claims = get_case_int(
        case,
        "min_claims",
        int(quality_validation.get("requirements", {}).get("min_claims", min_claims_default))
        if isinstance(quality_validation.get("requirements"), dict)
        else min_claims_default,
    )

    min_unique_evidence = get_case_int(
        case,
        "min_unique_evidence",
        int(
            quality_validation.get("requirements", {}).get(
                "min_unique_evidence_ids",
                min_unique_evidence_default,
            )
        )
        if isinstance(quality_validation.get("requirements"), dict)
        else min_unique_evidence_default,
    )

    requirements = quality_validation.get("requirements", {})
    detected_benchmarks = generation_log.get("detected_benchmarks")
    if not isinstance(detected_benchmarks, list):
        detected_benchmarks = generation_log.get("target_benchmarks", [])
    coverage_based_single_target = (
        isinstance(requirements, dict)
        and len(detected_benchmarks) == 1
        and bool(requirements.get("require_bhi_card_evidence"))
        and bool(requirements.get("require_paper_or_readme_evidence"))
    )
    if coverage_based_single_target:
        min_unique_evidence = min(min_unique_evidence, 2)

    claim_count = quality_validation.get("claim_count")

    if isinstance(claim_count, int):
        if claim_count < min_claims:
            failures.append(f"too few claims: {claim_count} < {min_claims}")
    else:
        warnings.append("claim_count missing from quality_validation")

    unique_evidence_count = quality_validation.get("unique_evidence_count")

    if isinstance(unique_evidence_count, int):
        if unique_evidence_count < min_unique_evidence:
            failures.append(
                f"too few unique evidence ids: {unique_evidence_count} < {min_unique_evidence}"
            )
    else:
        if len(set(used_evidence_ids)) < min_unique_evidence:
            failures.append(
                f"too few unique evidence ids: {len(set(used_evidence_ids))} < {min_unique_evidence}"
            )

    quality_errors = quality_validation.get("errors")

    if isinstance(quality_errors, list) and quality_errors:
        failures.append(f"quality validation errors: {quality_errors}")

    require_bhi_card = bool(case.get("require_bhi_card_evidence", False))
    require_paper_or_readme = bool(case.get("require_paper_or_readme_evidence", False))

    if is_bhi_diagnostic_question(question_type):
        require_bhi_card = True
        require_paper_or_readme = True

    if require_bhi_card and not has_used_bhi_card(generation_log):
        failures.append("missing BHI card evidence")

    if require_paper_or_readme and not has_used_paper_or_readme(generation_log):
        failures.append("missing paper or README evidence")

    expected_used_categories_any = case.get("expected_used_categories_any", [])
    if not isinstance(expected_used_categories_any, list):
        expected_used_categories_any = []

    if expected_used_categories_any:
        expected = {normalize_label(x) for x in expected_used_categories_any}
        observed = {normalize_label(x) for x in used_evidence_categories(generation_log)}

        if not observed.intersection(expected):
            failures.append(
                f"none of expected used evidence categories found: {expected_used_categories_any}"
            )

    expected_mentions = case.get("expected_answer_mentions_all", [])
    if not isinstance(expected_mentions, list):
        expected_mentions = []
    missing_mentions = [
        str(value) for value in expected_mentions
        if str(value).casefold() not in answer.casefold()
    ]
    if missing_mentions:
        failures.append(f"answer missing required benchmark mentions: {missing_mentions}")

    available_ids = {
        str(item.get("evidence_id")) for item in get_evidence_manifest(generation_log)
        if item.get("evidence_id")
    }
    valid_citation_count = sum(citation in available_ids for citation in citations)
    citation_rate = valid_citation_count / len(citations) if citations else 0.0
    observability = safe_dict(generation_log.get("metadata"))

    return {
        "id": case.get("id"),
        "query": case.get("query"),
        "question_type": question_type,
        "passed": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
        "answer_char_count": answer_char_count,
        "answer_preview": compact_text(answer, max_chars=500),
        "structured_validation_passed": structured_passed,
        "structured_validation_errors": structured_validation.get("errors"),
        "grounding_validation_passed": grounding_passed,
        "grounding_validation_errors": final_validation.get("errors"),
        "citations": citations,
        "invalid_citations": invalid_citations,
        "repair_used": repair_used,
        "fallback_used": fallback_used,
        "claim_count": claim_count,
        "unique_evidence_count": unique_evidence_count,
        "used_evidence_ids": used_evidence_ids,
        "used_evidence_categories": used_evidence_categories(generation_log),
        "has_bhi_card_evidence": has_used_bhi_card(generation_log),
        "has_paper_or_readme_evidence": has_used_paper_or_readme(generation_log),
        "generation_log_path": case.get("_generation_log_path"),
        "answer_path": get_nested(generation_log, ["metadata", "answer_path"]),
        "valid_citation_rate": round(citation_rate, 6),
        "citation_count": len(citations),
        "invalid_citation_count": len(invalid_citations),
        "citation_coverage": (
            round(len(set(citations)) / len(available_ids), 6) if available_ids else 0.0
        ),
        "unsupported_claim_count": len(final_validation.get("uncited_factual_lines", []) or []),
        "raw_generation_pass": generation_log.get("raw_generation_pass"),
        "post_repair_pass": generation_log.get("post_repair_pass"),
        "post_fallback_pass": generation_log.get("post_fallback_pass"),
        "generation_backend": observability.get("generation_backend") or generation_log.get("generation_backend"),
        "generation_model": observability.get("generation_model") or generation_log.get("generation_model"),
        "generation_latency_ms": observability.get("generation_api_latency_ms") or generation_log.get("generation_api_latency_ms"),
        "generation_input_tokens": observability.get("generation_input_tokens") or generation_log.get("generation_input_tokens"),
        "generation_output_tokens": observability.get("generation_output_tokens") or generation_log.get("generation_output_tokens"),
        "generation_total_tokens": observability.get("generation_total_tokens") or generation_log.get("generation_total_tokens"),
        "retrieval_fingerprint": generation_log.get("retrieval_fingerprint"),
    }


# ============================================================
# Run pipeline for eval cases
# ============================================================

def run_answer_eval_case(
    case: Dict[str, Any],
    config_path: str,
    top_k: int,
    candidate_k: int,
    dense_backend: Optional[str],
    device: str,
    model_name: Optional[str],
    generation_backend: Optional[str],
    frozen_retrieval_path: Optional[str],
    max_new_tokens: Optional[int],
    repair_attempts: int,
    fail_on_repair: bool,
    fail_on_fallback: bool,
    save_history: bool,
) -> Tuple[Dict[str, Any], Dict[str, Any], float]:
    """
    Run full RAG pipeline for one answer eval case and evaluate its generation log.
    """
    query = case.get("query")

    if not isinstance(query, str) or not query.strip():
        raise ValueError(f"Invalid query in eval case: {case}")

    started = time.perf_counter()

    result = run_rag_pipeline(
        query=query,
        config_path=config_path,
        top_k=int(case.get("top_k", top_k)),
        candidate_k=int(case.get("candidate_k", candidate_k)),
        dense_backend=dense_backend,
        model_name=model_name,
        generation_backend=generation_backend,
        frozen_retrieval_path=frozen_retrieval_path,
        max_new_tokens=max_new_tokens,
        repair_attempts=repair_attempts,
        device=device,
        save_latest=False,
        save_history=save_history,
        no_history=not save_history,
        retrieval_only=False,
    )

    duration_ms = (time.perf_counter() - started) * 1000.0

    generation_log = result.generation_log
    case_for_eval = dict(case)
    case_for_eval["_generation_log_path"] = result.paths.get("generation_log_path")

    evaluation = evaluate_generation_log(
        generation_log=generation_log,
        case=case_for_eval,
        fail_on_repair=fail_on_repair,
        fail_on_fallback=fail_on_fallback,
    )
    evaluation["duration_ms"] = round(duration_ms, 3)
    evaluation["paths"] = result.paths
    evaluation["retrieval_fingerprint"] = result.retrieval_package.get("retrieval_fingerprint")

    return evaluation, generation_log, duration_ms


def evaluate_generation_log_directory(
    generation_log_dir: Path,
    cases: List[Dict[str, Any]],
    *,
    fail_on_repair: bool = False,
    fail_on_fallback: bool = False,
) -> List[Dict[str, Any]]:
    """Reevaluate existing per-case artifacts without invoking the RAG pipeline."""
    if not generation_log_dir.is_dir():
        raise ValueError(f"Generation log directory does not exist: {generation_log_dir}")

    case_ids = [str(case.get("id") or "").strip() for case in cases]
    if any(not case_id for case_id in case_ids):
        raise ValueError("Every eval case must have a non-empty id for directory evaluation.")
    duplicate_ids = sorted({case_id for case_id in case_ids if case_ids.count(case_id) > 1})
    if duplicate_ids:
        raise ValueError(f"Duplicate eval case IDs: {duplicate_ids}")

    reports: List[Dict[str, Any]] = []
    for case in cases:
        case_id = str(case["id"])
        matches = sorted(generation_log_dir.glob(f"*_{case_id}.json"))
        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one generation artifact for {case_id}, found {len(matches)}."
            )
        path = matches[0]
        generation_log = read_json(path)
        if not isinstance(generation_log, dict):
            raise ValueError(f"Generation artifact must be a JSON object: {path}")
        expected_query = str(case.get("query") or "").strip()
        artifact_query = str(generation_log.get("query") or "").strip()
        if not expected_query or artifact_query != expected_query:
            raise ValueError(
                f"Generation artifact query mismatch for {case_id}: "
                f"expected {expected_query!r}, found {artifact_query!r}."
            )
        case_for_eval = dict(case)
        case_for_eval["_generation_log_path"] = str(path)
        reports.append(evaluate_generation_log(
            generation_log=generation_log,
            case=case_for_eval,
            fail_on_repair=fail_on_repair,
            fail_on_fallback=fail_on_fallback,
        ))
    return reports


def build_aggregate_diagnostics(case_reports: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate only metrics already present in evaluated generation artifacts."""
    numeric = lambda key: [float(item[key]) for item in case_reports if item.get(key) is not None]

    def mean_or_none(values: List[float]) -> Optional[float]:
        return round(sum(values) / len(values), 6) if values else None

    total = len(case_reports)
    raw_pass_count = sum(
        item.get("raw_generation_pass") is True
        and not bool(item.get("repair_used"))
        and not bool(item.get("fallback_used"))
        for item in case_reports
    )
    repair_count = sum(bool(item.get("repair_used")) for item in case_reports)
    fallback_count = sum(bool(item.get("fallback_used")) for item in case_reports)
    final_failure_count = sum(not bool(item.get("passed")) for item in case_reports)
    grounding_pass_count = sum(item.get("grounding_validation_passed") is True for item in case_reports)
    structured_pass_count = sum(item.get("structured_validation_passed") is True for item in case_reports)

    return {
        "valid_citation_rate": mean_or_none(numeric("valid_citation_rate")),
        "invalid_citation_count": sum(int(item.get("invalid_citation_count") or 0) for item in case_reports),
        "mean_citation_coverage": mean_or_none(numeric("citation_coverage")),
        "grounded_claim_count": sum(int(item.get("claim_count") or 0) for item in case_reports),
        "unsupported_claim_count": sum(int(item.get("unsupported_claim_count") or 0) for item in case_reports),
        "mean_answer_chars": mean_or_none(numeric("answer_char_count")),
        "generation_latency_ms": sum(float(item.get("generation_latency_ms") or 0) for item in case_reports),
        "mean_generation_latency_ms": mean_or_none(numeric("generation_latency_ms")),
        "generation_input_tokens": sum(int(item.get("generation_input_tokens") or 0) for item in case_reports),
        "generation_output_tokens": sum(int(item.get("generation_output_tokens") or 0) for item in case_reports),
        "generation_total_tokens": sum(int(item.get("generation_total_tokens") or 0) for item in case_reports),
        "mean_generation_input_tokens": mean_or_none(numeric("generation_input_tokens")),
        "mean_generation_output_tokens": mean_or_none(numeric("generation_output_tokens")),
        "mean_generation_total_tokens": mean_or_none(numeric("generation_total_tokens")),
        "repair_count": repair_count,
        "repair_used_rate": repair_count / total if total else 0.0,
        "fallback_count": fallback_count,
        "fallback_used_rate": fallback_count / total if total else 0.0,
        "raw_generation_pass_count": raw_pass_count,
        "raw_generation_pass_rate": raw_pass_count / total if total else 0.0,
        "raw_generation_failure_count": total - raw_pass_count,
        "final_failure_count": final_failure_count,
        "grounding_validation_pass_count": grounding_pass_count,
        "grounding_validation_success_rate": grounding_pass_count / total if total else 0.0,
        "structured_validation_pass_count": structured_pass_count,
        "structured_validation_success_rate": structured_pass_count / total if total else 0.0,
        "post_repair_pass_count": sum(item.get("post_repair_pass") is True for item in case_reports),
        "post_fallback_pass_count": sum(item.get("post_fallback_pass") is True for item in case_reports),
    }


# ============================================================
# Report generation
# ============================================================

def build_markdown_report(report: Dict[str, Any]) -> str:
    """
    Build markdown report from answer evaluation report.
    """
    lines: List[str] = []

    summary = report["summary"]
    runner = report.get("runner", {})

    lines.append("# Answer Evaluation Report")
    lines.append("")
    lines.append(f"- Total cases: {summary['total_cases']}")
    lines.append(f"- Passed: {summary['passed_cases']}")
    lines.append(f"- Failed: {summary['failed_cases']}")
    lines.append(f"- Pass rate: {summary['pass_rate']:.2%}")
    diagnostics = report.get("diagnostics", {})
    if diagnostics:
        lines.append(f"- Valid citation rate: `{diagnostics.get('valid_citation_rate')}`")
        lines.append(f"- Invalid citation count: `{diagnostics.get('invalid_citation_count')}`")
        lines.append(f"- Repair count: `{diagnostics.get('repair_count')}`")
        lines.append(f"- Fallback count: `{diagnostics.get('fallback_count')}`")
        lines.append(f"- Generation latency ms: `{diagnostics.get('generation_latency_ms')}`")
        lines.append(f"- Total tokens: `{diagnostics.get('generation_total_tokens')}`")

    if runner:
        lines.append(f"- Mode: `{runner.get('mode')}`")
        lines.append(f"- Dense backend: `{runner.get('dense_backend')}`")
        lines.append(f"- Candidate k: `{runner.get('candidate_k')}`")
        lines.append(f"- Top k: `{runner.get('top_k')}`")

    lines.append("")
    lines.append("## Case Summary")
    lines.append("")
    lines.append("| Status | ID | Query | Question Type | Failures | Warnings |")
    lines.append("|---|---|---|---|---|---|")

    for item in report["cases"]:
        status = "PASS" if item["passed"] else "FAIL"
        failures = "<br>".join(item["failures"]) if item["failures"] else ""
        warnings = "<br>".join(item["warnings"]) if item["warnings"] else ""
        query = str(item.get("query", "")).replace("|", "\\|")

        lines.append(
            f"| {status} | {item.get('id')} | {query} | "
            f"{item.get('question_type')} | {failures} | {warnings} |"
        )

    lines.append("")
    lines.append("## Details")
    lines.append("")

    for item in report["cases"]:
        status = "PASS" if item["passed"] else "FAIL"

        lines.append(f"### {status} - {item.get('id')}")
        lines.append("")
        lines.append(f"**Query:** {item.get('query')}")
        lines.append("")
        lines.append(f"**Question type:** `{item.get('question_type')}`")
        lines.append("")
        lines.append(f"**Answer chars:** `{item.get('answer_char_count')}`")
        lines.append("")
        lines.append(f"**Structured validation:** `{item.get('structured_validation_passed')}`")
        lines.append("")
        lines.append(f"**Grounding validation:** `{item.get('grounding_validation_passed')}`")
        lines.append("")
        lines.append(f"**Citations:** `{item.get('citations')}`")
        lines.append("")
        lines.append(f"**Invalid citations:** `{item.get('invalid_citations')}`")
        lines.append("")
        lines.append(f"**Claim count:** `{item.get('claim_count')}`")
        lines.append("")
        lines.append(f"**Unique evidence count:** `{item.get('unique_evidence_count')}`")
        lines.append("")
        lines.append(f"**Used evidence ids:** `{item.get('used_evidence_ids')}`")
        lines.append("")
        lines.append(f"**Used evidence categories:** `{item.get('used_evidence_categories')}`")
        lines.append("")
        lines.append(f"**Has BHI card evidence:** `{item.get('has_bhi_card_evidence')}`")
        lines.append("")
        lines.append(f"**Has paper/README evidence:** `{item.get('has_paper_or_readme_evidence')}`")
        lines.append("")

        if item.get("failures"):
            lines.append("**Failures:**")

            for failure in item["failures"]:
                lines.append(f"- {failure}")

            lines.append("")

        if item.get("warnings"):
            lines.append("**Warnings:**")

            for warning in item["warnings"]:
                lines.append(f"- {warning}")

            lines.append("")

        lines.append("**Answer preview:**")
        lines.append("")
        lines.append(item.get("answer_preview", ""))
        lines.append("")

    return "\n".join(lines)


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Evaluate generated RAG answers with deterministic grounding rules."
    )

    parser.add_argument(
        "--generation-log",
        type=str,
        default="data/rag_outputs/latest_generation.json",
        help="Path to one generation log JSON for evaluate-only mode.",
    )

    parser.add_argument(
        "--generation-log-dir",
        type=str,
        default=None,
        help="Directory of existing per-case generation logs for zero-call aggregate reevaluation.",
    )

    parser.add_argument(
        "--eval-set",
        type=str,
        default="data/eval/retrieval_eval_set.jsonl",
        help="Eval set JSONL/JSON used in run-cases mode.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/rag_config.yaml",
        help="Path to rag_config.yaml.",
    )

    parser.add_argument(
        "--run-cases",
        action="store_true",
        help="Run full RAG pipeline for each eval case before answer evaluation.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Top-k evidence chunks.",
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=40,
        help="Candidate-k before rerank.",
    )

    parser.add_argument(
        "--dense-backend",
        type=str,
        default=None,
        choices=["milvus", "local_numpy"],
        help="Dense backend override.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto, cuda, or cpu.",
    )

    parser.add_argument(
        "--generation-backend",
        choices=["local_hf", "siliconflow"],
        default=None,
        help="Generation backend override.",
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Generation model override.",
    )

    parser.add_argument(
        "--frozen-retrieval-dir",
        default=None,
        help="Generation-only mode: directory containing the saved per-case retrieval JSON files.",
    )

    parser.add_argument(
        "--case-output-dir",
        default="data/demo/generation_eval_runs",
        help="Directory for per-case generation logs in run-cases mode.",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Manual max_new_tokens override.",
    )

    parser.add_argument(
        "--repair-attempts",
        type=int,
        default=1,
        help="Number of repair attempts.",
    )

    parser.add_argument(
        "--fail-on-repair",
        action="store_true",
        help="Fail if repair_used=True.",
    )

    parser.add_argument(
        "--fail-on-fallback",
        action="store_true",
        help="Fail if fallback_used=True.",
    )

    parser.add_argument(
        "--save-history",
        action="store_true",
        help="Save history artifacts during run-cases mode.",
    )

    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Run only first N cases in run-cases mode.",
    )

    parser.add_argument(
        "--output-json",
        type=str,
        default="outputs/evaluation/answer_eval_report.json",
        help="Path to save JSON report.",
    )

    parser.add_argument(
        "--output-md",
        type=str,
        default="outputs/evaluation/answer_eval_report.md",
        help="Path to save Markdown report.",
    )

    parser.add_argument(
        "--no-fail-exit",
        action="store_true",
        help="Do not exit with code 1 when some cases fail.",
    )

    return parser.parse_args()


def main() -> None:
    """
    Main CLI entrypoint.
    """
    args = parse_args()
    project_root = Path.cwd()

    all_case_reports: List[Dict[str, Any]] = []

    if args.run_cases and args.generation_log_dir:
        raise ValueError("--run-cases and --generation-log-dir are mutually exclusive.")

    if args.run_cases:
        eval_set_path = resolve_eval_set_path(args.eval_set, project_root)
        cases = read_eval_cases(eval_set_path)

        if args.max_cases is not None:
            cases = cases[: args.max_cases]

        print("==========================================")
        print("Answer Evaluation: run-cases mode")
        print("==========================================")
        print(f"[INFO] eval_set: {eval_set_path}")
        print(f"[INFO] config: {args.config}")
        print(f"[INFO] dense_backend: {args.dense_backend}")
        print(f"[INFO] top_k: {args.top_k}")
        print(f"[INFO] candidate_k: {args.candidate_k}")
        print(f"[INFO] cases: {len(cases)}")
        print(f"[INFO] frozen_retrieval_dir: {args.frozen_retrieval_dir}")

        frozen_dir = Path(args.frozen_retrieval_dir) if args.frozen_retrieval_dir else None
        case_output_dir = Path(args.case_output_dir)
        case_output_dir.mkdir(parents=True, exist_ok=True)

        for idx, case in enumerate(cases, start=1):
            if case.get("enabled", True) is False:
                continue

            case_id = case.get("id", f"case_{idx}")
            print(f"\n[{idx}/{len(cases)}] Running answer eval case: {case_id}")
            print(f"Query: {case.get('query')}")

            frozen_path: Optional[Path] = None
            if frozen_dir is not None:
                matches = sorted(frozen_dir.glob(f"*_{case_id}.json"))
                if len(matches) != 1:
                    raise ValueError(
                        f"Expected exactly one frozen retrieval for {case_id}, found {len(matches)}."
                    )
                frozen_path = matches[0]

            try:
                case_report, generation_log, _duration_ms = run_answer_eval_case(
                    case=case,
                    config_path=args.config,
                    top_k=args.top_k,
                    candidate_k=args.candidate_k,
                    dense_backend=args.dense_backend,
                    device=args.device,
                    model_name=args.model_name,
                    generation_backend=args.generation_backend,
                    frozen_retrieval_path=str(frozen_path) if frozen_path else None,
                    max_new_tokens=args.max_new_tokens,
                    repair_attempts=args.repair_attempts,
                    fail_on_repair=args.fail_on_repair,
                    fail_on_fallback=args.fail_on_fallback,
                    save_history=args.save_history,
                )
                generation_log_path = case_output_dir / f"{idx:03d}_{case_id}.json"
                write_json(generation_log_path, generation_log)
                case_report["generation_log_path"] = str(generation_log_path)

            except Exception as error:
                case_report = {
                    "id": case_id,
                    "query": case.get("query"),
                    "question_type": infer_question_type_from_case(case),
                    "passed": False,
                    "failures": [
                        f"pipeline execution failed: {type(error).__name__}: {error}"
                    ],
                    "warnings": [],
                    "answer_char_count": 0,
                    "answer_preview": "",
                    "structured_validation_passed": None,
                    "structured_validation_errors": None,
                    "grounding_validation_passed": None,
                    "grounding_validation_errors": None,
                    "citations": [],
                    "invalid_citations": [],
                    "repair_used": None,
                    "fallback_used": None,
                    "claim_count": None,
                    "unique_evidence_count": None,
                    "used_evidence_ids": [],
                    "used_evidence_categories": [],
                    "has_bhi_card_evidence": False,
                    "has_paper_or_readme_evidence": False,
                }

            all_case_reports.append(case_report)

            status = "PASS" if case_report["passed"] else "FAIL"
            print(f"[{status}] {case_id}")

            if case_report["failures"]:
                for failure in case_report["failures"]:
                    print(f"  - {failure}")

            if case_report["warnings"]:
                for warning in case_report["warnings"]:
                    print(f"  [WARN] {warning}")

        mode = "run_cases"

    elif args.generation_log_dir:
        eval_set_path = resolve_eval_set_path(args.eval_set, project_root)
        cases = read_eval_cases(eval_set_path)
        generation_log_dir = Path(args.generation_log_dir)
        print("==========================================")
        print("Answer Evaluation: directory evaluate-only mode")
        print("==========================================")
        print(f"[INFO] eval_set: {eval_set_path}")
        print(f"[INFO] generation_log_dir: {generation_log_dir}")
        all_case_reports = evaluate_generation_log_directory(
            generation_log_dir,
            cases,
            fail_on_repair=args.fail_on_repair,
            fail_on_fallback=args.fail_on_fallback,
        )
        for case_report in all_case_reports:
            status = "PASS" if case_report["passed"] else "FAIL"
            print(f"[{status}] {case_report['id']}")
        mode = "evaluate_directory"

    else:
        generation_log_path = Path(args.generation_log)

        print("==========================================")
        print("Answer Evaluation: evaluate-only mode")
        print("==========================================")
        print(f"[INFO] generation_log: {generation_log_path}")

        generation_log = read_json(generation_log_path)

        case = {
            "id": "latest_generation",
            "query": generation_log.get("query"),
            "_generation_log_path": str(generation_log_path),
        }

        case_report = evaluate_generation_log(
            generation_log=generation_log,
            case=case,
            fail_on_repair=args.fail_on_repair,
            fail_on_fallback=args.fail_on_fallback,
        )

        all_case_reports.append(case_report)

        status = "PASS" if case_report["passed"] else "FAIL"
        print(f"[{status}] latest_generation")

        if case_report["failures"]:
            for failure in case_report["failures"]:
                print(f"  - {failure}")

        if case_report["warnings"]:
            for warning in case_report["warnings"]:
                print(f"  [WARN] {warning}")

        mode = "evaluate_only"

    total = len(all_case_reports)
    passed = sum(1 for item in all_case_reports if item["passed"])
    failed = total - passed

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "summary": {
            "total_cases": total,
            "passed_cases": passed,
            "failed_cases": failed,
            "pass_rate": passed / total if total else 0.0,
        },
        "runner": {
            "mode": mode,
            "config": args.config,
            "dense_backend": args.dense_backend,
            "top_k": args.top_k,
            "candidate_k": args.candidate_k,
            "generation_backend": args.generation_backend,
            "frozen_retrieval_dir": args.frozen_retrieval_dir,
            "generation_log_dir": args.generation_log_dir,
            "fail_on_repair": args.fail_on_repair,
            "fail_on_fallback": args.fail_on_fallback,
        },
        "cases": all_case_reports,
    }
    report["diagnostics"] = build_aggregate_diagnostics(all_case_reports)

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)

    write_json(output_json, report)
    write_text(output_md, build_markdown_report(report))

    print("\n==============================")
    print("Answer evaluation completed")
    print("==============================")
    print(f"Total cases: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Pass rate: {report['summary']['pass_rate']:.2%}")
    print(f"JSON report: {output_json}")
    print(f"Markdown report: {output_md}")

    if failed > 0 and not args.no_fail_exit:
        sys.exit(1)


if __name__ == "__main__":
    main()

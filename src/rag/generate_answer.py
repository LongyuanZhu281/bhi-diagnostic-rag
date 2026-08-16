from __future__ import annotations

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config_loader import load_rag_config
from src.providers.generation_provider import (
    GenerationProvider,
    GenerationResult,
    build_generation_request_config,
    resolve_generation_provider,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_PROMPT_PATH = PROJECT_ROOT / "data" / "rag_outputs" / "latest_prompt.md"
DEFAULT_RETRIEVAL_PATH = PROJECT_ROOT / "data" / "rag_outputs" / "latest_retrieval.json"
DEFAULT_ANSWER_PATH = PROJECT_ROOT / "data" / "rag_outputs" / "latest_answer.md"
DEFAULT_GENERATION_LOG_PATH = PROJECT_ROOT / "data" / "rag_outputs" / "latest_generation.json"

DEFAULT_MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_MAX_NEW_TOKENS = 900
DEFAULT_REPAIR_MAX_NEW_TOKENS = 900
DEFAULT_MAX_PROMPT_TOKENS = 24576

CITATION_PATTERN = re.compile(r"\[(E\d+)\]", flags=re.IGNORECASE)

METRIC_CN_LABELS = {
    "S_Imp": "影响力",
    "impact": "影响力",
    "S_Disc": "能力区分度",
    "capability discrimination": "能力区分度",
    "S_Sat": "抗饱和性",
    "anti-saturation": "抗饱和性",
}


# ============================================================
# Basic IO
# ============================================================

def read_text(path: str | Path) -> str:
    """
    Read text from a UTF-8 file.
    """
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        return f.read()


def write_text(text: str, path: str | Path) -> None:
    """
    Write text to a UTF-8 file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def read_json(path: str | Path) -> dict[str, Any]:
    """
    Read JSON from a file.
    """
    path = Path(path)

    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(record: dict[str, Any], path: str | Path) -> None:
    """
    Write JSON to a file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)


# ============================================================
# Config and path resolution
# ============================================================

def get_device(device_arg: str = "auto") -> str:
    """
    Resolve device setting.
    """
    if device_arg == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"

    return device_arg


def safe_get_section(config: dict[str, Any], section_name: str) -> dict[str, Any]:
    """
    Safely read a config section.
    """
    section = config.get(section_name, {})

    if isinstance(section, dict):
        return section

    return {}


def resolve_path(
    cli_value: str | None,
    config_value: Any,
    default_path: Path,
) -> Path:
    """
    Resolve a path from CLI argument, config value, or default.
    """
    if cli_value:
        return Path(cli_value)

    if config_value:
        return Path(config_value)

    return default_path


def resolve_model_name(
    cli_model_name: str | None,
    rag_config: dict[str, Any],
) -> str:
    """
    Resolve generation model name.
    """
    if cli_model_name:
        return cli_model_name

    generation_config = safe_get_section(rag_config, "generation")

    for key in ["model_name", "generation_model_name", "llm_model_name"]:
        if generation_config.get(key):
            return str(generation_config[key])

    model_config = safe_get_section(rag_config, "model")

    for key in ["model_name", "generation_model_name", "llm_model_name"]:
        if model_config.get(key):
            return str(model_config[key])

    return DEFAULT_MODEL_NAME


def resolve_max_new_tokens(
    cli_max_new_tokens: int | None,
    retrieval_package: dict[str, Any],
    rag_config: dict[str, Any],
    generation_backend: str | None = None,
) -> tuple[int, str]:
    """
    Resolve max_new_tokens from CLI, backend/question config, retrieval, or default.
    """
    if cli_max_new_tokens is not None:
        return int(cli_max_new_tokens), "manual_cli"

    generation_config_from_retrieval = retrieval_package.get("generation_config", {})
    generation_config = safe_get_section(rag_config, "generation")
    backend = str(
        generation_backend or generation_config.get("backend") or "local_hf"
    ).strip().lower()

    question_type = None
    if isinstance(generation_config_from_retrieval, dict):
        question_type = generation_config_from_retrieval.get("question_type")

    backend_limits = generation_config.get("backend_max_new_tokens", {})
    if isinstance(backend_limits, dict):
        selected_limits = backend_limits.get(backend)
        if isinstance(selected_limits, dict):
            key = (
                "comparison_max_new_tokens"
                if question_type == "benchmark_comparison"
                else "default_max_new_tokens"
            )
            if selected_limits.get(key) is not None:
                return (
                    int(selected_limits[key]),
                    f"config_generation.backend_max_new_tokens.{backend}.{key}",
                )

    if isinstance(generation_config_from_retrieval, dict):
        value = generation_config_from_retrieval.get("recommended_max_new_tokens")

        if value is not None:
            return int(value), "retrieval_generation_config"

    for key in ["max_new_tokens", "default_max_new_tokens"]:
        if generation_config.get(key) is not None:
            return int(generation_config[key]), f"config_generation.{key}"

    return DEFAULT_MAX_NEW_TOKENS, "default"


def resolve_max_prompt_tokens(
    tokenizer: AutoTokenizer,
    model: AutoModelForCausalLM,
    max_new_tokens: int,
) -> int:
    """
    Resolve max prompt tokens while leaving room for generated tokens.
    """
    model_max_positions = getattr(model.config, "max_position_embeddings", None)

    if model_max_positions is None:
        tokenizer_model_max = getattr(tokenizer, "model_max_length", None)

        if isinstance(tokenizer_model_max, int) and tokenizer_model_max < 1_000_000:
            model_max_positions = tokenizer_model_max

    if model_max_positions is None:
        return DEFAULT_MAX_PROMPT_TOKENS

    max_prompt_tokens = int(model_max_positions) - int(max_new_tokens) - 32

    return max(1024, min(DEFAULT_MAX_PROMPT_TOKENS, max_prompt_tokens))


# ============================================================
# Evidence helpers
# ============================================================

def normalize_evidence_id(value: Any) -> str:
    """
    Normalize evidence id to uppercase format, such as E1.
    """
    if value is None:
        return ""

    text = str(value).strip().upper()
    text = text.replace("[", "").replace("]", "")

    match = re.search(r"E\d+", text)

    if not match:
        return ""

    return match.group(0)


def extract_available_evidence_ids(
    retrieval_package: dict[str, Any],
) -> list[str]:
    """
    Extract available evidence ids from retrieval package.
    """
    grounding_policy = retrieval_package.get("grounding_policy", {})

    if isinstance(grounding_policy, dict):
        evidence_ids = grounding_policy.get("available_evidence_ids")

        if isinstance(evidence_ids, list) and evidence_ids:
            return [
                normalize_evidence_id(item)
                for item in evidence_ids
                if normalize_evidence_id(item)
            ]

    evidence_manifest = retrieval_package.get("evidence_manifest", [])

    if isinstance(evidence_manifest, list):
        ids = []

        for item in evidence_manifest:
            if isinstance(item, dict) and item.get("evidence_id"):
                evidence_id = normalize_evidence_id(item["evidence_id"])

                if evidence_id:
                    ids.append(evidence_id)

        if ids:
            return ids

    results = retrieval_package.get("results", [])
    ids = []

    if isinstance(results, list):
        for index, item in enumerate(results, start=1):
            if isinstance(item, dict):
                evidence_id = normalize_evidence_id(item.get("evidence_id", f"E{index}"))

                if evidence_id:
                    ids.append(evidence_id)

    return ids


def build_evidence_lookup(
    retrieval_package: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    """
    Build evidence id -> evidence metadata lookup.
    """
    lookup: dict[str, dict[str, Any]] = {}

    results = retrieval_package.get("results", [])

    if isinstance(results, list):
        for index, item in enumerate(results, start=1):
            if not isinstance(item, dict):
                continue

            evidence_id = normalize_evidence_id(item.get("evidence_id", f"E{index}"))

            if evidence_id:
                lookup[evidence_id] = item

    evidence_manifest = retrieval_package.get("evidence_manifest", [])

    if isinstance(evidence_manifest, list):
        for item in evidence_manifest:
            if not isinstance(item, dict):
                continue

            evidence_id = normalize_evidence_id(item.get("evidence_id"))

            if not evidence_id:
                continue

            if evidence_id not in lookup:
                lookup[evidence_id] = item
            else:
                lookup[evidence_id] = {
                    **item,
                    **lookup[evidence_id],
                }

    return lookup


def get_explicit_target_benchmarks(retrieval_package: dict[str, Any]) -> set[str]:
    """Return normalized explicitly detected benchmarks, if any."""
    values = retrieval_package.get("detected_benchmarks")
    if not isinstance(values, list):
        values = retrieval_package.get("target_benchmarks")
    if not isinstance(values, list):
        return set()
    return {str(value).strip().casefold() for value in values if str(value).strip()}


def evidence_matches_explicit_targets(
    evidence_id: str,
    evidence_lookup: dict[str, dict[str, Any]],
    targets: set[str],
) -> bool:
    """Prevent target claims from borrowing evidence from unrelated benchmarks."""
    if not targets:
        return True
    item = get_evidence_item(evidence_id, evidence_lookup)
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    benchmark_name = item.get("benchmark_name") or metadata.get("benchmark_name")
    return str(benchmark_name or "").strip().casefold() in targets


def target_safe_evidence_ids(retrieval_package: dict[str, Any]) -> list[str]:
    """Return all evidence IDs for global queries, or only explicit-target IDs."""
    available = extract_available_evidence_ids(retrieval_package)
    targets = get_explicit_target_benchmarks(retrieval_package)
    if not targets:
        return available
    lookup = build_evidence_lookup(retrieval_package)
    return [
        evidence_id for evidence_id in available
        if evidence_matches_explicit_targets(evidence_id, lookup, targets)
    ]


def get_evidence_item(
    evidence_id: str,
    evidence_lookup: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """
    Get one evidence item from lookup.
    """
    normalized_id = normalize_evidence_id(evidence_id)

    return evidence_lookup.get(normalized_id, {})


def get_evidence_category(
    evidence_id: str,
    evidence_lookup: dict[str, dict[str, Any]],
) -> str:
    """
    Get evidence content category.
    """
    item = get_evidence_item(evidence_id, evidence_lookup)

    return str(item.get("content_category", "unknown"))


def get_evidence_doc_type(
    evidence_id: str,
    evidence_lookup: dict[str, dict[str, Any]],
) -> str:
    """
    Get evidence document type.
    """
    item = get_evidence_item(evidence_id, evidence_lookup)

    return str(item.get("doc_type", "unknown"))


def get_evidence_chunk_type(
    evidence_id: str,
    evidence_lookup: dict[str, dict[str, Any]],
) -> str:
    """
    Get evidence chunk type.
    """
    item = get_evidence_item(evidence_id, evidence_lookup)

    return str(item.get("chunk_type", "unknown"))


def is_bhi_card_evidence(
    evidence_id: str,
    evidence_lookup: dict[str, dict[str, Any]],
) -> bool:
    """
    Check whether evidence is a BHI structured card.
    """
    category = get_evidence_category(evidence_id, evidence_lookup)
    doc_type = get_evidence_doc_type(evidence_id, evidence_lookup)
    chunk_type = get_evidence_chunk_type(evidence_id, evidence_lookup)

    return (
        category in {"bhi_metrics", "benchmark_card"}
        or doc_type == "bhi_structured_card"
        or chunk_type == "benchmark_card"
    )


def is_paper_or_readme_evidence(
    evidence_id: str,
    evidence_lookup: dict[str, dict[str, Any]],
) -> bool:
    """
    Check whether evidence comes from paper or README.
    """
    doc_type = get_evidence_doc_type(evidence_id, evidence_lookup)

    return doc_type in {"paper", "github_readme", "project_page"}


def truncate_text(text: str, max_chars: int) -> str:
    """
    Truncate long text for generation prompts.
    """
    text = str(text).strip()

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "\n...[truncated]"


def build_evidence_context_for_structured_generation(
    retrieval_package: dict[str, Any],
    max_chars_per_evidence: int = 1300,
) -> str:
    """
    Build compact evidence context for structured grounded generation.
    """
    results = retrieval_package.get("results", [])

    if not isinstance(results, list):
        return ""

    blocks = []

    for index, item in enumerate(results, start=1):
        if not isinstance(item, dict):
            continue

        evidence_id = normalize_evidence_id(item.get("evidence_id", f"E{index}"))
        content_category = item.get("content_category", "unknown")
        chunk_type = item.get("chunk_type", "unknown")
        doc_type = item.get("doc_type", "unknown")
        benchmark_name = item.get("benchmark_name", "N/A")
        source_title = item.get("source_title", "N/A")
        page_number = item.get("page_number", "N/A")
        text = truncate_text(str(item.get("text", "")), max_chars=max_chars_per_evidence)

        block = f"""
[{evidence_id}]
benchmark_name: {benchmark_name}
content_category: {content_category}
chunk_type: {chunk_type}
doc_type: {doc_type}
source_title: {source_title}
page_number: {page_number}
content:
{text}
""".strip()

        blocks.append(block)

    return "\n\n---\n\n".join(blocks)


def build_source_list_markdown(
    used_evidence_ids: list[str],
    retrieval_package: dict[str, Any],
) -> str:
    """
    Build user-facing source list from used evidence ids.
    """
    lookup = build_evidence_lookup(retrieval_package)
    unique_ids = []

    for evidence_id in used_evidence_ids:
        evidence_id = normalize_evidence_id(evidence_id)

        if evidence_id and evidence_id not in unique_ids:
            unique_ids.append(evidence_id)

    lines = []

    for evidence_id in unique_ids:
        item = lookup.get(evidence_id, {})
        source_title = item.get("source_title", "N/A")
        content_category = item.get("content_category", "unknown")
        doc_type = item.get("doc_type", "unknown")
        page_number = item.get("page_number", None)

        page_text = ""
        if page_number not in {None, "N/A", ""}:
            page_text = f", page {page_number}"

        lines.append(
            f"- [{evidence_id}] {source_title} ({doc_type}, {content_category}{page_text})"
        )

    if not lines:
        return ""

    return "## Sources\n\n" + "\n".join(lines)


# ============================================================
# Citation validation helpers
# ============================================================

def extract_citations(text: str) -> list[str]:
    """
    Extract evidence citations such as E1, E2 from rendered answer text.
    """
    citations = CITATION_PATTERN.findall(text)

    return [normalize_evidence_id(citation) for citation in citations if normalize_evidence_id(citation)]


def find_invalid_citations(
    answer: str,
    available_evidence_ids: list[str],
) -> list[str]:
    """
    Find citations that are not in available evidence ids.
    """
    available = set(normalize_evidence_id(item) for item in available_evidence_ids)
    used = set(extract_citations(answer))

    return sorted(used - available)


def is_probably_factual_line(line: str) -> bool:
    """
    Heuristic for identifying answer lines that should usually have citations.
    """
    stripped = line.strip()

    if not stripped:
        return False

    if stripped.startswith("#"):
        return False

    if stripped.startswith("```"):
        return False

    if stripped.startswith("- [E"):
        return False

    if stripped.lower().startswith("## sources"):
        return False

    if len(stripped) < 20:
        return False

    metadata_prefixes = {
        "- model_name:",
        "- device:",
        "- prompt_path:",
        "- retrieval_path:",
        "- max_new_tokens:",
        "- max_new_tokens_source:",
        "- repair_used:",
        "- fallback_used:",
        "- structured_validation:",
        "- grounding_validation:",
    }

    lower = stripped.lower()

    if any(lower.startswith(prefix) for prefix in metadata_prefixes):
        return False

    return True


def find_uncited_factual_lines(answer: str) -> list[str]:
    """
    Find likely factual lines without evidence citations.
    """
    uncited = []

    for line in answer.splitlines():
        stripped = line.strip()

        if not is_probably_factual_line(stripped):
            continue

        if not extract_citations(stripped):
            uncited.append(stripped)

    return uncited


def validate_rendered_answer(
    answer: str,
    available_evidence_ids: list[str],
    require_line_citations: bool = True,
) -> dict[str, Any]:
    """
    Validate final rendered markdown answer.
    """
    citations = extract_citations(answer)
    invalid_citations = find_invalid_citations(
        answer=answer,
        available_evidence_ids=available_evidence_ids,
    )
    uncited_factual_lines = (
        find_uncited_factual_lines(answer)
        if require_line_citations
        else []
    )

    errors = []

    if not citations:
        errors.append("missing_evidence_citations")

    if invalid_citations:
        errors.append("invalid_evidence_citations")

    if uncited_factual_lines:
        errors.append("uncited_factual_lines")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "available_evidence_ids": available_evidence_ids,
        "citations": citations,
        "unique_citations": sorted(set(citations)),
        "invalid_citations": invalid_citations,
        "uncited_factual_lines": uncited_factual_lines,
    }


# ============================================================
# Structured JSON parsing
# ============================================================

def strip_json_code_fence(text: str) -> str:
    """
    Remove common JSON markdown fences.
    """
    text = text.strip()

    if text.startswith("```json"):
        text = text[len("```json"):].strip()

    if text.startswith("```"):
        text = text[len("```"):].strip()

    if text.endswith("```"):
        text = text[:-3].strip()

    return text


def extract_json_object_text(text: str) -> str | None:
    """
    Extract the first JSON object from model output.
    """
    text = strip_json_code_fence(text)

    if text.startswith("{") and text.endswith("}"):
        return text

    start = text.find("{")
    end = text.rfind("}")

    if start == -1 or end == -1 or end <= start:
        return None

    return text[start:end + 1]


def parse_json_object(text: str) -> dict[str, Any] | None:
    """
    Parse a JSON object from model text.
    """
    json_text = extract_json_object_text(text)

    if not json_text:
        return None

    try:
        record = json.loads(json_text)
    except json.JSONDecodeError:
        return None

    if not isinstance(record, dict):
        return None

    return record


def normalize_evidence_ids_list(value: Any) -> list[str]:
    """
    Normalize a list-like evidence_ids field.
    """
    if value is None:
        return []

    if isinstance(value, str):
        raw_items = re.findall(r"E\d+", value, flags=re.IGNORECASE)

        if raw_items:
            normalized = []
            for item in raw_items:
                evidence_id = normalize_evidence_id(item)
                if evidence_id and evidence_id not in normalized:
                    normalized.append(evidence_id)
            return normalized

        evidence_id = normalize_evidence_id(value)
        return [evidence_id] if evidence_id else []

    if isinstance(value, list):
        normalized = []

        for item in value:
            evidence_id = normalize_evidence_id(item)

            if evidence_id and evidence_id not in normalized:
                normalized.append(evidence_id)

        return normalized

    return []


def normalize_claim_text(value: Any) -> str:
    """
    Normalize claim text.
    """
    if value is None:
        return ""

    text = str(value).strip()
    # evidence_ids are authoritative; remove only canonical model-written
    # evidence groups and leave ordinary bracketed prose untouched.
    text = re.sub(
        r"\[\s*E\d+(?:\s*,\s*E\d+)*\s*\]",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s+", " ", text)

    return text


def normalize_structured_answer_record(
    record: dict[str, Any],
) -> dict[str, Any]:
    """
    Normalize model-produced structured answer JSON.
    """
    conclusion_raw = record.get("conclusion", {})

    if isinstance(conclusion_raw, str):
        conclusion = {
            "text": normalize_claim_text(conclusion_raw),
            "evidence_ids": [],
        }
    elif isinstance(conclusion_raw, dict):
        conclusion = {
            "text": normalize_claim_text(conclusion_raw.get("text")),
            "evidence_ids": normalize_evidence_ids_list(conclusion_raw.get("evidence_ids")),
        }
    else:
        conclusion = {
            "text": "",
            "evidence_ids": [],
        }

    claims_raw = record.get("claims", [])

    if not isinstance(claims_raw, list):
        claims_raw = []

    claims = []

    for item in claims_raw:
        if isinstance(item, str):
            claim = {
                "text": normalize_claim_text(item),
                "evidence_ids": [],
                "role": "reason",
            }
        elif isinstance(item, dict):
            claim = {
                "text": normalize_claim_text(item.get("text")),
                "evidence_ids": normalize_evidence_ids_list(item.get("evidence_ids")),
                "role": normalize_claim_text(item.get("role")) or "reason",
            }
        else:
            continue

        if claim["text"]:
            claims.append(claim)

    return {
        "answer_language": normalize_claim_text(record.get("answer_language")),
        "conclusion": conclusion,
        "claims": claims,
    }


# ============================================================
# Answer quality validation
# ============================================================

def get_question_type(retrieval_package: dict[str, Any]) -> str:
    """
    Get question type from retrieval package.
    """
    question_type = retrieval_package.get("preliminary_question_type")

    if question_type:
        return str(question_type)

    metric_diagnosis = retrieval_package.get("metric_diagnosis", {})

    if isinstance(metric_diagnosis, dict) and metric_diagnosis.get("question_type"):
        return str(metric_diagnosis["question_type"])

    return "general_evidence_question"


def get_raw_query_intents(retrieval_package: dict[str, Any]) -> list[str]:
    """
    Get raw query intents from retrieval package.
    """
    raw_intents = retrieval_package.get("raw_query_intents")

    if isinstance(raw_intents, list):
        return [str(item) for item in raw_intents]

    query_intents = retrieval_package.get("query_intents", {})

    if isinstance(query_intents, dict):
        raw = query_intents.get("raw_intents")

        if isinstance(raw, list):
            return [str(item) for item in raw]

        return [
            key
            for key, value in query_intents.items()
            if isinstance(value, bool) and value
        ]

    return []


def collect_used_evidence_ids_from_structured_answer(
    record: dict[str, Any],
) -> list[str]:
    """
    Collect all evidence ids used by structured answer.
    """
    used = []

    conclusion = record.get("conclusion", {})

    if isinstance(conclusion, dict):
        for evidence_id in conclusion.get("evidence_ids", []):
            evidence_id = normalize_evidence_id(evidence_id)

            if evidence_id and evidence_id not in used:
                used.append(evidence_id)

    for claim in record.get("claims", []):
        if not isinstance(claim, dict):
            continue

        for evidence_id in claim.get("evidence_ids", []):
            evidence_id = normalize_evidence_id(evidence_id)

            if evidence_id and evidence_id not in used:
                used.append(evidence_id)

    return used


def count_unique_evidence_ids_in_record(record: dict[str, Any]) -> int:
    """
    Count unique evidence ids used by structured answer.
    """
    used = collect_used_evidence_ids_from_structured_answer(record)

    return len(set(used))


def count_claims(record: dict[str, Any]) -> int:
    """
    Count claims in structured answer.
    """
    claims = record.get("claims", [])

    if not isinstance(claims, list):
        return 0

    return len([claim for claim in claims if isinstance(claim, dict) and claim.get("text")])


def get_used_evidence_ids_from_record(record: dict[str, Any]) -> list[str]:
    """
    Get evidence ids used by conclusion and claims.
    """
    return collect_used_evidence_ids_from_structured_answer(record)


def build_answer_quality_requirements(
    retrieval_package: dict[str, Any],
) -> dict[str, Any]:
    """
    Build answer quality requirements based on question type and intents.
    """
    question_type = get_question_type(retrieval_package)
    raw_intents = get_raw_query_intents(retrieval_package)
    raw_intent_set = {intent.lower() for intent in raw_intents}
    explicit_targets = get_explicit_target_benchmarks(retrieval_package)

    is_single_target_bhi_identity = (
        len(explicit_targets) == 1
        and "identity" in raw_intent_set
        and bool(raw_intent_set & {"bhi", "bhi_explain", "bhi_metrics", "metric_diagnosis"})
    )

    is_bhi_diagnostic_question = question_type in {
        "single_benchmark_high_score",
        "single_benchmark_low_score",
        "benchmark_comparison",
    } or is_single_target_bhi_identity

    is_bhi_intent = (
        is_bhi_diagnostic_question
        or "bhi_explain" in raw_intent_set
        or "bhi_metrics" in raw_intent_set
    )

    if is_bhi_diagnostic_question:
        min_claims = 3
        min_unique_evidence_ids = 3 if question_type == "benchmark_comparison" else 2
    elif "citation" in raw_intent_set:
        min_claims = 1
        min_unique_evidence_ids = 1
    elif "dataset_usage" in raw_intent_set or "dataset" in raw_intent_set:
        min_claims = 1
        min_unique_evidence_ids = 1
    elif "authors" in raw_intent_set or "authors_affiliations" in raw_intent_set:
        min_claims = 1
        min_unique_evidence_ids = 1
    else:
        min_claims = 2
        min_unique_evidence_ids = 2

    return {
        "question_type": question_type,
        "raw_query_intents": raw_intents,
        "is_bhi_intent": is_bhi_intent,
        "is_bhi_diagnostic_question": is_bhi_diagnostic_question,
        "min_claims": min_claims,
        "min_unique_evidence_ids": min_unique_evidence_ids,
        "require_bhi_card_evidence": is_bhi_intent,
        "require_paper_or_readme_evidence": is_bhi_diagnostic_question,
        "quality_rules": [
            "For BHI diagnostic questions, produce at least 3 claims.",
            "For single-benchmark BHI diagnostics, use complementary BHI-card and official descriptive evidence; two strong sources are sufficient.",
            "For benchmark comparisons, use at least 3 unique evidence ids.",
            "For BHI diagnostic questions, cite the BHI structured card for metric-direction claims.",
            "For BHI diagnostic questions, cite paper or README evidence for concrete benchmark-design claims.",
            "Do not rely only on the BHI card for the full answer.",
        ],
    }


def validate_answer_quality(
    record: dict[str, Any],
    retrieval_package: dict[str, Any],
    available_evidence_ids: list[str],
) -> dict[str, Any]:
    """
    Validate answer quality beyond basic citation validity.
    """
    requirements = build_answer_quality_requirements(retrieval_package)
    evidence_lookup = build_evidence_lookup(retrieval_package)

    errors = []

    claim_count = count_claims(record)
    unique_evidence_count = count_unique_evidence_ids_in_record(record)
    used_evidence_ids = get_used_evidence_ids_from_record(record)

    if claim_count < requirements["min_claims"]:
        errors.append("too_few_claims")

    if unique_evidence_count < requirements["min_unique_evidence_ids"]:
        errors.append("too_few_unique_evidence_ids")

    has_bhi_card = any(
        is_bhi_card_evidence(evidence_id, evidence_lookup)
        for evidence_id in used_evidence_ids
    )

    has_paper_or_readme = any(
        is_paper_or_readme_evidence(evidence_id, evidence_lookup)
        for evidence_id in used_evidence_ids
    )

    if requirements["require_bhi_card_evidence"] and not has_bhi_card:
        errors.append("missing_bhi_card_evidence")

    if requirements["require_paper_or_readme_evidence"] and not has_paper_or_readme:
        errors.append("missing_paper_or_readme_evidence")

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "requirements": requirements,
        "claim_count": claim_count,
        "unique_evidence_count": unique_evidence_count,
        "used_evidence_ids": used_evidence_ids,
        "has_bhi_card_evidence": has_bhi_card,
        "has_paper_or_readme_evidence": has_paper_or_readme,
    }


def evidence_benchmark_name(item: Any) -> str:
    """Return a normalized benchmark identity from an evidence record."""
    if not isinstance(item, dict):
        return ""
    metadata = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
    return str(item.get("benchmark_name") or metadata.get("benchmark_name") or "").strip().casefold()


def detect_unambiguous_claim_benchmarks(
    text: str,
    retrieval_package: dict[str, Any],
) -> set[str]:
    """Detect known benchmark identities in one claim, resolving alias overlap."""
    evidence_lookup = build_evidence_lookup(retrieval_package)
    canonical_names = sorted(
        {evidence_benchmark_name(item) for item in evidence_lookup.values() if evidence_benchmark_name(item)},
        key=lambda value: (-len(value), value),
    )
    aliases: list[tuple[str, str]] = []
    for canonical in canonical_names:
        aliases.append((canonical, canonical))
        words = re.findall(r"[a-z0-9]+", canonical, flags=re.IGNORECASE)
        if len(words) >= 2:
            acronym = "".join(word[0] for word in words)
            if len(acronym) >= 2:
                aliases.append((acronym, canonical))

    occupied: list[tuple[int, int]] = []
    detected: set[str] = set()
    for alias, canonical in sorted(aliases, key=lambda row: (-len(row[0]), row[0])):
        pattern = re.compile(rf"(?<!\w){re.escape(alias)}(?!\w)", flags=re.IGNORECASE)
        for match in pattern.finditer(text):
            span = match.span()
            if any(span[0] < end and start < span[1] for start, end in occupied):
                continue
            occupied.append(span)
            detected.add(canonical)
    return detected


def filter_single_benchmark_claim_evidence(
    record: dict[str, Any] | None,
    retrieval_package: dict[str, Any],
) -> dict[str, Any] | None:
    """Remove citations belonging to other benchmarks from unambiguous claims."""
    if record is None:
        return None
    evidence_lookup = build_evidence_lookup(retrieval_package)
    claims = record.get("claims", [])
    if not isinstance(claims, list):
        return record

    for claim in claims:
        if not isinstance(claim, dict):
            continue
        evidence_ids = normalize_evidence_ids_list(claim.get("evidence_ids", []))
        claim["evidence_ids"] = evidence_ids
        named_benchmarks = detect_unambiguous_claim_benchmarks(
            text=str(claim.get("text", "")),
            retrieval_package=retrieval_package,
        )
        if len(named_benchmarks) != 1:
            continue
        expected = next(iter(named_benchmarks))
        if not any(
            evidence_benchmark_name(evidence_lookup.get(evidence_id)) == expected
            for evidence_id in evidence_ids
        ):
            # Preserve the prior validation/repair behavior when no matching
            # evidence was supplied at all.
            continue
        claim["evidence_ids"] = [
            evidence_id
            for evidence_id in evidence_ids
            if evidence_benchmark_name(evidence_lookup.get(evidence_id)) in {"", expected}
        ]
    return record


def validate_structured_answer_record(
    record: dict[str, Any] | None,
    available_evidence_ids: list[str],
    retrieval_package: dict[str, Any],
) -> dict[str, Any]:
    """
    Validate structured claim JSON before rendering.
    """
    errors = []

    if record is None:
        return {
            "passed": False,
            "errors": ["invalid_json"],
            "invalid_evidence_ids": [],
            "missing_evidence_items": [],
            "benchmark_evidence_mismatches": [],
            "quality_validation": None,
        }

    available = set(normalize_evidence_id(item) for item in available_evidence_ids)

    conclusion = record.get("conclusion", {})
    claims = record.get("claims", [])

    invalid_ids = []
    missing_evidence_items = []
    benchmark_evidence_mismatches = []

    if not isinstance(conclusion, dict) or not conclusion.get("text"):
        errors.append("missing_conclusion")

    if isinstance(conclusion, dict):
        conclusion_ids = conclusion.get("evidence_ids", [])

        if not conclusion_ids:
            missing_evidence_items.append("conclusion")

        for evidence_id in conclusion_ids:
            if evidence_id not in available:
                invalid_ids.append(evidence_id)

    if not claims:
        errors.append("missing_claims")

    for index, claim in enumerate(claims, start=1):
        text = claim.get("text", "")
        evidence_ids = claim.get("evidence_ids", [])

        if not text:
            errors.append(f"empty_claim_text_{index}")

        if not evidence_ids:
            missing_evidence_items.append(f"claim_{index}")

        for evidence_id in evidence_ids:
            if evidence_id not in available:
                invalid_ids.append(evidence_id)

        named_benchmarks = detect_unambiguous_claim_benchmarks(
            text=text,
            retrieval_package=retrieval_package,
        )
        if len(named_benchmarks) == 1 and evidence_ids:
            expected_benchmark = next(iter(named_benchmarks))
            evidence_lookup = build_evidence_lookup(retrieval_package)
            has_matching_evidence = any(
                evidence_benchmark_name(evidence_lookup.get(evidence_id, "")) == expected_benchmark
                for evidence_id in evidence_ids
            )
            if not has_matching_evidence:
                benchmark_evidence_mismatches.append({
                    "claim_index": index,
                    "benchmark_name": expected_benchmark,
                })

    invalid_ids = sorted(set(invalid_ids))

    if invalid_ids:
        errors.append("invalid_evidence_ids")

    if missing_evidence_items:
        errors.append("missing_evidence_ids")

    if benchmark_evidence_mismatches:
        errors.append("benchmark_evidence_mismatch")

    quality_validation = None

    if not errors:
        quality_validation = validate_answer_quality(
            record=record,
            retrieval_package=retrieval_package,
            available_evidence_ids=available_evidence_ids,
        )

        if not quality_validation["passed"]:
            errors.extend(quality_validation["errors"])

    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "invalid_evidence_ids": invalid_ids,
        "missing_evidence_items": missing_evidence_items,
        "benchmark_evidence_mismatches": benchmark_evidence_mismatches,
        "quality_validation": quality_validation,
    }


# ============================================================
# Prompt builders for structured generation
# ============================================================

def query_uses_chinese(query: str) -> bool:
    """Return whether the query contains CJK Unified Ideographs."""
    return any("\u4e00" <= char <= "\u9fff" for char in str(query))


def build_qualitative_answer_rules(retrieval_package: dict[str, Any]) -> list[str]:
    """Build narrow, query-shaped UX and evidence rules for grounded generation."""
    query = str(retrieval_package.get("query", ""))
    query_lower = query.lower()
    question_type = get_question_type(retrieval_package)
    targets = get_explicit_target_benchmarks(retrieval_package)
    rules = [
        "Write entirely in the user's language; never mix a Chinese heading or prefix into an English answer.",
        "Treat BHI structured cards as the primary evidence for measured benchmark-health diagnoses.",
        "Use papers, READMEs, and project pages only as benchmark-design context unless they explicitly state a causal relationship.",
        "Do not claim that a design feature caused a BHI result. Use calibrated phrasing such as 'provides context', 'is consistent with', or 'may help explain'.",
        "Do not invent metric formulas, benchmark facts, rankings, or causal explanations.",
    ]

    if question_type == "global_bhi_query":
        card_targets = []
        for item in retrieval_package.get("evidence_manifest", []):
            if not isinstance(item, dict):
                continue
            if str(item.get("doc_type", "")) != "bhi_structured_card" and str(item.get("content_category", "")) not in {"bhi_metrics", "benchmark_card"}:
                continue
            benchmark = str(item.get("benchmark_name", "")).strip()
            if benchmark and benchmark not in card_targets:
                card_targets.append(benchmark)
        rules.append(
            "For this global BHI question, the full configured demo universe was ranked deterministically from its structured BHI cards; "
            f"the selected top card-backed benchmark names available for citation are: {card_targets}."
        )
        rules.append("Do not turn benchmark names mentioned inside papers into recommendation or ranking candidates.")

    if any(term in query_lower for term in ("simple terms", "plain language", "not an evaluation expert")):
        rules.append("Start with one short everyday analogy, then explain briefly without specialist jargon.")

    if not targets and any(term in query_lower for term in ("which benchmark should i use", "recommend for my model")):
        rules.append(
            "The request is underspecified: give a conditional mapping for coding, factuality, long-context, reasoning, and multimodal goals, then ask which goal matters most; do not choose one arbitrary benchmark."
        )

    if not targets and any(term in query_lower for term in ("best llm benchmark", "best benchmark in the world", "best llm benchmark in the world")):
        rules.append("State clearly that there is no universal best benchmark; the best choice depends on the evaluation objective.")

    return rules

def build_structured_generation_prompt(
    retrieval_package: dict[str, Any],
) -> str:
    """
    Build prompt asking the model to output structured claim JSON.
    """
    query = retrieval_package.get("query", "")
    internal_bhi_signal = retrieval_package.get("internal_bhi_signal", {})
    evidence_highlights = retrieval_package.get("evidence_highlights", {})
    relevant_metric_glossary = retrieval_package.get("relevant_metric_glossary", {})
    answer_focus_policy = retrieval_package.get("answer_focus_policy", {})
    grounding_policy = retrieval_package.get("grounding_policy", {})
    global_bhi_comparison = retrieval_package.get("global_bhi_comparison")
    evidence_manifest = retrieval_package.get("evidence_manifest", [])
    available_evidence_ids = extract_available_evidence_ids(retrieval_package)
    evidence_context = build_evidence_context_for_structured_generation(retrieval_package)
    quality_requirements = build_answer_quality_requirements(retrieval_package)
    qualitative_rules = build_qualitative_answer_rules(retrieval_package)
    answer_language = "Chinese" if query_uses_chinese(query) else "English"

    prompt = f"""
You are a structured grounded-answer planner.

The user query is:
{query}

Your task:
Generate a compact JSON object. Do NOT generate the final markdown answer.
The program will render citations automatically from your evidence_ids.

Available evidence ids:
{json.dumps(available_evidence_ids, ensure_ascii=False, indent=2)}

Answer quality requirements:
{json.dumps(quality_requirements, ensure_ascii=False, indent=2)}

Qualitative safety and UX rules:
{json.dumps(qualitative_rules, ensure_ascii=False, indent=2)}

Internal BHI signal:
{json.dumps(internal_bhi_signal, ensure_ascii=False, indent=2)}

Relevant metric glossary:
{json.dumps(relevant_metric_glossary, ensure_ascii=False, indent=2)}

Evidence highlights:
{json.dumps(evidence_highlights, ensure_ascii=False, indent=2)}

Answer focus policy:
{json.dumps(answer_focus_policy, ensure_ascii=False, indent=2)}

Grounding policy:
{json.dumps(grounding_policy, ensure_ascii=False, indent=2)}

Global BHI comparison (when applicable):
{json.dumps(global_bhi_comparison, ensure_ascii=False, indent=2)}

Evidence manifest:
{json.dumps(evidence_manifest, ensure_ascii=False, indent=2)}

Evidence context:
{evidence_context}

Strict output rules:
1. Output ONLY valid JSON.
2. Do not wrap JSON in markdown fences.
3. Do not output the final answer directly.
4. Use the same language as the user query.
5. Every conclusion or claim must include evidence_ids.
6. evidence_ids must be selected only from Available evidence ids.
7. Do not invent evidence ids.
8. Do not mention exact BHI values unless the user explicitly asks for exact scores.
9. Satisfy Answer quality requirements.
10. For BHI diagnostic questions, include at least 3 claims.
11. For BHI diagnostic questions, use both BHI card evidence and paper/README evidence.
12. Each claim should be supported by the cited evidence.
13. If a claim explicitly names one benchmark, cite at least one evidence item belonging to that benchmark.

Required JSON schema:
{{
  "answer_language": "{answer_language}",
  "conclusion": {{
    "text": "one-sentence conclusion",
    "evidence_ids": ["E1", "E3"]
  }},
  "claims": [
    {{
      "role": "reason",
      "text": "one grounded claim",
      "evidence_ids": ["E3"]
    }}
  ]
}}

JSON:
""".strip()

    return prompt


def build_json_repair_prompt(
    previous_output: str,
    validation: dict[str, Any],
    retrieval_package: dict[str, Any],
) -> str:
    """
    Build repair prompt if the model failed to output valid grounded JSON.
    """
    available_evidence_ids = extract_available_evidence_ids(retrieval_package)
    evidence_context = build_evidence_context_for_structured_generation(retrieval_package)
    quality_requirements = build_answer_quality_requirements(retrieval_package)
    query = str(retrieval_package.get("query", ""))
    qualitative_rules = build_qualitative_answer_rules(retrieval_package)
    answer_language = "Chinese" if query_uses_chinese(query) else "English"

    prompt = f"""
You previously failed to produce valid grounded JSON.

Validation result:
{json.dumps(validation, ensure_ascii=False, indent=2)}

Answer quality requirements:
{json.dumps(quality_requirements, ensure_ascii=False, indent=2)}

Qualitative safety and UX rules:
{json.dumps(qualitative_rules, ensure_ascii=False, indent=2)}

Available evidence ids:
{json.dumps(available_evidence_ids, ensure_ascii=False, indent=2)}

Evidence context:
{evidence_context}

Previous output:
{previous_output}

Repair instructions:
1. Output ONLY valid JSON.
2. Do not use markdown fences.
3. Do not write the final answer directly.
4. Every conclusion and every claim must include non-empty evidence_ids.
5. Use only available evidence ids.
6. Do not invent evidence ids.
7. Satisfy Answer quality requirements.
8. If this is a BHI diagnostic question, include at least 3 claims.
9. For a single-benchmark BHI diagnostic, use complementary BHI-card and official descriptive evidence; two strong sources are sufficient. Comparisons should use at least 3 unique evidence ids.
10. If this is a BHI diagnostic question, include both BHI card evidence and paper/README evidence.
11. Same language as the user query.
12. If a claim explicitly names one benchmark, cite at least one evidence item belonging to that benchmark.

Required JSON schema:
{{
  "answer_language": "{answer_language}",
  "conclusion": {{
    "text": "one-sentence conclusion",
    "evidence_ids": ["E1"]
  }},
  "claims": [
    {{
      "role": "reason",
      "text": "one grounded claim",
      "evidence_ids": ["E3"]
    }}
  ]
}}

JSON:
""".strip()

    return prompt


# ============================================================
# Localized deterministic fallback
# ============================================================

def contains_any(text: str, keywords: list[str]) -> bool:
    """
    Check whether text contains any keyword.
    """
    text_lower = text.lower()

    return any(keyword.lower() in text_lower for keyword in keywords)


def cn_metric_label(metric: str, label: str | None = None) -> str:
    """
    Convert metric or label into Chinese display name.
    """
    if metric in METRIC_CN_LABELS:
        return METRIC_CN_LABELS[metric]

    if label and label in METRIC_CN_LABELS:
        return METRIC_CN_LABELS[label]

    if label:
        label_lower = label.lower()

        for key, value in METRIC_CN_LABELS.items():
            if key.lower() == label_lower:
                return value

    return metric or label or "相关维度"


def localize_bhi_main_message(
    retrieval_package: dict[str, Any],
) -> str:
    """
    Build a Chinese deterministic conclusion from BHI diagnostic signal.
    """
    metric_diagnosis = retrieval_package.get("metric_diagnosis", {})
    diagnosis_type = ""

    if isinstance(metric_diagnosis, dict):
        diagnosis_type = str(metric_diagnosis.get("diagnosis_type", ""))

    query = str(retrieval_package.get("query", ""))
    detected_benchmarks = retrieval_package.get("detected_benchmarks", [])

    benchmark_name = "该 benchmark"

    if isinstance(detected_benchmarks, list) and detected_benchmarks:
        benchmark_name = str(detected_benchmarks[0])
    elif isinstance(metric_diagnosis, dict) and metric_diagnosis.get("benchmark_name"):
        benchmark_name = str(metric_diagnosis["benchmark_name"])

    if not query_uses_chinese(query):
        if "comparison" in diagnosis_type:
            return "The retrieved evidence supports a cautious comparison; measured BHI cards establish health signals, while official documents provide design context."
        if "low" in diagnosis_type:
            return f"The retrieved BHI card measures {benchmark_name}'s health profile; official documents provide context but do not prove why the score is low."
        if "high" in diagnosis_type:
            return f"The retrieved BHI card measures {benchmark_name}'s health profile; official documents provide context but do not prove why the score is high."
        return f"The available evidence supports a limited, evidence-grounded answer about {benchmark_name}."

    if "low" in diagnosis_type:
        return (
            f"{benchmark_name} 的 BHI 表现偏弱，主要不是单一文本证据能解释，"
            "需要结合 BHI 卡片中的指标信号和论文/README 中的具体设计证据来看。"
        )

    if "comparison" in diagnosis_type:
        return (
            f"这个比较问题需要同时结合 BHI 卡片中的指标差异，以及论文/README 中的具体 benchmark 设计证据。"
        )

    if "BHI" in query or "得分高" in query or "为什么高" in query:
        return (
            f"{benchmark_name} 的 BHI 得分较高，不是由单一指标单独驱动，"
            "而是由 BHI 卡片中的多维度信号，以及论文中关于难度、区分能力和影响力的证据共同支撑。"
        )

    return f"可以根据检索到的证据对 {benchmark_name} 进行保守回答。"


def localize_highlight_claim(
    metric: str,
    label: str | None,
    snippet: str,
) -> str:
    """
    Convert an English evidence highlight into a natural Chinese claim.
    """
    cn_label = cn_metric_label(metric, label)
    snippet_lower = snippet.lower()

    if metric == "S_Imp" or cn_label == "影响力":
        if contains_any(snippet_lower, ["common reference point", "scientists", "policymakers", "governance"]):
            return (
                "在影响力方面，论文指出 HLE 可以作为科学家和政策制定者评估 AI 能力的共同参考点，"
                "因此它具有较强的研究、治理和公共讨论价值。"
            )

        if contains_any(snippet_lower, ["publicly release", "release hle", "private test set"]):
            return (
                "在影响力方面，HLE 公开发布大量题目用于能力测量，同时保留私有测试集来降低过拟合风险，"
                "这增强了它作为公共评测参考的价值。"
            )

        return (
            "在影响力方面，检索证据表明 HLE 被设计为评估 AI 能力进展的参考点，"
            "因此它对研究和治理讨论有实际价值。"
        )

    if metric == "S_Disc" or cn_label == "能力区分度":
        if contains_any(snippet_lower, ["low accuracy", "calibration", "gap between", "expert human frontier"]):
            return (
                "在能力区分度方面，论文显示当前先进 LLM 在 HLE 上仍然准确率和校准较低，"
                "说明它能够揭示当前模型能力与专家水平之间的差距。"
            )

        if contains_any(snippet_lower, ["frontier llms", "expert-level academic performance"]):
            return (
                "在能力区分度方面，论文表明 HLE 能够衡量 frontier LLM 与专家级学术表现之间的差距，"
                "因此适合作为区分高能力模型的评测。"
            )

        return (
            "在能力区分度方面，检索证据支持 HLE 能够区分不同模型在高难度学术任务上的表现。"
        )

    if metric == "S_Sat" or cn_label == "抗饱和性":
        if contains_any(snippet_lower, ["original", "precise", "unambiguous", "internet lookup", "database retrieval"]):
            return (
                "在抗饱和性方面，论文说明 HLE 的问题被设计为原创、精确、无歧义，"
                "并且抗简单网络检索或数据库检索，因此不容易被现有模型快速饱和。"
            )

        if contains_any(snippet_lower, ["multi-stage review", "review process", "question difficulty", "quality"]):
            return (
                "在抗饱和性方面，HLE 使用多阶段审查流程来保证题目难度和质量，"
                "这有助于维持 benchmark 的长期挑战性。"
            )

        if contains_any(snippet_lower, ["world-class mathematics", "deep reasoning"]):
            return (
                "在抗饱和性方面，HLE 强调世界级数学问题和深度推理能力，"
                "因此相比普通知识题更不容易被快速刷满。"
            )

        return (
            "在抗饱和性方面，检索证据表明 HLE 通过高难度、可验证的问题设计来保持挑战性。"
        )

    return f"在{cn_label}方面，检索到的证据为该诊断提供了支持。"


def localize_top_evidence_claim(
    evidence_id: str,
    evidence_item: dict[str, Any],
) -> str:
    """
    Build a localized fallback claim from one top evidence item.
    """
    category = str(evidence_item.get("content_category", "evidence"))
    doc_type = str(evidence_item.get("doc_type", "unknown"))
    text = str(evidence_item.get("text", ""))

    if doc_type == "bhi_structured_card" or category in {"bhi_metrics", "benchmark_card"}:
        return (
            "BHI structured card 提供了该 benchmark 的指标层诊断信号，"
            "用于判断它的整体健康度模式以及核心子维度表现。"
        )

    if category == "methodology":
        if contains_any(text, ["original", "precise", "unambiguous", "internet lookup", "database retrieval"]):
            return (
                "论文中的 methodology 证据表明，HLE 的问题被设计为原创、精确、无歧义，"
                "并且抗简单网络检索或数据库检索。"
            )

        if contains_any(text, ["multi-stage review", "review process"]):
            return (
                "论文中的 methodology 证据表明，HLE 使用多阶段审查流程来保证问题难度和质量。"
            )

        return "论文中的 methodology 证据为 HLE 的 benchmark 设计和评测方式提供了具体支撑。"

    if category == "evaluation_protocol":
        if contains_any(text, ["low accuracy", "calibration", "gap between"]):
            return (
                "论文中的 evaluation evidence 显示，当前先进模型在 HLE 上仍然表现出较低准确率或校准不足，"
                "说明该 benchmark 仍能暴露模型能力差距。"
            )

        if contains_any(text, ["publicly release", "private test set"]):
            return (
                "论文中的 evaluation protocol 说明 HLE 公开发布大量题目用于能力测量，"
                "同时保留私有测试集来降低潜在过拟合风险。"
            )

        return "论文中的 evaluation protocol 证据为 HLE 的评测可信度和使用方式提供了支撑。"

    if category == "core_design":
        if contains_any(text, ["common reference point", "scientists", "policymakers", "governance"]):
            return (
                "论文中的 core design / discussion 证据指出，HLE 可以作为科学家和政策制定者评估 AI 能力的共同参考点。"
            )

        return "论文中的 core design 证据说明 HLE 被设计为衡量结构化学术能力和推理能力的评测。"

    if category == "citation":
        return "README 中的 citation 证据提供了引用 HLE 论文或项目时应使用的来源信息。"

    if category == "dataset_usage":
        return "README 或论文中的 dataset usage 证据提供了 HLE 数据集使用方式和限制相关信息。"

    return "检索到的论文或 README 证据为该回答提供了具体支撑。"


def english_top_evidence_claim(evidence_item: dict[str, Any]) -> str:
    """Build a conservative English fallback claim from evidence metadata."""
    category = str(evidence_item.get("content_category", "evidence"))
    doc_type = str(evidence_item.get("doc_type", "unknown"))
    benchmark = str(evidence_item.get("benchmark_name", "the benchmark"))
    if doc_type == "bhi_structured_card" or category in {"bhi_metrics", "benchmark_card"}:
        return f"The retrieved BHI card provides measured health indicators for {benchmark}."
    if doc_type in {"paper", "github_readme", "project_page"}:
        source = doc_type.replace("_", " ")
        return f"The retrieved {source} provides design or evaluation context for {benchmark}; it does not by itself establish what caused a BHI result."
    return f"The retrieved evidence provides limited context for {benchmark}."


def first_existing_evidence_id(
    preferred_ids: list[str],
    available_evidence_ids: list[str],
) -> str | None:
    """
    Pick the first preferred evidence id that is available.
    """
    available = set(available_evidence_ids)

    for evidence_id in preferred_ids:
        normalized = normalize_evidence_id(evidence_id)

        if normalized in available:
            return normalized

    return available_evidence_ids[0] if available_evidence_ids else None


def deterministic_claims_from_highlights(
    retrieval_package: dict[str, Any],
) -> list[dict[str, Any]]:
    """
    Build localized fallback claims from evidence highlights.
    """
    evidence_highlights = retrieval_package.get("evidence_highlights", {})
    highlight_groups = evidence_highlights.get("highlight_groups", [])

    if not isinstance(highlight_groups, list):
        return []

    claims = []
    used_ids = set()
    evidence_lookup = build_evidence_lookup(retrieval_package)
    targets = get_explicit_target_benchmarks(retrieval_package)

    for group in highlight_groups:
        if not isinstance(group, dict):
            continue

        metric = str(group.get("metric", ""))
        label = group.get("label")
        highlights = group.get("highlights", [])

        if not isinstance(highlights, list) or not highlights:
            continue

        selected_highlight = None

        for item in highlights:
            if not isinstance(item, dict):
                continue

            evidence_id = normalize_evidence_id(item.get("evidence_id"))
            snippet = normalize_claim_text(item.get("snippet"))

            if not evidence_id or not snippet:
                continue

            if evidence_id in used_ids:
                continue

            if not evidence_matches_explicit_targets(evidence_id, evidence_lookup, targets):
                continue

            selected_highlight = item
            break

        if selected_highlight is None:
            selected_highlight = next(
                (
                    item
                    for item in highlights
                    if isinstance(item, dict)
                    and normalize_evidence_id(item.get("evidence_id"))
                    and normalize_claim_text(item.get("snippet"))
                    and evidence_matches_explicit_targets(
                        normalize_evidence_id(item.get("evidence_id")), evidence_lookup, targets
                    )
                ),
                None,
            )

        if selected_highlight is None:
            continue

        evidence_id = normalize_evidence_id(selected_highlight.get("evidence_id"))
        snippet = normalize_claim_text(selected_highlight.get("snippet"))

        if not evidence_id or not snippet:
            continue

        if query_uses_chinese(str(retrieval_package.get("query", ""))):
            claim_text = localize_highlight_claim(metric=metric, label=label, snippet=snippet)
        else:
            benchmark = str(evidence_lookup.get(evidence_id, {}).get("benchmark_name", "the benchmark"))
            claim_text = f"The retrieved evidence provides context for {benchmark}'s {metric or 'benchmark-health'} profile; it does not establish causation."

        claims.append(
            {
                "role": "reason",
                "text": claim_text,
                "evidence_ids": [evidence_id],
            }
        )

        used_ids.add(evidence_id)

    return claims


def deterministic_claims_from_top_evidence(
    retrieval_package: dict[str, Any],
    max_claims: int = 3,
) -> list[dict[str, Any]]:
    """
    Build localized fallback claims from top retrieval results when highlights are unavailable.
    """
    results = retrieval_package.get("results", [])

    if not isinstance(results, list):
        return []

    claims = []
    used_ids = set()
    evidence_lookup = build_evidence_lookup(retrieval_package)
    targets = get_explicit_target_benchmarks(retrieval_package)

    for index, item in enumerate(results, start=1):
        if not isinstance(item, dict):
            continue

        evidence_id = normalize_evidence_id(item.get("evidence_id", f"E{index}"))

        if not evidence_id or evidence_id in used_ids:
            continue

        if not evidence_matches_explicit_targets(evidence_id, evidence_lookup, targets):
            continue

        if query_uses_chinese(str(retrieval_package.get("query", ""))):
            claim_text = localize_top_evidence_claim(evidence_id=evidence_id, evidence_item=item)
        else:
            claim_text = english_top_evidence_claim(item)

        claims.append(
            {
                "role": "evidence",
                "text": claim_text,
                "evidence_ids": [evidence_id],
            }
        )

        used_ids.add(evidence_id)

        if len(claims) >= max_claims:
            break

    return claims


def ensure_quality_for_deterministic_record(
    record: dict[str, Any],
    retrieval_package: dict[str, Any],
) -> dict[str, Any]:
    """
    Ensure deterministic fallback record satisfies quality requirements when possible.
    """
    available_evidence_ids = target_safe_evidence_ids(retrieval_package)
    evidence_lookup = build_evidence_lookup(retrieval_package)
    requirements = build_answer_quality_requirements(retrieval_package)

    claims = record.get("claims", [])

    if not isinstance(claims, list):
        claims = []

    used_ids = collect_used_evidence_ids_from_structured_answer(record)

    if requirements["require_bhi_card_evidence"]:
        has_bhi = any(is_bhi_card_evidence(evidence_id, evidence_lookup) for evidence_id in used_ids)

        if not has_bhi:
            bhi_id = None

            for evidence_id in available_evidence_ids:
                if is_bhi_card_evidence(evidence_id, evidence_lookup):
                    bhi_id = evidence_id
                    break

            if bhi_id:
                conclusion = record.get("conclusion", {})

                if isinstance(conclusion, dict):
                    existing = normalize_evidence_ids_list(conclusion.get("evidence_ids", []))

                    if bhi_id not in existing:
                        existing.insert(0, bhi_id)

                    conclusion["evidence_ids"] = existing
                    record["conclusion"] = conclusion

    used_ids = collect_used_evidence_ids_from_structured_answer(record)

    if requirements["require_paper_or_readme_evidence"]:
        has_paper = any(is_paper_or_readme_evidence(evidence_id, evidence_lookup) for evidence_id in used_ids)

        if not has_paper:
            for evidence_id in available_evidence_ids:
                if is_paper_or_readme_evidence(evidence_id, evidence_lookup):
                    item = evidence_lookup.get(evidence_id, {})
                    claim_text = (
                        localize_top_evidence_claim(evidence_id, item)
                        if query_uses_chinese(str(retrieval_package.get("query", "")))
                        else english_top_evidence_claim(item)
                    )
                    claims.append(
                        {
                            "role": "reason",
                            "text": claim_text,
                            "evidence_ids": [evidence_id],
                        }
                    )
                    break

    while len(claims) < requirements["min_claims"]:
        extra_claims = deterministic_claims_from_top_evidence(
            retrieval_package=retrieval_package,
            max_claims=requirements["min_claims"],
        )

        added = False
        existing_texts = {claim.get("text") for claim in claims if isinstance(claim, dict)}

        for extra_claim in extra_claims:
            if extra_claim.get("text") in existing_texts:
                continue

            claims.append(extra_claim)
            added = True

            if len(claims) >= requirements["min_claims"]:
                break

        if not added:
            break

    record["claims"] = claims

    return record


def build_deterministic_structured_answer(
    retrieval_package: dict[str, Any],
) -> dict[str, Any]:
    """
    Build deterministic localized grounded structured answer if model JSON generation fails.
    """
    available_evidence_ids = target_safe_evidence_ids(retrieval_package)

    first_id = first_existing_evidence_id(
        preferred_ids=["E1", "E2", "E3"],
        available_evidence_ids=available_evidence_ids,
    )

    conclusion_text = localize_bhi_main_message(retrieval_package)
    claims = deterministic_claims_from_highlights(retrieval_package)
    uses_chinese = query_uses_chinese(str(retrieval_package.get("query", "")))

    if not claims:
        claims = deterministic_claims_from_top_evidence(retrieval_package)

    if not claims and first_id:
        claims = [
            {
                "role": "evidence",
                "text": (
                    "当前回答只能基于已检索到的证据进行保守总结。"
                    if uses_chinese
                    else "The answer is limited to a conservative summary of the retrieved evidence."
                ),
                "evidence_ids": [first_id],
            }
        ]

    conclusion_ids = [first_id] if first_id else []

    record = {
        "answer_language": "Chinese" if uses_chinese else "English",
        "conclusion": {
            "text": conclusion_text,
            "evidence_ids": conclusion_ids,
        },
        "claims": claims[:5],
    }

    record = ensure_quality_for_deterministic_record(
        record=record,
        retrieval_package=retrieval_package,
    )

    return record


# ============================================================
# Rendering
# ============================================================

def format_citations(evidence_ids: list[str]) -> str:
    """
    Render evidence ids as [E1][E2].
    """
    normalized = []

    for evidence_id in evidence_ids:
        evidence_id = normalize_evidence_id(evidence_id)

        if evidence_id and evidence_id not in normalized:
            normalized.append(evidence_id)

    return "".join(f"[{evidence_id}]" for evidence_id in normalized)


def render_structured_answer_to_markdown(
    record: dict[str, Any],
    retrieval_package: dict[str, Any],
) -> str:
    """
    Render structured claims into final markdown answer with citations.
    """
    conclusion = record.get("conclusion", {})
    claims = record.get("claims", [])

    parts = []
    uses_chinese = query_uses_chinese(str(retrieval_package.get("query", "")))

    if isinstance(conclusion, dict) and conclusion.get("text"):
        conclusion_text = conclusion["text"].rstrip("。.")
        citations = format_citations(conclusion.get("evidence_ids", []))
        if uses_chinese:
            parts.append(f"结论：{conclusion_text}。{citations}")
        else:
            parts.append(f"Conclusion: {conclusion_text} {citations}".rstrip())

    for claim in claims:
        if not isinstance(claim, dict):
            continue

        text = normalize_claim_text(claim.get("text"))

        if not text:
            continue

        text = text.rstrip("。.")
        citations = format_citations(claim.get("evidence_ids", []))
        punctuation = "。" if uses_chinese else ""
        parts.append(f"- {text}{punctuation}{citations}")

    used_evidence_ids = collect_used_evidence_ids_from_structured_answer(record)
    source_list = build_source_list_markdown(
        used_evidence_ids=used_evidence_ids,
        retrieval_package=retrieval_package,
    )

    if source_list:
        parts.append(source_list)

    return "\n\n".join(parts).strip()


# ============================================================
# Model loading and generation
# ============================================================

def load_generation_model(
    model_name: str,
    device: str,
) -> tuple[AutoTokenizer, AutoModelForCausalLM]:
    """
    Load tokenizer and causal language model for answer generation.
    """
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_kwargs: dict[str, Any] = {}

    if device == "cuda":
        model_kwargs["torch_dtype"] = torch.float16

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        **model_kwargs,
    )

    model.to(device)
    model.eval()

    return tokenizer, model


def build_chat_input_text(
    tokenizer: AutoTokenizer,
    prompt: str,
) -> str:
    """
    Convert prompt to model input text using chat template when available.
    """
    messages = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    if getattr(tokenizer, "chat_template", None):
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )

    return prompt


def clean_generated_text(text: str) -> str:
    """
    Clean common generation artifacts.
    """
    text = text.strip()

    prefixes = [
        "JSON:",
        "json:",
        "Final answer:",
        "最终答案：",
        "最终答案:",
        "Repaired final answer:",
        "修复后的答案：",
    ]

    for prefix in prefixes:
        if text.startswith(prefix):
            text = text[len(prefix):].strip()

    return text


def generate_once(
    prompt: str,
    provider: GenerationProvider,
    generation_config: dict[str, Any],
) -> GenerationResult:
    """
    Generate one model output from prompt.
    """
    result = provider.generate(
        [{"role": "user", "content": prompt}], generation_config
    )
    return GenerationResult(
        content=clean_generated_text(result.content),
        model_name=result.model_name,
        backend_name=result.backend_name,
        finish_reason=result.finish_reason,
        latency_ms=result.latency_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        total_tokens=result.total_tokens,
        retry_count=result.retry_count,
        request_count=result.request_count,
        thinking_mode_requested=result.thinking_mode_requested,
        thinking_control_method=result.thinking_control_method,
    )


# ============================================================
# Structured grounded generation pipeline
# ============================================================

def generate_structured_answer_record(
    retrieval_package: dict[str, Any],
    provider: GenerationProvider,
    generation_config: dict[str, Any],
    repair_generation_config: dict[str, Any],
    repair_max_new_tokens: int,
    repair_attempts: int,
    disable_citation_repair: bool,
) -> dict[str, Any]:
    """
    Generate structured answer JSON, validate it, repair if needed, and fallback if needed.
    """
    available_evidence_ids = extract_available_evidence_ids(retrieval_package)

    initial_prompt = build_structured_generation_prompt(retrieval_package)

    initial_result = generate_once(
        prompt=initial_prompt,
        provider=provider,
        generation_config=generation_config,
    )
    raw_output = initial_result.content

    parsed = parse_json_object(raw_output)
    normalized = normalize_structured_answer_record(parsed) if parsed is not None else None
    normalized = filter_single_benchmark_claim_evidence(normalized, retrieval_package)
    validation = validate_structured_answer_record(
        record=normalized,
        available_evidence_ids=available_evidence_ids,
        retrieval_package=retrieval_package,
    )

    attempts = [
        {
            "attempt_index": 1,
            "attempt_type": "structured_generation",
            "raw_output": raw_output,
            "parsed_record": normalized,
            "validation": validation,
            "provider_metadata": initial_result.observability(),
        }
    ]

    final_record = normalized
    final_validation = validation
    repair_used = False
    fallback_used = False

    if final_validation["passed"]:
        return {
            "structured_answer": final_record,
            "structured_validation": final_validation,
            "attempts": attempts,
            "repair_used": repair_used,
            "fallback_used": fallback_used,
        }

    if disable_citation_repair:
        return {
            "structured_answer": final_record,
            "structured_validation": final_validation,
            "attempts": attempts,
            "repair_used": repair_used,
            "fallback_used": fallback_used,
        }

    previous_output = raw_output

    for repair_index in range(1, repair_attempts + 1):
        repair_used = True

        repair_prompt = build_json_repair_prompt(
            previous_output=previous_output,
            validation=final_validation,
            retrieval_package=retrieval_package,
        )

        repaired_result = generate_once(
            prompt=repair_prompt,
            provider=provider,
            generation_config=repair_generation_config,
        )
        repaired_output = repaired_result.content

        parsed_repaired = parse_json_object(repaired_output)
        normalized_repaired = (
            normalize_structured_answer_record(parsed_repaired)
            if parsed_repaired is not None
            else None
        )
        normalized_repaired = filter_single_benchmark_claim_evidence(
            normalized_repaired, retrieval_package
        )
        repaired_validation = validate_structured_answer_record(
            record=normalized_repaired,
            available_evidence_ids=available_evidence_ids,
            retrieval_package=retrieval_package,
        )

        attempts.append(
            {
                "attempt_index": repair_index + 1,
                "attempt_type": "json_repair",
                "raw_output": repaired_output,
                "parsed_record": normalized_repaired,
                "validation": repaired_validation,
                "provider_metadata": repaired_result.observability(),
            }
        )

        final_record = normalized_repaired
        final_validation = repaired_validation
        previous_output = repaired_output

        if repaired_validation["passed"]:
            break

    if final_record is None or not final_validation["passed"]:
        fallback_used = True
        final_record = build_deterministic_structured_answer(retrieval_package)
        final_record = filter_single_benchmark_claim_evidence(final_record, retrieval_package)
        final_validation = validate_structured_answer_record(
            record=final_record,
            available_evidence_ids=available_evidence_ids,
            retrieval_package=retrieval_package,
        )

        attempts.append(
            {
                "attempt_index": len(attempts) + 1,
                "attempt_type": "deterministic_localized_fallback",
                "raw_output": None,
                "parsed_record": final_record,
                "validation": final_validation,
            }
        )

    return {
        "structured_answer": final_record,
        "structured_validation": final_validation,
        "attempts": attempts,
        "repair_used": repair_used,
        "fallback_used": fallback_used,
    }


def generate_grounded_answer(
    retrieval_package: dict[str, Any],
    provider: GenerationProvider,
    generation_config: dict[str, Any],
    repair_generation_config: dict[str, Any],
    repair_max_new_tokens: int,
    repair_attempts: int,
    disable_citation_repair: bool,
) -> dict[str, Any]:
    """
    Generate structured grounded answer and render final markdown with citations.
    """
    generation_started = time.perf_counter()
    available_evidence_ids = extract_available_evidence_ids(retrieval_package)

    structured_result = generate_structured_answer_record(
        retrieval_package=retrieval_package,
        provider=provider,
        generation_config=generation_config,
        repair_generation_config=repair_generation_config,
        repair_max_new_tokens=repair_max_new_tokens,
        repair_attempts=repair_attempts,
        disable_citation_repair=disable_citation_repair,
    )

    structured_answer = structured_result["structured_answer"]

    if structured_answer is None:
        structured_answer = build_deterministic_structured_answer(retrieval_package)
        structured_answer = filter_single_benchmark_claim_evidence(
            structured_answer, retrieval_package
        )
        structured_result["fallback_used"] = True
        fallback_validation = validate_structured_answer_record(
            record=structured_answer,
            available_evidence_ids=available_evidence_ids,
            retrieval_package=retrieval_package,
        )
        structured_result["structured_validation"] = fallback_validation
        structured_result["attempts"].append({
            "attempt_index": len(structured_result["attempts"]) + 1,
            "attempt_type": "deterministic_localized_fallback",
            "raw_output": None,
            "parsed_record": structured_answer,
            "validation": fallback_validation,
        })

    structured_answer = filter_single_benchmark_claim_evidence(
        structured_answer, retrieval_package
    )
    rendered_answer = render_structured_answer_to_markdown(
        record=structured_answer,
        retrieval_package=retrieval_package,
    )

    rendered_validation = validate_rendered_answer(
        answer=rendered_answer,
        available_evidence_ids=available_evidence_ids,
        require_line_citations=True,
    )

    attempt_metadata = [
        item.get("provider_metadata", {})
        for item in structured_result["attempts"]
        if isinstance(item.get("provider_metadata"), dict)
    ]
    api_latency = sum(float(item.get("generation_api_latency_ms") or 0) for item in attempt_metadata)
    input_tokens = sum(int(item.get("generation_input_tokens") or 0) for item in attempt_metadata)
    output_tokens = sum(int(item.get("generation_output_tokens") or 0) for item in attempt_metadata)
    total_tokens = sum(int(item.get("generation_total_tokens") or 0) for item in attempt_metadata)
    generation_ms = (time.perf_counter() - generation_started) * 1000.0
    validation_and_postprocess_ms = max(0.0, generation_ms - api_latency)
    initial_validation = structured_result["attempts"][0].get("validation", {})
    model_attempts = [item for item in structured_result["attempts"] if item.get("attempt_type") != "deterministic_localized_fallback"]
    last_model_validation = model_attempts[-1].get("validation", {}) if model_attempts else {}
    return {
        "answer": rendered_answer,
        "validation": rendered_validation,
        "structured_answer": structured_answer,
        "structured_validation": structured_result["structured_validation"],
        "attempts": structured_result["attempts"],
        "repair_used": structured_result["repair_used"],
        "fallback_used": structured_result["fallback_used"],
        "raw_generation_pass": bool(initial_validation.get("passed")),
        "post_repair_pass": bool(last_model_validation.get("passed")),
        "post_fallback_pass": bool(structured_result["structured_validation"].get("passed")),
        "generation_observability": {
            "generation_backend": provider.backend_name,
            "generation_model": provider.model_name,
            "generation_finish_reason": (
                attempt_metadata[-1].get("generation_finish_reason") if attempt_metadata else None
            ),
            "generation_api_latency_ms": round(api_latency, 3),
            "generation_api_request_count": sum(int(item.get("generation_api_request_count") or 0) for item in attempt_metadata),
            "generation_retry_count": sum(int(item.get("generation_retry_count") or 0) for item in attempt_metadata),
            "generation_input_tokens": input_tokens or None,
            "generation_output_tokens": output_tokens or None,
            "generation_total_tokens": total_tokens or None,
            "generation_temperature": generation_config.get("temperature"),
            "generation_max_tokens": generation_config.get("max_tokens"),
            "stage_timings": {
                "generation_ms": round(generation_ms, 3),
                "generation_provider_http_ms": round(api_latency, 3),
                "validation_and_postprocess_ms": round(validation_and_postprocess_ms, 3),
            },
            "thinking_mode_requested": (
                attempt_metadata[-1].get("thinking_mode_requested")
                if attempt_metadata else None
            ),
            "thinking_control_method": (
                attempt_metadata[-1].get("thinking_control_method")
                if attempt_metadata else None
            ),
        },
    }


# ============================================================
# Output formatting
# ============================================================

def build_answer_markdown(
    answer: str,
    metadata: dict[str, Any],
    validation: dict[str, Any],
    structured_validation: dict[str, Any],
) -> str:
    """
    Build markdown answer file.
    """
    validation_status = "PASS" if validation.get("passed") else "FAIL"
    structured_status = "PASS" if structured_validation.get("passed") else "FAIL"
    quality_validation = structured_validation.get("quality_validation") or {}

    markdown = f"""
# RAG Answer

## Generation Metadata

- model_name: `{metadata.get("model_name")}`
- device: `{metadata.get("device")}`
- prompt_path: `{metadata.get("prompt_path")}`
- retrieval_path: `{metadata.get("retrieval_path")}`
- max_new_tokens: `{metadata.get("max_new_tokens")}`
- max_new_tokens_source: `{metadata.get("max_new_tokens_source")}`
- repair_used: `{metadata.get("repair_used")}`
- fallback_used: `{metadata.get("fallback_used")}`
- structured_validation: `{structured_status}`
- grounding_validation: `{validation_status}`

## Structured Quality Validation

- quality_errors: `{quality_validation.get("errors")}`
- claim_count: `{quality_validation.get("claim_count")}`
- unique_evidence_count: `{quality_validation.get("unique_evidence_count")}`
- used_evidence_ids: `{quality_validation.get("used_evidence_ids")}`
- has_bhi_card_evidence: `{quality_validation.get("has_bhi_card_evidence")}`
- has_paper_or_readme_evidence: `{quality_validation.get("has_paper_or_readme_evidence")}`

## Grounding Validation

- available_evidence_ids: `{validation.get("available_evidence_ids")}`
- citations: `{validation.get("unique_citations")}`
- invalid_citations: `{validation.get("invalid_citations")}`
- errors: `{validation.get("errors")}`

## Answer

{answer}
""".strip()

    return markdown


def build_generation_log(
    args: argparse.Namespace,
    metadata: dict[str, Any],
    generation_result: dict[str, Any],
    retrieval_package: dict[str, Any],
) -> dict[str, Any]:
    """
    Build structured generation log.
    """
    return {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "metadata": metadata,
        "query": retrieval_package.get("query"),
        "retrieval_mode": retrieval_package.get("retrieval_mode"),
        "first_stage_retrieval_mode": retrieval_package.get("first_stage_retrieval_mode"),
        "reranker_model_name": retrieval_package.get("reranker_model_name"),
        "top_k": retrieval_package.get("top_k"),
        "candidate_k": retrieval_package.get("candidate_k"),
        "grounding_policy": retrieval_package.get("grounding_policy"),
        "evidence_manifest": retrieval_package.get("evidence_manifest"),
        "answer_quality_requirements": build_answer_quality_requirements(retrieval_package),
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
        "cli_args": {
            "config": args.config,
            "prompt_path": args.prompt_path,
            "retrieval_path": args.retrieval_path,
            "answer_path": args.answer_path,
            "generation_log_path": args.generation_log_path,
            "model_name": args.model_name,
            "max_new_tokens": args.max_new_tokens,
            "device": args.device,
            "repair_attempts": args.repair_attempts,
            "disable_citation_repair": args.disable_citation_repair,
        },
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
        "--prompt-path",
        type=str,
        default=None,
        help="Path to latest_prompt.md. Kept for compatibility; structured generation mainly uses retrieval JSON.",
    )

    parser.add_argument(
        "--retrieval-path",
        type=str,
        default=None,
        help="Path to latest_retrieval.json.",
    )

    parser.add_argument(
        "--answer-path",
        type=str,
        default=None,
        help="Path to save latest_answer.md.",
    )

    parser.add_argument(
        "--generation-log-path",
        type=str,
        default=None,
        help="Path to save generation log JSON.",
    )

    parser.add_argument(
        "--generation-backend",
        choices=["local_hf", "siliconflow"],
        default=None,
        help="Generation backend override; otherwise uses config.",
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default=None,
        help="Generation model name.",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum number of new tokens to generate.",
    )

    parser.add_argument(
        "--repair-max-new-tokens",
        type=int,
        default=DEFAULT_REPAIR_MAX_NEW_TOKENS,
        help="Maximum number of new tokens for JSON repair generation.",
    )

    parser.add_argument(
        "--repair-attempts",
        type=int,
        default=1,
        help="Number of JSON repair attempts if structured validation fails.",
    )

    parser.add_argument(
        "--disable-citation-repair",
        action="store_true",
        help="Disable automatic JSON repair and citation fallback.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto, cuda, or cpu.",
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
    Generate a structured grounded RAG answer from latest_retrieval.json.
    """
    args = parse_args()
    rag_config = load_rag_config(args.config)

    paths_config = safe_get_section(rag_config, "paths")

    prompt_path = resolve_path(
        cli_value=args.prompt_path,
        config_value=paths_config.get("latest_prompt_path"),
        default_path=DEFAULT_PROMPT_PATH,
    )

    retrieval_path = resolve_path(
        cli_value=args.retrieval_path,
        config_value=paths_config.get("latest_retrieval_path"),
        default_path=DEFAULT_RETRIEVAL_PATH,
    )

    answer_path = resolve_path(
        cli_value=args.answer_path,
        config_value=paths_config.get("latest_answer_path"),
        default_path=DEFAULT_ANSWER_PATH,
    )

    generation_log_path = resolve_path(
        cli_value=args.generation_log_path,
        config_value=paths_config.get("latest_generation_log_path"),
        default_path=DEFAULT_GENERATION_LOG_PATH,
    )

    prompt_exists = Path(prompt_path).exists()
    prompt_text = read_text(prompt_path) if prompt_exists else ""

    retrieval_package = read_json(retrieval_path)

    device = get_device(args.device)
    model_name = resolve_model_name(
        cli_model_name=args.model_name,
        rag_config=rag_config,
    )

    max_new_tokens, max_new_tokens_source = resolve_max_new_tokens(
        cli_max_new_tokens=args.max_new_tokens,
        retrieval_package=retrieval_package,
        rag_config=rag_config,
        generation_backend=args.generation_backend,
    )

    provider = resolve_generation_provider(
        rag_config,
        device=device,
        explicit_backend=args.generation_backend,
        explicit_model_name=args.model_name,
    )

    print("=" * 100)
    print("Structured Grounded RAG Answer Generation")
    print("=" * 100)
    print(f"Prompt path: {prompt_path}")
    print(f"Prompt file exists: {prompt_exists}")
    print(f"Retrieval path: {retrieval_path}")
    print(f"Answer path: {answer_path}")
    print(f"Generation log path: {generation_log_path}")
    print(f"Generation backend: {provider.backend_name}")
    print(f"Model name: {provider.model_name}")
    print(f"Device: {device}")
    print(f"Max new tokens: {max_new_tokens} ({max_new_tokens_source})")
    print(f"Repair attempts: {args.repair_attempts}")
    print(f"JSON repair enabled: {not args.disable_citation_repair}")
    print(f"Prompt chars loaded for compatibility: {len(prompt_text)}")

    generation_request_config = build_generation_request_config(
        rag_config, max_tokens=max_new_tokens, generation_backend=provider.backend_name
    )
    repair_request_config = build_generation_request_config(
        rag_config,
        max_tokens=args.repair_max_new_tokens,
        generation_backend=provider.backend_name,
    )

    generation_result = generate_grounded_answer(
        retrieval_package=retrieval_package,
        provider=provider,
        generation_config=generation_request_config,
        repair_generation_config=repair_request_config,
        repair_max_new_tokens=args.repair_max_new_tokens,
        repair_attempts=args.repair_attempts,
        disable_citation_repair=args.disable_citation_repair,
    )

    metadata = {
        "model_name": provider.model_name,
        "generation_backend": provider.backend_name,
        "device": device,
        "prompt_path": str(prompt_path),
        "retrieval_path": str(retrieval_path),
        "answer_path": str(answer_path),
        "generation_log_path": str(generation_log_path),
        "max_new_tokens": max_new_tokens,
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

    generation_log = build_generation_log(
        args=args,
        metadata=metadata,
        generation_result=generation_result,
        retrieval_package=retrieval_package,
    )

    write_text(answer_markdown, answer_path)
    write_json(generation_log, generation_log_path)

    validation = generation_result["validation"]
    structured_validation = generation_result["structured_validation"]
    quality_validation = structured_validation.get("quality_validation") or {}

    print("\nGeneration finished.")
    print(f"Structured validation passed: {structured_validation['passed']}")
    print(f"Structured validation errors: {structured_validation['errors']}")
    print(f"Quality validation errors: {quality_validation.get('errors')}")
    print(f"Claim count: {quality_validation.get('claim_count')}")
    print(f"Unique evidence count: {quality_validation.get('unique_evidence_count')}")
    print(f"Used evidence ids: {quality_validation.get('used_evidence_ids')}")
    print(f"Has BHI card evidence: {quality_validation.get('has_bhi_card_evidence')}")
    print(f"Has paper/README evidence: {quality_validation.get('has_paper_or_readme_evidence')}")
    print(f"Grounding validation passed: {validation['passed']}")
    print(f"Grounding validation errors: {validation['errors']}")
    print(f"Citations used: {validation['unique_citations']}")
    print(f"Invalid citations: {validation['invalid_citations']}")
    print(f"Repair used: {generation_result['repair_used']}")
    print(f"Fallback used: {generation_result['fallback_used']}")
    print(f"Saved answer to: {answer_path}")
    print(f"Saved generation log to: {generation_log_path}")

    if validation.get("uncited_factual_lines"):
        print("\nUncited factual lines:")
        for line in validation["uncited_factual_lines"]:
            print(f"- {line}")


if __name__ == "__main__":
    main()

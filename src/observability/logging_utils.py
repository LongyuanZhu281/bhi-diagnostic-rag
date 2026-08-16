from __future__ import annotations

import json
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_LOG_DIR = PROJECT_ROOT / "data" / "logs"
API_LOG_PATH = DEFAULT_LOG_DIR / "api_requests.jsonl"
PIPELINE_LOG_PATH = DEFAULT_LOG_DIR / "pipeline_runs.jsonl"

_WRITE_LOCK = threading.Lock()


# ============================================================
# Basic JSONL logging
# ============================================================

def utc_now_iso() -> str:
    """
    Return current UTC time in ISO format.
    """
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def new_request_id() -> str:
    """
    Create a short request id for connecting API logs and pipeline logs.
    """
    return uuid.uuid4().hex[:16]


def json_default(value: Any) -> Any:
    """
    Fallback JSON serializer for non-standard objects.
    """
    if isinstance(value, Path):
        return str(value)

    if isinstance(value, set):
        return sorted(value)

    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass

    return str(value)


def append_jsonl(path: Path, record: Dict[str, Any]) -> bool:
    """
    Append one JSON record as one line.

    Returns:
        bool: True if logging succeeded, False otherwise.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)

        line = json.dumps(
            record,
            ensure_ascii=False,
            default=json_default,
        )

        with _WRITE_LOCK:
            with path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

        return True

    except Exception:
        return False


def tail_jsonl(path: Path, limit: int = 20) -> List[Dict[str, Any]]:
    """
    Read the last N JSONL records.

    This is used by the FastAPI observability endpoint for quick inspection.
    """
    if not path.exists():
        return []

    limit = max(1, int(limit))

    try:
        with path.open("r", encoding="utf-8") as f:
            lines = f.readlines()[-limit:]
    except Exception:
        return []

    records: List[Dict[str, Any]] = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue

        if isinstance(obj, dict):
            records.append(obj)

    return records


# ============================================================
# Query / result summarization
# ============================================================

def compact_text(value: Any, max_chars: int = 300) -> str:
    """
    Compact long text fields for logs.
    """
    text = str(value or "")
    text = text.replace("\n", " ").strip()

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "...[truncated]"


def get_generation_validation_summary(generation_log: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract compact generation / grounding validation information.
    """
    if not isinstance(generation_log, dict):
        generation_log = {}

    metadata = generation_log.get("metadata", {})
    final_validation = generation_log.get("final_validation", {})
    structured_validation = generation_log.get("structured_validation", {})

    if not isinstance(metadata, dict):
        metadata = {}

    if not isinstance(final_validation, dict):
        final_validation = {}

    if not isinstance(structured_validation, dict):
        structured_validation = {}

    quality_validation = structured_validation.get("quality_validation") or {}

    if not isinstance(quality_validation, dict):
        quality_validation = {}

    return {
        "model_name": metadata.get("model_name"),
        "generation_backend": metadata.get("generation_backend"),
        "generation_model": metadata.get("generation_model") or metadata.get("model_name"),
        "generation_api_latency_ms": metadata.get("generation_api_latency_ms"),
        "generation_api_request_count": metadata.get("generation_api_request_count"),
        "generation_retry_count": metadata.get("generation_retry_count"),
        "generation_finish_reason": metadata.get("generation_finish_reason"),
        "generation_input_tokens": metadata.get("generation_input_tokens"),
        "generation_output_tokens": metadata.get("generation_output_tokens"),
        "generation_total_tokens": metadata.get("generation_total_tokens"),
        "stage_timings": metadata.get("stage_timings") or generation_log.get("stage_timings"),
        "generation_temperature": metadata.get("generation_temperature"),
        "generation_max_tokens": metadata.get("generation_max_tokens"),
        "device": metadata.get("device"),
        "max_new_tokens": metadata.get("max_new_tokens"),
        "max_new_tokens_source": metadata.get("max_new_tokens_source"),
        "repair_used": generation_log.get("repair_used"),
        "fallback_used": generation_log.get("fallback_used"),
        "generation_repair_used": generation_log.get("repair_used"),
        "generation_fallback_used": generation_log.get("fallback_used"),
        "raw_generation_pass": generation_log.get("raw_generation_pass"),
        "post_repair_pass": generation_log.get("post_repair_pass"),
        "post_fallback_pass": generation_log.get("post_fallback_pass"),
        "generation_validation_pass": final_validation.get("passed"),
        "structured_validation_passed": structured_validation.get("passed"),
        "structured_validation_errors": structured_validation.get("errors"),
        "grounding_validation_passed": final_validation.get("passed"),
        "grounding_validation_errors": final_validation.get("errors"),
        "citations": final_validation.get("unique_citations"),
        "invalid_citations": final_validation.get("invalid_citations"),
        "quality_errors": quality_validation.get("errors"),
        "claim_count": quality_validation.get("claim_count"),
        "unique_evidence_count": quality_validation.get("unique_evidence_count"),
        "used_evidence_ids": quality_validation.get("used_evidence_ids"),
    }


def summarize_retrieval_package(retrieval_package: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract compact retrieval information for logging.
    """
    if not isinstance(retrieval_package, dict):
        retrieval_package = {}

    results = retrieval_package.get("results", [])

    if not isinstance(results, list):
        results = []

    evidence_summary = []

    for item in results[:10]:
        if not isinstance(item, dict):
            continue

        evidence_summary.append(
            {
                "rank": item.get("rank"),
                "evidence_id": item.get("evidence_id"),
                "score": item.get("score"),
                "benchmark_name": item.get("benchmark_name"),
                "content_category": item.get("content_category"),
                "chunk_type": item.get("chunk_type"),
                "doc_type": item.get("doc_type"),
                "source_title": item.get("source_title"),
                "page_number": item.get("page_number"),
            }
        )

    return {
        "retrieval_mode": retrieval_package.get("retrieval_mode"),
        "first_stage_retrieval_mode": retrieval_package.get("first_stage_retrieval_mode"),
        "dense_backend": retrieval_package.get("dense_backend"),
        "embedding_backend": retrieval_package.get("embedding_backend"),
        "embedding_model": retrieval_package.get("embedding_model"),
        "embedding_dimension": retrieval_package.get("embedding_dimension"),
        "embedding_api_latency_ms": retrieval_package.get("embedding_api_latency_ms"),
        "embedding_api_request_count": retrieval_package.get("embedding_api_request_count"),
        "embedding_retry_count": retrieval_package.get("embedding_retry_count"),
        "top_k": retrieval_package.get("top_k"),
        "candidate_k": retrieval_package.get("candidate_k"),
        "dense_candidates": retrieval_package.get("dense_candidates"),
        "bm25_candidates": retrieval_package.get("bm25_candidates"),
        "reranker_model_name": retrieval_package.get("reranker_model_name"),
        "reranker_backend": retrieval_package.get("reranker_backend"),
        "reranker_model": retrieval_package.get("reranker_model"),
        "reranker_candidate_count": retrieval_package.get("reranker_candidate_count"),
        "reranker_returned_count": retrieval_package.get("reranker_returned_count"),
        "reranker_top_k": retrieval_package.get("reranker_top_k"),
        "reranker_api_latency_ms": retrieval_package.get("reranker_api_latency_ms"),
        "reranker_api_request_count": retrieval_package.get("reranker_api_request_count"),
        "reranker_retry_count": retrieval_package.get("reranker_retry_count"),
        "reranker_instruction_strategy": retrieval_package.get("reranker_instruction_strategy"),
        "reranker_truncated_document_count": retrieval_package.get("reranker_truncated_document_count"),
        "stage_timings": retrieval_package.get("stage_timings"),
        "detected_benchmarks": retrieval_package.get("detected_benchmarks"),
        "query_intents": retrieval_package.get("query_intents"),
        "preliminary_question_type": retrieval_package.get("preliminary_question_type"),
        "result_count": len(results),
        "evidence_summary": evidence_summary,
    }


# ============================================================
# Log record builders
# ============================================================

def build_api_log_record(
    request_id: str,
    method: str,
    path: str,
    endpoint: str,
    query: Optional[str],
    status_code: int,
    ok: bool,
    duration_ms: float,
    error: Optional[Exception] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build one API-level log record.
    """
    record: Dict[str, Any] = {
        "created_at": utc_now_iso(),
        "event_type": "api_request",
        "request_id": request_id,
        "method": method,
        "path": path,
        "endpoint": endpoint,
        "query_preview": compact_text(query),
        "status_code": status_code,
        "ok": ok,
        "duration_ms": round(float(duration_ms), 3),
    }

    if error is not None:
        record["error_type"] = type(error).__name__
        record["error_message"] = str(error)

    if extra:
        record["extra"] = extra

    return record


def build_pipeline_success_record(
    request_id: str,
    endpoint: str,
    query: str,
    duration_ms: float,
    result: Any,
    retrieval_only: bool,
) -> Dict[str, Any]:
    """
    Build one successful pipeline-level log record.
    """
    retrieval_package = getattr(result, "retrieval_package", {})
    generation_log = getattr(result, "generation_log", {})
    paths = getattr(result, "paths", {})

    return {
        "created_at": utc_now_iso(),
        "event_type": "pipeline_run",
        "request_id": request_id,
        "endpoint": endpoint,
        "ok": True,
        "retrieval_only": retrieval_only,
        "query_preview": compact_text(query),
        "duration_ms": round(float(duration_ms), 3),
        "retrieval": summarize_retrieval_package(retrieval_package),
        "generation": get_generation_validation_summary(generation_log),
        "paths": paths,
    }


def build_pipeline_error_record(
    request_id: str,
    endpoint: str,
    query: Optional[str],
    duration_ms: float,
    error: Exception,
    retrieval_only: bool,
) -> Dict[str, Any]:
    """
    Build one failed pipeline-level log record.
    """
    return {
        "created_at": utc_now_iso(),
        "event_type": "pipeline_run",
        "request_id": request_id,
        "endpoint": endpoint,
        "ok": False,
        "retrieval_only": retrieval_only,
        "query_preview": compact_text(query),
        "duration_ms": round(float(duration_ms), 3),
        "error_type": type(error).__name__,
        "error_message": str(error),
    }


# ============================================================
# Public logging functions
# ============================================================

def log_api_request(
    request_id: str,
    method: str,
    path: str,
    endpoint: str,
    query: Optional[str],
    status_code: int,
    ok: bool,
    duration_ms: float,
    error: Optional[Exception] = None,
    extra: Optional[Dict[str, Any]] = None,
) -> bool:
    """
    Write one API request log.
    """
    record = build_api_log_record(
        request_id=request_id,
        method=method,
        path=path,
        endpoint=endpoint,
        query=query,
        status_code=status_code,
        ok=ok,
        duration_ms=duration_ms,
        error=error,
        extra=extra,
    )

    return append_jsonl(API_LOG_PATH, record)


def log_pipeline_success(
    request_id: str,
    endpoint: str,
    query: str,
    duration_ms: float,
    result: Any,
    retrieval_only: bool,
) -> bool:
    """
    Write one successful pipeline run log.
    """
    record = build_pipeline_success_record(
        request_id=request_id,
        endpoint=endpoint,
        query=query,
        duration_ms=duration_ms,
        result=result,
        retrieval_only=retrieval_only,
    )

    return append_jsonl(PIPELINE_LOG_PATH, record)


def log_pipeline_error(
    request_id: str,
    endpoint: str,
    query: Optional[str],
    duration_ms: float,
    error: Exception,
    retrieval_only: bool,
) -> bool:
    """
    Write one failed pipeline run log.
    """
    record = build_pipeline_error_record(
        request_id=request_id,
        endpoint=endpoint,
        query=query,
        duration_ms=duration_ms,
        error=error,
        retrieval_only=retrieval_only,
    )

    return append_jsonl(PIPELINE_LOG_PATH, record)

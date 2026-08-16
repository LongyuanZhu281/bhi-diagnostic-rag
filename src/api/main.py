from __future__ import annotations

import asyncio
import logging
import os
import re
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Any, Deque, Dict, Literal, Optional
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, constr
from dotenv import load_dotenv
from starlette.concurrency import run_in_threadpool

from src.config_loader import load_rag_config
from src.observability.logging_utils import (
    API_LOG_PATH,
    PIPELINE_LOG_PATH,
    log_api_request,
    log_pipeline_error,
    log_pipeline_success,
    new_request_id,
    tail_jsonl,
)
from src.providers.reranker_provider import prewarm_local_reranker
from src.rag.generate_answer import get_device
from src.rag.pipeline import RagPipelineResult, run_rag_pipeline


# ============================================================
# FastAPI app / public-demo settings
# ============================================================

load_dotenv()
APP_ENV = os.getenv("APP_ENV", "development").strip().lower()
PUBLIC_TIMEOUT_SECONDS = 120.0
PUBLIC_MAX_CONCURRENCY = 2
PUBLIC_RATE_LIMIT = 5
PUBLIC_RATE_WINDOW_SECONDS = 600.0
PUBLIC_REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
LOGGER = logging.getLogger(__name__)


def fastapi_docs_settings(environment: str) -> Dict[str, Optional[str]]:
    """Disable interactive/schema routes when the process starts in production."""
    if environment == "production":
        return {"docs_url": None, "redoc_url": None, "openapi_url": None}
    return {"docs_url": "/docs", "redoc_url": "/redoc", "openapi_url": "/openapi.json"}


def prewarm_demo_reranker() -> None:
    """Load only the configured local demo reranker during process startup."""
    config = load_rag_config("config/rag_demo_config.yaml")
    prewarm_local_reranker(config, device=get_device("auto"))


@asynccontextmanager
async def app_lifespan(_app: FastAPI):
    try:
        await run_in_threadpool(prewarm_demo_reranker)
    except Exception as error:
        LOGGER.error(
            "Local demo reranker prewarm failed (error_type=%s).",
            type(error).__name__,
        )
        raise RuntimeError("Local demo reranker prewarm failed.") from None
    yield

app = FastAPI(
    title="BHI Diagnostic RAG API",
    description=(
        "HTTP API for the BHI Diagnostic RAG pipeline. "
        "The API calls the same run_rag_pipeline() function used by the CLI runner."
    ),
    version="0.2.0",
    lifespan=app_lifespan,
    **fastapi_docs_settings(APP_ENV),
)


def parse_cors_origins(value: Optional[str], environment: str) -> list[str]:
    """Parse an explicit comma-separated browser-origin allowlist."""
    if value is None and environment != "production":
        value = (
            "http://localhost:3000,http://localhost:5173,"
            "http://127.0.0.1:3000,http://127.0.0.1:5173"
        )
    origins = []
    for raw_origin in (value or "").split(","):
        origin = raw_origin.strip().rstrip("/")
        parsed = urlparse(origin)
        if origin == "*" or parsed.scheme not in {"http", "https"} or not parsed.netloc:
            continue
        if origin not in origins:
            origins.append(origin)
    return origins


PUBLIC_CORS_ORIGINS = parse_cors_origins(os.getenv("PUBLIC_CORS_ORIGINS"), APP_ENV)
if PUBLIC_CORS_ORIGINS:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=PUBLIC_CORS_ORIGINS,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type", "X-Request-ID"],
    )


# ============================================================
# Middleware
# ============================================================

@app.middleware("http")
async def add_request_id_header(request: Request, call_next):
    """
    Add X-Request-ID to every response.

    This connects API responses, api_requests.jsonl, and pipeline_runs.jsonl.
    """
    supplied_request_id = request.headers.get("x-request-id")
    if request.url.path.startswith("/public/"):
        request_id = (
            supplied_request_id
            if supplied_request_id and PUBLIC_REQUEST_ID_PATTERN.fullmatch(supplied_request_id)
            else new_request_id()
        )
    else:
        request_id = supplied_request_id or new_request_id()
    request.state.request_id = request_id

    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id

    return response


@app.middleware("http")
async def hide_internal_routes_in_production(request: Request, call_next):
    """Expose only health and the narrow public query route in production."""
    if APP_ENV == "production" and request.url.path not in {"/health", "/public/rag/query"}:
        return JSONResponse(status_code=404, content={"detail": "Not Found"})
    return await call_next(request)


# ============================================================
# Request models
# ============================================================

class RetrievalRequest(BaseModel):
    """
    Request body for retrieval-only search.

    This endpoint runs:
        Milvus dense retrieval
        + BM25 sparse retrieval
        + hybrid fusion
        + project-aware rerank

    It does not run generation.
    """
    query: str = Field(
        ...,
        min_length=1,
        description="User query.",
        examples=["HLE 为什么 BHI 得分高？"],
    )

    config_path: str = Field(
        default="config/rag_config.yaml",
        description="Path to rag_config.yaml.",
    )

    top_k: int = Field(
        default=8,
        ge=1,
        le=50,
        description="Final number of reranked evidence chunks.",
    )

    candidate_k: int = Field(
        default=40,
        ge=1,
        le=200,
        description="Number of hybrid candidates sent into reranker.",
    )

    dense_candidates: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Dense candidate count before hybrid fusion.",
    )

    bm25_candidates: int = Field(
        default=50,
        ge=1,
        le=500,
        description="BM25 candidate count before hybrid fusion.",
    )

    rrf_k: int = Field(
        default=60,
        ge=1,
        le=500,
        description="RRF smoothing constant.",
    )

    dense_backend: Optional[str] = Field(
        default=None,
        description="Dense backend override: milvus or local_numpy. If omitted, read from config.",
        examples=["milvus"],
    )

    milvus_filter_expr: str = Field(
        default="",
        description="Optional Milvus scalar filter expression.",
    )

    auto_filter: bool = Field(
        default=False,
        description="Automatically apply benchmark_name filter when one benchmark is detected.",
    )

    reranker_model_name: str = Field(
        default="BAAI/bge-reranker-base",
        description="Cross-encoder reranker model name.",
    )

    reranker_batch_size: int = Field(
        default=8,
        ge=1,
        le=64,
        description="Batch size for reranker scoring.",
    )

    reranker_max_length: int = Field(
        default=512,
        ge=64,
        le=2048,
        description="Max token length for query-chunk pairs in reranker.",
    )

    hybrid_score_weight: float = Field(
        default=0.05,
        ge=0.0,
        le=1.0,
        description="Small weight for first-stage hybrid score in final rerank score.",
    )

    device: str = Field(
        default="auto",
        description="auto, cuda, or cpu.",
    )

    save_latest: bool = Field(
        default=True,
        description="Save latest prompt/retrieval artifacts.",
    )

    save_history: bool = Field(
        default=False,
        description="Save timestamped history artifacts. Usually false for API calls.",
    )

    disable_project_rules: bool = Field(
        default=False,
        description="Disable project-aware rules in first-stage hybrid retrieval.",
    )

    disable_project_guardrails: bool = Field(
        default=False,
        description="Disable project-aware guardrails after rerank.",
    )

    include_results_text: bool = Field(
        default=True,
        description="Whether to include retrieved chunk text in API response.",
    )

    enable_logging: bool = Field(
        default=True,
        description="Whether to write API and pipeline logs for this request.",
    )


class RagQueryRequest(RetrievalRequest):
    """
    Request body for full RAG answer generation.

    This endpoint runs:
        retrieval + rerank
        + structured grounded generation
        + citation validation / repair / fallback
    """
    model_name: Optional[str] = Field(
        default=None,
        description="Generation model override. If omitted, read from config.",
    )

    max_new_tokens: Optional[int] = Field(
        default=None,
        ge=1,
        le=4096,
        description="Manual generation max_new_tokens override.",
    )

    repair_max_new_tokens: int = Field(
        default=900,
        ge=1,
        le=4096,
        description="Maximum new tokens for JSON/citation repair generation.",
    )

    repair_attempts: int = Field(
        default=1,
        ge=0,
        le=3,
        description="Number of repair attempts if structured generation fails validation.",
    )

    disable_citation_repair: bool = Field(
        default=False,
        description="Disable automatic citation repair and deterministic fallback.",
    )

    include_debug: bool = Field(
        default=False,
        description="Whether to include full retrieval package and generation log.",
    )


class PublicRagQueryRequest(BaseModel):
    """Strict public request: callers may provide only a bounded query."""
    model_config = ConfigDict(extra="forbid")

    query: constr(strip_whitespace=True, min_length=1, max_length=500)  # type: ignore[valid-type]


class PublicSource(BaseModel):
    evidence_id: str
    benchmark_name: Optional[str] = None
    source_title: Optional[str] = None
    source_url: Optional[str] = None
    doc_type: Optional[str] = None
    category: Optional[str] = None
    page: Optional[int] = None


class PublicMeta(BaseModel):
    request_id: str
    model: Optional[str] = None
    latency_ms: float
    status: Literal["success", "fallback"]


class PublicRagResponse(BaseModel):
    ok: Literal[True] = True
    query: str
    answer: str
    sources: list[PublicSource]
    meta: PublicMeta


class PublicErrorResponse(BaseModel):
    ok: Literal[False] = False
    request_id: str
    message: str


# ============================================================
# Response helpers
# ============================================================

def get_request_id(request: Request) -> str:
    """
    Get request id created by middleware.
    """
    request_id = getattr(request.state, "request_id", None)

    if request_id:
        return str(request_id)

    return new_request_id()


def compact_evidence_item(
    item: Dict[str, Any],
    include_text: bool,
) -> Dict[str, Any]:
    """
    Convert one evidence item into compact API response format.
    """
    record = {
        "rank": item.get("rank"),
        "evidence_id": item.get("evidence_id"),
        "score": item.get("score"),
        "reranker_score": item.get("reranker_score"),
        "hybrid_score": item.get("hybrid_score"),
        "dense_score": item.get("dense_score"),
        "bm25_score": item.get("bm25_score"),
        "benchmark_name": item.get("benchmark_name"),
        "content_category": item.get("content_category"),
        "chunk_type": item.get("chunk_type"),
        "doc_type": item.get("doc_type"),
        "source_title": item.get("source_title"),
        "source_url": item.get("source_url"),
        "local_path": item.get("local_path"),
        "page_number": item.get("page_number"),
        "labels": item.get("labels"),
    }

    if include_text:
        record["text"] = item.get("text", "")

    return record


def build_retrieval_response(
    result: RagPipelineResult,
    include_results_text: bool,
    request_id: str,
) -> Dict[str, Any]:
    """
    Build retrieval-only response from pipeline result.
    """
    retrieval_package = result.retrieval_package
    results = retrieval_package.get("results", [])

    if not isinstance(results, list):
        results = []

    return {
        "ok": True,
        "request_id": request_id,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "query": result.query,
        "retrieval_mode": retrieval_package.get("retrieval_mode"),
        "first_stage_retrieval_mode": retrieval_package.get("first_stage_retrieval_mode"),
        "dense_backend": retrieval_package.get("dense_backend"),
        "top_k": retrieval_package.get("top_k"),
        "candidate_k": retrieval_package.get("candidate_k"),
        "detected_benchmarks": retrieval_package.get("detected_benchmarks"),
        "query_intents": retrieval_package.get("query_intents"),
        "preliminary_question_type": retrieval_package.get("preliminary_question_type"),
        "grounding_policy": retrieval_package.get("grounding_policy"),
        "result_count": len(results),
        "results": [
            compact_evidence_item(item, include_text=include_results_text)
            for item in results
            if isinstance(item, dict)
        ],
        "paths": result.paths,
    }


def build_generation_summary(generation_log: Dict[str, Any]) -> Dict[str, Any]:
    """
    Build compact generation / grounding validation summary.
    """
    metadata = generation_log.get("metadata", {})
    final_validation = generation_log.get("final_validation", {})
    structured_validation = generation_log.get("structured_validation", {})
    quality_validation = structured_validation.get("quality_validation") or {}

    if not isinstance(metadata, dict):
        metadata = {}

    if not isinstance(final_validation, dict):
        final_validation = {}

    if not isinstance(structured_validation, dict):
        structured_validation = {}

    if not isinstance(quality_validation, dict):
        quality_validation = {}

    return {
        "model_name": metadata.get("model_name"),
        "device": metadata.get("device"),
        "max_new_tokens": metadata.get("max_new_tokens"),
        "max_new_tokens_source": metadata.get("max_new_tokens_source"),
        "repair_used": generation_log.get("repair_used"),
        "fallback_used": generation_log.get("fallback_used"),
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


def build_rag_response(
    result: RagPipelineResult,
    include_results_text: bool,
    include_debug: bool,
    request_id: str,
) -> Dict[str, Any]:
    """
    Build full RAG response from pipeline result.
    """
    retrieval_response = build_retrieval_response(
        result=result,
        include_results_text=include_results_text,
        request_id=request_id,
    )

    response = {
        **retrieval_response,
        "answer": result.answer,
        "generation": build_generation_summary(result.generation_log),
    }

    if include_debug:
        response["debug"] = {
            "retrieval_package": result.retrieval_package,
            "generation_log": result.generation_log,
            "prompt": result.prompt,
            "answer_markdown": result.answer_markdown,
        }

    return response


class ProcessLocalRateLimiter:
    """Small fixed-window-equivalent sliding limiter for a single demo process."""

    def __init__(self, limit: int, window_seconds: float) -> None:
        self.limit = int(limit)
        self.window_seconds = float(window_seconds)
        self._events: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, client_key: str, now: Optional[float] = None) -> bool:
        timestamp = time.monotonic() if now is None else float(now)
        cutoff = timestamp - self.window_seconds
        with self._lock:
            events = self._events[client_key]
            while events and events[0] <= cutoff:
                events.popleft()
            if len(events) >= self.limit:
                return False
            events.append(timestamp)
            return True

    def clear(self) -> None:
        with self._lock:
            self._events.clear()


_PUBLIC_RATE_LIMITER = ProcessLocalRateLimiter(
    PUBLIC_RATE_LIMIT, PUBLIC_RATE_WINDOW_SECONDS
)
_PUBLIC_CONCURRENCY = threading.BoundedSemaphore(PUBLIC_MAX_CONCURRENCY)


def safe_public_source_url(value: Any) -> Optional[str]:
    """Return only absolute HTTP(S) source URLs."""
    text = str(value or "").strip()
    parsed = urlparse(text)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return None
    return text


def ordered_used_evidence_ids(generation_log: Dict[str, Any]) -> list[str]:
    """Resolve cited evidence IDs in their existing deterministic order."""
    summary = build_generation_summary(generation_log)
    values = summary.get("used_evidence_ids") or summary.get("citations") or []
    if not isinstance(values, list):
        values = []
    ordered = []
    for value in values:
        evidence_id = str(value or "").strip().upper().replace("[", "").replace("]", "")
        if re.fullmatch(r"E\d+", evidence_id) and evidence_id not in ordered:
            ordered.append(evidence_id)
    return ordered


def build_public_rag_response(
    result: RagPipelineResult,
    request_id: str,
    latency_ms: float,
) -> Dict[str, Any]:
    """Build the narrow public contract from data already produced by the pipeline."""
    results = result.retrieval_package.get("results", [])
    if not isinstance(results, list):
        results = []
    by_evidence_id = {
        str(item.get("evidence_id", "")).strip().upper(): item
        for item in results
        if isinstance(item, dict) and item.get("evidence_id")
    }
    sources = []
    for evidence_id in ordered_used_evidence_ids(result.generation_log):
        item = by_evidence_id.get(evidence_id)
        if not isinstance(item, dict):
            continue
        page = item.get("page_number")
        sources.append({
            "evidence_id": evidence_id,
            "benchmark_name": item.get("benchmark_name"),
            "source_title": item.get("source_title"),
            "source_url": safe_public_source_url(item.get("source_url")),
            "doc_type": item.get("doc_type"),
            "category": item.get("content_category"),
            "page": int(page) if page is not None else None,
        })

    metadata = result.generation_log.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    return {
        "ok": True,
        "query": result.query,
        "answer": result.answer,
        "sources": sources,
        "meta": {
            "request_id": request_id,
            "model": metadata.get("generation_model") or metadata.get("model_name"),
            "latency_ms": round(float(latency_ms), 3),
            "status": "fallback" if result.generation_log.get("fallback_used") else "success",
        },
    }


def public_error_response(status_code: int, request_id: str, message: str) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"ok": False, "request_id": request_id, "message": message},
    )


def public_client_key(request: Request) -> str:
    """Use the direct peer address; do not trust unconfigured proxy headers."""
    return request.client.host if request.client and request.client.host else "unknown"


def _consume_background_future(future: Any) -> None:
    """Retrieve late worker exceptions after a public timeout."""
    try:
        future.result()
    except Exception:
        pass


def pipeline_error_to_http(error: Exception) -> HTTPException:
    """
    Convert pipeline exception into HTTP 500.

    The detailed string is useful during local development.
    For production, this could be replaced with safer error messages.
    """
    return HTTPException(
        status_code=500,
        detail={
            "error_type": type(error).__name__,
            "message": str(error),
        },
    )


# ============================================================
# Observability routes
# ============================================================

@app.get("/observability/logs")
def observability_log_paths() -> Dict[str, Any]:
    """
    Return local JSONL log file paths.
    """
    return {
        "ok": True,
        "api_log_path": str(API_LOG_PATH),
        "pipeline_log_path": str(PIPELINE_LOG_PATH),
    }


@app.get("/observability/recent")
def observability_recent_logs(
    log_name: str = "api",
    limit: int = 20,
) -> Dict[str, Any]:
    """
    Return recent JSONL log records.

    Args:
        log_name: api or pipeline.
        limit: Number of recent records.
    """
    if log_name == "api":
        path = API_LOG_PATH
    elif log_name == "pipeline":
        path = PIPELINE_LOG_PATH
    else:
        raise HTTPException(
            status_code=400,
            detail="log_name must be 'api' or 'pipeline'.",
        )

    return {
        "ok": True,
        "log_name": log_name,
        "path": str(path),
        "limit": limit,
        "records": tail_jsonl(path, limit=limit),
    }


# ============================================================
# Core routes
# ============================================================

@app.post(
    "/public/rag/query",
    response_model=PublicRagResponse,
    responses={
        429: {"model": PublicErrorResponse},
        503: {"model": PublicErrorResponse},
        504: {"model": PublicErrorResponse},
    },
)
async def public_rag_query(
    payload: PublicRagQueryRequest,
    request: Request,
) -> Any:
    """Run the frozen demo pipeline through a narrow, bounded public contract."""
    request_id = get_request_id(request)
    endpoint = "/public/rag/query"
    started = time.perf_counter()

    if not _PUBLIC_RATE_LIMITER.allow(public_client_key(request)):
        return public_error_response(
            429, request_id, "Too many requests. Please try again later."
        )

    if not _PUBLIC_CONCURRENCY.acquire(blocking=False):
        return public_error_response(
            503, request_id, "The benchmark assistant is currently busy."
        )

    def run_public_pipeline() -> RagPipelineResult:
        try:
            return run_rag_pipeline(
                query=payload.query,
                config_path="config/rag_demo_config.yaml",
                save_latest=False,
                save_history=False,
                no_history=True,
                retrieval_only=False,
            )
        finally:
            _PUBLIC_CONCURRENCY.release()

    loop = asyncio.get_running_loop()
    try:
        worker = loop.run_in_executor(None, run_public_pipeline)
    except Exception as error:
        _PUBLIC_CONCURRENCY.release()
        duration_ms = (time.perf_counter() - started) * 1000.0
        log_pipeline_error(
            request_id, endpoint, payload.query, duration_ms, error, False
        )
        log_api_request(
            request_id, request.method, str(request.url.path), endpoint,
            payload.query, 503, False, duration_ms, error=error,
        )
        return public_error_response(
            503, request_id, "The benchmark assistant is temporarily unavailable."
        )

    try:
        result = await asyncio.wait_for(
            asyncio.shield(worker), timeout=PUBLIC_TIMEOUT_SECONDS
        )
    except asyncio.TimeoutError:
        worker.add_done_callback(_consume_background_future)
        duration_ms = (time.perf_counter() - started) * 1000.0
        timeout_error = TimeoutError("Public RAG request exceeded its application deadline.")
        log_pipeline_error(
            request_id, endpoint, payload.query, duration_ms, timeout_error, False
        )
        log_api_request(
            request_id, request.method, str(request.url.path), endpoint,
            payload.query, 504, False, duration_ms, error=timeout_error,
        )
        return public_error_response(
            504, request_id, "The benchmark assistant timed out. Please try again."
        )
    except Exception as error:
        duration_ms = (time.perf_counter() - started) * 1000.0
        log_pipeline_error(
            request_id, endpoint, payload.query, duration_ms, error, False
        )
        log_api_request(
            request_id, request.method, str(request.url.path), endpoint,
            payload.query, 503, False, duration_ms, error=error,
        )
        return public_error_response(
            503, request_id, "The benchmark assistant is temporarily unavailable."
        )

    duration_ms = (time.perf_counter() - started) * 1000.0
    log_pipeline_success(
        request_id, endpoint, payload.query, duration_ms, result, False
    )
    log_api_request(
        request_id, request.method, str(request.url.path), endpoint,
        payload.query, 200, True, duration_ms,
        extra={"source_count": len(ordered_used_evidence_ids(result.generation_log))},
    )
    return build_public_rag_response(result, request_id, duration_ms)

@app.get("/health")
def health_check() -> Dict[str, Any]:
    """
    Basic process-level health check.

    This only verifies that the FastAPI process is running.
    It does not load models or query Milvus.
    """
    return {
        "ok": True,
        "service": "bhi-diagnostic-rag-api",
        "version": "0.2.0",
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }


@app.post("/retrieval/search")
async def retrieval_search(
    payload: RetrievalRequest,
    request: Request,
) -> Dict[str, Any]:
    """
    Run retrieval-only search.

    This is useful for debugging whether Milvus dense retrieval, BM25,
    hybrid fusion, and project-aware rerank are working before generation.
    """
    request_id = get_request_id(request)
    started = time.perf_counter()
    endpoint = "/retrieval/search"

    try:
        result = await run_in_threadpool(
            run_rag_pipeline,
            query=payload.query,
            config_path=payload.config_path,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            dense_candidates=payload.dense_candidates,
            bm25_candidates=payload.bm25_candidates,
            rrf_k=payload.rrf_k,
            dense_backend=payload.dense_backend,
            milvus_filter_expr=payload.milvus_filter_expr,
            auto_filter=payload.auto_filter,
            reranker_model_name=payload.reranker_model_name,
            reranker_batch_size=payload.reranker_batch_size,
            reranker_max_length=payload.reranker_max_length,
            hybrid_score_weight=payload.hybrid_score_weight,
            device=payload.device,
            save_latest=payload.save_latest,
            save_history=payload.save_history,
            no_history=not payload.save_history,
            retrieval_only=True,
            disable_project_rules=payload.disable_project_rules,
            disable_project_guardrails=payload.disable_project_guardrails,
        )

        duration_ms = (time.perf_counter() - started) * 1000.0

        if payload.enable_logging:
            log_pipeline_success(
                request_id=request_id,
                endpoint=endpoint,
                query=payload.query,
                duration_ms=duration_ms,
                result=result,
                retrieval_only=True,
            )
            log_api_request(
                request_id=request_id,
                method=request.method,
                path=str(request.url.path),
                endpoint=endpoint,
                query=payload.query,
                status_code=200,
                ok=True,
                duration_ms=duration_ms,
                extra={
                    "dense_backend": result.retrieval_package.get("dense_backend"),
                    "result_count": len(result.retrieval_package.get("results", [])),
                },
            )

        return build_retrieval_response(
            result=result,
            include_results_text=payload.include_results_text,
            request_id=request_id,
        )

    except Exception as error:
        duration_ms = (time.perf_counter() - started) * 1000.0

        if payload.enable_logging:
            log_pipeline_error(
                request_id=request_id,
                endpoint=endpoint,
                query=payload.query,
                duration_ms=duration_ms,
                error=error,
                retrieval_only=True,
            )
            log_api_request(
                request_id=request_id,
                method=request.method,
                path=str(request.url.path),
                endpoint=endpoint,
                query=payload.query,
                status_code=500,
                ok=False,
                duration_ms=duration_ms,
                error=error,
            )

        raise pipeline_error_to_http(error) from error


@app.post("/rag/query")
async def rag_query(
    payload: RagQueryRequest,
    request: Request,
) -> Dict[str, Any]:
    """
    Run full RAG answer generation.

    This endpoint uses the same core pipeline as run_rag.py:
        Milvus-backed hybrid retrieval
        -> project-aware rerank
        -> structured grounded generation
        -> citation validation / repair / fallback
    """
    request_id = get_request_id(request)
    started = time.perf_counter()
    endpoint = "/rag/query"

    try:
        result = await run_in_threadpool(
            run_rag_pipeline,
            query=payload.query,
            config_path=payload.config_path,
            top_k=payload.top_k,
            candidate_k=payload.candidate_k,
            dense_candidates=payload.dense_candidates,
            bm25_candidates=payload.bm25_candidates,
            rrf_k=payload.rrf_k,
            dense_backend=payload.dense_backend,
            milvus_filter_expr=payload.milvus_filter_expr,
            auto_filter=payload.auto_filter,
            reranker_model_name=payload.reranker_model_name,
            reranker_batch_size=payload.reranker_batch_size,
            reranker_max_length=payload.reranker_max_length,
            hybrid_score_weight=payload.hybrid_score_weight,
            model_name=payload.model_name,
            max_new_tokens=payload.max_new_tokens,
            repair_max_new_tokens=payload.repair_max_new_tokens,
            repair_attempts=payload.repair_attempts,
            disable_citation_repair=payload.disable_citation_repair,
            device=payload.device,
            save_latest=payload.save_latest,
            save_history=payload.save_history,
            no_history=not payload.save_history,
            retrieval_only=False,
            disable_project_rules=payload.disable_project_rules,
            disable_project_guardrails=payload.disable_project_guardrails,
        )

        duration_ms = (time.perf_counter() - started) * 1000.0

        if payload.enable_logging:
            generation_log = result.generation_log or {}
            final_validation = generation_log.get("final_validation", {})
            structured_validation = generation_log.get("structured_validation", {})

            log_pipeline_success(
                request_id=request_id,
                endpoint=endpoint,
                query=payload.query,
                duration_ms=duration_ms,
                result=result,
                retrieval_only=False,
            )
            log_api_request(
                request_id=request_id,
                method=request.method,
                path=str(request.url.path),
                endpoint=endpoint,
                query=payload.query,
                status_code=200,
                ok=True,
                duration_ms=duration_ms,
                extra={
                    "dense_backend": result.retrieval_package.get("dense_backend"),
                    "result_count": len(result.retrieval_package.get("results", [])),
                    "structured_validation_passed": structured_validation.get("passed"),
                    "grounding_validation_passed": final_validation.get("passed"),
                    "repair_used": generation_log.get("repair_used"),
                    "fallback_used": generation_log.get("fallback_used"),
                },
            )

        return build_rag_response(
            result=result,
            include_results_text=payload.include_results_text,
            include_debug=payload.include_debug,
            request_id=request_id,
        )

    except Exception as error:
        duration_ms = (time.perf_counter() - started) * 1000.0

        if payload.enable_logging:
            log_pipeline_error(
                request_id=request_id,
                endpoint=endpoint,
                query=payload.query,
                duration_ms=duration_ms,
                error=error,
                retrieval_only=False,
            )
            log_api_request(
                request_id=request_id,
                method=request.method,
                path=str(request.url.path),
                endpoint=endpoint,
                query=payload.query,
                status_code=500,
                ok=False,
                duration_ms=duration_ms,
                error=error,
            )

        raise pipeline_error_to_http(error) from error

from __future__ import annotations

import argparse
import json
from typing import Any

from src.rag.pipeline import RagPipelineResult, run_rag_pipeline


def parse_top_k(value: str) -> int:
    """
    Parse top-k argument.

    Kept compatible with old CLI style where --top-k could be "auto".
    """
    value = str(value).strip().lower()

    if value == "auto":
        return 8

    try:
        top_k = int(value)
    except ValueError as e:
        raise argparse.ArgumentTypeError(
            f"--top-k must be an integer or 'auto', got: {value}"
        ) from e

    if top_k <= 0:
        raise argparse.ArgumentTypeError("--top-k must be positive.")

    return top_k


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments for the RAG CLI runner.
    """
    parser = argparse.ArgumentParser(
        description=(
            "BHI Diagnostic RAG CLI. "
            "This is a thin CLI wrapper around src.rag.pipeline.run_rag_pipeline."
        )
    )

    parser.add_argument(
        "--query",
        type=str,
        required=True,
        help="User query for the end-to-end RAG pipeline.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/rag_config.yaml",
        help="Path to rag_config.yaml.",
    )

    parser.add_argument(
        "--top-k",
        type=parse_top_k,
        default=8,
        help="Final number of reranked evidence chunks, or 'auto'.",
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=40,
        help="Number of hybrid candidates to send into reranker.",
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
        "--reranker-backend",
        type=str,
        default=None,
        choices=["local_hf", "siliconflow"],
        help="Reranker backend override; otherwise uses config.",
    )

    parser.add_argument(
        "--reranker-model-name",
        type=str,
        default=None,
        help="Reranker model override; otherwise uses config.",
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
        help="Max token length for query-chunk pair in reranker.",
    )

    parser.add_argument(
        "--hybrid-score-weight",
        type=float,
        default=0.05,
        help="Small weight for first-stage hybrid score in final rerank score.",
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
        help="Hugging Face generation model name override.",
    )

    parser.add_argument(
        "--frozen-retrieval",
        default=None,
        help="Generation-only mode using a validated saved retrieval JSON.",
    )

    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Manual override for generation max_new_tokens.",
    )

    parser.add_argument(
        "--repair-max-new-tokens",
        type=int,
        default=900,
        help="Maximum new tokens for citation/JSON repair generation.",
    )

    parser.add_argument(
        "--repair-attempts",
        type=int,
        default=1,
        help="Number of repair attempts if structured grounded generation fails validation.",
    )

    parser.add_argument(
        "--disable-citation-repair",
        action="store_true",
        help="Disable automatic structured JSON repair and deterministic fallback.",
    )

    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="auto, cuda, or cpu.",
    )

    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Only run Milvus-backed retrieval + rerank, skip generation.",
    )

    parser.add_argument(
        "--disable-project-rules",
        action="store_true",
        help="Disable project-aware rules in first-stage hybrid retrieval.",
    )

    parser.add_argument(
        "--disable-project-guardrails",
        action="store_true",
        help="Disable project-aware guardrails after rerank.",
    )

    parser.add_argument(
        "--no-history",
        action="store_true",
        help="Do not save timestamped run artifacts under data/rag_outputs/runs.",
    )

    parser.add_argument(
        "--json-summary",
        action="store_true",
        help="Print compact JSON summary instead of verbose text summary.",
    )

    return parser.parse_args()


def build_summary(result: RagPipelineResult) -> dict[str, Any]:
    """
    Build compact CLI/API-friendly summary.
    """
    retrieval_package = result.retrieval_package
    generation_log = result.generation_log or {}

    final_validation = generation_log.get("final_validation", {})
    structured_validation = generation_log.get("structured_validation", {})

    return {
        "query": result.query,
        "retrieval_mode": retrieval_package.get("retrieval_mode"),
        "first_stage_retrieval_mode": retrieval_package.get("first_stage_retrieval_mode"),
        "dense_backend": retrieval_package.get("dense_backend"),
        "top_k": retrieval_package.get("top_k"),
        "candidate_k": retrieval_package.get("candidate_k"),
        "detected_benchmarks": retrieval_package.get("detected_benchmarks"),
        "query_intents": retrieval_package.get("query_intents"),
        "preliminary_question_type": retrieval_package.get("preliminary_question_type"),
        "result_count": len(retrieval_package.get("results", [])),
        "answer_available": bool(result.answer),
        "grounding_validation_passed": final_validation.get("passed"),
        "structured_validation_passed": structured_validation.get("passed"),
        "repair_used": generation_log.get("repair_used"),
        "fallback_used": generation_log.get("fallback_used"),
        "generation_backend": generation_log.get("generation_backend"),
        "generation_model": generation_log.get("generation_model"),
        "generation_finish_reason": generation_log.get("generation_finish_reason"),
        "generation_total_tokens": generation_log.get("generation_total_tokens"),
        "retrieval_fingerprint": retrieval_package.get("retrieval_fingerprint"),
        "paths": result.paths,
    }


def print_retrieval_summary(result: RagPipelineResult) -> None:
    """
    Print compact retrieval summary.
    """
    retrieval_package = result.retrieval_package

    print("\n[Retrieval Summary]")
    print(f"Retrieval mode: {retrieval_package.get('retrieval_mode')}")
    print(f"First-stage retrieval mode: {retrieval_package.get('first_stage_retrieval_mode')}")
    print(f"Dense backend: {retrieval_package.get('dense_backend')}")
    print(f"Detected benchmarks: {retrieval_package.get('detected_benchmarks')}")
    print(f"Query intents: {retrieval_package.get('query_intents')}")
    print(f"Question type: {retrieval_package.get('preliminary_question_type')}")
    print(f"Top k: {retrieval_package.get('top_k')}")
    print(f"Candidate k: {retrieval_package.get('candidate_k')}")

    print("\nTop retrieved evidence:")

    for item in retrieval_package.get("results", []):
        print(
            f"Rank {item.get('rank')} | "
            f"{item.get('evidence_id')} | "
            f"{item.get('benchmark_name')} | "
            f"{item.get('content_category')} | "
            f"{item.get('doc_type')} | "
            f"{item.get('source_title')}"
        )


def print_generation_summary(result: RagPipelineResult) -> None:
    """
    Print compact generation summary.
    """
    if not result.generation_log:
        print("\n[Generation Summary]")
        print("Generation skipped because --retrieval-only was used.")
        return

    final_validation = result.generation_log.get("final_validation", {})
    structured_validation = result.generation_log.get("structured_validation", {})
    metadata = result.generation_log.get("metadata", {})

    print("\n[Generation Summary]")
    print(f"Model name: {metadata.get('model_name')}")
    print(f"Device: {metadata.get('device')}")
    print(f"Structured validation passed: {structured_validation.get('passed')}")
    print(f"Structured validation errors: {structured_validation.get('errors')}")
    print(f"Grounding validation passed: {final_validation.get('passed')}")
    print(f"Grounding validation errors: {final_validation.get('errors')}")
    print(f"Citations used: {final_validation.get('unique_citations')}")
    print(f"Invalid citations: {final_validation.get('invalid_citations')}")
    print(f"Repair used: {result.generation_log.get('repair_used')}")
    print(f"Fallback used: {result.generation_log.get('fallback_used')}")


def print_answer_preview(result: RagPipelineResult, max_chars: int = 3000) -> None:
    """
    Print final answer preview.
    """
    if not result.answer:
        return

    print("\n[Final Answer]")
    print("-" * 100)
    print(result.answer[:max_chars])

    if len(result.answer) > max_chars:
        print("\n[Output truncated in terminal preview. Full answer saved to latest_answer.md]")


def print_paths(result: RagPipelineResult) -> None:
    """
    Print saved artifact paths.
    """
    print("\n[Saved Artifacts]")

    for key, value in result.paths.items():
        print(f"{key}: {value}")


def main() -> None:
    """
    Run the end-to-end RAG pipeline from CLI.
    """
    args = parse_args()

    print("=" * 100)
    print("BHI Diagnostic RAG Pipeline")
    print("=" * 100)
    print(f"Query: {args.query}")
    print(f"Config: {args.config}")
    print(f"Top k: {args.top_k}")
    print(f"Candidate k: {args.candidate_k}")
    print(f"Dense backend override: {args.dense_backend}")
    print(f"Retrieval only: {args.retrieval_only}")

    result = run_rag_pipeline(
        query=args.query,
        config_path=args.config,
        top_k=args.top_k,
        candidate_k=args.candidate_k,
        dense_candidates=args.dense_candidates,
        bm25_candidates=args.bm25_candidates,
        rrf_k=args.rrf_k,
        dense_backend=args.dense_backend,
        milvus_filter_expr=args.milvus_filter_expr,
        auto_filter=args.auto_filter,
        reranker_backend=args.reranker_backend,
        reranker_model_name=args.reranker_model_name,
        reranker_batch_size=args.reranker_batch_size,
        reranker_max_length=args.reranker_max_length,
        hybrid_score_weight=args.hybrid_score_weight,
        model_name=args.model_name,
        generation_backend=args.generation_backend,
        frozen_retrieval_path=args.frozen_retrieval,
        max_new_tokens=args.max_new_tokens,
        repair_max_new_tokens=args.repair_max_new_tokens,
        repair_attempts=args.repair_attempts,
        disable_citation_repair=args.disable_citation_repair,
        device=args.device,
        no_history=args.no_history,
        retrieval_only=args.retrieval_only,
        disable_project_rules=args.disable_project_rules,
        disable_project_guardrails=args.disable_project_guardrails,
    )

    summary = build_summary(result)

    if args.json_summary:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    print_retrieval_summary(result)
    print_generation_summary(result)
    print_answer_preview(result)
    print_paths(result)

    print("\nPipeline finished.")


if __name__ == "__main__":
    main()

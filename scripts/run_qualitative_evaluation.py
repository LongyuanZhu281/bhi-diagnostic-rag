"""Run guarded, unscored qualitative questions through the existing full RAG pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Callable

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.rag.pipeline import RagPipelineResult, run_rag_pipeline


REVIEW_FIELDS = (
    "Relevance",
    "Understandability",
    "Explanation quality",
    "Evidence use",
    "Calibration",
    "Usefulness",
    "Notes",
)


def load_cases(path: Path) -> list[dict[str, str]]:
    """Load and validate qualitative JSONL cases without evaluation expectations."""
    cases: list[dict[str, str]] = []
    seen: set[str] = set()
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"Case at {path}:{line_number} must be an object.")
            case_id = str(value.get("id") or "").strip()
            query = str(value.get("query") or "").strip()
            if not case_id or not query:
                raise ValueError(f"Case at {path}:{line_number} requires id and query.")
            if case_id in seen:
                raise ValueError(f"Duplicate qualitative case id: {case_id}")
            seen.add(case_id)
            cases.append({"id": case_id, "query": query})
    return cases


def build_case_artifact(case: dict[str, str], result: RagPipelineResult) -> dict[str, Any]:
    """Select objective pipeline outputs for later human review."""
    retrieval = result.retrieval_package
    generation = result.generation_log
    structured = generation.get("structured_validation", {})
    grounding = generation.get("final_validation", {})
    metadata = generation.get("metadata", {})
    evidence_manifest = retrieval.get("evidence_manifest", [])
    if not isinstance(evidence_manifest, list):
        evidence_manifest = []
    return {
        "id": case["id"],
        "query": case["query"],
        "detected_benchmarks": retrieval.get("detected_benchmarks", []),
        "detected_intents": retrieval.get("raw_query_intents", []),
        "question_type": retrieval.get("preliminary_question_type"),
        "evidence_manifest": evidence_manifest[:8],
        "final_answer": result.answer,
        "citations": grounding.get("unique_citations", []),
        "invalid_citations": grounding.get("invalid_citations", []),
        "structured_validation": {
            "passed": structured.get("passed"),
            "errors": structured.get("errors", []),
        },
        "grounding_validation": {
            "passed": grounding.get("passed"),
            "errors": grounding.get("errors", []),
        },
        "repair_used": generation.get("repair_used"),
        "fallback_used": generation.get("fallback_used"),
        "generation": {
            "backend": metadata.get("generation_backend") or generation.get("generation_backend"),
            "model": metadata.get("generation_model") or generation.get("generation_model"),
            "finish_reason": metadata.get("generation_finish_reason") or generation.get("generation_finish_reason"),
            "latency_ms": metadata.get("generation_api_latency_ms") or generation.get("generation_api_latency_ms"),
            "input_tokens": metadata.get("generation_input_tokens") or generation.get("generation_input_tokens"),
            "output_tokens": metadata.get("generation_output_tokens") or generation.get("generation_output_tokens"),
            "total_tokens": metadata.get("generation_total_tokens") or generation.get("generation_total_tokens"),
            "request_count": metadata.get("generation_api_request_count") or generation.get("generation_api_request_count"),
            "retry_count": metadata.get("generation_retry_count") or generation.get("generation_retry_count"),
            "thinking_mode_requested": metadata.get("thinking_mode_requested") if "thinking_mode_requested" in metadata else generation.get("thinking_mode_requested"),
            "thinking_control_method": metadata.get("thinking_control_method") or generation.get("thinking_control_method"),
        },
    }


def build_review_markdown(artifacts: list[dict[str, Any]]) -> str:
    """Render objective outputs followed by intentionally blank review fields."""
    lines = ["# Qualitative RAG Review", "", "No automatic PASS/FAIL or subjective score is assigned.", ""]
    for artifact in artifacts:
        lines.extend([
            f"## {artifact['id']}", "", "Question:", str(artifact["query"]), "",
            "Detected intent/benchmarks:",
            f"- Benchmarks: `{artifact['detected_benchmarks']}`",
            f"- Intents: `{artifact['detected_intents']}`",
            f"- Question type: `{artifact['question_type']}`", "", "Top evidence:",
        ])
        for evidence in artifact.get("evidence_manifest", []):
            lines.append(
                f"- {evidence.get('evidence_id')}: {evidence.get('benchmark_name')} | "
                f"{evidence.get('doc_type')} | {evidence.get('content_category')} | "
                f"{evidence.get('source_title')}"
            )
        validation = {
            "structured": artifact["structured_validation"],
            "grounding": artifact["grounding_validation"],
            "repair_used": artifact["repair_used"],
            "fallback_used": artifact["fallback_used"],
            "citations": artifact["citations"],
            "invalid_citations": artifact["invalid_citations"],
        }
        lines.extend([
            "", "Answer:", str(artifact["final_answer"]), "", "Validation:",
            "```json", json.dumps(validation, ensure_ascii=False, indent=2), "```", "",
            "Human review:",
        ])
        lines.extend(f"- {field}:" for field in REVIEW_FIELDS)
        lines.append("")
    return "\n".join(lines)


def run_cases(
    cases: list[dict[str, str]],
    *,
    config_path: str,
    output_dir: Path,
    review_path: Path,
    device: str = "auto",
    pipeline_runner: Callable[..., RagPipelineResult] = run_rag_pipeline,
) -> list[dict[str, Any]]:
    """Execute full live retrieval/generation and persist unscored review artifacts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[dict[str, Any]] = []
    for index, case in enumerate(cases, start=1):
        print(f"[{index}/{len(cases)}] {case['id']}: {case['query']}")
        result = pipeline_runner(
            query=case["query"],
            config_path=config_path,
            top_k=8,
            candidate_k=40,
            reranker_backend="local_hf",
            generation_backend="siliconflow",
            device=device,
            save_latest=False,
            save_history=False,
            no_history=True,
            retrieval_only=False,
        )
        artifact = build_case_artifact(case, result)
        artifact_path = output_dir / f"{case['id']}.json"
        artifact_path.write_text(
            json.dumps(artifact, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        artifacts.append(artifact)
    review_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.write_text(build_review_markdown(artifacts) + "\n", encoding="utf-8")
    return artifacts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-set", default="data/demo/demo_qualitative_eval_set.jsonl")
    parser.add_argument("--config", default="config/rag_demo_config.yaml")
    parser.add_argument("--output-dir", default="data/demo/qualitative_runs")
    parser.add_argument("--review", default="data/demo/qualitative_review.md")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confirm-paid-calls", action="store_true")
    args = parser.parse_args()
    if not args.confirm_paid_calls:
        raise SystemExit("Refusing live qualitative evaluation without --confirm-paid-calls.")
    cases = load_cases(Path(args.eval_set))
    if len(cases) != 15:
        raise SystemExit(f"Expected exactly 15 qualitative cases, found {len(cases)}.")
    run_cases(
        cases,
        config_path=args.config,
        output_dir=Path(args.output_dir),
        review_path=Path(args.review),
        device=args.device,
    )
    print(f"Saved {len(cases)} qualitative artifacts to {args.output_dir}")
    print(f"Human review file: {args.review}")


if __name__ == "__main__":
    main()

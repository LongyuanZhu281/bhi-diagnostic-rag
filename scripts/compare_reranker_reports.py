"""Compare B1 local-reranker and B2 SiliconFlow-reranker evaluation reports."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.evaluate_retrieval import find_results_list
from src.evaluation.reranker_diagnostics import (
    aggregate_ranking_diagnostics,
    case_ranking_diagnostics,
)


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def read_eval_cases(path: Path) -> dict[str, dict[str, Any]]:
    cases: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            item = json.loads(line)
            cases[str(item["id"])] = item
    return cases


def resolve_source_path(value: Any, report_path: Path) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    if path.is_absolute():
        return path
    for base in (Path.cwd(), report_path.parent):
        candidate = base / path
        if candidate.exists():
            return candidate
    return Path.cwd() / path


def enrich_report(
    report: dict[str, Any], report_path: Path, eval_cases: dict[str, dict[str, Any]]
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    enriched_cases: list[dict[str, Any]] = []
    payloads: dict[str, dict[str, Any]] = {}
    for case_report in report.get("cases", []):
        item = dict(case_report)
        case_id = str(item.get("id"))
        source = resolve_source_path(item.get("retrieval_file"), report_path)
        payload: dict[str, Any] = {}
        if source and source.exists():
            payload = read_json(source)
            payloads[case_id] = payload
        if not item.get("ranking_diagnostics"):
            case = eval_cases.get(case_id, item)
            results = find_results_list(payload) if payload else item.get("top_results", [])
            item["ranking_diagnostics"] = case_ranking_diagnostics(case, results, top_n=8)
        enriched_cases.append(item)
    diagnostic_cases = {
        str(item.get("id")): item.get("ranking_diagnostics", {}) for item in enriched_cases
    }
    return aggregate_ranking_diagnostics(enriched_cases), payloads, diagnostic_cases


def representative_settings(report: dict[str, Any], payloads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    payload = next(iter(payloads.values()), {})
    runner = report.get("runner", {})
    return {
        "dense_backend": payload.get("dense_backend", runner.get("dense_backend")),
        "candidate_k": payload.get("candidate_k", runner.get("candidate_k")),
        "top_k": payload.get("top_k", runner.get("top_k")),
        "chunk_index_path": payload.get("chunk_index_path"),
        "chunk_embeddings_path": payload.get("chunk_embeddings_path"),
        "embedding_model_name": payload.get("embedding_model_name"),
        "reranker_backend": payload.get("reranker_backend", "local_hf"),
        "reranker_model_name": payload.get("reranker_model_name"),
        "project_rules_enabled_in_hybrid": payload.get("project_rules_enabled_in_hybrid"),
        "project_guardrails_enabled_after_rerank": payload.get("project_guardrails_enabled_after_rerank"),
        "hybrid_score_weight": payload.get("hybrid_score_weight"),
    }


def metric_delta(before: Any, after: Any) -> float | None:
    if before is None or after is None:
        return None
    return round(float(after) - float(before), 6)


def build_comparison(
    baseline: dict[str, Any], candidate: dict[str, Any], baseline_path: Path,
    candidate_path: Path, eval_cases: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    baseline_diag, baseline_payloads, baseline_case_diag = enrich_report(baseline, baseline_path, eval_cases)
    candidate_diag, candidate_payloads, candidate_case_diag = enrich_report(candidate, candidate_path, eval_cases)
    baseline_cases = {str(item.get("id")): item for item in baseline.get("cases", [])}
    candidate_cases = {str(item.get("id")): item for item in candidate.get("cases", [])}
    regressions: list[dict[str, Any]] = []
    for case_id in sorted(set(baseline_cases).intersection(candidate_cases)):
        left = baseline_cases[case_id]
        right = candidate_cases[case_id]
        if bool(left.get("passed")) and not bool(right.get("passed")):
            regressions.append({"case_id": case_id, "type": "pass_to_fail"})
        left_diag = baseline_case_diag.get(case_id, {})
        right_diag = candidate_case_diag.get(case_id, {})
        left_rank = left_diag.get("first_target_benchmark_rank")
        right_rank = right_diag.get("first_target_benchmark_rank")
        if left_rank is not None and (right_rank is None or right_rank > left_rank):
            regressions.append({
                "case_id": case_id, "type": "target_rank_worsened",
                "baseline": left_rank, "candidate": right_rank,
            })
        left_coverage = left_diag.get("comparison_target_coverage")
        right_coverage = right_diag.get("comparison_target_coverage")
        if left_coverage is not None and (right_coverage is None or right_coverage < left_coverage):
            regressions.append({
                "case_id": case_id, "type": "comparison_coverage_worsened",
                "baseline": left_coverage, "candidate": right_coverage,
            })
    baseline_settings = representative_settings(baseline, baseline_payloads)
    candidate_settings = representative_settings(candidate, candidate_payloads)
    allowed_changes = {"reranker_backend", "reranker_model_name"}
    unexpected = {
        key: {"baseline": baseline_settings.get(key), "candidate": candidate_settings.get(key)}
        for key in baseline_settings
        if key not in allowed_changes and baseline_settings.get(key) != candidate_settings.get(key)
    }
    diagnostic_deltas = {
        key: metric_delta(baseline_diag.get(key), candidate_diag.get(key))
        for key in baseline_diag
        if key != "cases_with_diagnostics"
    }
    return {
        "baseline_report": str(baseline_path),
        "candidate_report": str(candidate_path),
        "baseline_summary": baseline.get("summary", {}),
        "candidate_summary": candidate.get("summary", {}),
        "baseline_reranker_runtime": baseline.get("reranker_runtime", {}),
        "candidate_reranker_runtime": candidate.get("reranker_runtime", {}),
        "pass_rate_delta": metric_delta(
            baseline.get("summary", {}).get("pass_rate"),
            candidate.get("summary", {}).get("pass_rate"),
        ),
        "baseline_ranking_diagnostics": baseline_diag,
        "candidate_ranking_diagnostics": candidate_diag,
        "ranking_deltas": diagnostic_deltas,
        "baseline_case_diagnostics": baseline_case_diag,
        "candidate_case_diagnostics": candidate_case_diag,
        "baseline_settings": baseline_settings,
        "candidate_settings": candidate_settings,
        "unexpected_non_reranker_changes": unexpected,
        "regressions": regressions,
        "comparison_valid": not unexpected,
    }


def markdown(report: dict[str, Any]) -> str:
    return "\n".join([
        "# Reranker A/B Comparison",
        "",
        f"- Comparison valid (reranker-only): `{report['comparison_valid']}`",
        f"- Baseline pass rate: `{report['baseline_summary'].get('pass_rate')}`",
        f"- Candidate pass rate: `{report['candidate_summary'].get('pass_rate')}`",
        f"- Pass-rate delta: `{report['pass_rate_delta']}`",
        f"- Regression count: `{len(report['regressions'])}`",
        "",
        "## Ranking diagnostics",
        "",
        "```json",
        json.dumps({
            "baseline": report["baseline_ranking_diagnostics"],
            "candidate": report["candidate_ranking_diagnostics"],
            "delta": report["ranking_deltas"],
        }, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Unexpected non-reranker changes",
        "",
        "```json",
        json.dumps(report["unexpected_non_reranker_changes"], ensure_ascii=False, indent=2),
        "```",
        "",
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default="data/demo/retrieval_eval_report.json")
    parser.add_argument("--candidate", default="data/demo/retrieval_eval_report_qwen_reranker.json")
    parser.add_argument("--eval-set", default="data/demo/demo_retrieval_eval_set.jsonl")
    parser.add_argument("--output-json", default="data/demo/reranker_ab_report.json")
    parser.add_argument("--output-md", default="data/demo/reranker_ab_report.md")
    args = parser.parse_args()
    baseline_path = Path(args.baseline)
    candidate_path = Path(args.candidate)
    comparison = build_comparison(
        read_json(baseline_path), read_json(candidate_path), baseline_path,
        candidate_path, read_eval_cases(Path(args.eval_set)),
    )
    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_md.write_text(markdown(comparison), encoding="utf-8")
    print(json.dumps({
        "comparison_valid": comparison["comparison_valid"],
        "pass_rate_delta": comparison["pass_rate_delta"],
        "regression_count": len(comparison["regressions"]),
        "output_json": str(output_json),
        "output_md": str(output_md),
    }, indent=2))


if __name__ == "__main__":
    main()

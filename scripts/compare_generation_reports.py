"""Compare local and Qwen3.6 answer-evaluation reports on identical frozen retrieval."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


SAMPLE_IDS = {
    "demo_hle_bhi", "demo_mmlu_pro_bhi", "demo_swe_bench_bhi",
    "demo_healthbench_bhi", "demo_compare_mmlu",
}


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def delta(left: Any, right: Any) -> float | None:
    if left is None or right is None:
        return None
    return round(float(right) - float(left), 6)


def load_generation_log(case: dict[str, Any]) -> dict[str, Any]:
    path = case.get("generation_log_path")
    if not path:
        return {}
    file_path = Path(str(path))
    return read_json(file_path) if file_path.exists() else {}


def report_metrics(report: dict[str, Any]) -> dict[str, Any]:
    """Normalize comparable metrics, deriving them from cases for older reports."""
    cases = [item for item in report.get("cases", []) if isinstance(item, dict)]
    diagnostics = report.get("diagnostics", {})
    summary = report.get("summary", {})
    total = int(summary.get("total_cases") or len(cases))

    def mean(key: str) -> float | None:
        values = [float(item[key]) for item in cases if item.get(key) is not None]
        return round(sum(values) / len(values), 6) if values else None

    raw_pass = sum(
        item.get("raw_generation_pass") is True
        and not bool(item.get("repair_used"))
        and not bool(item.get("fallback_used"))
        for item in cases
    )
    repairs = sum(bool(item.get("repair_used")) for item in cases)
    fallbacks = sum(bool(item.get("fallback_used")) for item in cases)
    grounding = sum(item.get("grounding_validation_passed") is True for item in cases)
    structured = sum(item.get("structured_validation_passed") is True for item in cases)
    final_failures = int(summary.get("failed_cases") or 0)
    return {
        "total_cases": total,
        "final_pass_rate": summary.get("pass_rate"),
        "raw_generation_pass_rate": raw_pass / total if total else 0.0,
        "repair_used_rate": repairs / total if total else 0.0,
        "fallback_used_rate": fallbacks / total if total else 0.0,
        "raw_generation_failure_count": total - raw_pass,
        "final_failure_count": final_failures,
        "valid_citation_rate": diagnostics.get("valid_citation_rate"),
        "invalid_citation_count": diagnostics.get("invalid_citation_count"),
        "grounding_validation_success_rate": grounding / total if total else 0.0,
        "structured_validation_success_rate": structured / total if total else 0.0,
        "mean_generation_latency_ms": mean("generation_latency_ms"),
        "mean_generation_input_tokens": mean("generation_input_tokens"),
        "mean_generation_output_tokens": mean("generation_output_tokens"),
        "mean_generation_total_tokens": mean("generation_total_tokens"),
    }


def build_comparison_report(local: dict[str, Any], qwen: dict[str, Any]) -> dict[str, Any]:
    local_cases = {str(item.get("id")): item for item in local.get("cases", [])}
    qwen_cases = {str(item.get("id")): item for item in qwen.get("cases", [])}
    if len(local_cases) != len(local.get("cases", [])) or len(qwen_cases) != len(qwen.get("cases", [])):
        raise ValueError("Generation reports contain duplicate case IDs.")
    if set(local_cases) != set(qwen_cases):
        raise ValueError("Generation reports contain different case IDs.")
    mismatches = [
        case_id for case_id in local_cases
        if not local_cases[case_id].get("retrieval_fingerprint")
        or local_cases[case_id].get("retrieval_fingerprint")
        != qwen_cases[case_id].get("retrieval_fingerprint")
    ]
    if mismatches:
        raise ValueError(f"Frozen retrieval fingerprints differ: {mismatches}")
    local_diag = local.get("diagnostics", {})
    qwen_diag = qwen.get("diagnostics", {})
    metric_keys = sorted(set(local_diag).union(qwen_diag))
    local_metrics = report_metrics(local)
    qwen_metrics = report_metrics(qwen)
    comparison_keys = sorted(set(local_metrics).union(qwen_metrics))
    regressions = [
        case_id for case_id in local_cases
        if local_cases[case_id].get("passed") and not qwen_cases[case_id].get("passed")
    ]
    return {
        "comparison_valid": True,
        "retrieval_fingerprint_mismatches": [],
        "local_summary": local.get("summary", {}),
        "qwen_summary": qwen.get("summary", {}),
        "pass_rate_delta": delta(local_metrics.get("final_pass_rate"), qwen_metrics.get("final_pass_rate")),
        "local_metrics": local_metrics,
        "qwen_metrics": qwen_metrics,
        "metric_deltas": {key: delta(local_metrics.get(key), qwen_metrics.get(key)) for key in comparison_keys},
        "local_diagnostics": local_diag,
        "qwen_diagnostics": qwen_diag,
        "diagnostic_deltas": {key: delta(local_diag.get(key), qwen_diag.get(key)) for key in metric_keys},
        "pass_to_fail_regressions": regressions,
    }


def build_samples(
    local_cases: dict[str, dict[str, Any]], qwen_cases: dict[str, dict[str, Any]]
) -> str:
    lines = ["# Generation A/B Human Review Samples", "", "No automatic winner is assigned.", ""]
    for case_id in sorted(SAMPLE_IDS):
        local = local_cases.get(case_id, {})
        qwen = qwen_cases.get(case_id, {})
        local_log = load_generation_log(local)
        qwen_log = load_generation_log(qwen)
        local_manifest = local_log.get("evidence_manifest", [])
        qwen_manifest = qwen_log.get("evidence_manifest", [])
        if local.get("retrieval_fingerprint") != qwen.get("retrieval_fingerprint"):
            raise ValueError(f"Sample {case_id} does not use identical frozen retrieval.")
        evidence_ids = [item.get("evidence_id") for item in local_manifest if isinstance(item, dict)]
        lines.extend([
            f"## {case_id}", "", f"**Question:** {local.get('query')}", "",
            f"**Frozen evidence IDs:** `{evidence_ids}`", "",
            f"**Retrieval fingerprint:** `{local.get('retrieval_fingerprint')}`", "",
            "### Local answer", "", str(local_log.get("final_answer") or "Not available"), "",
            f"Validation: passed={local.get('passed')}, citations={local.get('citations')}, repair={local.get('repair_used')}, fallback={local.get('fallback_used')}", "",
            "### Qwen3.6 answer", "", str(qwen_log.get("final_answer") or "Not available"), "",
            f"Validation: passed={qwen.get('passed')}, citations={qwen.get('citations')}, repair={qwen.get('repair_used')}, fallback={qwen.get('fallback_used')}", "",
        ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", default="data/demo/answer_eval_report_local.json")
    parser.add_argument("--qwen", default="data/demo/answer_eval_report_qwen36.json")
    parser.add_argument("--output-json", default="data/demo/generation_ab_report.json")
    parser.add_argument("--output-md", default="data/demo/generation_ab_report.md")
    parser.add_argument("--samples-md", default="data/demo/generation_ab_samples.md")
    args = parser.parse_args()
    local = read_json(Path(args.local))
    qwen = read_json(Path(args.qwen))
    report = build_comparison_report(local, qwen)
    local_cases = {str(item.get("id")): item for item in local.get("cases", [])}
    qwen_cases = {str(item.get("id")): item for item in qwen.get("cases", [])}
    output_json = Path(args.output_json)
    output_md = Path(args.output_md)
    samples_md = Path(args.samples_md)
    for path in (output_json, output_md, samples_md):
        path.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    output_md.write_text("\n".join([
        "# Generation A/B Report", "",
        f"- Frozen retrieval identical: `{report['comparison_valid']}`",
        f"- Local pass rate: `{report['local_summary'].get('pass_rate')}`",
        f"- Qwen3.6 pass rate: `{report['qwen_summary'].get('pass_rate')}`",
        f"- Pass-rate delta: `{report['pass_rate_delta']}`",
        f"- Pass-to-fail regressions: `{len(report['pass_to_fail_regressions'])}`", "",
        "## Core A/B Metrics", "", "```json",
        json.dumps({"local": report["local_metrics"], "qwen36": report["qwen_metrics"], "delta": report["metric_deltas"]}, indent=2),
        "```", "",
        "## Diagnostics", "", "```json",
        json.dumps({"local": report["local_diagnostics"], "qwen36": report["qwen_diagnostics"], "delta": report["diagnostic_deltas"]}, indent=2),
        "```", "",
    ]), encoding="utf-8")
    samples_md.write_text(build_samples(local_cases, qwen_cases), encoding="utf-8")
    print(json.dumps({
        "comparison_valid": True,
        "pass_rate_delta": report["pass_rate_delta"],
        "regression_count": len(report["pass_to_fail_regressions"]),
        "output_json": str(output_json),
        "output_md": str(output_md),
        "samples_md": str(samples_md),
    }, indent=2))


if __name__ == "__main__":
    main()

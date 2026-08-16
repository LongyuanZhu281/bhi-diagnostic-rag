"""Guarded paid smoke test for SiliconFlow grounded JSON generation."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_rag_config
from src.providers.generation_provider import (
    GenerationResponseError,
    build_generation_request_config,
    resolve_generation_provider,
)


SMOKE_MAX_TOKENS = 512


def build_smoke_request(config: dict) -> dict:
    """Build the isolated tiny-smoke request without changing RAG defaults."""
    return build_generation_request_config(
        config,
        max_tokens=SMOKE_MAX_TOKENS,
        request_enable_thinking=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/rag_demo_config.yaml")
    parser.add_argument("--confirm-paid-call", action="store_true")
    args = parser.parse_args()
    if not args.confirm_paid_call:
        raise SystemExit("Refusing paid inference call without --confirm-paid-call.")
    config = load_rag_config(args.config)
    provider = resolve_generation_provider(config, explicit_backend="siliconflow")
    prompt = """Use only the supplied evidence. Output one valid JSON object with keys answer and evidence_ids.
Evidence:
[E1] Humanity's Last Exam is a broad expert-level benchmark.
[E2] A BHI card summarizes diagnostic benchmark-health metrics.
Question: What is Humanity's Last Exam?
Every factual answer must cite only E1 or E2."""
    request = build_smoke_request(config)
    try:
        result = provider.generate([{"role": "user", "content": prompt}], request)
    except GenerationResponseError as error:
        print("SAFE EMPTY-CONTENT DIAGNOSTIC", file=sys.stderr)
        print(json.dumps(error.diagnostics, ensure_ascii=False, indent=2), file=sys.stderr)
        raise
    if result.model_name != provider.model_name:
        raise SystemExit(
            f"Generation smoke model mismatch: expected {provider.model_name}, got {result.model_name}."
        )
    citations = sorted(set(re.findall(r"E\d+", result.content, flags=re.IGNORECASE)))
    invalid = [item for item in citations if item.upper() not in {"E1", "E2"}]
    if not result.content.strip() or invalid:
        raise SystemExit(f"Generation smoke validation failed; invalid citations={invalid}")
    print("LIVE PAID GENERATION API CALL completed")
    print(json.dumps({
        "model": result.model_name,
        "finish_reason": result.finish_reason,
        "citations": citations,
        "invalid_citations": invalid,
        "latency_ms": round(result.latency_ms, 3),
        "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens,
        "total_tokens": result.total_tokens,
        "answer_preview": result.content[:500],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

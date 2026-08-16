"""Paid opt-in smoke test for the configured SiliconFlow reranker; never run automatically."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_rag_config
from src.providers.reranker_provider import resolve_reranker_provider


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/rag_demo_config.yaml")
    parser.add_argument("--confirm-paid-call", action="store_true")
    args = parser.parse_args()
    if not args.confirm_paid_call:
        raise SystemExit("Refusing paid inference call without --confirm-paid-call.")
    provider = resolve_reranker_provider(load_rag_config(args.config), explicit_backend="siliconflow")
    documents = [
        "Humanity's Last Exam is a broad expert-level benchmark.",
        "MMLU measures knowledge across many academic subjects.",
        "The paper's authors and citation formatting are listed here.",
    ]
    scores = provider.rerank("What is Humanity's Last Exam?", documents)
    ranked = sorted(scores, key=lambda item: (-item.score, item.original_index))
    print("LIVE PAID API CALL completed")
    print(json.dumps({
        "ranking": [{"index": item.original_index, "score": item.score} for item in ranked],
        "expected_top_index": 0,
        "qualitative_pass": bool(ranked and ranked[0].original_index == 0),
        "observability": provider.observability(),
    }, ensure_ascii=False, indent=2))
    if not ranked or ranked[0].original_index != 0:
        raise SystemExit("Smoke expectation failed: HLE overview was not ranked first.")


if __name__ == "__main__":
    main()

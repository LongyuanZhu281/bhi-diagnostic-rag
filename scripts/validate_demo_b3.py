"""Zero-cost Phase B3 config, answer-eval, and frozen retrieval validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_rag_config
from src.rag.frozen_retrieval import load_frozen_retrieval


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/rag_demo_config.yaml")
    parser.add_argument("--eval-set", default="data/demo/demo_answer_eval_set.jsonl")
    parser.add_argument("--frozen-retrieval-dir", default="data/demo/rag_outputs/eval_runs")
    args = parser.parse_args()
    config = load_rag_config(args.config)
    if config["reranker"].get("backend") != "local_hf":
        raise ValueError("Phase B3 demo must hold reranking fixed to local_hf.")
    if config["reranker"].get("local_model_name") != "BAAI/bge-reranker-base":
        raise ValueError("Phase B3 demo has an unexpected local reranker.")
    generation = config["generation"]
    if generation.get("backend") != "siliconflow" or generation.get("model_name") != "Qwen/Qwen3.6-27B":
        raise ValueError("Phase B3 candidate generation config is invalid.")
    if generation.get("send_enable_thinking") is not False:
        raise ValueError("Phase B3 must not send enable_thinking by default.")
    cases = [
        json.loads(line) for line in Path(args.eval_set).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(cases) != 23 or len({case["id"] for case in cases}) != 23:
        raise ValueError("Phase B3 answer eval must contain 23 unique cases.")
    frozen_dir = Path(args.frozen_retrieval_dir)
    fingerprints: set[str] = set()
    for case in cases:
        matches = list(frozen_dir.glob(f"*_{case['id']}.json"))
        if len(matches) != 1:
            raise ValueError(f"Frozen retrieval mapping failed for {case['id']}.")
        payload = load_frozen_retrieval(matches[0], expected_query=case["query"])
        fingerprints.add(payload["retrieval_fingerprint"])
    print("Phase B3 zero-cost validation passed.")
    print(f"answer_eval_cases={len(cases)}")
    print(f"frozen_retrieval_artifacts={len(fingerprints)}")
    print(f"reranker_backend={config['reranker']['backend']}")
    print(f"generation_backend={generation['backend']}")
    print(f"generation_model={generation['model_name']}")
    print(f"thinking_field_sent={generation['send_enable_thinking']}")


if __name__ == "__main__":
    main()

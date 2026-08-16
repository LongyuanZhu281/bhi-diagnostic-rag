"""LIVE no-inference check for a configured SiliconFlow model identifier."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_rag_config
from src.providers.siliconflow_client import SiliconFlowClient


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/rag_demo_config.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--kind", choices=["embedding", "reranker", "generation"], default="embedding")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_rag_config(args.config)
    section = config.get(args.kind, {})
    load_dotenv()
    env_name = {
        "embedding": "SILICONFLOW_EMBEDDING_MODEL",
        "reranker": "SILICONFLOW_RERANKER_MODEL",
        "generation": "SILICONFLOW_GENERATION_MODEL",
    }[args.kind]
    target = args.model or os.getenv(env_name) or section.get("model_name")
    client = SiliconFlowClient(
        base_url=section.get("base_url"),
        connect_timeout=float(section.get("connect_timeout", 10)),
        read_timeout=float(section.get("read_timeout", 90)),
        max_retries=int(section.get("max_retries", 3)),
    )
    print("LIVE NETWORK CHECK (no embedding inference)")
    payload = client.list_models()
    data = payload.get("data", [])
    model_ids = {
        str(item.get("id")) for item in data if isinstance(item, dict) and item.get("id")
    }
    available = str(target) in model_ids
    print(f"model={target}")
    print(f"kind={args.kind}")
    print(f"available={str(available).lower()}")
    print(f"models_returned={len(model_ids)}")
    if not available:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

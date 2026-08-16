"""Zero-cost Phase B1 config, corpus, and isolation validation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_rag_config
from src.retrieval.chunk_mapping import normalize_bool, unique_chunk_map


def read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/rag_demo_config.yaml")
    args = parser.parse_args()
    config = load_rag_config(args.config)
    paths = config["paths"]
    embedding = config["embedding"]
    milvus = config["vector_store"]["milvus"]
    if embedding.get("backend") != "siliconflow":
        raise ValueError("Demo embedding backend must be siliconflow.")
    if embedding.get("model_name") != "Qwen/Qwen3-Embedding-8B":
        raise ValueError("Unexpected demo embedding model.")
    if int(embedding.get("dimension")) != 4096:
        raise ValueError("Demo embedding dimension must be 4096.")
    if milvus.get("collection_name") != "bhi_chunks_qwen3_demo":
        raise ValueError("Unexpected demo Milvus collection name.")
    if milvus.get("collection_name") == "bhi_chunks":
        raise ValueError("Demo config points at protected baseline collection.")
    demo_root = (PROJECT_ROOT / "data/demo").resolve()
    for key in ["embeddings_path", "chunk_index_path", "embedding_config_path"]:
        if demo_root not in Path(paths[key]).resolve().parents:
            raise ValueError(f"{key} is not isolated under data/demo.")
    chunks = read_jsonl(Path(paths["chunks_path"]))
    unique_chunk_map(chunks, "Phase A corpus")
    retrievable = [
        row for row in chunks
        if normalize_bool(row.get("retrievable", row.get("metadata", {}).get("retrievable", True)))
    ]
    eval_rows = read_jsonl(PROJECT_ROOT / "data/demo/demo_retrieval_eval_set.jsonl")
    covered = {
        name for row in eval_rows for name in row.get("expected_benchmarks_all", [])
    }
    corpus_benchmarks = {row.get("benchmark_name") for row in chunks}
    missing_eval = sorted(corpus_benchmarks - covered)
    if missing_eval:
        raise ValueError(f"Demo retrieval eval does not cover benchmarks: {missing_eval}")
    print("Phase B1 zero-cost validation passed.")
    print(f"total_chunks={len(chunks)}")
    print(f"retrievable_chunks={len(retrievable)}")
    print(f"unique_chunk_ids={len({row['chunk_id'] for row in chunks})}")
    print(f"demo_eval_cases={len(eval_rows)}")
    print(f"demo_collection={milvus['collection_name']}")
    print(f"embedding_dimension={embedding['dimension']}")


if __name__ == "__main__":
    main()

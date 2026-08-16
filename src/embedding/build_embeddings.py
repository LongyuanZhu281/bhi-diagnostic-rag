'''
这个文件是把文本chunks编成向量的, 
也就是embedding model那一步
'''

from pathlib import Path
import argparse
import json
from typing import Any

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.config_loader import format_project_path, load_rag_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
INDEX_DIR = PROJECT_ROOT / "data" / "index"

EMBEDDINGS_PATH = INDEX_DIR / "chunk_embeddings.npy"
CHUNK_INDEX_PATH = INDEX_DIR / "chunk_index.jsonl"
CONFIG_PATH = INDEX_DIR / "embedding_config.json"

MODEL_NAME = "intfloat/multilingual-e5-small"
BATCH_SIZE = 32


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """
    Read a JSONL file.

    Args:
        path: The JSONL file path.

    Returns:
        list[dict]: Loaded records.
    """
    if not path.exists():
        raise FileNotFoundError(f"JSONL file not found: {path}")

    records = []

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            records.append(json.loads(line))

    return records


def write_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    """
    Write records to a JSONL file.

    Args:
        records: Records to write.
        path: Output JSONL file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(record: dict[str, Any], path: Path) -> None:
    """
    Write one JSON object to a file.

    Args:
        record: JSON-serializable record.
        path: Output JSON file path.
    """
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(record, f, ensure_ascii=False, indent=2)


def get_device() -> str:
    """
    Select the best available device.

    Returns:
        str: The device name.
    """
    if torch.cuda.is_available():
        return "cuda"

    return "cpu"


# 新增：根据 chunking 阶段生成的 retrievable 字段，跳过 /gid 等不可检索噪声 chunk。
def normalize_bool(value) -> bool:
    """
    Convert a value to a boolean.

    Args:
        value: Raw value.

    Returns:
        bool: Boolean value.
    """
    if isinstance(value, bool):
        return value

    if value is None:
        return True

    if isinstance(value, str):
        return value.strip().lower() not in {"false", "0", "no", "none", ""}

    return bool(value)


# 新增：只把 retrievable=True 的 chunk 编进向量索引，解决 PDF 乱码污染向量库的问题。
def filter_retrievable_chunks(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Keep only chunks marked as retrievable.

    Args:
        chunks: Raw chunk records.

    Returns:
        list[dict]: Retrievable chunk records.
    """
    filtered = []

    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        retrievable = chunk.get("retrievable", metadata.get("retrievable", True))

        if normalize_bool(retrievable):
            filtered.append(chunk)

    return filtered


def build_embedding_text(chunk: dict[str, Any]) -> str:
    """
    Build the text string that will be sent to the embedding model.

    Args:
        chunk: One chunk record.

    Returns:
        str: Text for embedding.
    """
    metadata = chunk.get("metadata", {})

    benchmark_name = chunk.get("benchmark_name", "")
    chunk_type = chunk.get("chunk_type", "")
    doc_type = chunk.get("doc_type", "")
    source_title = chunk.get("source_title", "")
    section_title = chunk.get("section_title", "")
    content_category = chunk.get("content_category", metadata.get("content_category", "general"))
    text = chunk.get("text", "")

    # 新增：把 content_category 也写进 embedding text，让作者类、citation 类 chunk 在相关 query 下更容易被正确召回。
    embedding_text = (
        f"Benchmark: {benchmark_name}\n"
        f"Chunk type: {chunk_type}\n"
        f"Document type: {doc_type}\n"
        f"Content category: {content_category}\n"
        f"Source: {source_title}\n"
        f"Section: {section_title}\n\n"
        f"{text}"
    )

    return embedding_text.strip()


def prepare_passages(chunks: list[dict[str, Any]]) -> list[str]:
    """
    Prepare passage strings for E5-style embedding models.

    Args:
        chunks: Chunk records.

    Returns:
        list[str]: Passage strings.
    """
    passages = []

    for chunk in chunks:
        embedding_text = build_embedding_text(chunk)
        passages.append(f"passage: {embedding_text}")

    return passages


def encode_passages(
    model: SentenceTransformer,
    passages: list[str],
    batch_size: int,
) -> np.ndarray:
    """
    Encode passages into dense vectors.

    Args:
        model: SentenceTransformer model.
        passages: Passage strings.
        batch_size: Encoding batch size.

    Returns:
        np.ndarray: Embedding matrix.
    """
    embeddings = model.encode(
        passages,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embeddings.astype("float32")


def build_chunk_index(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Build the chunk index records stored alongside the embedding matrix.

    Args:
        chunks: Chunk records.

    Returns:
        list[dict]: Chunk index records.
    """
    index_records = []

    for embedding_index, chunk in enumerate(chunks):
        metadata = chunk.get("metadata", {})

        content_category = chunk.get(
            "content_category",
            metadata.get("content_category", "general"),
        )

        retrievable = chunk.get(
            "retrievable",
            metadata.get("retrievable", True),
        )

        # 新增：chunk_index 里显式保存 content_category 和 retrievable，方便 retrieval 阶段过滤。
        record = {
            "embedding_index": embedding_index,
            "chunk_id": chunk["chunk_id"],
            "chunk_type": chunk["chunk_type"],
            "benchmark_name": chunk["benchmark_name"],
            "doc_type": chunk["doc_type"],
            "source_title": chunk["source_title"],
            "source_url": chunk["source_url"],
            "local_path": chunk["local_path"],
            "page_number": chunk.get("page_number"),
            "section_title": chunk.get("section_title"),
            "chunk_index": chunk.get("chunk_index"),
            "content_category": content_category,
            "retrievable": normalize_bool(retrievable),
            "text": chunk["text"],
            "metadata": metadata,
        }

        index_records.append(record)

    return index_records


def parse_args() -> argparse.Namespace:
    """
    Parse command line arguments.
    """
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to rag_config.yaml.",
    )

    return parser.parse_args()


def main() -> None:
    """
    Run the embedding-building pipeline.
    """
    args = parse_args()
    rag_config = load_rag_config(args.config)
    paths_config = rag_config["paths"]
    embedding_config = rag_config["embedding"]

    chunks_path = paths_config.get("chunks_path", CHUNKS_PATH)
    index_dir = paths_config.get("index_dir", INDEX_DIR)
    embeddings_path = paths_config.get("embeddings_path", EMBEDDINGS_PATH)
    chunk_index_path = paths_config.get("chunk_index_path", CHUNK_INDEX_PATH)
    config_path = paths_config.get("embedding_config_path", CONFIG_PATH)
    model_name = embedding_config.get("model_name", MODEL_NAME)
    batch_size = int(embedding_config.get("batch_size", BATCH_SIZE))

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Config path: {rag_config['_metadata']['config_path']}")
    print(f"Chunks path: {chunks_path}")
    print(f"Index directory: {index_dir}")
    print(f"Model name: {model_name}")
    print(f"Batch size: {batch_size}")

    raw_chunks = read_jsonl(chunks_path)

    # 新增：embedding 前过滤 retrievable=False 的 chunk，解决 /gid 乱码进入向量库的问题。
    chunks = filter_retrievable_chunks(raw_chunks)

    print(f"Loaded chunks: {len(raw_chunks)}")
    print(f"Retrievable chunks: {len(chunks)}")
    print(f"Filtered chunks: {len(raw_chunks) - len(chunks)}")

    device = get_device()

    print(f"Using device: {device}")

    model = SentenceTransformer(model_name, device=device)

    passages = prepare_passages(chunks)

    embeddings = encode_passages(
        model=model,
        passages=passages,
        batch_size=batch_size,
    )

    index_records = build_chunk_index(chunks)

    index_dir.mkdir(parents=True, exist_ok=True)

    np.save(embeddings_path, embeddings)
    write_jsonl(index_records, chunk_index_path)

    config = {
        "rag_config_path": str(rag_config["_metadata"]["config_path"]),
        "model_name": model_name,
        "batch_size": batch_size,
        "device": device,
        "num_raw_chunks": len(raw_chunks),
        "num_retrievable_chunks": len(chunks),
        "num_filtered_chunks": len(raw_chunks) - len(chunks),
        "embedding_shape": list(embeddings.shape),
        "normalized_embeddings": True,
        "chunks_path": format_project_path(chunks_path),
        "embeddings_path": format_project_path(embeddings_path),
        "chunk_index_path": format_project_path(chunk_index_path),
    }

    write_json(config, config_path)

    print("\nEmbedding building finished.")
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Saved embeddings to: {embeddings_path}")
    print(f"Saved chunk index to: {chunk_index_path}")
    print(f"Saved config to: {config_path}")


if __name__ == "__main__":
    main()

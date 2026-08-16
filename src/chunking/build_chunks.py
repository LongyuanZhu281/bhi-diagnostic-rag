'''
这个文件把parsing切成chunks
第一版按字符长度切, 每个chunk大约不超过1600个字符, 
保留250字符的overlap,
后边升级成token-based chunking
'''

from pathlib import Path
import argparse
import json
import re
from typing import Any

import pandas as pd

from src.config_loader import load_rag_config


PROJECT_ROOT = Path(__file__).resolve().parents[2]

PARSED_DOCUMENTS_PATH = PROJECT_ROOT / "data" / "processed" / "parsed_documents.jsonl"
BHI_DIR = PROJECT_ROOT / "data" / "bhi"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"

MAX_CHARS = 1600
OVERLAP_CHARS = 250
MIN_CHARS = 80


# 新增：这些类别用于解决 citation、作者机构、PDF 乱码等低价值 chunk 被错误召回的问题。
CONTENT_CATEGORIES = {
    "bhi_metrics",
    "core_design",
    "methodology",
    "results",
    "evaluation_protocol",
    "freshness_metadata",
    "citation",
    "references",
    "authors_affiliations",
    "dataset_usage",
    "appendix_guidelines",
    "noise_artifact",
    "general",
}


def normalize_text(value) -> str:
    """
    Convert a value to a stripped string.
    """
    if pd.isna(value):
        return ""

    return str(value).strip()


def slugify(value: str) -> str:
    """
    Convert a string into a stable lowercase identifier.
    """
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = value.strip("_")

    return value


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


def clean_chunk_text(text: str) -> str:
    """
    Apply light cleaning before chunking.
    """
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = text.strip()

    return text


# 新增：识别 PDF 抽取出来的 /gid000... 乱码，避免这类无意义文本进入后续检索结果。
def is_noise_artifact(text: str) -> bool:
    """
    Detect PDF extraction artifacts or unreadable text.

    Args:
        text: Chunk text.

    Returns:
        bool: Whether the text is likely noise.
    """
    if not text:
        return True

    gid_count = len(re.findall(r"/gid\d+", text))

    if gid_count >= 5:
        return True

    sample = text[:1200]
    alpha_num_count = len(re.findall(r"[A-Za-z0-9]", sample))
    visible_count = len(re.sub(r"\s+", "", sample))

    if visible_count == 0:
        return True

    alpha_num_ratio = alpha_num_count / visible_count

    if len(sample) >= 300 and alpha_num_ratio < 0.25:
        return True

    return False


# 新增：识别 citation section，后续只有用户问引用方式时才优先检索它。
def is_citation_content(section_title: str, text: str) -> bool:
    """
    Detect citation-related chunks.

    Args:
        section_title: Section title.
        text: Chunk text.

    Returns:
        bool: Whether the chunk is citation-related.
    """
    combined = f"{section_title}\n{text}".lower()

    citation_patterns = [
        "citation",
        "cite our work",
        "if you use",
        "bibtex",
        "bibliography",
        "how to cite",
    ]

    return any(pattern in combined for pattern in citation_patterns)


# 新增：识别作者、贡献者、机构等内容，避免诊断类问题错误召回作者列表。
def is_authors_affiliations_content(section_title: str, text: str) -> bool:
    """
    Detect author, contributor, or affiliation chunks.

    Args:
        section_title: Section title.
        text: Chunk text.

    Returns:
        bool: Whether the chunk is author or affiliation related.
    """
    combined = f"{section_title}\n{text}"
    combined_lower = combined.lower()
    sample = combined[:2200]

    strong_markers = [
        "affiliations",
        "affiliation",
        "contributors",
        "contributor",
        "hle-rolling contributors",
        "authors",
        "independent researcher",
        "university of",
        "massachusetts institute of technology",
        "stanford university",
        "harvard university",
        "university of california",
        "carnegie mellon university",
        "university of cambridge",
        "university of oxford",
    ]

    if any(marker in combined_lower for marker in strong_markers):
        return True

    name_with_superscript_count = len(
        re.findall(
            r"\b[A-Z][A-Za-zÀ-ÖØ-öø-ÿ.'-]+\s+"
            r"[A-Z][A-Za-zÀ-ÖØ-öø-ÿ.'-]+(?:\s+\d{1,3})?\b",
            sample,
        )
    )

    comma_count = sample.count(",")

    design_markers = [
        "benchmark",
        "evaluation",
        "dataset",
        "questions",
        "models",
        "accuracy",
        "saturation",
        "reasoning",
        "grading",
        "review process",
    ]

    design_signal_count = sum(marker in combined_lower for marker in design_markers)

    if comma_count >= 25 and name_with_superscript_count >= 25 and design_signal_count <= 2:
        return True

    if comma_count >= 15 and name_with_superscript_count >= 12 and re.search(r"\b\d{1,3},", sample):
        return True

    return False


# 新增：识别附录里的提交/审核 guideline。它不是无效内容，但诊断类问题里通常优先级低。
def is_appendix_guideline_content(text: str) -> bool:
    """
    Detect appendix guideline chunks.

    Args:
        text: Chunk text.

    Returns:
        bool: Whether the chunk looks like appendix guidelines.
    """
    text_lower = text.lower()

    guideline_markers = [
        "scoring guideline",
        "please prioritize",
        "review a question",
        "question should ask",
        "discard",
        "unsure",
        "reviewers were instructed",
    ]

    return any(marker in text_lower for marker in guideline_markers)


# 新增：识别 references / bibliography，解决参考文献页被错分成 methodology 或 core_design 的问题。
def is_references_content(section_title: str, text: str) -> bool:
    """
    Detect references or bibliography chunks.

    Args:
        section_title: Section title.
        text: Chunk text.

    Returns:
        bool: Whether the chunk is reference-related.
    """
    combined = f"{section_title}\n{text}"
    combined_lower = combined.lower()

    if "references" in combined_lower or "bibliography" in combined_lower:
        return True

    numbered_reference_count = len(re.findall(r"\[\d+\]", text))
    url_count = (
        combined_lower.count("urlhttp")
        + combined_lower.count("https://")
        + combined_lower.count("arxiv.org/abs")
    )

    if numbered_reference_count >= 3 and url_count >= 2:
        return True

    if numbered_reference_count >= 5:
        return True

    return False


# 新增：识别 dataset loading / usage 代码块，避免健康度诊断问题优先召回“怎么加载数据集”。
def is_dataset_usage_content(section_title: str, text: str) -> bool:
    """
    Detect dataset loading or usage chunks.

    Args:
        section_title: Section title.
        text: Chunk text.

    Returns:
        bool: Whether the chunk is dataset usage related.
    """
    combined = f"{section_title}\n{text}".lower()

    usage_markers = [
        "load the dataset",
        "load_dataset",
        "huggingface",
        "pip install",
        "from datasets import",
        "dataset =",
        "how to use",
        "usage",
    ]

    return any(marker in combined for marker in usage_markers)


# 新增：给每个 chunk 打 content_category，用于后续 retrieval 阶段根据 query intent 过滤。
def classify_content_category(
    chunk_type: str,
    doc_type: str,
    section_title: str,
    text: str,
) -> str:
    """
    Classify a chunk into a retrieval content category.

    Args:
        chunk_type: Chunk type.
        doc_type: Document type.
        section_title: Section title.
        text: Chunk text.

    Returns:
        str: Content category.
    """
    if chunk_type == "benchmark_card":
        return "bhi_metrics"

    if is_noise_artifact(text):
        return "noise_artifact"

    # 新增：references 要优先于 authors/citation 判断，避免参考文献页因为很多人名被误判成作者页。
    if is_references_content(section_title, text):
        return "references"

    if is_citation_content(section_title, text):
        return "citation"

    if is_authors_affiliations_content(section_title, text):
        return "authors_affiliations"

    # 新增：dataset usage 单独分类，避免诊断类问题误召回加载数据集代码块。
    if is_dataset_usage_content(section_title, text):
        return "dataset_usage"

    if is_appendix_guideline_content(text):
        return "appendix_guidelines"

    text_lower = text.lower()

    result_markers = [
        "accuracy",
        "calibration",
        "table",
        "results",
        "model performance",
        "score",
        "scores",
    ]

    protocol_markers = [
        "exact match",
        "automatic grading",
        "grading",
        "answer format",
        "scoring",
        "evaluation protocol",
    ]

    methodology_markers = [
        "review",
        "audit",
        "expert",
        "submission",
        "quality control",
        "filter",
        "verification",
        "validation",
    ]

    design_markers = [
        "benchmark",
        "consists of",
        "designed to",
        "questions",
        "subjects",
        "coverage",
        "frontier",
        "closed-ended",
        "multi-modal",
        "reasoning",
        "knowledge",
    ]

    if any(marker in text_lower for marker in protocol_markers):
        return "evaluation_protocol"

    if any(marker in text_lower for marker in methodology_markers):
        return "methodology"

    if any(marker in text_lower for marker in result_markers):
        return "results"

    if any(marker in text_lower for marker in design_markers):
        return "core_design"

    return "general"


# 新增：references 和 noise_artifact 默认不进向量库，减少无效 chunk 污染检索结果。
def is_retrievable_by_default(content_category: str) -> bool:
    """
    Decide whether a chunk should enter the embedding index by default.

    Args:
        content_category: Content category.

    Returns:
        bool: Whether the chunk should be embedded.
    """
    return content_category not in {"noise_artifact", "references"}


def split_markdown_sections(text: str) -> list[tuple[str, str]]:
    """
    Split markdown-like text into heading-based sections.

    Args:
        text: Markdown-like text.

    Returns:
        list[tuple[str, str]]: A list of (section_title, section_text).
    """
    lines = text.splitlines()

    sections = []
    current_title = "document"
    current_lines = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("#"):
            if current_lines:
                sections.append((current_title, "\n".join(current_lines).strip()))
                current_lines = []

            current_title = stripped.lstrip("#").strip() or "section"
            current_lines.append(line)
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_title, "\n".join(current_lines).strip()))

    return [(title, body) for title, body in sections if body.strip()]


def split_text_by_length(
    text: str,
    max_chars: int = MAX_CHARS,
    overlap_chars: int = OVERLAP_CHARS,
    min_chars: int = MIN_CHARS,
) -> list[str]:
    """
    Split text into overlapping chunks using character length.

    Args:
        text: Input text.
        max_chars: Maximum characters per chunk.
        overlap_chars: Overlap characters between chunks.
        min_chars: Minimum characters for keeping a chunk.

    Returns:
        list[str]: Text chunks.
    """
    text = clean_chunk_text(text)

    if not text:
        return []

    if len(text) <= max_chars:
        return [text] if len(text) >= min_chars else []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:
        raw_end = min(start + max_chars, text_length)

        if raw_end < text_length:
            window = text[start:raw_end]

            paragraph_break = window.rfind("\n\n")
            sentence_break = window.rfind(". ")
            space_break = window.rfind(" ")

            break_pos = max(paragraph_break, sentence_break, space_break)

            if break_pos < int(max_chars * 0.5):
                end = raw_end
            else:
                end = start + break_pos
        else:
            end = raw_end

        chunk = text[start:end].strip()

        if len(chunk) >= min_chars:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(end - overlap_chars, start + 1)

        if next_start <= start:
            next_start = end

        start = next_start

    return chunks


def build_document_chunks(
    parsed_records: list[dict[str, Any]],
    max_chars: int = MAX_CHARS,
    overlap_chars: int = OVERLAP_CHARS,
    min_chars: int = MIN_CHARS,
) -> list[dict[str, Any]]:
    """
    Build retrieval chunks from parsed document records.

    Args:
        parsed_records: Parsed document records.
        max_chars: Maximum characters per chunk.
        overlap_chars: Overlap characters between chunks.
        min_chars: Minimum characters for keeping a chunk.

    Returns:
        list[dict]: Chunk records.
    """
    chunks = []

    for record in parsed_records:
        parsed_doc_id = record["parsed_doc_id"]
        benchmark_name = record["benchmark_name"]
        doc_type = record["doc_type"]
        page_number = record.get("page_number")
        text = record.get("text", "")
        metadata = record.get("metadata", {})

        if not text:
            continue

        if doc_type in {
            "github_readme",
            "dataset_card",
            "website",
            "project_page",
            "changelog",
        }:
            sections = split_markdown_sections(text)
        else:
            section_title = f"page_{page_number}" if page_number is not None else "document"
            sections = [(section_title, text)]

        chunk_counter = 0

        for section_title, section_text in sections:
            section_chunks = split_text_by_length(
                text=section_text,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
                min_chars=min_chars,
            )

            for section_chunk_idx, chunk_text in enumerate(section_chunks):
                chunk_id = (
                    f"{parsed_doc_id}_"
                    f"{slugify(section_title)}_"
                    f"chunk_{chunk_counter:04d}"
                )

                # 新增：这里给 chunk 打标签，解决作者页、citation、PDF 乱码被诊断类 query 误召回的问题。
                content_category = classify_content_category(
                    chunk_type="document_chunk",
                    doc_type=doc_type,
                    section_title=section_title,
                    text=chunk_text,
                )
                retrievable = is_retrievable_by_default(content_category)

                chunk_record = {
                    "chunk_id": chunk_id,
                    "chunk_type": "document_chunk",
                    "benchmark_name": benchmark_name,
                    "doc_type": doc_type,
                    "source_title": record["source_title"],
                    "source_url": record["source_url"],
                    "local_path": record["local_path"],
                    "page_number": page_number,
                    "section_title": section_title,
                    "chunk_index": chunk_counter,
                    "content_category": content_category,
                    "retrievable": retrievable,
                    "text": chunk_text,
                    "metadata": {
                        **metadata,
                        "chunk_id": chunk_id,
                        "chunk_type": "document_chunk",
                        "section_title": section_title,
                        "chunk_index": chunk_counter,
                        "section_chunk_index": section_chunk_idx,
                        "char_count": len(chunk_text),
                        "content_category": content_category,
                        "retrievable": retrievable,
                    },
                }

                chunks.append(chunk_record)
                chunk_counter += 1

    return chunks


def find_benchmark_column(df: pd.DataFrame) -> str:
    """
    Find the benchmark-name column in a BHI dataframe.

    Args:
        df: Input dataframe.

    Returns:
        str: The benchmark-name column.
    """
    candidates = [
        "Benchmark",
        "benchmark",
        "benchmark_name",
        "Benchmark Name",
        "benchmark name",
    ]

    for candidate in candidates:
        if candidate in df.columns:
            return candidate

    raise ValueError(f"Cannot find benchmark column in columns: {list(df.columns)}")


def load_bhi_tables(bhi_dir: Path = BHI_DIR) -> dict[str, dict[str, str]]:
    """
    Load BHI CSV files and collect structured metrics by benchmark.

    Returns:
        dict: Mapping from benchmark name to structured metrics.
    """
    if not bhi_dir.exists():
        raise FileNotFoundError(f"BHI directory not found: {bhi_dir}")

    benchmark_metrics = {}

    csv_paths = sorted(bhi_dir.glob("*.csv"))

    for csv_path in csv_paths:
        df = pd.read_csv(csv_path, dtype=str, encoding="utf-8-sig")
        benchmark_col = find_benchmark_column(df)
        source_prefix = csv_path.stem

        for _, row in df.iterrows():
            benchmark_name = normalize_text(row[benchmark_col])

            if not benchmark_name:
                continue

            if benchmark_name not in benchmark_metrics:
                benchmark_metrics[benchmark_name] = {}

            for col in df.columns:
                if col == benchmark_col:
                    continue

                value = normalize_text(row[col])

                if not value:
                    continue

                metric_key = f"{source_prefix}.{col}"
                benchmark_metrics[benchmark_name][metric_key] = value

    return benchmark_metrics


def build_bhi_card_text(benchmark_name: str, metrics: dict[str, str]) -> str:
    """
    Build a text representation of structured BHI metrics.

    Args:
        benchmark_name: Benchmark name.
        metrics: Structured BHI metrics.

    Returns:
        str: Benchmark card text.
    """
    lines = [
        f"Benchmark: {benchmark_name}",
        "This is a structured Benchmark Health Index card.",
        "It summarizes BHI scores and sub-metrics used for benchmark diagnosis.",
    ]

    for key in sorted(metrics.keys()):
        lines.append(f"- {key}: {metrics[key]}")

    return "\n".join(lines)


def build_bhi_card_chunks(
    selected_benchmarks: set[str] | None = None,
    bhi_dir: Path = BHI_DIR,
) -> list[dict[str, Any]]:
    """
    Build one structured BHI card chunk per benchmark.

    Args:
        selected_benchmarks: Optional benchmark names to include.
        bhi_dir: Directory containing BHI CSV files.

    Returns:
        list[dict]: Structured benchmark card chunks.
    """
    benchmark_metrics = load_bhi_tables(bhi_dir=bhi_dir)

    chunks = []

    for benchmark_name, metrics in benchmark_metrics.items():
        if selected_benchmarks is not None and benchmark_name not in selected_benchmarks:
            continue

        text = build_bhi_card_text(benchmark_name, metrics)

        chunk_id = f"{slugify(benchmark_name)}_bhi_card"

        # 新增：BHI card 明确标记为 bhi_metrics，保证诊断类问题可以稳定 forced retrieve。
        content_category = "bhi_metrics"
        retrievable = True

        chunk_record = {
            "chunk_id": chunk_id,
            "chunk_type": "benchmark_card",
            "benchmark_name": benchmark_name,
            "doc_type": "bhi_structured_card",
            "source_title": "BHI structured metrics",
            "source_url": "internal:bhi_metrics",
            "local_path": "data/bhi",
            "page_number": None,
            "section_title": "bhi_structured_metrics",
            "chunk_index": 0,
            "content_category": content_category,
            "retrievable": retrievable,
            "text": text,
            "metadata": {
                "chunk_id": chunk_id,
                "chunk_type": "benchmark_card",
                "benchmark_name": benchmark_name,
                "doc_type": "bhi_structured_card",
                "source_title": "BHI structured metrics",
                "source_url": "internal:bhi_metrics",
                "local_path": "data/bhi",
                "trust_level": "internal",
                "section_title": "bhi_structured_metrics",
                "chunk_index": 0,
                "char_count": len(text),
                "content_category": content_category,
                "retrievable": retrievable,
                "metrics": metrics,
            },
        }

        chunks.append(chunk_record)

    return chunks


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
    Run the chunk-building pipeline.
    """
    args = parse_args()
    rag_config = load_rag_config(args.config)
    paths_config = rag_config["paths"]
    chunking_config = rag_config["chunking"]

    parsed_documents_path = paths_config.get("parsed_documents_path", PARSED_DOCUMENTS_PATH)
    bhi_dir = paths_config.get("bhi_dir", BHI_DIR)
    output_path = paths_config.get("chunks_path", OUTPUT_PATH)
    max_chars = int(chunking_config.get("max_chars", MAX_CHARS))
    overlap_chars = int(chunking_config.get("overlap_chars", OVERLAP_CHARS))
    min_chars = int(chunking_config.get("min_chars", MIN_CHARS))

    print(f"Project root: {PROJECT_ROOT}")
    print(f"Config path: {rag_config['_metadata']['config_path']}")
    print(f"Parsed documents path: {parsed_documents_path}")
    print(f"BHI directory: {bhi_dir}")
    print(f"Output path: {output_path}")
    print(f"Chunk size config: max_chars={max_chars}, overlap_chars={overlap_chars}, min_chars={min_chars}")

    parsed_records = read_jsonl(parsed_documents_path)

    selected_benchmarks = {
        record["benchmark_name"]
        for record in parsed_records
        if record.get("benchmark_name")
    }

    print(f"Loaded parsed records: {len(parsed_records)}")
    print(f"Selected benchmarks: {sorted(selected_benchmarks)}")

    document_chunks = build_document_chunks(
        parsed_records=parsed_records,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
        min_chars=min_chars,
    )
    bhi_card_chunks = build_bhi_card_chunks(
        selected_benchmarks=selected_benchmarks,
        bhi_dir=bhi_dir,
    )

    all_chunks = bhi_card_chunks + document_chunks

    write_jsonl(all_chunks, output_path)

    category_counts = {}
    retrievable_counts = {"retrievable": 0, "non_retrievable": 0}

    for chunk in all_chunks:
        category = chunk.get("content_category", "unknown")
        category_counts[category] = category_counts.get(category, 0) + 1

        if chunk.get("retrievable", True):
            retrievable_counts["retrievable"] += 1
        else:
            retrievable_counts["non_retrievable"] += 1

    print("\nChunk building finished.")
    print(f"BHI card chunks: {len(bhi_card_chunks)}")
    print(f"Document chunks: {len(document_chunks)}")
    print(f"Total chunks: {len(all_chunks)}")
    print(f"Content category counts: {category_counts}")
    print(f"Retrievable counts: {retrievable_counts}")
    print(f"Saved chunks to: {output_path}")


if __name__ == "__main__":
    main()

'''
这个文件用于把不同的文件解析成json records, 目前支持:
PDG
Markdown / txt
两种
'''
from pathlib import Path
import json
import re
from typing import Any

import pandas as pd
from pypdf import PdfReader


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = PROJECT_ROOT / "data" / "sources" / "source_manifest.csv"
ARXIV_METADATA_PATH = PROJECT_ROOT / "data" / "processed" / "arxiv_metadata.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "parsed_documents.jsonl"


def normalize_text(value) -> str:
    """
    Convert a cell value to a stripped string.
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


def clean_extracted_text(text: str) -> str:
    """
    Apply light cleaning to extracted text.
    """
    text = text.replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Some PDFs expose lone UTF-16 surrogate code points through pypdf.  They
    # are not valid UTF-8 and would otherwise abort the complete JSONL write.
    text = text.encode("utf-8", errors="replace").decode("utf-8")
    text = text.strip()

    return text


def load_manifest() -> pd.DataFrame:
    """
    Load source_manifest.csv.

    Returns:
        pd.DataFrame: The source manifest table.
    """
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest file not found: {MANIFEST_PATH}")

    return pd.read_csv(MANIFEST_PATH, dtype=str, encoding="utf-8-sig")


def save_manifest(df: pd.DataFrame) -> None:
    """
    Save the updated source manifest back to source_manifest.csv.

    Args:
        df: The updated manifest dataframe.
    """
    df.to_csv(MANIFEST_PATH, index=False, encoding="utf-8-sig")


def load_arxiv_metadata() -> pd.DataFrame:
    """
    Load arXiv metadata if available.

    Returns:
        pd.DataFrame: The arXiv metadata table.
    """
    if not ARXIV_METADATA_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(ARXIV_METADATA_PATH, dtype=str, encoding="utf-8-sig")


def build_arxiv_lookup(arxiv_df: pd.DataFrame) -> dict[tuple[str, str], dict[str, Any]]:
    """
    Build a lookup table for arXiv metadata.

    Args:
        arxiv_df: The arXiv metadata dataframe.

    Returns:
        dict: Mapping from (benchmark_name, source_url) to metadata.
    """
    lookup = {}

    if arxiv_df.empty:
        return lookup

    for _, row in arxiv_df.iterrows():
        benchmark_name = normalize_text(row.get("benchmark_name", ""))
        source_url = normalize_text(row.get("source_url", ""))

        key = (benchmark_name, source_url)

        lookup[key] = {
            "arxiv_id": normalize_text(row.get("arxiv_id", "")),
            "arxiv_latest_version": normalize_text(row.get("arxiv_latest_version", "")),
            "arxiv_first_submitted": normalize_text(row.get("arxiv_first_submitted", "")),
            "arxiv_last_updated": normalize_text(row.get("arxiv_last_updated", "")),
            "paper_age_days": normalize_text(row.get("paper_age_days", "")),
            "days_since_last_update": normalize_text(row.get("days_since_last_update", "")),
            "revision_count": normalize_text(row.get("revision_count", "")),
            "update_frequency_per_year": normalize_text(row.get("update_frequency_per_year", "")),
            "metadata_status": normalize_text(row.get("metadata_status", "")),
        }

    return lookup


def build_base_metadata(row: pd.Series, arxiv_lookup: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    """
    Build base metadata for one source row.

    Args:
        row: One manifest row.
        arxiv_lookup: Lookup table for arXiv metadata.

    Returns:
        dict: Metadata dictionary.
    """
    benchmark_name = normalize_text(row["benchmark_name"])
    source_url = normalize_text(row["source_url"])

    metadata = {
        "benchmark_name": benchmark_name,
        "benchmark_slug": normalize_text(row.get("benchmark_slug", "")),
        "aliases": normalize_text(row.get("aliases", "")),
        "demo_group": normalize_text(row.get("demo_group", "")),
        "doc_type": normalize_text(row["doc_type"]),
        "source_title": normalize_text(row["source_title"]),
        "source_url": source_url,
        "source_priority": normalize_text(row["source_priority"]),
        "trust_level": normalize_text(row["trust_level"]),
        "source_scope": normalize_text(row.get("source_scope", "")),
        "local_path": normalize_text(row["local_path"]),
        "download_status": normalize_text(row["download_status"]),
        "downloaded_at": normalize_text(row.get("downloaded_at", "")),
        "sha256": normalize_text(row.get("sha256", "")),
        "parse_status": normalize_text(row.get("parse_status", "")),
        "notes": normalize_text(row["notes"]),
    }

    arxiv_metadata = arxiv_lookup.get((benchmark_name, source_url), {})
    metadata.update(arxiv_metadata)

    return metadata


def parse_pdf(row: pd.Series, arxiv_lookup: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Parse a PDF file into page-level records.

    Args:
        row: One manifest row.
        arxiv_lookup: Lookup table for arXiv metadata.

    Returns:
        list[dict]: Parsed page records.
    """
    benchmark_name = normalize_text(row["benchmark_name"])
    doc_type = normalize_text(row["doc_type"])
    local_path = normalize_text(row["local_path"])

    file_path = PROJECT_ROOT / local_path

    if not file_path.exists():
        raise FileNotFoundError(f"PDF file not found: {file_path}")

    reader = PdfReader(str(file_path))

    base_metadata = build_base_metadata(row, arxiv_lookup)

    records = []

    for page_idx, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        text = clean_extracted_text(raw_text)

        if not text:
            continue

        parsed_doc_id = (
            f"{slugify(benchmark_name)}_"
            f"{slugify(doc_type)}_"
            f"page_{page_idx}"
        )

        record = {
            "parsed_doc_id": parsed_doc_id,
            "benchmark_name": benchmark_name,
            "doc_type": doc_type,
            "source_title": base_metadata["source_title"],
            "source_url": base_metadata["source_url"],
            "local_path": local_path,
            "page_number": page_idx,
            "text": text,
            "metadata": {
                **base_metadata,
                "page_number": page_idx,
                "file_extension": ".pdf",
            },
        }

        records.append(record)

    return records


def read_text_file(file_path: Path) -> str:
    """
    Read a text-like file with fallback encodings.

    Args:
        file_path: The local file path.

    Returns:
        str: File content.
    """
    encodings = ["utf-8", "utf-8-sig", "latin-1"]

    for encoding in encodings:
        try:
            return file_path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue

    return file_path.read_text(errors="ignore")


def parse_text_like_file(row: pd.Series, arxiv_lookup: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Parse a text-like file into one document-level record.

    Args:
        row: One manifest row.
        arxiv_lookup: Lookup table for arXiv metadata.

    Returns:
        list[dict]: Parsed document records.
    """
    benchmark_name = normalize_text(row["benchmark_name"])
    doc_type = normalize_text(row["doc_type"])
    local_path = normalize_text(row["local_path"])

    file_path = PROJECT_ROOT / local_path

    if not file_path.exists():
        raise FileNotFoundError(f"Text file not found: {file_path}")

    raw_text = read_text_file(file_path)
    text = clean_extracted_text(raw_text)

    if not text:
        return []

    base_metadata = build_base_metadata(row, arxiv_lookup)

    parsed_doc_id = (
        f"{slugify(benchmark_name)}_"
        f"{slugify(doc_type)}_"
        f"doc"
    )

    record = {
        "parsed_doc_id": parsed_doc_id,
        "benchmark_name": benchmark_name,
        "doc_type": doc_type,
        "source_title": base_metadata["source_title"],
        "source_url": base_metadata["source_url"],
        "local_path": local_path,
        "page_number": None,
        "text": text,
        "metadata": {
            **base_metadata,
            "page_number": None,
            "file_extension": file_path.suffix.lower(),
        },
    }

    return [record]


def parse_source_row(row: pd.Series, arxiv_lookup: dict[tuple[str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Parse one source row based on local file extension.

    Args:
        row: One manifest row.
        arxiv_lookup: Lookup table for arXiv metadata.

    Returns:
        list[dict]: Parsed records.
    """
    local_path = normalize_text(row["local_path"])
    file_path = PROJECT_ROOT / local_path
    suffix = file_path.suffix.lower()

    if suffix == ".pdf":
        return parse_pdf(row, arxiv_lookup)

    if suffix in {".md", ".txt", ".rst"}:
        return parse_text_like_file(row, arxiv_lookup)

    raise ValueError(f"Unsupported file extension: {suffix} for {file_path}")


def write_jsonl(records: list[dict[str, Any]], output_path: Path) -> None:
    """
    Write records to a JSONL file.

    Args:
        records: Parsed document records.
        output_path: Target JSONL path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_manifest_sources(df: pd.DataFrame, arxiv_lookup: dict[tuple[str, str], dict[str, Any]]) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """
    Parse all downloaded or manually provided sources in the manifest.

    Args:
        df: The source manifest dataframe.
        arxiv_lookup: Lookup table for arXiv metadata.

    Returns:
        tuple: Parsed records and updated manifest dataframe.
    """
    all_records = []

    for row_idx, row in df.iterrows():
        source_title = normalize_text(row["source_title"])
        download_status = normalize_text(row["download_status"])

        if download_status not in {"downloaded", "manual"}:
            print(f"[SKIP] Row {row_idx}: download_status={download_status} - {source_title}")
            continue

        print("\n" + "=" * 80)
        print(f"[PARSE] Row {row_idx}: {source_title}")

        try:
            records = parse_source_row(row, arxiv_lookup)
            all_records.extend(records)

            df.loc[row_idx, "parse_status"] = "parsed"

            print(f"[OK] Parsed records: {len(records)}")

        except Exception as e:
            df.loc[row_idx, "parse_status"] = "failed"

            print(f"[FAILED] Row {row_idx}: {source_title}")
            print(f"Reason: {e}")

    return all_records, df


def main() -> None:
    """
    Run the document parsing pipeline.
    """
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Manifest path: {MANIFEST_PATH}")
    print(f"ArXiv metadata path: {ARXIV_METADATA_PATH}")
    print(f"Output path: {OUTPUT_PATH}")

    manifest_df = load_manifest()
    arxiv_df = load_arxiv_metadata()
    arxiv_lookup = build_arxiv_lookup(arxiv_df)

    print(f"Loaded manifest rows: {len(manifest_df)}")
    print(f"Loaded arXiv metadata rows: {len(arxiv_df)}")

    records, updated_manifest_df = parse_manifest_sources(manifest_df, arxiv_lookup)

    write_jsonl(records, OUTPUT_PATH)
    save_manifest(updated_manifest_df)

    print("\nDocument parsing finished.")
    print(f"Parsed records: {len(records)}")
    print(f"Saved parsed documents to: {OUTPUT_PATH}")
    print(f"Updated manifest saved to: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()

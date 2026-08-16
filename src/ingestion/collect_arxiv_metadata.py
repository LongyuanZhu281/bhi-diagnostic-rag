from pathlib import Path
from datetime import datetime, timezone
import re
import xml.etree.ElementTree as ET

import pandas as pd
import requests
import certifi


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = PROJECT_ROOT / "data" / "sources" / "source_manifest.csv"
OUTPUT_PATH = PROJECT_ROOT / "data" / "processed" / "arxiv_metadata.csv"


ARXIV_API_URL = "http://export.arxiv.org/api/query"


def normalize_text(value) -> str:
    """
    Convert a cell value to a stripped string.
    """
    if pd.isna(value):
        return ""

    return str(value).strip()


def load_manifest() -> pd.DataFrame:
    """
    Load source_manifest.csv.

    Returns:
        pd.DataFrame: The source manifest table.
    """
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest file not found: {MANIFEST_PATH}")

    df = pd.read_csv(MANIFEST_PATH, dtype=str, encoding="utf-8-sig")

    return df


def extract_arxiv_id(source_url: str) -> str:
    """
    Extract an arXiv ID from an arXiv URL.

    Args:
        source_url: An arXiv abs or pdf URL.

    Returns:
        str: The arXiv ID without version suffix when possible.
    """
    source_url = source_url.strip()

    patterns = [
        r"arxiv\.org/abs/([^?#]+)",
        r"arxiv\.org/pdf/([^?#]+)",
    ]

    for pattern in patterns:
        match = re.search(pattern, source_url)

        if match:
            arxiv_id = match.group(1)
            arxiv_id = arxiv_id.replace(".pdf", "")
            arxiv_id = re.sub(r"v\d+$", "", arxiv_id)
            return arxiv_id

    return ""


def fetch_arxiv_entry(arxiv_id: str) -> ET.Element:
    """
    Fetch one arXiv API entry by arXiv ID.

    Args:
        arxiv_id: The arXiv paper ID.

    Returns:
        ET.Element: The Atom entry element.
    """
    response = requests.get(
        ARXIV_API_URL,
        params={"id_list": arxiv_id},
        timeout=30,
        verify=certifi.where(),
    )

    response.raise_for_status()

    root = ET.fromstring(response.content)

    namespaces = {
        "atom": "http://www.w3.org/2005/Atom",
    }

    entry = root.find("atom:entry", namespaces)

    if entry is None:
        raise ValueError(f"No arXiv entry found for id: {arxiv_id}")

    return entry


def parse_arxiv_entry(entry: ET.Element) -> dict:
    """
    Parse metadata from an arXiv Atom entry.

    Args:
        entry: The Atom entry element.

    Returns:
        dict: Parsed arXiv metadata.
    """
    namespaces = {
        "atom": "http://www.w3.org/2005/Atom",
    }

    title = entry.findtext("atom:title", default="", namespaces=namespaces)
    entry_id = entry.findtext("atom:id", default="", namespaces=namespaces)
    published = entry.findtext("atom:published", default="", namespaces=namespaces)
    updated = entry.findtext("atom:updated", default="", namespaces=namespaces)
    summary = entry.findtext("atom:summary", default="", namespaces=namespaces)

    latest_version = 1

    version_match = re.search(r"v(\d+)$", entry_id)

    if version_match:
        latest_version = int(version_match.group(1))

    return {
        "arxiv_title": " ".join(title.split()),
        "arxiv_entry_id": entry_id,
        "arxiv_latest_version": latest_version,
        "arxiv_first_submitted": published,
        "arxiv_last_updated": updated,
        "arxiv_summary": " ".join(summary.split()),
    }


def compute_update_features(
    first_submitted: str,
    last_updated: str,
    latest_version: int,
) -> dict:
    """
    Compute freshness and update-frequency features.

    Args:
        first_submitted: First submitted timestamp from arXiv.
        last_updated: Last updated timestamp from arXiv.
        latest_version: Latest arXiv version number.

    Returns:
        dict: Computed update features.
    """
    now = datetime.now(timezone.utc)

    first_dt = datetime.fromisoformat(first_submitted.replace("Z", "+00:00"))
    last_dt = datetime.fromisoformat(last_updated.replace("Z", "+00:00"))

    age_days = max((now - first_dt).days, 1)
    days_since_last_update = max((now - last_dt).days, 0)

    revision_count = max(latest_version - 1, 0)
    age_years = age_days / 365.25

    update_frequency_per_year = revision_count / age_years if age_years > 0 else 0.0

    return {
        "paper_age_days": age_days,
        "days_since_last_update": days_since_last_update,
        "revision_count": revision_count,
        "update_frequency_per_year": round(update_frequency_per_year, 4),
    }


def collect_arxiv_metadata(df: pd.DataFrame) -> pd.DataFrame:
    """
    Collect arXiv metadata for paper sources in the manifest.

    Args:
        df: The source manifest dataframe.

    Returns:
        pd.DataFrame: The collected arXiv metadata table.
    """
    records = []

    paper_df = df[df["doc_type"].apply(normalize_text).eq("paper")].copy()

    for row_idx, row in paper_df.iterrows():
        benchmark_name = normalize_text(row["benchmark_name"])
        source_title = normalize_text(row["source_title"])
        source_url = normalize_text(row["source_url"])
        local_path = normalize_text(row["local_path"])

        arxiv_id = extract_arxiv_id(source_url)

        if not arxiv_id:
            print(f"[SKIP] Row {row_idx}: not an arXiv source - {source_url}")
            continue

        print("\n" + "=" * 80)
        print(f"[ARXIV] Row {row_idx}")
        print(f"Benchmark: {benchmark_name}")
        print(f"Source title: {source_title}")
        print(f"arXiv ID: {arxiv_id}")

        try:
            entry = fetch_arxiv_entry(arxiv_id)
            metadata = parse_arxiv_entry(entry)

            update_features = compute_update_features(
                first_submitted=metadata["arxiv_first_submitted"],
                last_updated=metadata["arxiv_last_updated"],
                latest_version=metadata["arxiv_latest_version"],
            )

            record = {
                "benchmark_name": benchmark_name,
                "source_title": source_title,
                "source_url": source_url,
                "local_path": local_path,
                "arxiv_id": arxiv_id,
                **metadata,
                **update_features,
                "metadata_status": "collected",
            }

            records.append(record)

            print(
                f"[OK] version={metadata['arxiv_latest_version']}, "
                f"first={metadata['arxiv_first_submitted']}, "
                f"updated={metadata['arxiv_last_updated']}"
            )

        except Exception as e:
            print(f"[FAILED] {benchmark_name} - {source_title}")
            print(f"Reason: {e}")

            records.append(
                {
                    "benchmark_name": benchmark_name,
                    "source_title": source_title,
                    "source_url": source_url,
                    "local_path": local_path,
                    "arxiv_id": arxiv_id,
                    "metadata_status": "failed",
                    "error": str(e),
                }
            )

    metadata_df = pd.DataFrame(records)

    return metadata_df


def main() -> None:
    """
    Run the arXiv metadata collection pipeline.
    """
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Manifest path: {MANIFEST_PATH}")
    print(f"Output path: {OUTPUT_PATH}")

    df = load_manifest()

    metadata_df = collect_arxiv_metadata(df)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    metadata_df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\nArXiv metadata collection finished.")
    print(f"Saved to: {OUTPUT_PATH}")
    print(metadata_df)


if __name__ == "__main__":
    main()
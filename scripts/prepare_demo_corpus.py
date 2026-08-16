"""Prepare and audit the fixed 20-benchmark public-demo corpus.

This Phase A utility performs no source discovery, embedding, vector-store, model,
or paid API work.  Its network access is limited to URLs declared in
config/demo_benchmarks.yaml and deterministic raw-document transformations of
those URLs (GitHub/Hugging Face README endpoints).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import mimetypes
import re
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import requests
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "demo_benchmarks.yaml"
MANIFEST_PATH = PROJECT_ROOT / "data" / "sources" / "source_manifest.csv"
BHI_PATH = PROJECT_ROOT / "data" / "bhi" / "final_bhi_rankings.csv"
CHUNKS_PATH = PROJECT_ROOT / "data" / "processed" / "chunks.jsonl"
DEMO_DIR = PROJECT_ROOT / "data" / "demo"
PROVENANCE_PATH = DEMO_DIR / "source_provenance.json"
REPORT_JSON_PATH = DEMO_DIR / "preflight_report.json"
REPORT_MD_PATH = DEMO_DIR / "preflight_report.md"
QUESTIONS_PATH = DEMO_DIR / "demo_questions.json"

EXPECTED_ROSTER = [
    "Humanity's Last Exam", "SimpleQA", "BrowseComp", "ARC-AGI-2",
    "LiveCodeBench-V6", "ZeroBench", "SWE-Bench", "GPQA-Diamond",
    "MMLU-Pro", "HealthBench", "MathVista", "LongBench-v2", "IFEval",
    "HumanEval", "MBPP", "GSM8K", "MMLU", "HellaSwag", "C-Eval",
    "ARC-Challenge",
]

MANIFEST_COLUMNS = [
    "benchmark_name", "benchmark_slug", "aliases", "demo_group", "doc_type",
    "source_title", "source_url", "source_priority", "trust_level",
    "source_scope", "local_path", "download_status", "downloaded_at",
    "sha256", "parse_status", "notes",
]

USER_AGENT = "BHI-Diagnostic-RAG-DemoCorpus/1.0 (deterministic documentation fetch)"
TIMEOUT_SECONDS = 45
MAX_ATTEMPTS = 3


class VisibleTextParser(HTMLParser):
    """Small dependency-free extractor for official-page textual snapshots."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.hidden_depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "svg", "noscript"}:
            self.hidden_depth += 1
        elif not self.hidden_depth and tag in {"h1", "h2", "h3", "h4", "p", "li", "br"}:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "svg", "noscript"} and self.hidden_depth:
            self.hidden_depth -= 1
        elif not self.hidden_depth and tag in {"h1", "h2", "h3", "h4", "p", "li"}:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.hidden_depth:
            self.parts.append(data)

    def text(self) -> str:
        value = html.unescape("".join(self.parts)).replace("\u00a0", " ")
        lines = [re.sub(r"\s+", " ", line).strip() for line in value.splitlines()]
        return "\n\n".join(line for line in lines if line)


def utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def load_yaml_config() -> dict[str, Any]:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle) or {}
    if not isinstance(config, dict):
        raise ValueError("Demo config must be a YAML mapping")
    return config


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_manifest(rows: list[dict[str, str]]) -> None:
    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def validate_config(config: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    benchmarks = config.get("benchmarks")
    if not isinstance(benchmarks, list):
        return ["'benchmarks' must be a list"]
    names = [item.get("benchmark_name") for item in benchmarks if isinstance(item, dict)]
    if names != EXPECTED_ROSTER:
        errors.append(f"Roster/order differs from the fixed 20 identities: {names}")
    slugs = [item.get("benchmark_slug") for item in benchmarks if isinstance(item, dict)]
    if len(slugs) != len(set(slugs)):
        errors.append("benchmark_slug values must be unique")
    allowed_groups = {"frontier", "contrast", "saturated_legacy"}
    for item in benchmarks:
        name = item.get("benchmark_name", "<missing>")
        if item.get("demo_group") not in allowed_groups:
            errors.append(f"{name}: invalid demo_group")
        aliases = item.get("aliases", [])
        if not isinstance(aliases, list) or any(not isinstance(alias, str) for alias in aliases):
            errors.append(f"{name}: aliases must be an explicit string list")
        sources = item.get("sources", [])
        if not sources:
            errors.append(f"{name}: no sources")
        if not any(source.get("doc_type") == "paper" for source in sources):
            errors.append(f"{name}: no paper source")
        if not any(source.get("doc_type") != "paper" for source in sources):
            errors.append(f"{name}: no official documentation source")
        for source in sources:
            field = source.get("url_field")
            url = item.get(field) if field else None
            if not url or not str(url).startswith("https://"):
                errors.append(f"{name}: invalid or missing fixed URL for {field}")
            filename = str(source.get("filename", ""))
            if Path(filename).name != filename or Path(filename).suffix.lower() not in {".pdf", ".md"}:
                errors.append(f"{name}: unsafe/unsupported filename {filename!r}")
    return errors


def resolve_bhi_identities(config: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    bhi_rows = read_csv(BHI_PATH)
    exact_names = {row.get("Benchmark", "") for row in bhi_rows}
    by_name = {row.get("Benchmark", ""): (index, row) for index, row in enumerate(bhi_rows, 1)}
    errors: list[str] = []
    results: list[dict[str, Any]] = []

    project_aliases = {"HLE": "Humanity's Last Exam"}
    explicit_alias_targets: dict[str, set[str]] = defaultdict(set)
    for benchmark in config["benchmarks"]:
        for alias in benchmark.get("aliases", []):
            explicit_alias_targets[alias].add(benchmark["benchmark_name"])

    for benchmark in config["benchmarks"]:
        requested = benchmark["benchmark_name"]
        canonical: str | None = None
        match_method = "missing"
        aliases_used: list[str] = []
        notes: list[str] = []
        if requested in exact_names:
            canonical = requested
            match_method = "exact"
        elif requested in project_aliases and project_aliases[requested] in exact_names:
            canonical = project_aliases[requested]
            match_method = "project_alias"
            aliases_used = [requested]
        else:
            candidates = {
                target for alias in benchmark.get("aliases", [])
                for target in explicit_alias_targets.get(alias, set()) if target in exact_names
            }
            if len(candidates) == 1:
                canonical = next(iter(candidates))
                match_method = "demo_alias"
                aliases_used = [requested]
            elif len(candidates) > 1:
                match_method = "ambiguous"
                notes.append(f"Explicit aliases resolve to multiple BHI identities: {sorted(candidates)}")

        if canonical is None:
            errors.append(f"{requested}: {match_method}")
            row: dict[str, str] = {}
            rank = None
        else:
            rank, row = by_name[canonical]

        if requested == "GPQA-Diamond":
            notes.append("Distinct from GPQA; sources describe the parent benchmark and Diamond subset.")
        elif requested == "LiveCodeBench-V6":
            notes.append("BHI V6 identity retained; paper scope is the LiveCodeBench family.")
        elif requested == "ARC-AGI-2":
            notes.append("Distinct from ARC-AGI and ARC-Challenge.")
        elif requested == "ARC-Challenge":
            notes.append("AI2 ARC identity; not mapped to the ARC-AGI family.")

        results.append({
            "requested_name": requested,
            "canonical_bhi_name": canonical,
            "match_method": match_method,
            "aliases_used": aliases_used,
            "bhi_rank": rank,
            "BHI": row.get("BHI") or None,
            "S_Disc": row.get("S_Disc") or None,
            "S_Sat": row.get("S_Sat") or None,
            "S_Imp": row.get("S_Imp") or None,
            "ambiguity_or_mismatch_notes": notes,
        })
    return results, errors


def build_manifest_rows(config: dict[str, Any], previous: list[dict[str, str]]) -> list[dict[str, str]]:
    previous_by_key = {
        (row.get("benchmark_name", ""), row.get("source_url", "")): row for row in previous
    }
    rows: list[dict[str, str]] = []
    for benchmark in config["benchmarks"]:
        for source in benchmark["sources"]:
            source_url = str(benchmark[source["url_field"]])
            local_path = f"data/raw/benchmarks/{benchmark['benchmark_slug']}/{source['filename']}"
            prior = previous_by_key.get((benchmark["benchmark_name"], source_url), {})
            path = PROJECT_ROOT / local_path
            valid_existing = path.exists() and path.stat().st_size > 0
            checksum = sha256_bytes(path.read_bytes()) if valid_existing else ""
            downloaded_at = prior.get("downloaded_at", "")
            if valid_existing and not downloaded_at:
                downloaded_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).replace(microsecond=0).isoformat()
            rows.append({
                "benchmark_name": benchmark["benchmark_name"],
                "benchmark_slug": benchmark["benchmark_slug"],
                "aliases": json.dumps(benchmark.get("aliases", []), ensure_ascii=False, separators=(",", ":")),
                "demo_group": benchmark["demo_group"],
                "doc_type": source["doc_type"],
                "source_title": source["source_title"],
                "source_url": source_url,
                "source_priority": "P0",
                "trust_level": "official",
                "source_scope": source.get("source_scope", benchmark.get("source_scope", "benchmark_documentation")),
                "local_path": local_path,
                "download_status": "downloaded" if valid_existing else "pending",
                "downloaded_at": downloaded_at,
                "sha256": checksum or prior.get("sha256", ""),
                "parse_status": prior.get("parse_status", "pending") if valid_existing else "pending",
                "notes": benchmark.get("notes", ""),
            })
    return rows


def github_candidates(url: str) -> list[str]:
    parts = urlparse(url).path.strip("/").split("/")
    if len(parts) < 2:
        return [url]
    owner, repo = parts[:2]
    if len(parts) >= 5 and parts[2] == "tree":
        branch = parts[3]
        subdir = "/".join(parts[4:])
        return [f"https://raw.githubusercontent.com/{owner}/{repo}/{branch}/{subdir}/README.md"]
    return [
        f"https://raw.githubusercontent.com/{owner}/{repo}/main/README.md",
        f"https://raw.githubusercontent.com/{owner}/{repo}/master/README.md",
    ]


def download_candidates(source_url: str, doc_type: str) -> list[str]:
    if source_url.startswith("https://github.com/") and doc_type == "github_readme":
        # The fixed repository landing page is a final documentation fallback
        # for repositories that do not publish a root README on main/master.
        return github_candidates(source_url) + [source_url]
    if source_url.startswith("https://huggingface.co/datasets/") and doc_type == "dataset_card":
        return [source_url.rstrip("/") + "/resolve/main/README.md"]
    return [source_url]


def validate_and_transform(content: bytes, content_type: str, output_path: Path) -> bytes:
    if output_path.suffix.lower() == ".pdf":
        if "pdf" not in content_type.lower() and "octet-stream" not in content_type.lower():
            raise ValueError(f"unexpected PDF content type: {content_type!r}")
        if not content.startswith(b"%PDF-"):
            raise ValueError("response does not have a PDF file signature")
        return content
    if not content.strip():
        raise ValueError("empty text response")
    if "html" in content_type.lower() or content.lstrip().lower().startswith((b"<!doctype html", b"<html")):
        parser = VisibleTextParser()
        parser.feed(content.decode("utf-8", errors="replace"))
        text = parser.text()
        if len(text) < 80:
            raise ValueError("official page produced an empty/too-short textual snapshot")
        return (text + "\n").encode("utf-8")
    text = content.decode("utf-8", errors="strict").strip()
    if len(text) < 20:
        raise ValueError("text response is empty/too short")
    return (text + "\n").encode("utf-8")


def remove_markdown_section(text: str, heading_words: str) -> str:
    """Remove a named Markdown section while retaining the surrounding document."""
    lines = text.splitlines()
    output: list[str] = []
    index = 0
    pattern = re.compile(rf"^(#{{1,6}})\s+.*(?:{heading_words}).*$", re.IGNORECASE)
    while index < len(lines):
        match = pattern.match(lines[index].strip())
        if not match:
            output.append(lines[index])
            index += 1
            continue
        removed_level = len(match.group(1))
        output.append("[Sample-level content removed by public demo corpus policy.]")
        index += 1
        while index < len(lines):
            next_heading = re.match(r"^(#{1,6})\s+", lines[index].strip())
            if next_heading and len(next_heading.group(1)) <= removed_level:
                break
            index += 1
    return "\n".join(output)


def sanitize_documentation(content: bytes, benchmark_name: str, doc_type: str) -> bytes:
    """Remove embedded sample rows while preserving descriptive official docs."""
    if doc_type == "paper":
        return content
    text = content.decode("utf-8", errors="replace")
    original = text

    if benchmark_name == "HealthBench":
        text = re.sub(
            r"\nEval Example\n.*?(?=\nHealthBench conversations are split)",
            "\n[HealthBench example conversation, response, and rubric removed by public demo corpus policy.]\n",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
    elif benchmark_name == "MathVista":
        text = remove_markdown_section(text, r"dataset examples")
        text = re.sub(
            r"An example of such an input query is:\s*```.*?```",
            "[MathVista benchmark query example removed by public demo corpus policy.]",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
        text = re.sub(
            r"Below are examples of extracting short answers from long responses:\s*```.*?```",
            "[MathVista question, model-response, and answer examples removed by public demo corpus policy.]",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
    elif benchmark_name == "GSM8K":
        text = re.sub(
            r"We show an example below, with the socratic subquestions in bold:.*?</pre>",
            "[GSM8K question and worked answer removed by public demo corpus policy.]",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
    elif benchmark_name == "C-Eval":
        text = re.sub(
            r"Below is a dev example from computer network:.*?(?=\n## How to Evaluate on C-Eval)",
            "[C-Eval dev question, options, answer, and explanation removed by public demo corpus policy.]\n\n",
            text,
            flags=re.DOTALL | re.IGNORECASE,
        )
    elif benchmark_name == "ARC-Challenge":
        text = remove_markdown_section(text, r"data instances")
    elif benchmark_name == "LongBench-v2":
        text = re.sub(r"^.*data_instance.*$", "[Sample illustration removed by public demo corpus policy.]", text, flags=re.MULTILINE | re.IGNORECASE)

    if text != original:
        text = re.sub(r"\n{3,}", "\n\n", text).strip() + "\n"
    return text.encode("utf-8")


def download_sources(rows: list[dict[str, str]]) -> tuple[list[dict[str, str]], dict[str, Any]]:
    prior_ledger = load_json(PROVENANCE_PATH, {"sources": []})
    prior_by_path = {item.get("local_path"): item for item in prior_ledger.get("sources", [])}
    response_cache: dict[str, tuple[bytes, str]] = {}
    provenance: list[dict[str, Any]] = []
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT, "Accept-Encoding": "gzip, deflate"})

    for index, row in enumerate(rows, 1):
        output_path = PROJECT_ROOT / row["local_path"]
        prior = prior_by_path.get(row["local_path"], {})
        if output_path.exists() and output_path.stat().st_size > 0:
            existing = output_path.read_bytes()
            try:
                validated = validate_and_transform(
                    existing,
                    mimetypes.guess_type(output_path.name)[0] or "text/plain",
                    output_path,
                )
                validated = sanitize_documentation(validated, row["benchmark_name"], row["doc_type"])
                existing_hash = sha256_bytes(existing)
                if prior.get("sha256") and prior.get("sha256") != existing_hash:
                    raise ValueError("local file checksum differs from provenance ledger")
                if validated != existing:
                    output_path.write_bytes(validated)
                    existing = validated
                    existing_hash = sha256_bytes(existing)
                    row["downloaded_at"] = utc_now()
                    status = "sanitized"
                else:
                    status = "unchanged"
                if validated == existing:
                    row["download_status"] = "downloaded"
                    row["sha256"] = existing_hash
                    row["downloaded_at"] = row["downloaded_at"] or prior.get("downloaded_at") or datetime.fromtimestamp(output_path.stat().st_mtime, timezone.utc).replace(microsecond=0).isoformat()
                    provenance.append({**row, "status": status, "resolved_url": prior.get("resolved_url", row["source_url"]), "byte_count": len(existing)})
                    print(f"[{index:02d}/{len(rows)}] {status.upper()} {row['benchmark_name']} / {row['doc_type']}")
                    continue
            except Exception:
                pass

        success = False
        failure_messages: list[str] = []
        for candidate in download_candidates(row["source_url"], row["doc_type"]):
            for attempt in range(1, MAX_ATTEMPTS + 1):
                try:
                    if candidate in response_cache:
                        raw_content, content_type = response_cache[candidate]
                    else:
                        response = session.get(candidate, timeout=TIMEOUT_SECONDS)
                        response.raise_for_status()
                        raw_content = response.content
                        content_type = response.headers.get("Content-Type", "")
                        response_cache[candidate] = (raw_content, content_type)
                    content = validate_and_transform(raw_content, content_type, output_path)
                    content = sanitize_documentation(content, row["benchmark_name"], row["doc_type"])
                    output_path.parent.mkdir(parents=True, exist_ok=True)
                    output_path.write_bytes(content)
                    checksum = sha256_bytes(content)
                    timestamp = utc_now()
                    row.update({"download_status": "downloaded", "downloaded_at": timestamp, "sha256": checksum, "parse_status": "pending"})
                    provenance.append({**row, "status": "downloaded", "resolved_url": candidate, "http_content_type": content_type, "byte_count": len(content)})
                    print(f"[{index:02d}/{len(rows)}] DOWNLOADED {row['benchmark_name']} / {row['doc_type']}")
                    success = True
                    break
                except Exception as exc:
                    failure_messages.append(f"{candidate} attempt {attempt}: {exc}")
                    if attempt < MAX_ATTEMPTS:
                        time.sleep(2 ** (attempt - 1))
            if success:
                break
        if not success:
            row.update({"download_status": "failed", "parse_status": "pending"})
            provenance.append({**row, "status": "failed", "resolved_url": None, "errors": failure_messages})
            print(f"[{index:02d}/{len(rows)}] FAILED {row['benchmark_name']} / {row['doc_type']}")

    ledger = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "policy": "fixed descriptive sources only; no benchmark sample rows",
        "source_count": len(provenance),
        "sources": provenance,
    }
    return rows, ledger


def write_demo_questions() -> None:
    questions = [
        "HLE 为什么 BHI 得分高？",
        "ZeroBench 为什么 anti-saturation 很高，但整体影响力有限？",
        "MMLU-Pro 为什么比 MMLU 更适合评估现在的大模型？",
        "LiveCodeBench-V6 和 HumanEval 最大的区别是什么？",
        "SWE-Bench 和 HumanEval 分别测什么能力？",
        "ARC-AGI-2 和 ARC-Challenge 是同一种 benchmark 吗？",
        "为什么 GSM8K 很有名，但现在 BHI 较低？",
        "GPQA-Diamond 为什么适合测专家级科学推理？",
        "HealthBench 是怎么评价医疗回答的？",
        "LongBench-v2 为什么不仅仅是在测 context window 长度？",
        "MathVista 同时考察了哪些能力？",
        "IFEval 如何把 instruction following 变成可验证的评测？",
    ]
    write_json(QUESTIONS_PATH, {"gating": False, "purpose": "public demo candidates", "questions": [{"id": f"demo_{index:02d}", "question": question} for index, question in enumerate(questions, 1)]})


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                records.append(json.loads(line))
    return records


def duplicate_count(values: list[str]) -> int:
    return sum(count - 1 for count in Counter(value for value in values if value).values() if count > 1)


def build_report(config: dict[str, Any], identities: list[dict[str, Any]]) -> dict[str, Any]:
    manifest = read_csv(MANIFEST_PATH)
    chunks = read_jsonl(CHUNKS_PATH)
    manifest_by_benchmark: dict[str, list[dict[str, str]]] = defaultdict(list)
    chunks_by_benchmark: Counter[str] = Counter()
    for row in manifest:
        manifest_by_benchmark[row["benchmark_name"]].append(row)
    for chunk in chunks:
        chunks_by_benchmark[chunk.get("benchmark_name", "")] += 1

    downloaded = [row for row in manifest if row.get("download_status") == "downloaded"]
    failed = [row for row in manifest if row.get("download_status") == "failed"]
    parsed = [row for row in manifest if row.get("parse_status") == "parsed"]
    paper_coverage = []
    official_doc_coverage = []
    per_benchmark_sources: dict[str, int] = {}
    warnings: list[str] = []
    for benchmark in EXPECTED_ROSTER:
        rows = manifest_by_benchmark.get(benchmark, [])
        good_rows = [row for row in rows if row.get("download_status") == "downloaded" and row.get("parse_status") == "parsed"]
        if any(row.get("doc_type") == "paper" for row in good_rows):
            paper_coverage.append(benchmark)
        else:
            warnings.append(f"{benchmark}: missing parsed paper")
        if any(row.get("doc_type") != "paper" for row in good_rows):
            official_doc_coverage.append(benchmark)
        else:
            warnings.append(f"{benchmark}: missing parsed official documentation")
        per_benchmark_sources[benchmark] = len([row for row in rows if row.get("download_status") == "downloaded"])
        if chunks_by_benchmark.get(benchmark, 0) < 5:
            warnings.append(f"{benchmark}: suspiciously low chunk count ({chunks_by_benchmark.get(benchmark, 0)})")

    chunk_ids = [str(chunk.get("chunk_id", "")) for chunk in chunks]
    report = {
        "schema_version": 1,
        "generated_at": utc_now(),
        "phase": "A",
        "paid_api_calls": 0,
        "corpus_coverage": {
            "requested_benchmarks": 20,
            "safely_matched_bhi_benchmarks": sum(item["match_method"] in {"exact", "project_alias", "demo_alias"} for item in identities),
            "benchmarks_with_paper_source": len(paper_coverage),
            "paper_benchmarks": paper_coverage,
            "benchmarks_with_official_documentation_source": len(official_doc_coverage),
            "official_documentation_benchmarks": official_doc_coverage,
            "missing_or_failed_sources": [{key: row.get(key) for key in ["benchmark_name", "doc_type", "source_url", "download_status", "parse_status"]} for row in manifest if row.get("download_status") != "downloaded" or row.get("parse_status") != "parsed"],
        },
        "bhi_identity": identities,
        "source_statistics": {
            "manifest_source_records": len(manifest),
            "total_downloaded_sources": len(downloaded),
            "total_parsed_sources": len(parsed),
            "sources_per_benchmark": per_benchmark_sources,
            "sources_per_source_type": dict(sorted(Counter(row["doc_type"] for row in downloaded).items())),
            "failed_download_count": len(failed),
            "duplicate_source_url_count": duplicate_count([row.get("source_url", "") for row in manifest]),
            "duplicate_source_checksum_count": duplicate_count([row.get("sha256", "") for row in downloaded]),
            "duplicate_source_record_count": duplicate_count(["|".join([row.get("benchmark_name", ""), row.get("source_url", ""), row.get("local_path", "")]) for row in manifest]),
        },
        "chunk_statistics": {
            "total_chunks": len(chunks),
            "retrievable_chunks": sum(bool(chunk.get("retrievable", True)) for chunk in chunks),
            "chunks_per_benchmark": {name: chunks_by_benchmark.get(name, 0) for name in EXPECTED_ROSTER},
            "chunks_per_doc_type": dict(sorted(Counter(str(chunk.get("doc_type", "unknown")) for chunk in chunks).items())),
            "chunks_per_content_category": dict(sorted(Counter(str(chunk.get("content_category", "unknown")) for chunk in chunks).items())),
            "duplicate_chunk_count": duplicate_count(chunk_ids),
        },
        "warnings": warnings,
    }
    return report


def render_report_markdown(report: dict[str, Any]) -> str:
    coverage = report["corpus_coverage"]
    sources = report["source_statistics"]
    chunks = report["chunk_statistics"]
    lines = [
        "# Demo corpus preflight report", "",
        f"Generated: `{report['generated_at']}`", "",
        "## Summary", "",
        f"- Requested benchmarks: {coverage['requested_benchmarks']}",
        f"- Safely matched BHI benchmarks: {coverage['safely_matched_bhi_benchmarks']}",
        f"- Benchmarks with a parsed paper: {coverage['benchmarks_with_paper_source']}",
        f"- Benchmarks with parsed official documentation: {coverage['benchmarks_with_official_documentation_source']}",
        f"- Downloaded source records: {sources['total_downloaded_sources']} / {sources['manifest_source_records']}",
        f"- Parsed source records: {sources['total_parsed_sources']}",
        f"- Failed downloads: {sources['failed_download_count']}",
        f"- Total chunks: {chunks['total_chunks']}",
        f"- Retrievable chunks: {chunks['retrievable_chunks']}",
        f"- Duplicate chunk IDs: {chunks['duplicate_chunk_count']}",
        f"- Paid API calls: {report['paid_api_calls']}", "",
        "## BHI identity", "",
        "| Requested | Canonical BHI name | Match | Rank | BHI | S_Disc | S_Sat | S_Imp | Notes |",
        "|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["bhi_identity"]:
        notes = " ".join(item["ambiguity_or_mismatch_notes"])
        lines.append(f"| {item['requested_name']} | {item['canonical_bhi_name'] or ''} | {item['match_method']} | {item['bhi_rank'] or ''} | {item['BHI'] or ''} | {item['S_Disc'] or ''} | {item['S_Sat'] or ''} | {item['S_Imp'] or ''} | {notes} |")
    lines.extend(["", "## Sources per benchmark", "", "| Benchmark | Sources | Chunks |", "|---|---:|---:|"])
    for name in EXPECTED_ROSTER:
        lines.append(f"| {name} | {sources['sources_per_benchmark'].get(name, 0)} | {chunks['chunks_per_benchmark'].get(name, 0)} |")
    lines.extend(["", "## Duplicate/source statistics", "",
        f"- Repeated fixed URLs beyond their first use: {sources['duplicate_source_url_count']}",
        f"- Repeated content checksums beyond their first use: {sources['duplicate_source_checksum_count']}",
        f"- Exact duplicate source records: {sources['duplicate_source_record_count']}", "",
        "Shared documentation (notably OpenAI `simple-evals`) may intentionally produce repeated URL/checksum counts across distinct benchmark identities.", "",
        "## Warnings", ""])
    lines.extend([f"- {warning}" for warning in report["warnings"]] or ["- None"])
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Download only the fixed manifest sources.")
    parser.add_argument("--report", action="store_true", help="Generate preflight reports from current manifest/chunks.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml_config()
    config_errors = validate_config(config)
    identities, identity_errors = resolve_bhi_identities(config)
    if config_errors or identity_errors:
        for error in config_errors + identity_errors:
            print(f"[ERROR] {error}")
        raise SystemExit(1)

    previous_manifest = read_csv(MANIFEST_PATH)
    rows = build_manifest_rows(config, previous_manifest)
    if args.download:
        rows, ledger = download_sources(rows)
        write_json(PROVENANCE_PATH, ledger)
    write_manifest(rows)
    write_demo_questions()

    print(f"Validated fixed roster: {len(config['benchmarks'])}/20")
    print(f"Safely matched BHI identities: {len(identities)}/20 (all exact: {all(item['match_method'] == 'exact' for item in identities)})")
    print(f"Manifest source records: {len(rows)}")
    print(f"Wrote manifest: {MANIFEST_PATH.relative_to(PROJECT_ROOT)}")

    if args.report:
        report = build_report(config, identities)
        write_json(REPORT_JSON_PATH, report)
        REPORT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
        REPORT_MD_PATH.write_text(render_report_markdown(report), encoding="utf-8", newline="\n")
        print(f"Wrote reports: {REPORT_JSON_PATH.relative_to(PROJECT_ROOT)}, {REPORT_MD_PATH.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()

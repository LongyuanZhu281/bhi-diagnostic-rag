from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.evaluation.reranker_diagnostics import (
    aggregate_ranking_diagnostics,
    case_ranking_diagnostics,
)


# =========================
# Data structures
# =========================

@dataclass
class NormalizedResult:
    text: str
    metadata: Dict[str, Any]
    score: Optional[float]
    raw: Dict[str, Any]


# =========================
# Basic file utilities
# =========================

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e

            if not isinstance(obj, dict):
                raise ValueError(f"Eval case at {path}:{line_no} is not a JSON object.")

            cases.append(obj)

    return cases


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        f.write(text)


def read_eval_cases(path: Path) -> List[Dict[str, Any]]:
    """
    Read eval cases from either JSONL or JSON.

    Supported JSON formats:
    1. JSONL:
       {"id": "...", "query": "..."}
       {"id": "...", "query": "..."}

    2. JSON list:
       [
         {"id": "...", "query": "..."}
       ]

    3. JSON object:
       {
         "cases": [
           {"id": "...", "query": "..."}
         ]
       }
    """
    suffix = path.suffix.lower()

    if suffix == ".jsonl":
        return read_jsonl(path)

    payload = load_json(path)

    if isinstance(payload, list):
        cases = payload
    elif isinstance(payload, dict) and isinstance(payload.get("cases"), list):
        cases = payload["cases"]
    else:
        raise ValueError(
            f"Unsupported eval-set JSON format: {path}. "
            "Use JSONL, JSON list, or JSON object with key 'cases'."
        )

    normalized_cases: List[Dict[str, Any]] = []

    for idx, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            raise ValueError(f"Eval case #{idx} in {path} is not a JSON object.")

        normalized_cases.append(case)

    return normalized_cases


# =========================
# Config utilities
# =========================

def load_yaml_config(config_path: Optional[Path]) -> Dict[str, Any]:
    """
    Load YAML config.

    The evaluator still works without PyYAML for basic CLI behavior,
    but config is useful for logging dense_backend and path choices.
    """
    if config_path is None or not config_path.exists():
        return {}

    try:
        import yaml  # type: ignore
    except Exception:
        return {}

    with config_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        return {}

    return data


def resolve_path_maybe(
    path_str: str,
    project_root: Path,
    config_path: Optional[Path],
) -> Path:
    p = Path(path_str)

    if p.is_absolute():
        return p

    candidate_from_root = project_root / p

    if candidate_from_root.exists():
        return candidate_from_root

    if config_path is not None:
        candidate_from_config_dir = config_path.parent / p

        if candidate_from_config_dir.exists():
            return candidate_from_config_dir

    return candidate_from_root


def resolve_eval_set_path(
    explicit_path: str,
    project_root: Path,
) -> Path:
    """
    Resolve eval set path with several project-compatible fallbacks.
    """
    candidate = Path(explicit_path)

    if candidate.is_absolute() and candidate.exists():
        return candidate

    direct = project_root / candidate

    if direct.exists():
        return direct

    fallback_paths = [
        project_root / "data" / "eval" / "retrieval_eval_set.jsonl",
        project_root / "data" / "eval" / "retrieval_eval_set.json",
        project_root / "src" / "evaluation" / "retrieval_eval_set.jsonl",
        project_root / "src" / "evaluation" / "retrieval_eval_set.json",
        project_root / "retrieval_eval_set.jsonl",
        project_root / "retrieval_eval_set.json",
    ]

    for path in fallback_paths:
        if path.exists():
            return path

    return direct


def get_nested_config_value(
    config: Dict[str, Any],
    path: List[str],
    default: Any = None,
) -> Any:
    current: Any = config

    for key in path:
        if not isinstance(current, dict):
            return default

        if key not in current:
            return default

        current = current[key]

    return current


def resolve_dense_backend_for_report(
    config: Dict[str, Any],
    explicit_dense_backend: Optional[str],
) -> str:
    """
    Resolve dense backend for eval runner logging.

    Priority:
    1. CLI --dense-backend
    2. retrieval.dense_backend
    3. vector_store.backend
    4. local_numpy
    """
    backend = (
        explicit_dense_backend
        or get_nested_config_value(config, ["retrieval", "dense_backend"])
        or get_nested_config_value(config, ["vector_store", "backend"])
        or "local_numpy"
    )

    backend = str(backend).strip().lower()

    alias_map = {
        "numpy": "local_numpy",
        "local": "local_numpy",
        "local_dense": "local_numpy",
        "local-numpy": "local_numpy",
    }

    backend = alias_map.get(backend, backend)

    if backend not in {"local_numpy", "milvus"}:
        raise ValueError(
            f"Unsupported dense backend: {backend}. "
            "Use local_numpy or milvus."
        )

    return backend


def find_values_by_key_contains(obj: Any, patterns: List[str]) -> List[str]:
    """
    Recursively search config dict for path-like values whose key contains
    latest_retrieval / retrieval_output / retrieval_json.
    """
    found: List[str] = []

    if isinstance(obj, dict):
        for k, v in obj.items():
            k_lower = str(k).lower()

            if any(pattern in k_lower for pattern in patterns):
                if isinstance(v, str):
                    found.append(v)

            found.extend(find_values_by_key_contains(v, patterns))

    elif isinstance(obj, list):
        for item in obj:
            found.extend(find_values_by_key_contains(item, patterns))

    return found


# =========================
# Retrieval runner
# =========================

def safe_case_id(value: Any) -> str:
    """
    Convert case id into a safe filename stem.
    """
    text = str(value).strip()

    if not text:
        text = "case"

    text = re.sub(r"[^A-Za-z0-9_.-]+", "_", text)
    text = text.strip("._-")

    return text or "case"


def run_retriever_module(
    module_name: str,
    query: str,
    config_path: Optional[Path],
    top_k: int,
    candidate_k: Optional[int],
    output_path: Optional[Path],
    pass_top_k: bool,
    pass_candidate_k: bool,
    pass_output: bool,
    dense_backend: Optional[str],
    extra_args: List[str],
) -> Tuple[int, str, str, List[str]]:
    """
    Run the retrieval module once for one eval case.

    Default now targets:
        python -m src.retrieval.rerank_search
            --query ...
            --config ...
            --top-k ...
            --candidate-k ...
            --output data/rag_outputs/eval_runs/<case_id>.json

    This avoids evaluating the same stale latest_retrieval.json for all cases.
    """
    cmd = [sys.executable, "-m", module_name, "--query", query]

    if config_path is not None:
        cmd.extend(["--config", str(config_path)])

    if pass_top_k:
        cmd.extend(["--top-k", str(top_k)])

    if pass_candidate_k and candidate_k is not None:
        cmd.extend(["--candidate-k", str(candidate_k)])

    if pass_output and output_path is not None:
        cmd.extend(["--output", str(output_path)])

    if dense_backend is not None:
        cmd.extend(["--dense-backend", dense_backend])

    if extra_args:
        cmd.extend(extra_args)

    env = os.environ.copy()

    # Important on Windows:
    # prevents UnicodeEncodeError when subprocess prints non-GBK characters.
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"

    completed = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )

    return completed.returncode, completed.stdout, completed.stderr, cmd


def extract_first_json_from_text(text: str) -> Optional[Any]:
    """
    Fallback only.

    Some scripts may print a JSON object/list to stdout. We normally prefer
    the explicit per-case output file because stdout may contain unrelated logs.
    """
    decoder = json.JSONDecoder()

    for i, ch in enumerate(text):
        if ch not in ("{", "["):
            continue

        try:
            obj, _ = decoder.raw_decode(text[i:])
            return obj
        except json.JSONDecodeError:
            continue

    return None


def find_latest_retrieval_file(
    project_root: Path,
    config: Dict[str, Any],
    config_path: Optional[Path],
    explicit_latest_retrieval: Optional[Path],
    start_time: float,
) -> Optional[Path]:
    """
    Find a retrieval output file updated during this case.

    This is a fallback. The preferred path is the explicit per-case output file.
    """
    candidates: List[Path] = []

    if explicit_latest_retrieval is not None:
        candidates.append(explicit_latest_retrieval)

    for raw_path in find_values_by_key_contains(
        config,
        patterns=["latest_retrieval", "retrieval_output", "retrieval_json"],
    ):
        candidates.append(resolve_path_maybe(raw_path, project_root, config_path))

    common_paths = [
        project_root / "data" / "rag_outputs" / "latest_retrieval.json",
        project_root / "latest_retrieval.json",
        project_root / "outputs" / "latest_retrieval.json",
        project_root / "outputs" / "rag" / "latest_retrieval.json",
        project_root / "data" / "output" / "latest_retrieval.json",
        project_root / "data" / "outputs" / "latest_retrieval.json",
    ]
    candidates.extend(common_paths)

    unique_candidates: List[Path] = []
    seen = set()

    for p in candidates:
        try:
            resolved = p.resolve()
        except Exception:
            resolved = p

        if str(resolved) not in seen:
            seen.add(str(resolved))
            unique_candidates.append(p)

    existing = [p for p in unique_candidates if p.exists() and p.is_file()]

    if not existing:
        return None

    changed: List[Path] = []

    for p in existing:
        try:
            if p.stat().st_mtime >= start_time - 0.5:
                changed.append(p)
        except OSError:
            pass

    if not changed:
        return None

    changed.sort(key=lambda x: x.stat().st_mtime, reverse=True)

    return changed[0]


def load_case_payload(
    case_output_path: Optional[Path],
    project_root: Path,
    config: Dict[str, Any],
    config_path: Optional[Path],
    explicit_latest_retrieval: Optional[Path],
    start_time: float,
    stdout: str,
    evaluate_only: bool,
) -> Tuple[Optional[Any], Optional[Path], str]:
    """
    Load retrieval payload for one case.

    Priority in normal runner mode:
    1. Explicit per-case output file.
    2. Latest retrieval file only if updated during this case.
    3. JSON parsed from stdout.

    In evaluate-only mode:
    1. --latest-retrieval file only.
    """
    if evaluate_only:
        if explicit_latest_retrieval is None:
            return None, None, "evaluate_only requires --latest-retrieval"

        if explicit_latest_retrieval.exists():
            return load_json(explicit_latest_retrieval), explicit_latest_retrieval, "evaluate_only_latest"

        return None, explicit_latest_retrieval, "evaluate_only_latest_missing"

    if case_output_path is not None and case_output_path.exists():
        return load_json(case_output_path), case_output_path, "case_output"

    latest_path = find_latest_retrieval_file(
        project_root=project_root,
        config=config,
        config_path=config_path,
        explicit_latest_retrieval=explicit_latest_retrieval,
        start_time=start_time,
    )

    if latest_path is not None:
        return load_json(latest_path), latest_path, "fresh_latest_retrieval"

    payload_from_stdout = extract_first_json_from_text(stdout)

    if payload_from_stdout is not None:
        return payload_from_stdout, None, "stdout_json"

    return None, None, "missing"


# =========================
# Retrieval result normalization
# =========================

TEXT_KEYS = [
    "text",
    "chunk_text",
    "content",
    "page_content",
    "body",
    "snippet",
    "document",
]

METADATA_KEYS = [
    "metadata",
    "meta",
    "payload",
]

SCORE_KEYS = [
    "score",
    "similarity",
    "similarity_score",
    "dense_score",
    "rerank_score",
    "reranker_score",
]


def looks_like_retrieval_result(item: Dict[str, Any]) -> bool:
    candidate_keys = {
        "text",
        "chunk_text",
        "content",
        "page_content",
        "snippet",
        "metadata",
        "meta",
        "payload",
        "score",
        "similarity",
        "similarity_score",
        "benchmark_name",
        "content_category",
        "chunk_type",
        "doc_type",
        "source_url",
        "local_path",
    }

    return any(key in item for key in candidate_keys)


def score_result_list(items: List[Any]) -> int:
    """
    Score how much a list looks like retrieved chunks.
    """
    if not isinstance(items, list) or not items:
        return 0

    dict_items = [x for x in items if isinstance(x, dict)]

    if not dict_items:
        return 0

    score = 0

    for item in dict_items[:10]:
        if looks_like_retrieval_result(item):
            score += 3

        keys = set(item.keys())

        if keys.intersection({"text", "chunk_text", "content", "page_content", "snippet"}):
            score += 2

        if keys.intersection({"metadata", "meta", "payload"}):
            score += 2

        if keys.intersection({"score", "similarity", "similarity_score", "reranker_score"}):
            score += 1

        if keys.intersection({"benchmark_name", "content_category", "chunk_type", "doc_type"}):
            score += 1

        if keys.intersection({"chunk", "result", "document"}):
            score += 1

    return score


def find_results_list(payload: Any) -> List[Dict[str, Any]]:
    """
    Find retrieved chunks in retrieval output JSON.
    """
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]

    if not isinstance(payload, dict):
        return []

    preferred_keys = [
        "results",
        "retrieval_results",
        "retrieved_results",
        "retrieved_chunks",
        "ranked_results",
        "ranked_chunks",
        "final_results",
        "chunks",
        "contexts",
        "documents",
        "items",
    ]

    for key in preferred_keys:
        value = payload.get(key)

        if isinstance(value, list):
            dict_items = [x for x in value if isinstance(x, dict)]

            if dict_items:
                return dict_items

        if isinstance(value, dict):
            nested = find_results_list(value)

            if nested:
                return nested

    candidates: List[Tuple[int, List[Dict[str, Any]]]] = []

    def walk(obj: Any) -> None:
        if isinstance(obj, list):
            dict_items = [x for x in obj if isinstance(x, dict)]
            list_score = score_result_list(obj)

            if dict_items and list_score > 0:
                candidates.append((list_score, dict_items))

            for item in obj:
                walk(item)

        elif isinstance(obj, dict):
            for value in obj.values():
                walk(value)

    walk(payload)

    if not candidates:
        return []

    candidates.sort(key=lambda x: x[0], reverse=True)

    return candidates[0][1]


def merge_nested_candidate(raw: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge nested chunk/document/result dict into top-level raw.
    """
    merged = dict(raw)

    for nested_key in ["chunk", "result", "document", "node"]:
        nested = raw.get(nested_key)

        if isinstance(nested, dict):
            for k, v in nested.items():
                merged.setdefault(k, v)

            nested_metadata = nested.get("metadata")

            if isinstance(nested_metadata, dict):
                top_metadata = merged.get("metadata")

                if isinstance(top_metadata, dict):
                    combined_metadata = dict(nested_metadata)
                    combined_metadata.update(top_metadata)
                    merged["metadata"] = combined_metadata
                else:
                    merged["metadata"] = nested_metadata

    return merged


def normalize_one_result(raw: Dict[str, Any]) -> NormalizedResult:
    raw = merge_nested_candidate(raw)

    metadata: Dict[str, Any] = {}

    for key in METADATA_KEYS:
        value = raw.get(key)

        if isinstance(value, dict):
            metadata.update(value)

    for k, v in raw.items():
        if k in TEXT_KEYS or k in METADATA_KEYS:
            continue

        if isinstance(v, (str, int, float, bool)) or v is None:
            metadata.setdefault(k, v)

    text = ""

    for key in TEXT_KEYS:
        value = raw.get(key)

        if isinstance(value, str) and value.strip():
            text = value.strip()
            break

    if not text:
        text = json.dumps(raw, ensure_ascii=False)

    score: Optional[float] = None

    for key in SCORE_KEYS:
        value = raw.get(key, metadata.get(key))

        if isinstance(value, (int, float)):
            score = float(value)
            break

        if isinstance(value, str):
            try:
                score = float(value)
                break
            except ValueError:
                pass

    return NormalizedResult(
        text=text,
        metadata=metadata,
        score=score,
        raw=raw,
    )


def normalize_results(payload: Any) -> List[NormalizedResult]:
    raw_results = find_results_list(payload)
    return [normalize_one_result(x) for x in raw_results]


# =========================
# Evaluation checks
# =========================

def lower_str(x: Any) -> str:
    return str(x).lower()


def result_haystack(result: NormalizedResult) -> str:
    """
    Search benchmark/entity names in both text and metadata.
    """
    return (
        result.text
        + "\n"
        + json.dumps(result.metadata, ensure_ascii=False)
    ).lower()


def collect_labels(result: NormalizedResult) -> List[str]:
    """
    Collect category/type labels from metadata.
    """
    label_keys = [
        "content_category",
        "chunk_type",
        "doc_type",
        "source_type",
        "category",
        "type",
        "labels",
    ]

    labels: List[str] = []

    for key in label_keys:
        value = result.metadata.get(key)

        if value is None:
            continue

        if isinstance(value, list):
            labels.extend([lower_str(x) for x in value])
        else:
            labels.append(lower_str(value))

    return sorted(set(label for label in labels if label))


def any_expected_benchmark_hit(
    results: List[NormalizedResult],
    expected_benchmarks_any: List[str],
) -> bool:
    if not expected_benchmarks_any:
        return True

    for result in results:
        haystack = result_haystack(result)

        for expected in expected_benchmarks_any:
            if expected.lower() in haystack:
                return True

    return False


def expected_labels_hit(
    results: List[NormalizedResult],
    expected_labels_any: List[str],
) -> bool:
    if not expected_labels_any:
        return True

    expected = {x.lower() for x in expected_labels_any}
    observed = set()

    for result in results:
        observed.update(collect_labels(result))

    return len(expected.intersection(observed)) > 0


def expected_labels_all_hit(
    results: List[NormalizedResult],
    expected_labels_all: List[str],
) -> Tuple[bool, List[str]]:
    if not expected_labels_all:
        return True, []

    expected = {x.lower() for x in expected_labels_all}
    observed = set()

    for result in results:
        observed.update(collect_labels(result))

    missing = sorted(expected - observed)

    return len(missing) == 0, missing


def count_forbidden_labels(
    results: List[NormalizedResult],
    forbidden_labels: List[str],
) -> Tuple[int, List[Dict[str, Any]]]:
    if not forbidden_labels:
        return 0, []

    forbidden = {x.lower() for x in forbidden_labels}
    violations: List[Dict[str, Any]] = []

    for idx, result in enumerate(results, start=1):
        labels = set(collect_labels(result))
        hit = sorted(labels.intersection(forbidden))

        if hit:
            violations.append(
                {
                    "rank": idx,
                    "forbidden_labels": hit,
                    "metadata": result.metadata,
                    "text_preview": result.text[:200],
                }
            )

    return len(violations), violations


def expected_benchmarks_all_hit(
    results: List[NormalizedResult],
    expected_benchmarks_all: List[str],
) -> Tuple[bool, List[str]]:
    """
    Check whether every expected benchmark appears somewhere in retrieved results.
    """
    if not expected_benchmarks_all:
        return True, []

    missing: List[str] = []

    for benchmark in expected_benchmarks_all:
        benchmark_lower = benchmark.lower()
        found = False

        for result in results:
            if benchmark_lower in result_haystack(result):
                found = True
                break

        if not found:
            missing.append(benchmark)

    return len(missing) == 0, missing


def label_appears_within_top_n(
    results: List[NormalizedResult],
    label: str,
    top_n: int,
) -> bool:
    """
    Check whether a label appears in any result within top N.
    """
    label_lower = label.lower()

    for result in results[:top_n]:
        labels = {x.lower() for x in collect_labels(result)}

        if label_lower in labels:
            return True

    return False


def check_expected_categories_top_n(
    results: List[NormalizedResult],
    expected_categories_top_n: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """
    Example schema:

    "expected_categories_top_n": {
      "citation": 3,
      "dataset_usage": 3
    }
    """
    if not expected_categories_top_n:
        return True, []

    failures: List[str] = []

    for category, top_n_raw in expected_categories_top_n.items():
        try:
            top_n = int(top_n_raw)
        except (TypeError, ValueError):
            failures.append(
                f"invalid top_n for expected category {category}: {top_n_raw}"
            )
            continue

        if top_n <= 0:
            failures.append(
                f"top_n for expected category {category} must be positive, got {top_n}"
            )
            continue

        if not label_appears_within_top_n(results, category, top_n):
            failures.append(
                f"expected category '{category}' not found within top {top_n}"
            )

    return len(failures) == 0, failures


def check_forbidden_categories_top_n(
    results: List[NormalizedResult],
    forbidden_categories_top_n: Dict[str, Any],
) -> Tuple[bool, List[str]]:
    """
    Example schema:

    "forbidden_categories_top_n": {
      "top_n": 3,
      "categories": ["references", "noise_artifact"]
    }
    """
    if not forbidden_categories_top_n:
        return True, []

    top_n_raw = forbidden_categories_top_n.get("top_n", 3)
    categories_raw = forbidden_categories_top_n.get("categories", [])

    try:
        top_n = int(top_n_raw)
    except (TypeError, ValueError):
        return False, [f"invalid forbidden top_n: {top_n_raw}"]

    if top_n <= 0:
        return False, [f"forbidden top_n must be positive, got {top_n}"]

    if not isinstance(categories_raw, list):
        return False, ["forbidden_categories_top_n.categories must be a list"]

    forbidden = {str(x).lower() for x in categories_raw}
    failures: List[str] = []

    for idx, result in enumerate(results[:top_n], start=1):
        labels = {x.lower() for x in collect_labels(result)}
        hits = sorted(labels.intersection(forbidden))

        if hits:
            failures.append(
                f"forbidden categories {hits} appeared at rank {idx} within top {top_n}"
            )

    return len(failures) == 0, failures


def get_case_list(case: Dict[str, Any], *keys: str) -> List[str]:
    for key in keys:
        value = case.get(key)

        if isinstance(value, list):
            return [str(x) for x in value]

    return []


def evaluate_case(
    case: Dict[str, Any],
    results: List[NormalizedResult],
) -> Dict[str, Any]:
    failures: List[str] = []
    warnings: List[str] = []

    min_results = int(case.get("min_results", 1))

    expected_benchmarks_any = get_case_list(
        case,
        "expected_benchmarks_any",
        "expected_benchmarks",
    )

    expected_labels_any = get_case_list(
        case,
        "expected_labels_any",
        "expected_categories_any",
    )

    expected_labels_all = get_case_list(
        case,
        "expected_labels_all",
        "expected_categories_all",
    )

    forbidden_labels = get_case_list(
        case,
        "forbidden_labels",
        "forbidden_categories",
    )

    expected_benchmarks_all = get_case_list(
        case,
        "expected_benchmarks_all",
    )

    expected_categories_top_n = case.get("expected_categories_top_n", {})
    if not isinstance(expected_categories_top_n, dict):
        expected_categories_top_n = {}

    forbidden_categories_top_n = case.get("forbidden_categories_top_n", {})
    if not isinstance(forbidden_categories_top_n, dict):
        forbidden_categories_top_n = {}

    forbidden_max_count = int(
        case.get(
            "forbidden_labels_max_count",
            case.get("forbidden_categories_max_count", 0),
        )
    )

    if len(results) < min_results:
        failures.append(
            f"result_count {len(results)} < min_results {min_results}"
        )

    if not any_expected_benchmark_hit(results, expected_benchmarks_any):
        failures.append(
            f"expected benchmark not found: {expected_benchmarks_any}"
        )

    benchmarks_all_ok, missing_benchmarks = expected_benchmarks_all_hit(
        results,
        expected_benchmarks_all,
    )

    if not benchmarks_all_ok:
        failures.append(
            f"missing required benchmarks: {missing_benchmarks}"
        )

    if not expected_labels_hit(results, expected_labels_any):
        failures.append(
            f"none of expected labels found: {expected_labels_any}"
        )

    labels_all_ok, missing_labels = expected_labels_all_hit(
        results,
        expected_labels_all,
    )

    if not labels_all_ok:
        failures.append(
            f"missing required labels: {missing_labels}"
        )

    categories_top_n_ok, categories_top_n_failures = check_expected_categories_top_n(
        results,
        expected_categories_top_n,
    )

    if not categories_top_n_ok:
        failures.extend(categories_top_n_failures)

    forbidden_count, forbidden_violations = count_forbidden_labels(
        results,
        forbidden_labels,
    )

    if forbidden_count > forbidden_max_count:
        failures.append(
            f"forbidden labels appeared {forbidden_count} times, "
            f"allowed max {forbidden_max_count}: {forbidden_labels}"
        )

    forbidden_top_n_ok, forbidden_top_n_failures = check_forbidden_categories_top_n(
        results,
        forbidden_categories_top_n,
    )

    if not forbidden_top_n_ok:
        failures.extend(forbidden_top_n_failures)

    observed_labels = sorted(
        {
            label
            for result in results
            for label in collect_labels(result)
        }
    )

    top_results = []

    for idx, result in enumerate(results[:5], start=1):
        top_results.append(
            {
                "rank": idx,
                "score": result.score,
                "labels": collect_labels(result),
                "benchmark_name": result.metadata.get("benchmark_name"),
                "doc_type": result.metadata.get("doc_type"),
                "content_category": result.metadata.get("content_category"),
                "chunk_type": result.metadata.get("chunk_type"),
                "source_url": result.metadata.get("source_url"),
                "local_path": result.metadata.get("local_path"),
                "text_preview": result.text[:300],
            }
        )

    return {
        "id": case.get("id"),
        "query": case.get("query"),
        "passed": len(failures) == 0,
        "failures": failures,
        "warnings": warnings,
        "result_count": len(results),
        "observed_labels": observed_labels,
        "forbidden_violations": forbidden_violations,
        "top_results": top_results,
        "ranking_diagnostics": case_ranking_diagnostics(case, results, top_n=8),
        "notes": case.get("notes", ""),
    }


# =========================
# Report generation
# =========================

def build_markdown_report(report: Dict[str, Any]) -> str:
    lines: List[str] = []

    summary = report["summary"]
    runner = report.get("runner", {})

    lines.append("# Retrieval Evaluation Report")
    lines.append("")
    lines.append(f"- Total cases: {summary['total_cases']}")
    lines.append(f"- Passed: {summary['passed_cases']}")
    lines.append(f"- Failed: {summary['failed_cases']}")
    lines.append(f"- Pass rate: {summary['pass_rate']:.2%}")
    diagnostics = report.get("ranking_diagnostics", {})
    if diagnostics:
        lines.append(f"- Mean reciprocal rank: {diagnostics.get('mean_reciprocal_rank')}")
        lines.append(f"- Mean target chunks in top 8: {diagnostics.get('mean_target_benchmark_count_top_n')}")
    runtime = report.get("reranker_runtime", {})
    if runtime:
        lines.append(f"- Reranker API requests: {runtime.get('api_request_count')}")
        lines.append(f"- Reranker API total latency ms: {runtime.get('total_api_latency_ms')}")
        lines.append(f"- Mean reranker latency/query ms: {runtime.get('mean_api_latency_ms_per_case')}")
        lines.append(f"- Reranker retries: {runtime.get('retry_count')}")

    if runner:
        lines.append(f"- Retriever module: `{runner.get('retriever_module')}`")
        lines.append(f"- Dense backend: `{runner.get('dense_backend')}`")
        lines.append(f"- Candidate k: `{runner.get('candidate_k')}`")
        lines.append(f"- Per-case output dir: `{runner.get('case_output_dir')}`")

    lines.append("")
    lines.append("## Case Summary")
    lines.append("")
    lines.append("| Status | ID | Query | Retrieval file | Failures |")
    lines.append("|---|---|---|---|---|")

    for case_result in report["cases"]:
        status = "PASS" if case_result["passed"] else "FAIL"
        failures = "<br>".join(case_result["failures"]) if case_result["failures"] else ""
        query = str(case_result["query"]).replace("|", "\\|")
        retrieval_file = str(case_result.get("retrieval_file") or "").replace("|", "\\|")

        lines.append(
            f"| {status} | {case_result['id']} | {query} | {retrieval_file} | {failures} |"
        )

    lines.append("")
    lines.append("## Details")
    lines.append("")

    for case_result in report["cases"]:
        status = "PASS" if case_result["passed"] else "FAIL"

        lines.append(f"### {status} - {case_result['id']}")
        lines.append("")
        lines.append(f"**Query:** {case_result['query']}")
        lines.append("")
        lines.append(f"**Retrieval file:** `{case_result.get('retrieval_file')}`")
        lines.append("")
        lines.append(f"**Payload source:** `{case_result.get('payload_source')}`")
        lines.append("")
        lines.append(f"**Result count:** {case_result['result_count']}")
        lines.append("")
        lines.append(
            "**Observed labels:** "
            + (
                ", ".join(case_result["observed_labels"])
                if case_result["observed_labels"]
                else "N/A"
            )
        )
        lines.append("")

        if case_result["failures"]:
            lines.append("**Failures:**")

            for failure in case_result["failures"]:
                lines.append(f"- {failure}")

            lines.append("")

        if case_result.get("warnings"):
            lines.append("**Warnings:**")

            for warning in case_result["warnings"]:
                lines.append(f"- {warning}")

            lines.append("")

        lines.append("**Top results:**")
        lines.append("")

        for item in case_result["top_results"]:
            lines.append(
                f"{item['rank']}. "
                f"score={item['score']}, "
                f"benchmark={item['benchmark_name']}, "
                f"doc_type={item['doc_type']}, "
                f"content_category={item['content_category']}, "
                f"chunk_type={item['chunk_type']}, "
                f"labels={item['labels']}"
            )

            preview = str(item["text_preview"]).replace("\n", " ")
            lines.append(f"   - preview: {preview}")

        lines.append("")

    return "\n".join(lines)


# =========================
# Main
# =========================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval behavior for the BHI Diagnostic RAG project."
    )

    parser.add_argument(
        "--eval-set",
        type=str,
        default="data/eval/retrieval_eval_set.jsonl",
        help="Path to retrieval eval JSONL or JSON file.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/rag_config.yaml",
        help="Path to RAG config YAML.",
    )

    parser.add_argument(
        "--retriever-module",
        type=str,
        default="src.retrieval.rerank_search",
        help=(
            "Module to run for each query. "
            "Default now uses src.retrieval.rerank_search so each eval case "
            "gets its own Milvus-backed reranked retrieval output."
        ),
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Top-k passed to retriever module.",
    )

    parser.add_argument(
        "--candidate-k",
        type=int,
        default=40,
        help="Candidate-k passed to rerank_search before final top-k.",
    )

    parser.add_argument(
        "--dense-backend",
        type=str,
        default=None,
        choices=["local_numpy", "milvus"],
        help=(
            "Dense backend passed to retriever module. "
            "If omitted, evaluator records config default."
        ),
    )

    parser.add_argument(
        "--case-output-dir",
        type=str,
        default="data/rag_outputs/eval_runs",
        help="Directory for per-case retrieval JSON files.",
    )

    parser.add_argument(
        "--pass-top-k",
        action="store_true",
        default=True,
        help="Pass --top-k to retriever module. Enabled by default.",
    )

    parser.add_argument(
        "--no-pass-top-k",
        action="store_false",
        dest="pass_top_k",
        help="Do not pass --top-k to retriever module.",
    )

    parser.add_argument(
        "--pass-candidate-k",
        action="store_true",
        default=True,
        help="Pass --candidate-k to retriever module. Enabled by default.",
    )

    parser.add_argument(
        "--no-pass-candidate-k",
        action="store_false",
        dest="pass_candidate_k",
        help="Do not pass --candidate-k to retriever module.",
    )

    parser.add_argument(
        "--pass-output",
        action="store_true",
        default=True,
        help="Pass --output per-case JSON path to retriever module. Enabled by default.",
    )

    parser.add_argument(
        "--no-pass-output",
        action="store_false",
        dest="pass_output",
        help="Do not pass --output to retriever module.",
    )

    parser.add_argument(
        "--latest-retrieval",
        type=str,
        default=None,
        help=(
            "Explicit latest_retrieval.json. "
            "Only recommended with --evaluate-only; otherwise per-case output is preferred."
        ),
    )

    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help=(
            "Do not run retriever. Evaluate --latest-retrieval against all cases. "
            "This reproduces the old behavior and is not recommended for full regression."
        ),
    )

    parser.add_argument(
        "--output-json",
        type=str,
        default="outputs/evaluation/retrieval_eval_report.json",
        help="Path to save JSON report.",
    )

    parser.add_argument(
        "--output-md",
        type=str,
        default="outputs/evaluation/retrieval_eval_report.md",
        help="Path to save Markdown report.",
    )

    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Run only first N cases for quick debugging.",
    )

    parser.add_argument(
        "--extra-arg",
        action="append",
        default=[],
        help=(
            "Extra argument passed to retriever module. "
            "Can be used multiple times."
        ),
    )

    parser.add_argument(
        "--no-fail-exit",
        action="store_true",
        help="Do not exit with code 1 when some cases fail.",
    )

    args = parser.parse_args()

    project_root = Path.cwd()
    eval_set_path = resolve_eval_set_path(args.eval_set, project_root)
    config_path = Path(args.config) if args.config else None
    explicit_latest = Path(args.latest_retrieval) if args.latest_retrieval else None
    case_output_dir = Path(args.case_output_dir)

    cases = read_eval_cases(eval_set_path)

    if args.max_cases is not None:
        cases = cases[: args.max_cases]

    config = load_yaml_config(config_path)
    dense_backend_for_report = resolve_dense_backend_for_report(
        config=config,
        explicit_dense_backend=args.dense_backend,
    )

    all_case_reports: List[Dict[str, Any]] = []

    print("==========================================")
    print("Retrieval Evaluation")
    print("==========================================")
    print(f"[INFO] eval_set: {eval_set_path}")
    print(f"[INFO] config: {config_path}")
    print(f"[INFO] retriever_module: {args.retriever_module}")
    print(f"[INFO] dense_backend: {dense_backend_for_report}")
    print(f"[INFO] top_k: {args.top_k}")
    print(f"[INFO] candidate_k: {args.candidate_k}")
    print(f"[INFO] case_output_dir: {case_output_dir}")
    print(f"[INFO] evaluate_only: {args.evaluate_only}")

    for idx, case in enumerate(cases, start=1):
        if case.get("enabled", True) is False:
            continue

        case_id = case.get("id", f"case_{idx}")
        safe_id = safe_case_id(case_id)
        query = case.get("query")

        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"Case {case_id} has invalid query: {query}")

        case_top_k = int(case.get("top_k", args.top_k))
        case_candidate_k = int(case.get("candidate_k", args.candidate_k))
        case_output_path = case_output_dir / f"{idx:03d}_{safe_id}.json"

        print(f"\n[{idx}/{len(cases)}] Running retrieval eval case: {case_id}")
        print(f"Query: {query}")
        print(f"[INFO] case_top_k: {case_top_k}")
        print(f"[INFO] case_candidate_k: {case_candidate_k}")
        print(f"[INFO] case_output_path: {case_output_path}")

        start_time = time.time()
        returncode = 0
        stdout = ""
        stderr = ""
        cmd: List[str] = []

        if not args.evaluate_only:
            if case_output_path.exists():
                try:
                    case_output_path.unlink()
                except OSError:
                    pass

            returncode, stdout, stderr, cmd = run_retriever_module(
                module_name=args.retriever_module,
                query=query,
                config_path=config_path,
                top_k=case_top_k,
                candidate_k=case_candidate_k,
                output_path=case_output_path,
                pass_top_k=args.pass_top_k,
                pass_candidate_k=args.pass_candidate_k,
                pass_output=args.pass_output,
                dense_backend=args.dense_backend,
                extra_args=args.extra_arg,
            )

            print(f"[INFO] command: {' '.join(cmd)}")
            print(f"[INFO] retriever_returncode: {returncode}")

        payload, retrieval_file, payload_source = load_case_payload(
            case_output_path=case_output_path if args.pass_output else None,
            project_root=project_root,
            config=config,
            config_path=config_path,
            explicit_latest_retrieval=explicit_latest,
            start_time=start_time,
            stdout=stdout,
            evaluate_only=args.evaluate_only,
        )

        if payload is None:
            failure_messages = [
                "Could not find per-case retrieval output and could not parse retrieval results from stdout."
            ]

            if returncode != 0:
                failure_messages.append(
                    f"retriever module exited with code {returncode}"
                )
                failure_messages.append(stderr[-2000:])

            case_report = {
                "id": case_id,
                "query": query,
                "passed": False,
                "failures": failure_messages,
                "warnings": [],
                "result_count": 0,
                "observed_labels": [],
                "forbidden_violations": [],
                "top_results": [],
                "notes": case.get("notes", ""),
                "retrieval_file": str(retrieval_file) if retrieval_file else None,
                "payload_source": payload_source,
                "retriever_returncode": returncode,
                "retriever_command": cmd,
                "stdout_tail": stdout[-2000:],
                "stderr_tail": stderr[-2000:],
            }

            all_case_reports.append(case_report)
            print(f"[FAIL] {case_id}: no retrieval output found")
            continue

        if retrieval_file is not None:
            print(f"[INFO] Using retrieval file: {retrieval_file}")
        else:
            print(f"[INFO] Using retrieval payload source: {payload_source}")

        warnings: List[str] = []

        if returncode != 0:
            warnings.append(
                f"retriever module exited with code {returncode}, "
                "but retrieval output was found and evaluated."
            )
            print(f"[WARN] {warnings[-1]}")

        payload_query = None
        if isinstance(payload, dict):
            payload_query = payload.get("query")

        if isinstance(payload_query, str) and payload_query.strip() and payload_query.strip() != query.strip():
            warnings.append(
                f"payload query differs from case query: payload_query={payload_query!r}"
            )

        results = normalize_results(payload)

        case_report = evaluate_case(case, results)
        case_report["warnings"].extend(warnings)
        case_report["retrieval_file"] = str(retrieval_file) if retrieval_file else None
        case_report["payload_source"] = payload_source
        case_report["retriever_returncode"] = returncode
        case_report["retriever_command"] = cmd
        case_report["stdout_tail"] = stdout[-2000:]
        case_report["stderr_tail"] = stderr[-2000:]

        if isinstance(payload, dict):
            case_report["payload_query"] = payload.get("query")
            case_report["payload_retrieval_mode"] = payload.get("retrieval_mode")
            case_report["payload_first_stage_retrieval_mode"] = payload.get("first_stage_retrieval_mode")
            case_report["payload_dense_backend"] = payload.get("dense_backend")
            case_report["reranker_observability"] = {
                key: payload.get(key)
                for key in (
                    "reranker_backend", "reranker_model", "reranker_model_name",
                    "reranker_candidate_count", "reranker_returned_count", "reranker_top_k",
                    "reranker_api_latency_ms", "reranker_api_request_count",
                    "reranker_retry_count", "reranker_instruction_strategy",
                    "reranker_truncated_document_count", "reranker_token_usage",
                )
            }

        all_case_reports.append(case_report)

        status = "PASS" if case_report["passed"] else "FAIL"
        print(f"[{status}] {case_id}")

        if case_report["failures"]:
            for failure in case_report["failures"]:
                print(f"  - {failure}")

        if case_report["warnings"]:
            for warning in case_report["warnings"]:
                print(f"  [WARN] {warning}")

    total = len(all_case_reports)
    passed = sum(1 for x in all_case_reports if x["passed"])
    failed = total - passed

    report = {
        "summary": {
            "total_cases": total,
            "passed_cases": passed,
            "failed_cases": failed,
            "pass_rate": passed / total if total else 0.0,
        },
        "runner": {
            "retriever_module": args.retriever_module,
            "dense_backend": dense_backend_for_report,
            "top_k": args.top_k,
            "candidate_k": args.candidate_k,
            "case_output_dir": str(case_output_dir),
            "eval_set_path": str(eval_set_path),
            "config_path": str(config_path) if config_path else None,
            "evaluate_only": args.evaluate_only,
        },
        "cases": all_case_reports,
    }
    report["ranking_diagnostics"] = aggregate_ranking_diagnostics(all_case_reports)
    runtime_rows = [
        item.get("reranker_observability", {}) for item in all_case_reports
        if isinstance(item.get("reranker_observability"), dict)
    ]
    total_latency = sum(float(item.get("reranker_api_latency_ms") or 0.0) for item in runtime_rows)
    report["reranker_runtime"] = {
        "api_request_count": sum(int(item.get("reranker_api_request_count") or 0) for item in runtime_rows),
        "total_api_latency_ms": round(total_latency, 3),
        "mean_api_latency_ms_per_case": round(total_latency / len(runtime_rows), 3) if runtime_rows else 0.0,
        "retry_count": sum(int(item.get("reranker_retry_count") or 0) for item in runtime_rows),
        "candidate_count": sum(int(item.get("reranker_candidate_count") or 0) for item in runtime_rows),
        "returned_count": sum(int(item.get("reranker_returned_count") or 0) for item in runtime_rows),
        "truncated_document_count": sum(int(item.get("reranker_truncated_document_count") or 0) for item in runtime_rows),
    }

    output_json = Path(args.output_json)
    output_md = Path(args.output_md)

    write_json(output_json, report)
    write_text(output_md, build_markdown_report(report))

    print("\n==============================")
    print("Retrieval evaluation completed")
    print("==============================")
    print(f"Total cases: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Pass rate: {report['summary']['pass_rate']:.2%}")
    print(f"JSON report: {output_json}")
    print(f"Markdown report: {output_md}")

    if failed > 0 and not args.no_fail_exit:
        sys.exit(1)


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List


# ============================================================
# Basic IO
# ============================================================

def read_json(path: Path) -> Any:
    """
    Read JSON file.
    """
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    """
    Read JSONL file.
    """
    records: List[Dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                record = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSONL at {path}:{line_no}: {e}") from e

            if not isinstance(record, dict):
                raise ValueError(f"Record at {path}:{line_no} is not a JSON object.")

            records.append(record)

    return records


def load_yaml(path: Path) -> Dict[str, Any]:
    """
    Load YAML config with PyYAML.
    """
    try:
        import yaml  # type: ignore
    except Exception as e:
        raise RuntimeError(
            "PyYAML is required for ci_smoke_check.py. "
            "Install it with: pip install pyyaml"
        ) from e

    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    if not isinstance(data, dict):
        raise ValueError(f"YAML config must be a dictionary: {path}")

    return data


# ============================================================
# Check helpers
# ============================================================

def check_file_exists(path: Path, failures: List[str]) -> None:
    """
    Check whether one file exists.
    """
    if not path.exists() or not path.is_file():
        failures.append(f"missing required file: {path}")


def check_dir_exists(path: Path, failures: List[str]) -> None:
    """
    Check whether one directory exists.
    """
    if not path.exists() or not path.is_dir():
        failures.append(f"missing required directory: {path}")


def get_nested(config: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    """
    Safely read nested config values.
    """
    current: Any = config

    for key in keys:
        if not isinstance(current, dict):
            return default

        if key not in current:
            return default

        current = current[key]

    return current


def require_config_section(
    config: Dict[str, Any],
    section_name: str,
    failures: List[str],
) -> None:
    """
    Require a top-level config section.
    """
    value = config.get(section_name)

    if not isinstance(value, dict):
        failures.append(f"missing or invalid config section: {section_name}")


def require_config_key(
    config: Dict[str, Any],
    path: List[str],
    failures: List[str],
) -> None:
    """
    Require a nested config key to exist.
    """
    value = get_nested(config, path, default=None)

    if value is None:
        failures.append(f"missing config key: {'.'.join(path)}")


def validate_eval_cases(
    eval_set_path: Path,
    failures: List[str],
    warnings: List[str],
) -> None:
    """
    Validate retrieval/answer eval set schema.
    """
    if not eval_set_path.exists():
        failures.append(f"eval set not found: {eval_set_path}")
        return

    suffix = eval_set_path.suffix.lower()

    if suffix == ".jsonl":
        cases = read_jsonl(eval_set_path)
    elif suffix == ".json":
        payload = read_json(eval_set_path)

        if isinstance(payload, list):
            cases = payload
        elif isinstance(payload, dict) and isinstance(payload.get("cases"), list):
            cases = payload["cases"]
        else:
            failures.append(
                f"unsupported eval set JSON format: {eval_set_path}. "
                "Expected a list or object with key 'cases'."
            )
            return
    else:
        failures.append(f"unsupported eval set suffix: {eval_set_path.suffix}")
        return

    if not cases:
        failures.append(f"eval set is empty: {eval_set_path}")
        return

    seen_ids = set()

    for idx, case in enumerate(cases, start=1):
        if not isinstance(case, dict):
            failures.append(f"case #{idx} is not a JSON object")
            continue

        case_id = case.get("id")
        query = case.get("query")

        if not isinstance(case_id, str) or not case_id.strip():
            failures.append(f"case #{idx} missing non-empty id")

        if isinstance(case_id, str):
            if case_id in seen_ids:
                failures.append(f"duplicate case id: {case_id}")

            seen_ids.add(case_id)

        if not isinstance(query, str) or not query.strip():
            failures.append(f"case #{idx} missing non-empty query")

        expected_any = case.get("expected_labels_any", case.get("expected_categories_any", []))
        expected_top_n = case.get("expected_categories_top_n", {})

        if expected_any and not isinstance(expected_any, list):
            failures.append(f"case #{idx} expected labels/categories must be a list")

        if expected_top_n and not isinstance(expected_top_n, dict):
            failures.append(f"case #{idx} expected_categories_top_n must be a dict")

    if len(cases) < 3:
        warnings.append(
            f"eval set has only {len(cases)} cases; this is okay for smoke CI but weak for regression."
        )


def validate_config(
    config_path: Path,
    failures: List[str],
    warnings: List[str],
) -> None:
    """
    Validate rag_config.yaml structure.
    """
    if not config_path.exists():
        failures.append(f"config not found: {config_path}")
        return

    config = load_yaml(config_path)

    for section in [
        "project",
        "paths",
        "embedding",
        "retrieval",
        "generation",
        "outputs",
        "vector_store",
    ]:
        require_config_section(config, section, failures)

    required_keys = [
        ["paths", "chunk_index_path"],
        ["paths", "embeddings_path"],
        ["paths", "embedding_config_path"],
        ["paths", "latest_retrieval_path"],
        ["paths", "latest_answer_path"],
        ["embedding", "model_name"],
        ["retrieval", "dense_backend"],
        ["retrieval", "mode"],
        ["generation", "model_name"],
        ["vector_store", "backend"],
        ["vector_store", "milvus", "uri"],
        ["vector_store", "milvus", "collection_name"],
    ]

    for key_path in required_keys:
        require_config_key(config, key_path, failures)

    dense_backend = get_nested(config, ["retrieval", "dense_backend"])
    vector_backend = get_nested(config, ["vector_store", "backend"])

    if dense_backend not in {"milvus", "local_numpy"}:
        failures.append(
            f"retrieval.dense_backend must be milvus or local_numpy, got: {dense_backend}"
        )

    if vector_backend not in {"milvus", "local_numpy"}:
        warnings.append(
            f"vector_store.backend is unusual: {vector_backend}. Expected milvus for current project."
        )

    milvus_uri = get_nested(config, ["vector_store", "milvus", "uri"])

    if isinstance(milvus_uri, str) and "localhost" in milvus_uri:
        warnings.append(
            "Milvus URI uses localhost. On Windows, 127.0.0.1 is often more stable than localhost."
        )


def validate_project_files(project_root: Path, failures: List[str]) -> None:
    """
    Validate that key project files exist.
    """
    required_files = [
        "src/rag/pipeline.py",
        "src/rag/run_rag.py",
        "src/api/main.py",
        "src/observability/logging_utils.py",
        "src/evaluation/evaluate_retrieval.py",
        "src/evaluation/evaluate_answer.py",
        "src/retrieval/hybrid_search.py",
        "src/retrieval/rerank_search.py",
        "src/retrieval/milvus_search.py",
        "src/vector_store/build_milvus.py",
        "requirements.txt",
        "config/rag_config.yaml",
    ]

    for rel_path in required_files:
        check_file_exists(project_root / rel_path, failures)


# ============================================================
# CLI
# ============================================================

def parse_args() -> argparse.Namespace:
    """
    Parse CLI arguments.
    """
    parser = argparse.ArgumentParser(
        description="Lightweight CI smoke checks for the BHI Diagnostic RAG project."
    )

    parser.add_argument(
        "--project-root",
        type=str,
        default=".",
        help="Project root directory.",
    )

    parser.add_argument(
        "--config",
        type=str,
        default="config/rag_config.yaml",
        help="Path to rag_config.yaml.",
    )

    parser.add_argument(
        "--eval-set",
        type=str,
        default="data/eval/retrieval_eval_set.jsonl",
        help="Path to retrieval eval set.",
    )

    parser.add_argument(
        "--skip-eval-set",
        action="store_true",
        help="Skip eval set validation.",
    )

    return parser.parse_args()


def main() -> None:
    """
    Run lightweight CI checks.
    """
    args = parse_args()

    project_root = Path(args.project_root).resolve()
    config_path = project_root / args.config
    eval_set_path = project_root / args.eval_set

    failures: List[str] = []
    warnings: List[str] = []

    print("==========================================")
    print("BHI Diagnostic RAG CI Smoke Check")
    print("==========================================")
    print(f"Project root: {project_root}")
    print(f"Config path: {config_path}")
    print(f"Eval set path: {eval_set_path}")

    check_dir_exists(project_root / "src", failures)
    validate_project_files(project_root, failures)
    validate_config(config_path, failures, warnings)

    if not args.skip_eval_set:
        validate_eval_cases(eval_set_path, failures, warnings)

    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"- {warning}")

    if failures:
        print("\nFailures:")
        for failure in failures:
            print(f"- {failure}")

        print("\nCI smoke check FAILED.")
        sys.exit(1)

    print("\nCI smoke check PASSED.")


if __name__ == "__main__":
    main()
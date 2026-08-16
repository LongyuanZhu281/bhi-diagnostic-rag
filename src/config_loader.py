from copy import deepcopy
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "rag_config.yaml"


DEFAULT_RAG_CONFIG: dict[str, Any] = {
    "project": {
        "output_dir": "data/rag_outputs",
        "runs_dir": "data/rag_outputs/runs",
    },
    "paths": {
        "bhi_dir": "data/bhi",
        "processed_dir": "data/processed",
        "index_dir": "data/index",
        "parsed_documents_path": "data/processed/parsed_documents.jsonl",
        "chunks_path": "data/processed/chunks.jsonl",
        "embeddings_path": "data/index/chunk_embeddings.npy",
        "chunk_index_path": "data/index/chunk_index.jsonl",
        "embedding_config_path": "data/index/embedding_config.json",
        "latest_prompt_path": "data/rag_outputs/latest_prompt.md",
        "latest_retrieval_path": "data/rag_outputs/latest_retrieval.json",
        "latest_answer_path": "data/rag_outputs/latest_answer.md",
        "latest_generation_log_path": "data/rag_outputs/latest_generation.json",
    },
    "embedding": {
        "backend": "local_hf",
        "model_name": "intfloat/multilingual-e5-small",
        "batch_size": 32,
        "normalize": True,
    },
    "reranker": {
        "backend": "local_hf",
        "model_name": "BAAI/bge-reranker-base",
        "batch_size": 8,
        "max_length": 512,
    },
    "retrieval": {
        "default_top_k_single": 8,
        "default_top_k_comparison": 12,
        "default_top_k_general": 6,
        "default_top_k_vector": 5,
        "default_show_chars": 900,
        "force_bhi_card": True,
    },
    "generation": {
        "backend": "local_hf",
        "model_name": "Qwen/Qwen2.5-1.5B-Instruct",
        "temperature": 0.0,
        "top_p": 0.8,
        "response_format": "json_object",
        "send_enable_thinking": False,
        "max_input_tokens": 12000,
        "default_max_new_tokens": 900,
        "comparison_max_new_tokens": 1200,
        "multi_metric_max_new_tokens": 1100,
        "single_metric_max_new_tokens": 900,
        "torch_dtype_cuda": "float16",
        "torch_dtype_cpu": "float32",
    },
    "chunking": {
        "max_chars": 1600,
        "overlap_chars": 250,
        "min_chars": 80,
    },
    "outputs": {
        "save_latest": True,
        "save_history": True,
    },
}


def get_config_path(config_path: str | Path | None = None) -> Path:
    """
    Return the absolute RAG config path.
    """
    if config_path is None:
        return DEFAULT_CONFIG_PATH

    path = Path(config_path)

    if path.is_absolute():
        return path

    return (PROJECT_ROOT / path).resolve()


def resolve_project_path(path_value: str | Path) -> Path:
    """
    Resolve a project-relative path from PROJECT_ROOT.
    """
    path = Path(path_value)

    if path.is_absolute():
        return path

    return (PROJECT_ROOT / path).resolve()


def format_project_path(path_value: str | Path) -> str:
    """
    Format a path relative to PROJECT_ROOT when possible.
    """
    path = resolve_project_path(path_value)

    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """
    Merge nested dictionaries without dropping default keys.
    """
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_merge(base[key], value)
        else:
            base[key] = value

    return base


def _load_yaml(path: Path) -> dict[str, Any]:
    """
    Load one YAML file.
    """
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load rag_config.yaml. "
            "Install dependencies with: pip install -r requirements.txt"
        ) from exc

    with path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}

    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {path}")

    return loaded


def _resolve_config_paths(config: dict[str, Any]) -> dict[str, Any]:
    """
    Resolve path-like config values from PROJECT_ROOT.
    """
    resolved = deepcopy(config)

    project_config = resolved.get("project", {})

    for key in ["output_dir", "runs_dir"]:
        if key in project_config and project_config[key] is not None:
            project_config[key] = resolve_project_path(project_config[key])

    paths_config = resolved.get("paths", {})

    for key, value in list(paths_config.items()):
        if value is not None:
            paths_config[key] = resolve_project_path(value)

    return resolved


def load_rag_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """
    Load rag_config.yaml with safe defaults.
    """
    effective_path = get_config_path(config_path)
    config = deepcopy(DEFAULT_RAG_CONFIG)
    config_loaded = False

    if effective_path.exists():
        user_config = _load_yaml(effective_path)
        _deep_merge(config, user_config)
        config_loaded = True
    elif config_path is not None:
        raise FileNotFoundError(f"Config file not found: {effective_path}")

    config = _resolve_config_paths(config)
    config["_metadata"] = {
        "project_root": PROJECT_ROOT,
        "config_path": effective_path,
        "config_loaded": config_loaded,
    }

    return config

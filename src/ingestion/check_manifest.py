'''这个文件负责检查：

source_manifest.csv 是否规范
benchmark_name 是否能和 final_bhi_rankings.csv 对上
每个 benchmark 是否至少有一个官方核心来源
'''
from pathlib import Path
import hashlib
import re
import pandas as pd

# parent[2]网上找两级, 加载路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# 保证代码找到数据文件
MANIFEST_PATH = PROJECT_ROOT / "data" / "sources" / "source_manifest.csv"
BHI_RANKING_PATH = PROJECT_ROOT / "data" / "bhi" / "final_bhi_rankings.csv"
RAW_BENCHMARK_DIR = PROJECT_ROOT / "data" / "raw" / "benchmarks"

# 规定必须有的列
REQUIRED_COLUMNS = [
    "benchmark_name",
    "benchmark_slug",
    "aliases",
    "demo_group",
    "doc_type",
    "source_title",
    "source_url",
    "source_priority",
    "trust_level",
    "source_scope",
    "local_path",
    "download_status",
    "downloaded_at",
    "sha256",
    "parse_status",
    "notes",
]

# 规定数据类型
ALLOWED_DOC_TYPE = {
    "paper",
    "github_readme",
    "dataset_card",
    "website",
    "project_page",
    "blog",
    "technical_report",
    "model_report_snippet",
    "leaderboard",
    "changelog",
    "external_comment",
    "other",
}


# 固定字段取值, 后面代码不会遇到 p0、P0 、official 、官方 这种混乱情况。
ALLOWED_SOURCE_PRIORITY = {"P0", "P1", "P2"}
ALLOWED_TRUST_LEVEL = {"official", "semi_official", "external"}
ALLOWED_DOWNLOAD_STATUS = {"pending", "downloaded", "failed", "manual"}
ALLOWED_PARSE_STATUS = {"pending", "parsed", "failed"}
ALLOWED_DEMO_GROUP = {"frontier", "contrast", "saturated_legacy"}


# 把单元格内容统一变成去掉前后空格的字符串。函数主要用于避免空值和多余空格影响检查。
def normalize_text(value) -> str:
    """
    Convert a cell value to a stripped string.
    """
    if pd.isna(value):
        return ""

    return str(value).strip()


# 读取 data/sources/source_manifest.csv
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


# 读取 data/bhi/final_bhi_rankings.csv 里的 Benchmark 列。
# 保证 manifest 里的 benchmark 名称和 BHI 结果表能 join 上。
def load_bhi_benchmark_names() -> set[str]:
    """
    Load valid benchmark names from final_bhi_rankings.csv.

    Returns:
        set[str]: A set of benchmark names from the BHI ranking file.
    """
    if not BHI_RANKING_PATH.exists():
        raise FileNotFoundError(f"BHI ranking file not found: {BHI_RANKING_PATH}")

    df = pd.read_csv(BHI_RANKING_PATH, dtype=str, encoding="utf-8-sig")

    if "Benchmark" not in df.columns:
        raise ValueError(
            "final_bhi_rankings.csv must contain a column named 'Benchmark'."
        )

    benchmark_names = set(df["Benchmark"].dropna().astype(str).str.strip())

    return benchmark_names


# 检查 manifest 有没有缺列，或者有没有多出来的不该出现的列。
def check_required_columns(df: pd.DataFrame) -> list[str]:
    """
    Check whether all required columns exist and no unexpected columns are present.

    Args:
        df: The manifest dataframe.

    Returns:
        list[str]: Error messages.
    """
    errors = []

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in df.columns]

    if missing_columns:
        errors.append(f"Missing required columns: {missing_columns}")

    extra_columns = [col for col in df.columns if col not in REQUIRED_COLUMNS]

    if extra_columns:
        errors.append(
            f"Unexpected columns found: {extra_columns}. "
            f"Please remove them from source_manifest.csv."
        )

    return errors


# 检查关键列是否有空值。比如 source_url、local_path、trust_level 不能空。
def check_empty_required_values(df: pd.DataFrame) -> list[str]:
    """
    Check whether key required fields contain empty values.

    Args:
        df: The manifest dataframe.

    Returns:
        list[str]: Error messages.
    """
    errors = []

    key_columns = [
        "benchmark_name",
        "benchmark_slug",
        "demo_group",
        "doc_type",
        "source_title",
        "source_url",
        "source_priority",
        "trust_level",
        "source_scope",
        "local_path",
        "download_status",
        "parse_status",
    ]

    for col in key_columns:
        empty_count = df[col].apply(normalize_text).eq("").sum()

        if empty_count > 0:
            errors.append(f"Column '{col}' contains {empty_count} empty values.")

    return errors



# 检查字段前后是否有多余空格。这个对 benchmark_name 很重要，因为 "GSM8K" 和 "GSM8K " 在 join 时可能对不上。
def check_no_leading_or_trailing_spaces(df: pd.DataFrame) -> list[str]:
    """
    Check whether key fields contain leading or trailing spaces.

    Args:
        df: The manifest dataframe.

    Returns:
        list[str]: Error messages.
    """
    errors = []

    columns_to_check = [
        "benchmark_name",
        "benchmark_slug",
        "demo_group",
        "doc_type",
        "source_priority",
        "trust_level",
        "download_status",
        "parse_status",
        "local_path",
    ]

    for col in columns_to_check:
        for row_idx, value in df[col].items():
            if pd.isna(value):
                continue

            raw_value = str(value)
            stripped_value = raw_value.strip()

            if raw_value != stripped_value:
                errors.append(
                    f"Row {row_idx}: column '{col}' has leading/trailing spaces: "
                    f"'{raw_value}'"
                )

    return errors


# 检查枚举字段是否合法。比如 source_priority 只能是 P0/P1/P2。
def check_allowed_values(df: pd.DataFrame) -> list[str]:
    """
    Check whether controlled fields only use allowed values.

    Args:
        df: The manifest dataframe.

    Returns:
        list[str]: Error messages.
    """
    errors = []

    checks = {
        "doc_type": ALLOWED_DOC_TYPE,
        "source_priority": ALLOWED_SOURCE_PRIORITY,
        "trust_level": ALLOWED_TRUST_LEVEL,
        "download_status": ALLOWED_DOWNLOAD_STATUS,
        "parse_status": ALLOWED_PARSE_STATUS,
        "demo_group": ALLOWED_DEMO_GROUP,
    }

    for col, allowed_values in checks.items():
        actual_values = set(df[col].dropna().astype(str).str.strip())
        invalid_values = actual_values - allowed_values

        if invalid_values:
            errors.append(
                f"Column '{col}' has invalid values: {sorted(invalid_values)}. "
                f"Allowed values: {sorted(allowed_values)}"
            )

    return errors

# 检查 manifest 中的 benchmark_name 是否存在于 final_bhi_rankings.csv 的 Benchmark 列里。
# 也就是benchmark 名称以 BHI 排名文件为准。
def check_benchmark_names_match_bhi_ranking(
    df: pd.DataFrame,
    valid_benchmark_names: set[str],
) -> list[str]:
    """
    Check whether benchmark_name values exist in final_bhi_rankings.csv.

    Args:
        df: The manifest dataframe.
        valid_benchmark_names: Valid benchmark names from the BHI ranking file.

    Returns:
        list[str]: Error messages.
    """
    errors = []

    manifest_names = set(df["benchmark_name"].dropna().astype(str).str.strip())
    invalid_names = sorted(manifest_names - valid_benchmark_names)

    if invalid_names:
        errors.append(
            "The following benchmark_name values are not found in "
            f"final_bhi_rankings.csv column 'Benchmark': {invalid_names}"
        )

    return errors


# 检查每个 source 的本地保存路径是否都在 data/raw/benchmarks/ 下面，保证 raw documents 目录结构统一。
def check_local_paths(df: pd.DataFrame) -> list[str]:
    """
    Check whether local_path values are under data/raw/benchmarks/.

    Args:
        df: The manifest dataframe.

    Returns:
        list[str]: Error messages.
    """
    errors = []

    for row_idx, local_path in df["local_path"].items():
        local_path = normalize_text(local_path)

        if not local_path:
            continue

        normalized_path_str = str(Path(local_path)).replace("\\", "/")

        if not normalized_path_str.startswith("data/raw/benchmarks/"):
            errors.append(
                f"Row {row_idx}: local_path should start with "
                f"'data/raw/benchmarks/', got: {local_path}"
            )

    return errors


# 检查每个 benchmark 至少有一个 P0 + official source。
# 注意这个不是给 benchmark 定好坏，而是保证每个 benchmark 至少有一个核心官方资料来源。
def check_benchmark_has_official_p0(df: pd.DataFrame) -> list[str]:
    """
    Check whether each benchmark has at least one P0 official source.

    Args:
        df: The manifest dataframe.

    Returns:
        list[str]: Error messages.
    """
    errors = []

    for benchmark_name, group in df.groupby("benchmark_name"):
        has_official_p0 = (
            (group["source_priority"].astype(str).str.strip() == "P0")
            & (group["trust_level"].astype(str).str.strip() == "official")
        ).any()

        if not has_official_p0:
            errors.append(
                f"Benchmark '{benchmark_name}' does not have any P0 official source."
            )

    return errors


def check_provenance_and_duplicates(df: pd.DataFrame) -> list[str]:
    """Validate checksums for downloaded files and reject exact duplicate records."""
    errors = []

    duplicate_mask = df.duplicated(
        subset=["benchmark_name", "source_url", "local_path"], keep=False
    )
    if duplicate_mask.any():
        duplicate_rows = list(df.index[duplicate_mask])
        errors.append(f"Exact duplicate source records found at rows: {duplicate_rows}")

    for row_idx, row in df.iterrows():
        if normalize_text(row["download_status"]) != "downloaded":
            continue

        checksum = normalize_text(row["sha256"])
        downloaded_at = normalize_text(row["downloaded_at"])
        if not re.fullmatch(r"[0-9a-f]{64}", checksum):
            errors.append(f"Row {row_idx}: downloaded source has invalid SHA-256")
        if not downloaded_at:
            errors.append(f"Row {row_idx}: downloaded source has no download timestamp")

        local_path = normalize_text(row["local_path"])
        file_path = PROJECT_ROOT / local_path
        if not file_path.exists() or file_path.stat().st_size == 0:
            errors.append(f"Row {row_idx}: downloaded source file is missing or empty: {local_path}")
            continue

        content = file_path.read_bytes()
        actual_checksum = hashlib.sha256(content).hexdigest()
        if checksum and actual_checksum != checksum:
            errors.append(f"Row {row_idx}: SHA-256 does not match local file: {local_path}")
        if file_path.suffix.lower() == ".pdf" and not content.startswith(b"%PDF-"):
            errors.append(f"Row {row_idx}: PDF signature is invalid: {local_path}")

    return errors


def main() -> None:
    """
    Run all source manifest validation checks.
    """
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Manifest path: {MANIFEST_PATH}")
    print(f"BHI ranking path: {BHI_RANKING_PATH}")

    df = load_manifest()
    valid_benchmark_names = load_bhi_benchmark_names()

    print(f"Loaded manifest rows: {len(df)}")
    print(f"Loaded manifest columns: {list(df.columns)}")
    print(f"Loaded BHI benchmark names: {len(valid_benchmark_names)}")

    errors = []

    errors.extend(check_required_columns(df))

    if not errors:
        errors.extend(check_empty_required_values(df))
        errors.extend(check_no_leading_or_trailing_spaces(df))
        errors.extend(check_allowed_values(df))
        errors.extend(
            check_benchmark_names_match_bhi_ranking(
                df=df,
                valid_benchmark_names=valid_benchmark_names,
            )
        )
        errors.extend(check_local_paths(df))
        errors.extend(check_benchmark_has_official_p0(df))
        errors.extend(check_provenance_and_duplicates(df))

    if errors:
        print("\nManifest validation failed.\n")
        for i, error in enumerate(errors, start=1):
            print(f"{i}. {error}")
        raise SystemExit(1)

    print("\nManifest validation passed.")


if __name__ == "__main__":
    main()

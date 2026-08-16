'''
这个文件负责：

读取 source_manifest.csv
根据 source_url 下载 paper / README
保存到 local_path
更新 download_status
'''
from pathlib import Path
import pandas as pd
import requests
import certifi

# 定位项目根目录和 source manifest 文件
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MANIFEST_PATH = PROJECT_ROOT / "data" / "sources" / "source_manifest.csv"


# 统一清理单元格内容，避免空值和多余空格影响下载逻辑。
def normalize_text(value) -> str:
    """
    Convert a cell value to a stripped string.
    """
    if pd.isna(value):
        return ""

    return str(value).strip()


# 读取 source_manifest.csv
def read_manifest() -> pd.DataFrame:
    """
    Load source_manifest.csv.

    Returns:
        pd.DataFrame: The source manifest table.
    """
    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found: {MANIFEST_PATH}")

    df = pd.read_csv(MANIFEST_PATH, dtype=str, encoding="utf-8-sig")

    return df


# 把更新后的 manifest 写回去。下载成功后，download_status 会从 pending 变成 downloaded；下载失败会变成 failed。
def save_manifest(df: pd.DataFrame) -> None:
    """
    Save the updated source manifest back to source_manifest.csv.

    Args:
        df: The updated manifest dataframe.
    """
    df.to_csv(MANIFEST_PATH, index=False, encoding="utf-8-sig")


# 把 arXiv 的摘要页链接转成 PDF 下载链接。比如：https://arxiv.org/abs/2110.14168
# 转成：https://arxiv.org/pdf/2110.14168.pdf
def build_arxiv_pdf_url(source_url: str) -> str:
    """
    Convert an arXiv abstract URL to an arXiv PDF URL.

    Args:
        source_url: The original source URL.

    Returns:
        str: The PDF download URL.
    """
    source_url = source_url.strip()

    if "/abs/" not in source_url:
        return source_url

    paper_id = source_url.split("/abs/")[-1].strip()
    paper_id = paper_id.split("?")[0]

    return f"https://arxiv.org/pdf/{paper_id}.pdf"


# 把 GitHub repo 链接转成 raw README 候选链接。
# 因为有的仓库默认分支是 main，有的是 master，README 后缀也可能不同，所以它会生成多个候选地址依次尝试。
def build_github_readme_candidates(source_url: str) -> list[str]:
    """
    Build candidate raw README URLs for a GitHub repository.

    Args:
        source_url: The GitHub repository URL.

    Returns:
        list[str]: Candidate raw README URLs.
    """
    source_url = source_url.strip().rstrip("/")

    if not source_url.startswith("https://github.com/"):
        return [source_url]

    parts = source_url.replace("https://github.com/", "").split("/")

    if len(parts) < 2:
        return [source_url]

    owner = parts[0]
    repo = parts[1]

    branches = ["main", "master"]
    filenames = ["README.md", "README.rst", "README.txt"]

    candidates = []

    for branch in branches:
        for filename in filenames:
            raw_url = (
                f"https://raw.githubusercontent.com/"
                f"{owner}/{repo}/{branch}/{filename}"
            )
            candidates.append(raw_url)

    return candidates


# 根据 source_url、doc_type、local_path 判断应该用什么下载链接。
# arXiv paper 走 PDF，GitHub README 走 raw README，其他 URL 原样尝试。
def get_download_candidates(source_url: str, doc_type: str, local_path: str) -> list[str]:
    """
    Build candidate download URLs based on source metadata.

    Args:
        source_url: The original source URL.
        doc_type: The document type.
        local_path: The target local path.

    Returns:
        list[str]: Candidate download URLs.
    """
    source_url = source_url.strip()
    doc_type = doc_type.strip()
    local_path = local_path.strip()

    if "arxiv.org/abs/" in source_url and local_path.endswith(".pdf"):
        return [build_arxiv_pdf_url(source_url)]

    if source_url.startswith("https://github.com/") and doc_type == "github_readme":
        return build_github_readme_candidates(source_url)

    return [source_url]


# 真正执行下载，把 URL 内容保存到本地文件
def download_url(url: str, output_path: Path) -> None:
    """
    Download a URL to a local file.

    Args:
        url: The download URL.
        output_path: The target local file path.
    """
    headers = {
        "User-Agent": (
            "Mozilla/5.0 "
            "(compatible; BHI-Diagnostic-RAG/0.1; +local-learning-project)"
        )
    }

    response = requests.get(
        url,
        headers=headers,
        timeout=30,
        verify=certifi.where(),
    )

    response.raise_for_status()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(response.content)


# 核心下载循环。它逐行读取 manifest，如果 download_status 是 pending 或 failed，就尝试下载；
# 如果已经是 downloaded 或 manual，就跳过。
def download_manifest_sources(df: pd.DataFrame) -> pd.DataFrame:
    """
    Download all pending sources listed in the manifest.

    Args:
        df: The source manifest dataframe.

    Returns:
        pd.DataFrame: The updated manifest dataframe.
    """
    for row_idx, row in df.iterrows():
        benchmark_name = normalize_text(row["benchmark_name"])
        doc_type = normalize_text(row["doc_type"])
        source_title = normalize_text(row["source_title"])
        source_url = normalize_text(row["source_url"])
        local_path = normalize_text(row["local_path"])
        download_status = normalize_text(row["download_status"])

        if download_status in {"downloaded", "manual"}:
            print(f"[SKIP] Row {row_idx}: already {download_status} - {source_title}")
            continue

        output_path = PROJECT_ROOT / local_path

        if output_path.exists() and output_path.stat().st_size > 0:
            print(f"[EXISTS] Row {row_idx}: {output_path}")
            df.loc[row_idx, "download_status"] = "downloaded"
            continue

        candidates = get_download_candidates(
            source_url=source_url,
            doc_type=doc_type,
            local_path=local_path,
        )

        print("\n" + "=" * 80)
        print(f"[DOWNLOAD] Row {row_idx}")
        print(f"Benchmark: {benchmark_name}")
        print(f"Title: {source_title}")
        print(f"Local path: {local_path}")

        success = False

        for candidate_url in candidates:
            try:
                print(f"Trying: {candidate_url}")
                download_url(candidate_url, output_path)
                print(f"[OK] Saved to: {output_path}")

                df.loc[row_idx, "download_status"] = "downloaded"
                success = True
                break

            except Exception as e:
                print(f"[FAILED] {candidate_url}")
                print(f"Reason: {e}")

        if not success:
            print(f"[FAILED ALL] Row {row_idx}: {source_title}")
            df.loc[row_idx, "download_status"] = "failed"

    return df


def main() -> None:
    """
    Run the source download pipeline.
    """
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Manifest path: {MANIFEST_PATH}")

    df = read_manifest()

    print(f"Loaded manifest rows: {len(df)}")

    updated_df = download_manifest_sources(df)

    save_manifest(updated_df)

    print("\nDownload process finished.")
    print(f"Updated manifest saved to: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
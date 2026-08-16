# BHI Diagnostic RAG Platform

An evidence-grounded RAG system for understanding, comparing, and selecting LLM benchmarks using structured Benchmark Health Index (BHI) metrics, original papers, and official documentation.

**[Live Demo](https://longyuanzhu281.github.io/bhi-diagnostic-rag/)** · **[GitHub Repository](https://github.com/LongyuanZhu281/bhi-diagnostic-rag)**

## Product preview

![BHI Diagnostic RAG Platform demo](docs/assets/demo.png)

## Demo modes

| Mode | Experience | Runtime requirements |
| --- | --- | --- |
| **Static GitHub Pages demo** | Four interactive, precomputed responses previously generated and validated by the full RAG pipeline. This is not live inference. | Static hosting only; no backend, Python process, or API key. |
| **Local live mode** | Arbitrary benchmark questions through the real retrieval, reranking, generation, and validation pipeline. | FastAPI, Milvus, local reranker, prepared corpus, and configured model providers. |

## Why this project

LLM benchmarks differ in difficulty, capability discrimination, saturation, design quality, relevance, and usefulness for a particular evaluation goal. Knowing a benchmark's name is not enough to determine whether it is still informative, why two similar benchmarks differ, or which evaluations suit a new model.

This platform turns a curated set of benchmark documentation and project-owned BHI metrics into a diagnostic question-answering interface. Every answer is built from identified evidence, rendered with citations, and checked for structural and grounding failures before it reaches the user.

## Architecture

```mermaid
flowchart TD
    A[User query] --> B[Query understanding and benchmark identity normalization]
    B --> C[Dense retrieval<br/>Qwen3 Embedding + Milvus]
    B --> D[BM25 sparse retrieval]
    C --> E[Hybrid fusion]
    D --> E
    E --> F[Project-aware retrieval rules]
    F --> G[Local BGE cross-encoder reranking]
    G --> H[Grounded prompt construction]
    H --> I[Qwen3.6-27B generation]
    I --> J[Structured validation]
    J --> K[Citation and grounding validation]
    K --> L[JSON repair or deterministic fallback when required]
    L --> M[Answer with cited sources]
```

The demo stack uses the Qwen3 Embedding API for dense vectors, Milvus for vector retrieval, BM25 for sparse retrieval, a local `BAAI/bge-reranker-base` cross-encoder, and `Qwen/Qwen3.6-27B` generation through SiliconFlow. FastAPI exposes the public backend; the product interface is dependency-free HTML, CSS, and JavaScript.

## Engineering highlights

- **Traceable corpus:** source manifest, stable source identities, URLs, checksums, and provenance metadata.
- **Hybrid retrieval:** dense Milvus search and BM25 sparse retrieval combined through reciprocal-rank fusion.
- **Project-aware guardrails:** benchmark identity, question intent, target coverage, BHI-card coverage, and source-type rules applied deterministically.
- **Cross-encoder reranking:** local BGE scoring with process-scoped model reuse and serialized inference.
- **Grounded generation:** structured JSON answers whose claims reference explicit evidence IDs.
- **Validation and recovery:** citation allow-listing, grounding checks, JSON repair, and deterministic fallback rather than silent ungrounded output.
- **Identity handling:** canonical benchmark names and alias normalization for single- and multi-benchmark questions.
- **Provider abstraction:** local and SiliconFlow backends with safe error diagnostics, retry metadata, token accounting, and secret redaction.
- **Production-shaped API:** Pydantic request boundaries, explicit CORS, safe errors, request IDs, timeouts, rate limiting, and concurrency controls.
- **Operational visibility:** stage-level latency profiling, provider latency separation, structured logs, and warm-process reuse of the reranker and BM25 index.
- **Automated verification:** zero-cost mocked regression tests and lightweight GitHub Actions CI checks.

## Evaluation

The project uses fixed retrieval and generation evaluation sets. Raw structured pass means the first model response passed without repair or fallback; final pass includes the configured validation and recovery path.

| Evaluation | Result | Additional validation |
| --- | ---: | --- |
| Demo retrieval | **23 / 23 passed** | Target and evidence-coverage expectations |
| Local generation baseline | **2 / 23 raw**, **22 / 23 final** | 100% citation validity and grounding validation |
| SiliconFlow Qwen3.6-27B | **23 / 23 raw**, **23 / 23 final** | 100% citation validity and grounding validation |
| Current zero-cost test suite | **132 / 132 passed** | Provider calls mocked or guarded |

See [the compact evaluation summary](docs/evaluation_summary.md) for the controlled generation comparison and metric definitions.

## Example questions

- Why is Humanity's Last Exam considered a strong benchmark?
- MMLU and MMLU-Pro sound very similar. Why would I choose one over the other?
- I want to evaluate a model's coding ability. Should I use HumanEval, SWE-Bench, or LiveCodeBench-V6?
- Which benchmarks look like they are becoming outdated or saturated?

The static demo supports these four examples. Local live mode supports arbitrary benchmark questions.

## Technology stack

| Layer | Technologies |
| --- | --- |
| Application | Python, FastAPI, Pydantic |
| Retrieval | Qwen3-Embedding-8B, SiliconFlow, Milvus, BM25, reciprocal-rank fusion |
| Reranking | PyTorch, Hugging Face Transformers, `BAAI/bge-reranker-base` |
| Generation | `Qwen/Qwen3.6-27B`, SiliconFlow, structured JSON output |
| Frontend | HTML, CSS, JavaScript |
| Infrastructure | Docker, GitHub Actions |
| Data and evaluation | CSV, JSON, JSONL, source manifests, mocked regression tests |

## Repository structure

```text
src/        RAG pipeline, providers, retrieval, validation, API, and observability
config/     Baseline and demo pipeline configuration
scripts/    Corpus preparation, embedding, smoke, and evaluation entry points
tests/      Zero-cost unit and integration regression tests
frontend/   Live/static browser interface and sanitized static demo responses
data/       Project-owned BHI data, eval sets, source identities, and provenance
docs/       Engineering notes and public evaluation summary
.github/    Lightweight CI workflow
```

## Local setup

### Prerequisites

- Python 3.11 or a compatible recent Python 3 release
- Docker for the included local Milvus helper
- PyTorch, Hugging Face Transformers, and Sentence Transformers for local model components
- A SiliconFlow API key for the configured Qwen3 embedding and Qwen3.6 generation providers

### 1. Create an environment and install dependencies

```bash
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install torch transformers sentence-transformers
```

Activate the environment with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on POSIX systems.

### 2. Configure local environment variables

Copy `.env.example` to `.env`, then replace the placeholder `SILICONFLOW_API_KEY`. Never put provider credentials in frontend files.

```powershell
# PowerShell
Copy-Item .env.example .env
```

```bash
# POSIX shell
cp .env.example .env
```

### 3. Start Milvus

The included Windows helper starts Milvus Standalone through Docker:

```powershell
.\standalone.bat start
```

The demo configuration expects Milvus at `http://127.0.0.1:19530`. On other platforms, start a compatible Milvus instance and update the non-secret URI in `config/rag_demo_config.yaml` if necessary.

### 4. Prepare the corpus and indexes

Downloaded source documents, parsed full text, chunks, embeddings, and Milvus state are deliberately not committed. Rebuilding the live demo therefore requires the preparation pipeline and network/model-provider access:

```bash
python scripts/prepare_demo_corpus.py --download
python -m src.ingestion.collect_arxiv_metadata
python -m src.ingestion.parse_documents
python -m src.chunking.build_chunks --config config/rag_demo_config.yaml
python scripts/build_demo_embeddings.py --config config/rag_demo_config.yaml --full-corpus
python -m src.vector_store.build_milvus --config config/rag_demo_config.yaml --reset
```

These steps download the fixed source roster and create local derived artifacts; they may incur provider usage where configured.

### 5. Start the live backend and frontend

```bash
python -m uvicorn src.api.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
python -m http.server 5173 --directory frontend
```

Open `http://127.0.0.1:5173`. The public endpoint accepts only `{"query": "..."}` and runs the fixed `config/rag_demo_config.yaml` pipeline. Configure `PUBLIC_CORS_ORIGINS` explicitly for any other browser origin.

The same live pipeline is available from the CLI:

```bash
python -m src.rag.run_rag --config config/rag_demo_config.yaml --query "Why is Humanity's Last Exam considered a strong benchmark?"
```

## Static demo configuration

`frontend/config.js` defaults to live mode:

```javascript
window.BHI_CONFIG = {
  mode: "live",
  apiBaseUrl: "http://127.0.0.1:8000"
};
```

For backend-free static hosting, deliberately set `mode` to `"static"`. The interface then loads the four validated public responses from `frontend/demo_responses/` using repository-relative paths. Arbitrary input receives an honest local-backend notice and never calls the live API.

## Data and reproducibility policy

The public repository intentionally does **not** redistribute downloaded benchmark PDFs, copied GitHub/Hugging Face/project-page content, parsed third-party full text, chunk indexes containing that text, embeddings, or Milvus runtime data.

Instead, it publishes source identities and URLs, provenance metadata, preparation scripts, project-owned BHI data, evaluation sets, and sanitized aggregate evaluation results. This boundary keeps the implementation reproducible while avoiding redistribution of third-party corpora and machine-local artifacts.

## Limitations

- The static GitHub Pages experience is limited to four precomputed examples; arbitrary questions require the local live backend.
- The current demo corpus covers a curated set of 20 benchmarks rather than every LLM evaluation.
- Live embedding and generation depend on external model APIs, availability, latency, and usage limits.
- The retrieval corpus prioritizes original papers and official project documentation over broad third-party commentary.

## License

No open-source license has been specified for this repository.

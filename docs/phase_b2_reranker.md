# Phase B2 reranker integration

Phase B2 changes only the reranker after the existing 40-candidate Milvus/BM25 hybrid stage. The demo default is `siliconflow` with `Qwen/Qwen3-Reranker-8B`; `--reranker-backend local_hf` selects the preserved `BAAI/bge-reranker-base` baseline.

SiliconFlow's documented `/rerank` request schema accepts `model`, `query`, `documents`, `top_n`, and `return_documents`, but does not expose a separate instruction field. Consequently, `instruction_strategy: query_prefix` prepends the configured task instruction to the transient query sent to the reranker. `instruction_strategy: none` sends the original query unchanged. Neither mode modifies candidate text or canonical corpus data.

The provider requests one score for every input candidate and requires a complete, unique set of zero-based original indexes. Scores must be finite and higher scores rank first. The original hybrid order is the deterministic tie-breaker. Existing project-aware score adjustments and post-rerank guardrails run afterward, unchanged, before final top-eight selection.

Remote inputs use configurable `head_tail` character truncation and expose a truncation count. The current demo's largest retrievable chunk is 1,599 characters, below the configured 12,000-character ceiling, so no current chunk requires truncation.

Live checks are deliberately opt-in. The model-list check performs no inference. The tiny smoke test requires `--confirm-paid-call`; normal retrieval and the 23-case evaluation also invoke paid embedding/rerank APIs.

# Phase B3 generation integration

Phase B3 keeps Qwen3 embeddings, `bhi_chunks_qwen3_demo`, BM25/hybrid retrieval, and the local BGE reranker fixed. The demo generation candidate is SiliconFlow `Qwen/Qwen3.6-27B`; `--generation-backend local_hf` selects the preserved `Qwen/Qwen2.5-1.5B-Instruct` baseline.

Both providers receive the same existing structured grounded-answer prompt and feed their content into the same JSON parser, evidence-ID checks, quality validation, repair, deterministic fallback, markdown renderer, and citation validator. Provider errors never trigger a backend fallback.

The API request is non-streaming, uses JSON mode, temperature `0.0`, top-p `0.8`, and the existing question-dependent token ceilings. Thinking is not sent by default: current SiliconFlow Chat Completions documentation lists `Qwen/Qwen3.6-27B`, but does not list that model among those supporting `enable_thinking`. The adapter never consumes or logs `reasoning_content`.

Generation A/B should use `--frozen-retrieval-dir data/demo/rag_outputs/eval_runs`. Each artifact is checked for exact query, eight unique chunks, Qwen3 embedding provenance, 4096 dimensions, Milvus, local BGE reranking, demo paths, and a deterministic fingerprint. This mode bypasses embedding, Milvus, BM25, and reranking entirely.

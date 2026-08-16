from __future__ import annotations

import unittest
from unittest.mock import patch

from src.rag.pipeline import (
    MAJOR_PIPELINE_TIMING_FIELDS,
    normalize_pipeline_stage_timings,
    run_rag_pipeline,
)
from src.retrieval.hybrid_search import BM25Index, ChunkRecord, SearchHit, hybrid_retrieve


class LatencyProfilingTests(unittest.TestCase):
    def test_major_stage_timings_are_present_and_non_negative(self):
        timings = normalize_pipeline_stage_timings(
            {"query_embedding_ms": -1.0, "dense_retrieval_ms": 2.25},
            {"generation_ms": 8.5},
            total_pipeline_ms=12.0,
        )

        self.assertTrue(set(MAJOR_PIPELINE_TIMING_FIELDS).issubset(timings))
        self.assertTrue(all(value >= 0.0 for value in timings.values()))
        self.assertEqual(timings["query_embedding_ms"], 0.0)
        self.assertEqual(timings["total_pipeline_ms"], 12.0)

    def test_hybrid_stage_boundaries_preserve_retrieval_result(self):
        chunks = [
            ChunkRecord(
                index=0,
                text="alpha benchmark evidence",
                metadata={"benchmark_name": "Example", "doc_type": "paper"},
                raw={},
            )
        ]
        bm25 = BM25Index([chunks[0].text])
        dense_hits = [SearchHit(index=0, score=0.9, dense_rank=1)]

        with patch(
            "src.retrieval.hybrid_search.milvus_dense_search_hits",
            return_value=dense_hits,
        ), patch(
            "src.retrieval.hybrid_search.get_last_dense_stage_timings",
            return_value={"query_embedding_ms": 1.0, "dense_retrieval_ms": 2.0},
        ):
            profile, results = hybrid_retrieve(
                query="alpha",
                chunks=chunks,
                chunk_embeddings=None,
                bm25_index=bm25,
                model_name="unused",
                tokenizer=None,
                model=None,
                device="cpu",
                top_k=1,
                dense_candidates=1,
                bm25_candidates=1,
                rrf_k=60,
                mode="hybrid",
                enable_project_rules=False,
                config={},
                dense_backend="milvus",
            )

        self.assertEqual([item["text"] for item in results], ["alpha benchmark evidence"])
        for field_name in (
            "query_embedding_ms",
            "dense_retrieval_ms",
            "sparse_bm25_ms",
            "hybrid_fusion_ms",
            "first_stage_retrieval_ms",
        ):
            self.assertGreaterEqual(profile.stage_timings[field_name], 0.0)

    def test_pipeline_aggregates_timings_without_calling_providers(self):
        retrieval_package = {
            "query": "profile me",
            "results": [],
            "stage_timings": {
                "query_embedding_ms": 1.0,
                "dense_retrieval_ms": 2.0,
                "sparse_bm25_ms": 3.0,
                "hybrid_fusion_ms": 4.0,
                "reranker_ms": 5.0,
            },
        }
        generation_log = {
            "metadata": {"model_name": "mock-model"},
            "stage_timings": {
                "generation_ms": 6.0,
                "generation_provider_http_ms": 4.5,
                "validation_and_postprocess_ms": 1.5,
            },
        }

        with patch(
            "src.rag.pipeline.load_rag_config",
            return_value={"outputs": {"save_latest": False, "save_history": False}},
        ), patch(
            "src.rag.pipeline.run_retrieval_stage", return_value=retrieval_package
        ) as retrieval, patch(
            "src.rag.pipeline.run_generation_stage",
            return_value=("unchanged answer", "unchanged markdown", generation_log),
        ) as generation, patch(
            "src.rag.pipeline.resolve_generation_provider"
        ) as provider:
            result = run_rag_pipeline(
                query="profile me",
                config_path=None,
                save_latest=False,
                save_history=False,
            )

        retrieval.assert_called_once()
        generation.assert_called_once()
        provider.assert_not_called()
        self.assertEqual(result.answer, "unchanged answer")
        self.assertEqual(result.retrieval_package["results"], [])
        timings = result.generation_log["stage_timings"]
        self.assertTrue(set(MAJOR_PIPELINE_TIMING_FIELDS).issubset(timings))
        self.assertGreaterEqual(timings["total_pipeline_ms"], 0.0)
        self.assertEqual(result.generation_log["metadata"]["stage_timings"], timings)


if __name__ == "__main__":
    unittest.main()

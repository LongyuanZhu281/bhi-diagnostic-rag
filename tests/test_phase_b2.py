from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import torch

from scripts.build_demo_embeddings import close_memmap
from src.config_loader import load_rag_config
from src.providers.errors import ProviderResponseError
from src.providers.reranker_provider import (
    LocalHFRerankerProvider,
    RerankScore,
    SiliconFlowRerankerProvider,
    reset_local_reranker_cache,
    resolve_reranker_provider,
    truncate_document,
)
from src.providers.siliconflow_client import ClientStats
from src.retrieval.rerank_search import rerank_candidate_results_with_provider


class FakeRerankClient:
    def __init__(self, payload):
        self.payload = payload
        self.stats = ClientStats()
        self.call = None

    def create_rerank(self, model, query, documents, top_n, *, return_documents=False):
        self.call = {
            "model": model, "query": query, "documents": documents,
            "top_n": top_n, "return_documents": return_documents,
        }
        self.stats.request_count += 1
        return self.payload


class FakeProvider:
    backend_name = "fake"
    model_name = "fake-reranker"

    def __init__(self, scores):
        self.scores = scores

    def rerank(self, query, documents):
        return self.scores

    def observability(self):
        return {"reranker_backend": self.backend_name, "reranker_candidate_count": len(self.scores)}


class SiliconFlowRerankerTests(unittest.TestCase):
    def test_response_is_mapped_by_original_index(self):
        client = FakeRerankClient({"results": [
            {"index": 1, "relevance_score": 0.2},
            {"index": 0, "relevance_score": 0.9},
        ], "tokens": {"input_tokens": 10, "output_tokens": 0}})
        provider = SiliconFlowRerankerProvider(client, max_document_chars=100)
        scores = provider.rerank("q", ["first", "second"])
        self.assertEqual([(row.original_index, row.score) for row in scores], [(1, 0.2), (0, 0.9)])
        self.assertEqual(client.call["top_n"], 2)
        self.assertFalse(client.call["return_documents"])

    def test_top_n_is_forwarded_and_subset_indexes_remain_valid(self):
        client = FakeRerankClient({"results": [{"index": 1, "relevance_score": 0.8}]})
        provider = SiliconFlowRerankerProvider(client)
        scores = provider.rerank("q", ["a", "b"], top_n=1)
        self.assertEqual(client.call["top_n"], 1)
        self.assertEqual([(item.original_index, item.score) for item in scores], [(1, 0.8)])
        self.assertEqual(provider.observability()["reranker_returned_count"], 1)

    def test_missing_duplicate_and_out_of_range_indexes_fail(self):
        bad_results = [
            [{"index": 0, "relevance_score": 1.0}],
            [{"index": 0, "relevance_score": 1.0}, {"index": 0, "relevance_score": 0.5}],
            [{"index": 0, "relevance_score": 1.0}, {"index": 3, "relevance_score": 0.5}],
        ]
        for results in bad_results:
            provider = SiliconFlowRerankerProvider(FakeRerankClient({"results": results}))
            with self.subTest(results=results), self.assertRaises(ProviderResponseError):
                provider.rerank("q", ["a", "b"])

    def test_invalid_scores_and_missing_fields_fail(self):
        bad_rows = [
            {"index": 0},
            {"index": 0, "relevance_score": float("nan")},
            {"index": 0, "relevance_score": float("inf")},
            {"relevance_score": 0.5},
        ]
        for row in bad_rows:
            provider = SiliconFlowRerankerProvider(FakeRerankClient({"results": [row]}))
            with self.subTest(row=row), self.assertRaises(ProviderResponseError):
                provider.rerank("q", ["a"])

    def test_truncation_and_query_prefix_are_explicit(self):
        client = FakeRerankClient({"results": [{"index": 0, "relevance_score": 1.0}]})
        provider = SiliconFlowRerankerProvider(
            client, max_document_chars=50, truncation_policy="head_tail",
            instruction_strategy="query_prefix", instruction="Rank BHI evidence.",
        )
        provider.rerank("health?", ["a" * 100])
        self.assertEqual(len(client.call["documents"][0]), 50)
        self.assertTrue(client.call["query"].startswith("Rank BHI evidence."))
        self.assertEqual(provider.observability()["reranker_truncated_document_count"], 1)

    def test_instruction_none_does_not_rewrite_query(self):
        client = FakeRerankClient({"results": [{"index": 0, "relevance_score": 1.0}]})
        provider = SiliconFlowRerankerProvider(client, instruction_strategy="none")
        provider.rerank("original query", ["passage"])
        self.assertEqual(client.call["query"], "original query")

    def test_head_tail_preserves_both_ends(self):
        value, truncated = truncate_document("HEAD" + "x" * 100 + "TAIL", 40, "head_tail")
        self.assertTrue(truncated)
        self.assertTrue(value.startswith("HEAD"))
        self.assertTrue(value.endswith("TAIL"))
        self.assertEqual(len(value), 40)

    def test_demo_config_selects_remote_and_local_override_is_preserved(self):
        reset_local_reranker_cache()
        config = load_rag_config("config/rag_demo_config.yaml")
        baseline = load_rag_config("config/rag_config.yaml")
        self.assertEqual(baseline["reranker"]["backend"], "local_hf")
        self.assertEqual(config["reranker"]["backend"], "local_hf")
        fake_client = FakeRerankClient({"results": []})
        remote = resolve_reranker_provider(config, explicit_backend="siliconflow", client=fake_client)
        self.assertEqual(remote.backend_name, "siliconflow")
        with patch("src.providers.reranker_provider.LocalHFRerankerProvider") as local:
            local.return_value = MagicMock(backend_name="local_hf")
            selected = resolve_reranker_provider(config, explicit_backend="local_hf")
            self.assertEqual(selected.backend_name, "local_hf")
            self.assertEqual(local.call_args.kwargs["model_name"], "BAAI/bge-reranker-base")
        reset_local_reranker_cache()


class RerankIntegrationTests(unittest.TestCase):
    def candidates(self):
        return [
            {"chunk_id": "c0", "text": "zero", "score": 0.5, "metadata": {"chunk_id": "c0"}},
            {"chunk_id": "c1", "text": "one", "score": 0.5, "metadata": {"chunk_id": "c1"}},
        ]

    def test_strict_mapping_and_deterministic_ties(self):
        candidates = self.candidates()
        original = [dict(item) for item in candidates]
        provider = FakeProvider([RerankScore(1, 0.7), RerankScore(0, 0.7)])
        results, obs = rerank_candidate_results_with_provider(
            "neutral", [], candidates, provider, top_k=2, disable_project_guardrails=True
        )
        self.assertEqual([item["chunk_id"] for item in results], ["c0", "c1"])
        self.assertEqual([item["reranker_original_index"] for item in results], [0, 1])
        self.assertEqual(candidates, original)
        self.assertEqual(obs["reranker_candidate_count"], 2)

    def test_missing_score_is_rejected_before_rules(self):
        with self.assertRaises(ValueError):
            rerank_candidate_results_with_provider(
                "q", [], self.candidates(), FakeProvider([RerankScore(0, 1.0)]),
                top_k=2, disable_project_guardrails=True,
            )

    def test_local_provider_keeps_cross_encoder_score_semantics(self):
        class Tokenizer:
            def __call__(self, queries, documents, **kwargs):
                return {"input_ids": torch.zeros((len(documents), 2), dtype=torch.long)}

        class Model:
            name_or_path = "BAAI/bge-reranker-base"

            def __call__(self, **kwargs):
                return type("Output", (), {"logits": torch.tensor([[0.1], [0.9]])})()

        provider = LocalHFRerankerProvider(
            tokenizer=Tokenizer(), model=Model(), device="cpu", batch_size=8
        )
        scores = provider.rerank("q", ["a", "b"])
        score_by_index = {item.original_index: round(item.score, 1) for item in scores}
        self.assertEqual(score_by_index, {0: 0.1, 1: 0.9})

    @staticmethod
    def evidence(chunk_id, benchmark, doc_type, category):
        return {
            "chunk_id": chunk_id,
            "text": f"{benchmark} {doc_type} {category}",
            "score": 0.5,
            "metadata": {
                "chunk_id": chunk_id,
                "benchmark_name": benchmark,
                "doc_type": doc_type,
                "content_category": category,
                "chunk_type": "benchmark_card" if category == "bhi_metrics" else "text",
            },
        }

    def test_single_target_bhi_ranking_prioritizes_target_and_source_coverage(self):
        candidates = [
            self.evidence("simple-card", "SimpleQA", "bhi_structured_card", "bhi_metrics"),
            self.evidence("simple-paper", "SimpleQA", "paper", "results"),
            self.evidence("simple-readme", "SimpleQA", "github_readme", "core_design"),
            self.evidence("long-card", "LongBench-v2", "bhi_structured_card", "bhi_metrics"),
            self.evidence("ifeval-card", "IFEval", "bhi_structured_card", "bhi_metrics"),
        ]
        # Unrelated cards deliberately receive better raw reranker scores.
        scores = [-10.0, -5.0, -4.0, 6.0, 5.0]
        provider = FakeProvider([RerankScore(i, score) for i, score in enumerate(scores)])
        results, _ = rerank_candidate_results_with_provider(
            "What is SimpleQA and what is its BHI profile?",
            ["bhi_metrics", "identity"],
            candidates,
            provider,
            top_k=3,
            target_benchmarks=["SimpleQA"],
        )
        self.assertEqual([item["metadata"]["benchmark_name"] for item in results], [
            "SimpleQA", "SimpleQA", "SimpleQA",
        ])
        self.assertEqual(results[0]["chunk_id"], "simple-card")
        self.assertTrue(any(item["metadata"]["doc_type"] in {"paper", "github_readme"} for item in results))

    def test_comparison_prioritizes_both_targets_and_global_bhi_remains_open(self):
        candidates = [
            self.evidence("hle-card", "Humanity's Last Exam", "bhi_structured_card", "bhi_metrics"),
            self.evidence("simple-card", "SimpleQA", "bhi_structured_card", "bhi_metrics"),
            self.evidence("other-card", "IFEval", "bhi_structured_card", "bhi_metrics"),
        ]
        provider = FakeProvider([RerankScore(i, 0.0) for i in range(3)])
        compared, _ = rerank_candidate_results_with_provider(
            "Compare HLE and SimpleQA", ["bhi_metrics"], candidates, provider,
            top_k=2, target_benchmarks=["Humanity's Last Exam", "SimpleQA"],
        )
        self.assertEqual(
            {item["metadata"]["benchmark_name"] for item in compared},
            {"Humanity's Last Exam", "SimpleQA"},
        )
        global_results, _ = rerank_candidate_results_with_provider(
            "Which benchmarks have high BHI scores?", ["bhi_metrics"], candidates,
            provider, top_k=3, target_benchmarks=[],
        )
        self.assertEqual(len({item["metadata"]["benchmark_name"] for item in global_results}), 3)


class WindowsMemmapCleanupTests(unittest.TestCase):
    def test_memmap_handle_is_closed_before_unlink(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "partial.npy"
            matrix = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=(2, 2))
            handle = matrix._mmap
            close_memmap(matrix)
            self.assertTrue(handle.closed)
            path.unlink()
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from fastapi.testclient import TestClient

import src.api.main as api
from src.providers.reranker_provider import (
    LocalHFRerankerProvider,
    reset_local_reranker_cache,
    resolve_reranker_provider,
)
from src.retrieval.hybrid_search import (
    BM25Index,
    get_cached_bm25_index,
    reset_bm25_index_cache,
)


LOCAL_CONFIG = {
    "reranker": {
        "backend": "local_hf",
        "model_name": "test-reranker",
        "batch_size": 2,
        "max_length": 64,
    }
}


class ResourceLifecycleTests(unittest.TestCase):
    def setUp(self):
        reset_local_reranker_cache()
        reset_bm25_index_cache()

    def tearDown(self):
        reset_local_reranker_cache()
        reset_bm25_index_cache()

    def test_compatible_reranker_is_constructed_once(self):
        cached = MagicMock(backend_name="local_hf", model_name="test-reranker")
        with patch(
            "src.providers.reranker_provider.LocalHFRerankerProvider",
            return_value=cached,
        ) as constructor:
            first = resolve_reranker_provider(LOCAL_CONFIG, device="cpu")
            second = resolve_reranker_provider(LOCAL_CONFIG, device="cpu")

        self.assertIs(first, second)
        constructor.assert_called_once_with(
            model_name="test-reranker", device="cpu", batch_size=2, max_length=64
        )

    def test_simultaneous_initialization_does_not_duplicate_model(self):
        constructed = MagicMock(backend_name="local_hf", model_name="test-reranker")
        call_count = 0
        count_lock = threading.Lock()

        def construct(**_kwargs):
            nonlocal call_count
            with count_lock:
                call_count += 1
            time.sleep(0.02)
            return constructed

        with patch(
            "src.providers.reranker_provider.LocalHFRerankerProvider",
            side_effect=construct,
        ):
            with ThreadPoolExecutor(max_workers=4) as executor:
                providers = list(
                    executor.map(
                        lambda _: resolve_reranker_provider(LOCAL_CONFIG, device="cpu"),
                        range(4),
                    )
                )

        self.assertEqual(call_count, 1)
        self.assertTrue(all(provider is constructed for provider in providers))

    def test_repeated_and_concurrent_reranking_is_identical_and_serialized(self):
        class Tokenizer:
            def __call__(self, _queries, documents, **_kwargs):
                values = [[float(len(text))] for text in documents]
                return {"input_ids": torch.tensor(values)}

        class Model:
            def __init__(self):
                self.active = 0
                self.max_active = 0
                self.lock = threading.Lock()

            def __call__(self, input_ids):
                with self.lock:
                    self.active += 1
                    self.max_active = max(self.max_active, self.active)
                time.sleep(0.01)
                with self.lock:
                    self.active -= 1
                return SimpleNamespace(logits=input_ids)

        model = Model()
        provider = LocalHFRerankerProvider(
            model_name="fake",
            device="cpu",
            batch_size=3,
            max_length=64,
            tokenizer=Tokenizer(),
            model=model,
        )
        documents = ["a", "longer", "mid"]
        expected = provider.rerank("q", documents)
        repeated = provider.rerank("q", documents)
        with ThreadPoolExecutor(max_workers=2) as executor:
            concurrent = list(executor.map(lambda _: provider.rerank("q", documents), range(2)))

        self.assertEqual(repeated, expected)
        self.assertEqual(concurrent, [expected, expected])
        self.assertEqual(model.max_active, 1)

    def test_bm25_builds_once_and_warm_output_is_identical(self):
        documents = ["alpha beta", "beta gamma", "unrelated"]
        with patch(
            "src.retrieval.hybrid_search.BM25Index", wraps=BM25Index
        ) as constructor:
            cold, cold_hit, _cold_ms = get_cached_bm25_index(documents)
            warm, warm_hit, warm_ms = get_cached_bm25_index(documents)

        self.assertEqual(constructor.call_count, 1)
        self.assertIs(cold, warm)
        self.assertFalse(cold_hit)
        self.assertTrue(warm_hit)
        self.assertEqual(warm_ms, 0.0)
        self.assertEqual(cold.search("beta", 3), warm.search("beta", 3))

    def test_changed_corpus_identity_does_not_reuse_stale_bm25(self):
        first, _, _ = get_cached_bm25_index(["alpha", "beta"])
        changed, changed_hit, _ = get_cached_bm25_index(["alpha", "gamma"])

        self.assertIsNot(first, changed)
        self.assertFalse(changed_hit)
        self.assertEqual([hit.index for hit in changed.search("gamma", 2)], [1])

    def test_fastapi_lifespan_invokes_local_only_prewarm(self):
        with patch.object(api, "prewarm_demo_reranker") as prewarm:
            with TestClient(api.app):
                pass
        prewarm.assert_called_once_with()

    def test_prewarm_does_not_resolve_embedding_or_generation_providers(self):
        with patch.object(api, "load_rag_config", return_value=LOCAL_CONFIG), patch.object(
            api, "get_device", return_value="cpu"
        ), patch.object(api, "prewarm_local_reranker") as reranker, patch(
            "src.providers.embedding_provider.resolve_embedding_provider"
        ) as embedding, patch(
            "src.providers.generation_provider.resolve_generation_provider"
        ) as generation:
            api.prewarm_demo_reranker()

        reranker.assert_called_once_with(LOCAL_CONFIG, device="cpu")
        embedding.assert_not_called()
        generation.assert_not_called()


if __name__ == "__main__":
    unittest.main()

from __future__ import annotations

import os
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from src.config_loader import load_rag_config
from src.providers.embedding_provider import (
    SiliconFlowEmbeddingProvider,
    resolve_embedding_provider,
)
from src.providers.errors import (
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderRequestError,
    ProviderResponseError,
)
from src.providers.siliconflow_client import ClientStats, SiliconFlowClient
from src.retrieval.chunk_mapping import validate_canonical_embedding_coverage
from src.retrieval.hybrid_search import ChunkRecord, milvus_results_to_search_hits
from src.retrieval.milvus_search import validate_collection_dimension
from src.vector_store.build_milvus import validate_demo_isolation


ROOT = Path(__file__).resolve().parents[1]


class FakeResponse:
    def __init__(self, status: int, payload: object, headers: dict[str, str] | None = None):
        self.status_code = status
        self._payload = payload
        self.headers = headers or {}
        self.ok = 200 <= status < 300

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses: list[FakeResponse]):
        self.responses = list(responses)
        self.headers: dict[str, str] = {}
        self.calls = 0

    def request(self, **kwargs):
        self.calls += 1
        return self.responses.pop(0)


class FakeEmbeddingClient:
    def __init__(self, payloads: list[dict]):
        self.payloads = list(payloads)
        self.stats = ClientStats()

    def create_embeddings(self, model: str, texts: list[str], dimension: int):
        self.stats.request_count += 1
        return self.payloads.pop(0)


class SiliconFlowClientTests(unittest.TestCase):
    def test_missing_api_key(self):
        with patch.dict(os.environ, {}, clear=True), patch("src.providers.siliconflow_client.load_dotenv"):
            with self.assertRaises(ProviderConfigurationError):
                SiliconFlowClient(api_key=None, session=FakeSession([]))

    def test_invalid_key_is_typed_and_redacted(self):
        secret = "never-print-this-secret"
        session = FakeSession([FakeResponse(401, {"error": secret})])
        client = SiliconFlowClient(api_key=secret, session=session, max_retries=3)
        with self.assertRaises(ProviderAuthenticationError) as caught:
            client.list_models()
        self.assertNotIn(secret, str(caught.exception))
        self.assertEqual(session.calls, 1)

    def test_rate_limit_retries(self):
        session = FakeSession([FakeResponse(429, {}), FakeResponse(200, {"data": []})])
        client = SiliconFlowClient(api_key="x", session=session, max_retries=2, sleep=lambda _: None)
        self.assertEqual(client.list_models(), {"data": []})
        self.assertEqual(client.stats.retry_count, 1)
        self.assertEqual(session.calls, 2)

    def test_5xx_retries(self):
        session = FakeSession([FakeResponse(503, {}), FakeResponse(200, {"data": []})])
        client = SiliconFlowClient(api_key="x", session=session, max_retries=1, sleep=lambda _: None)
        client.list_models()
        self.assertEqual(client.stats.retry_count, 1)

    def test_permanent_400_does_not_retry(self):
        session = FakeSession([FakeResponse(400, {"error": "bad"})])
        client = SiliconFlowClient(api_key="x", session=session, max_retries=3, sleep=lambda _: None)
        with self.assertRaises(ProviderRequestError):
            client.list_models()
        self.assertEqual(session.calls, 1)


class EmbeddingProviderTests(unittest.TestCase):
    def provider(self, payloads, dimension=3, batch_size=10):
        return SiliconFlowEmbeddingProvider(
            FakeEmbeddingClient(payloads), model_name="test-model", dimension=dimension,
            batch_size=batch_size, normalize=False,
        )

    def test_success_and_batch_order_preservation(self):
        provider = self.provider([{"data": [
            {"index": 1, "embedding": [4, 5, 6]},
            {"index": 0, "embedding": [1, 2, 3]},
        ]}])
        matrix = provider.embed_documents(["first", "second"])
        np.testing.assert_array_equal(matrix, np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32))

    def test_row_count_mismatch(self):
        provider = self.provider([{"data": [{"index": 0, "embedding": [1, 2, 3]}]}])
        with self.assertRaises(ProviderResponseError):
            provider.embed_documents(["one", "two"])

    def test_wrong_dimension(self):
        provider = self.provider([{"data": [{"index": 0, "embedding": [1, 2]}]}])
        with self.assertRaises(ProviderResponseError):
            provider.embed_query("one")

    def test_nan_inf_rejected(self):
        for bad in [float("nan"), float("inf")]:
            provider = self.provider([{"data": [{"index": 0, "embedding": [1, 2, bad]}]}])
            with self.assertRaises(ProviderResponseError):
                provider.embed_query("one")

    def test_provider_resolution_local_vs_siliconflow(self):
        local_config = {"embedding": {"backend": "local_hf", "model_name": "local"}}
        with patch("src.providers.embedding_provider.LocalHFEmbeddingProvider") as local:
            local.return_value = MagicMock(backend_name="local_hf")
            self.assertEqual(resolve_embedding_provider(local_config).backend_name, "local_hf")
        sf_config = {"embedding": {"backend": "siliconflow", "model_name": "remote", "dimension": 3}}
        fake_client = FakeEmbeddingClient([])
        self.assertEqual(resolve_embedding_provider(sf_config, client=fake_client).backend_name, "siliconflow")


class ConfigAndIsolationTests(unittest.TestCase):
    def test_demo_config_resolution_and_separation(self):
        baseline = load_rag_config("config/rag_config.yaml")
        demo = load_rag_config("config/rag_demo_config.yaml")
        self.assertEqual(baseline["vector_store"]["milvus"]["collection_name"], "bhi_chunks")
        self.assertEqual(demo["vector_store"]["milvus"]["collection_name"], "bhi_chunks_qwen3_demo")
        self.assertEqual(demo["embedding"]["dimension"], 4096)
        self.assertNotEqual(baseline["paths"]["embeddings_path"], demo["paths"]["embeddings_path"])
        self.assertNotEqual(baseline["paths"]["chunk_index_path"], demo["paths"]["chunk_index_path"])

    def test_demo_builder_refuses_old_collection_and_paths(self):
        config = {"embedding": {"backend": "siliconflow", "dimension": 4096}}
        with self.assertRaises(ValueError):
            validate_demo_isolation(
                config, "bhi_chunks",
                ROOT / "data/demo/index/qwen3_chunk_index.jsonl",
                ROOT / "data/demo/index/qwen3_chunk_embeddings.npy", 4096,
            )
        with self.assertRaises(ValueError):
            validate_demo_isolation(
                config, "bhi_chunks_qwen3_demo",
                ROOT / "data/index/chunk_index.jsonl",
                ROOT / "data/index/chunk_embeddings.npy", 4096,
            )


class ChunkMappingTests(unittest.TestCase):
    def rows(self):
        return [{
            "chunk_id": "c1", "benchmark_name": "B1", "text": "hello world",
            "retrievable": True, "metadata": {"chunk_id": "c1", "benchmark_name": "B1"},
        }]

    def test_canonical_embedding_coverage(self):
        result = validate_canonical_embedding_coverage(self.rows(), self.rows())
        self.assertEqual(result["embedded_rows"], 1)
        with self.assertRaises(ValueError):
            validate_canonical_embedding_coverage(self.rows(), [])

    def test_strict_milvus_chunk_mapping(self):
        row = self.rows()[0]
        chunk = ChunkRecord(index=0, text=row["text"], metadata=row["metadata"], raw=row)
        result = {
            "id": "chunk_000000_abc", "chunk_id": "c1", "benchmark_name": "B1",
            "text": "hello\nworld", "score": 0.8, "metadata": {"chunk_id": "c1"},
        }
        hits = milvus_results_to_search_hits([result], [chunk])
        self.assertEqual(hits[0].index, 0)
        for mutation in [
            {"chunk_id": "missing", "metadata": {"chunk_id": "missing"}},
            {"chunk_id": "", "metadata": {}},
            {"benchmark_name": "WRONG"},
            {"text": "wrong text"},
        ]:
            bad = dict(result)
            bad.update(mutation)
            with self.assertRaises(ValueError):
                milvus_results_to_search_hits([bad], [chunk])

    def test_duplicate_canonical_chunk_id(self):
        row = self.rows()[0]
        chunks = [
            ChunkRecord(index=i, text=row["text"], metadata=row["metadata"], raw=row)
            for i in range(2)
        ]
        with self.assertRaises(ValueError):
            milvus_results_to_search_hits([], chunks)


class MilvusDimensionTests(unittest.TestCase):
    def test_incompatible_dimension_detection(self):
        client = MagicMock()
        client.describe_collection.return_value = {
            "fields": [{"name": "vector", "params": {"dim": 384}}]
        }
        with self.assertRaises(RuntimeError):
            validate_collection_dimension(client, "demo", "vector", 4096)


if __name__ == "__main__":
    unittest.main()

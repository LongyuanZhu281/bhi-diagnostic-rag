from __future__ import annotations

import threading
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import src.api.main as api
from src.rag.pipeline import RagPipelineResult


def fake_result(*, fallback: bool = False) -> RagPipelineResult:
    results = [
        {
            "evidence_id": "E1", "benchmark_name": "MMLU", "source_title": "MMLU paper",
            "source_url": "https://example.org/mmlu", "doc_type": "paper",
            "content_category": "core_design", "page_number": 4, "local_path": "secret/path",
            "score": 99.0, "text": "private evidence text",
        },
        {
            "evidence_id": "E2", "benchmark_name": "MMLU", "source_title": "BHI card",
            "source_url": "internal:bhi_metrics", "doc_type": "bhi_structured_card",
            "content_category": "bhi_metrics", "page_number": None, "local_path": "data/bhi",
            "reranker_score": 12.0, "text": "private metric text",
        },
        {
            "evidence_id": "E3", "benchmark_name": "C-Eval", "source_title": "Unused",
            "source_url": "https://example.org/unused", "doc_type": "paper",
            "content_category": "methodology", "page_number": 2,
        },
    ]
    generation_log = {
        "metadata": {
            "model_name": "Qwen/Qwen3.6-27B",
            "stage_timings": {"generation_ms": 10.0, "total_pipeline_ms": 20.0},
        },
        "stage_timings": {"generation_ms": 10.0, "total_pipeline_ms": 20.0},
        "fallback_used": fallback,
        "final_validation": {
            "passed": True,
            "unique_citations": ["E2", "E1"],
            "invalid_citations": [],
        },
        "structured_validation": {
            "passed": True,
            "errors": [],
            "quality_validation": {
                "used_evidence_ids": ["E2", "E1", "E2"],
            },
        },
    }
    return RagPipelineResult(
        query="Which benchmark?",
        retrieval_package={
            "results": results,
            "stage_timings": {"query_embedding_ms": 1.0},
            "bm25_cache_hit": True,
        },
        prompt="private prompt",
        answer="Grounded answer [E2][E1]",
        answer_markdown="private markdown",
        generation_log=generation_log,
        paths={"prompt_path": "secret/path"},
    )


class PublicApiTests(unittest.TestCase):
    def setUp(self):
        api._PUBLIC_RATE_LIMITER.clear()
        self.concurrency_patch = patch.object(
            api, "_PUBLIC_CONCURRENCY", threading.BoundedSemaphore(2)
        )
        self.concurrency_patch.start()
        self.log_patches = [
            patch.object(api, "log_pipeline_success"),
            patch.object(api, "log_pipeline_error"),
            patch.object(api, "log_api_request"),
        ]
        for item in self.log_patches:
            item.start()
        self.client = TestClient(api.app)

    def tearDown(self):
        for item in reversed(self.log_patches):
            item.stop()
        self.concurrency_patch.stop()

    def test_public_request_accepts_only_query_and_uses_fixed_safe_settings(self):
        with patch.object(api, "run_rag_pipeline", return_value=fake_result()) as pipeline:
            response = self.client.post("/public/rag/query", json={"query": "  Which benchmark?  "})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(pipeline.call_args.kwargs, {
            "query": "Which benchmark?",
            "config_path": "config/rag_demo_config.yaml",
            "save_latest": False,
            "save_history": False,
            "no_history": True,
            "retrieval_only": False,
        })

    def test_internal_control_fields_are_rejected(self):
        response = self.client.post(
            "/public/rag/query", json={"query": "q", "top_k": 50, "include_debug": True}
        )
        self.assertEqual(response.status_code, 422)

    def test_empty_and_overlong_queries_are_rejected(self):
        self.assertEqual(
            self.client.post("/public/rag/query", json={"query": "   "}).status_code, 422
        )
        self.assertEqual(
            self.client.post("/public/rag/query", json={"query": "x" * 501}).status_code, 422
        )

    def test_public_response_contains_only_cited_compact_sources(self):
        with patch.object(api, "run_rag_pipeline", return_value=fake_result()):
            response = self.client.post("/public/rag/query", json={"query": "Which benchmark?"})
        body = response.json()
        self.assertEqual([item["evidence_id"] for item in body["sources"]], ["E2", "E1"])
        self.assertIsNone(body["sources"][0]["source_url"])
        self.assertEqual(body["sources"][1]["source_url"], "https://example.org/mmlu")
        serialized = str(body)
        for forbidden in ("local_path", "score", "private evidence", "prompt", "debug", "candidate_k"):
            self.assertNotIn(forbidden, serialized)
        self.assertEqual(set(body), {"ok", "query", "answer", "sources", "meta"})
        self.assertEqual(set(body["meta"]), {"request_id", "model", "latency_ms", "status"})
        self.assertNotIn("stage_timings", response.text)
        self.assertNotIn("bm25_cache_hit", response.text)

    def test_safe_error_does_not_leak_exception(self):
        with patch.object(
            api, "run_rag_pipeline", side_effect=RuntimeError("C:\\secret\\config API_KEY=bad")
        ):
            response = self.client.post("/public/rag/query", json={"query": "q"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["message"], "The benchmark assistant is temporarily unavailable.")
        self.assertNotIn("secret", response.text)
        self.assertNotIn("RuntimeError", response.text)

    def test_public_timeout_is_safe(self):
        def slow_pipeline(**kwargs):
            time.sleep(0.05)
            return fake_result()

        with patch.object(api, "PUBLIC_TIMEOUT_SECONDS", 0.005), patch.object(
            api, "run_rag_pipeline", side_effect=slow_pipeline
        ):
            response = self.client.post("/public/rag/query", json={"query": "q"})
        self.assertEqual(response.status_code, 504)
        self.assertIn("timed out", response.json()["message"])
        time.sleep(0.06)

    def test_concurrency_guard_returns_safe_503(self):
        self.assertTrue(api._PUBLIC_CONCURRENCY.acquire(blocking=False))
        self.assertTrue(api._PUBLIC_CONCURRENCY.acquire(blocking=False))
        try:
            response = self.client.post("/public/rag/query", json={"query": "q"})
        finally:
            api._PUBLIC_CONCURRENCY.release()
            api._PUBLIC_CONCURRENCY.release()
        self.assertEqual(response.status_code, 503)
        self.assertIn("busy", response.json()["message"])

    def test_rate_limit_allows_five_then_returns_429(self):
        with patch.object(api, "run_rag_pipeline", return_value=fake_result()):
            statuses = [
                self.client.post("/public/rag/query", json={"query": "q"}).status_code
                for _ in range(6)
            ]
        self.assertEqual(statuses, [200, 200, 200, 200, 200, 429])

    def test_request_id_is_validated_and_matches_header(self):
        with patch.object(api, "run_rag_pipeline", return_value=fake_result()):
            accepted = self.client.post(
                "/public/rag/query", json={"query": "q"}, headers={"X-Request-ID": "demo-123"}
            )
            replaced = self.client.post(
                "/public/rag/query", json={"query": "q"}, headers={"X-Request-ID": "bad id/../"}
            )
        self.assertEqual(accepted.json()["meta"]["request_id"], "demo-123")
        self.assertEqual(accepted.headers["X-Request-ID"], "demo-123")
        generated = replaced.json()["meta"]["request_id"]
        self.assertRegex(generated, api.PUBLIC_REQUEST_ID_PATTERN)
        self.assertEqual(replaced.headers["X-Request-ID"], generated)

    def test_production_hides_internal_routes_and_docs(self):
        self.assertEqual(api.fastapi_docs_settings("production"), {
            "docs_url": None, "redoc_url": None, "openapi_url": None,
        })
        with patch.object(api, "APP_ENV", "production"):
            self.assertEqual(self.client.get("/observability/logs").status_code, 404)
            self.assertEqual(self.client.post("/rag/query", json={"query": "q"}).status_code, 404)
            self.assertEqual(self.client.get("/docs").status_code, 404)
            self.assertEqual(self.client.get("/health").status_code, 200)

    def test_development_preserves_internal_routes_and_docs(self):
        with patch.object(api, "APP_ENV", "development"):
            self.assertEqual(self.client.get("/observability/logs").status_code, 200)
            self.assertEqual(self.client.get("/docs").status_code, 200)

    def test_cors_is_explicit_and_production_never_accepts_wildcard(self):
        self.assertEqual(
            api.parse_cors_origins("https://demo.example, http://localhost:5173", "production"),
            ["https://demo.example", "http://localhost:5173"],
        )
        self.assertEqual(api.parse_cors_origins("*", "production"), [])
        response = self.client.options(
            "/public/rag/query",
            headers={
                "Origin": "http://localhost:5173",
                "Access-Control-Request-Method": "POST",
            },
        )
        self.assertEqual(response.headers.get("access-control-allow-origin"), "http://localhost:5173")

    def test_fallback_is_exposed_only_as_safe_status(self):
        with patch.object(api, "run_rag_pipeline", return_value=fake_result(fallback=True)):
            response = self.client.post("/public/rag/query", json={"query": "q"})
        self.assertEqual(response.json()["meta"]["status"], "fallback")
        self.assertNotIn("fallback_used", response.text)


if __name__ == "__main__":
    unittest.main()

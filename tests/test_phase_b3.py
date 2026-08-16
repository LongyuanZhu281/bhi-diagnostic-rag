from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

from src.config_loader import load_rag_config
from src.evaluation.evaluate_answer import (
    build_aggregate_diagnostics,
    evaluate_generation_log,
    evaluate_generation_log_directory,
    read_eval_cases,
)
from src.providers.errors import ProviderAuthenticationError, ProviderResponseError
from src.providers.generation_provider import (
    GenerationResponseError,
    GenerationResult,
    LocalHFGenerationProvider,
    SiliconFlowGenerationProvider,
    build_generation_request_config,
    resolve_generation_provider,
)
from src.providers.siliconflow_client import ClientStats, SiliconFlowClient
from src.rag.frozen_retrieval import load_frozen_retrieval
from src.rag.generate_answer import (
    build_deterministic_structured_answer,
    generate_grounded_answer,
    resolve_max_new_tokens,
    validate_structured_answer_record,
    validate_rendered_answer,
)
from src.rag.pipeline import run_rag_pipeline
from scripts.smoke_siliconflow_generation import SMOKE_MAX_TOKENS, build_smoke_request
from scripts.compare_generation_reports import build_comparison_report


ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "data/demo/rag_outputs/eval_runs/001_demo_hle_bhi.json"


class FakeGenerationClient:
    def __init__(self, payload):
        self.payload = payload
        self.stats = ClientStats()
        self.call = None

    def create_chat_completion(self, model, messages, generation_config):
        self.call = {"model": model, "messages": messages, "config": generation_config}
        self.stats.request_count += 1
        self.stats.latency_ms += 12.5
        return self.payload


class FakeResponse:
    def __init__(self, status, payload):
        self.status_code = status
        self._payload = payload
        self.headers = {}
        self.ok = 200 <= status < 300

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, responses):
        self.responses = list(responses)
        self.headers = {}
        self.calls = 0
        self.last_request = None

    def request(self, **kwargs):
        self.calls += 1
        self.last_request = kwargs
        return self.responses.pop(0)


class StaticProvider:
    backend_name = "fake"
    model_name = "fake-model"

    def __init__(self, content="{}", error=None):
        self.content = content
        self.error = error

    def generate(self, messages, generation_config):
        if self.error:
            raise self.error
        return GenerationResult(
            self.content, self.model_name, self.backend_name, "stop", 1.0,
            input_tokens=10, output_tokens=5, total_tokens=15, request_count=0,
        )


class GenerationProviderTests(unittest.TestCase):
    def response(self, **overrides):
        value = {
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14},
            "model": "Qwen/Qwen3.6-27B",
        }
        value.update(overrides)
        return value

    def test_successful_parse_usage_and_parameter_mapping(self):
        client = FakeGenerationClient(self.response())
        provider = SiliconFlowGenerationProvider(client, "Qwen/Qwen3.6-27B")
        result = provider.generate(
            [{"role": "user", "content": "return json"}],
            {"max_tokens": 100, "temperature": 0.0, "top_p": 0.8},
        )
        self.assertEqual(result.content, '{"ok": true}')
        self.assertEqual((result.input_tokens, result.output_tokens, result.total_tokens), (10, 4, 14))
        self.assertFalse(client.call["config"]["stream"])
        self.assertEqual(client.call["config"]["temperature"], 0.0)

    def test_missing_choices_and_invalid_finish_reason(self):
        payloads = [
            {},
            self.response(choices=[{"message": {"content": "x"}, "finish_reason": "mystery"}]),
        ]
        for payload in payloads:
            with self.subTest(payload=payload), self.assertRaises(ProviderResponseError):
                SiliconFlowGenerationProvider(FakeGenerationClient(payload), "m").generate(
                    [{"role": "user", "content": "q"}], {"max_tokens": 10}
                )

    def test_empty_content_with_reasoning_exposes_only_safe_lengths(self):
        secret_reasoning = "hidden-reasoning-secret"
        payload = self.response(
            choices=[{
                "message": {"content": None, "reasoning_content": secret_reasoning},
                "finish_reason": "length",
            }],
            usage={
                "prompt_tokens": 21,
                "completion_tokens": 40,
                "total_tokens": 61,
                "completion_tokens_details": {"reasoning_tokens": 40},
            },
        )
        provider = SiliconFlowGenerationProvider(FakeGenerationClient(payload), "Qwen/Qwen3.6-27B")
        with self.assertRaises(GenerationResponseError) as caught:
            provider.generate(
                [{"role": "user", "content": "q"}],
                {"max_tokens": 40, "response_format": {"type": "json_object"}},
            )
        diagnostics = caught.exception.diagnostics
        self.assertEqual(set(diagnostics), {
            "model", "thinking_mode_requested", "thinking_control_method",
            "finish_reason",
            "content_present", "content_length",
            "reasoning_content_present", "reasoning_content_length",
            "prompt_tokens", "completion_tokens", "total_tokens",
            "reasoning_tokens", "max_tokens_sent", "response_format_sent",
            "retry_count", "latency_ms",
        })
        self.assertEqual(diagnostics["model"], "Qwen/Qwen3.6-27B")
        self.assertIsNone(diagnostics["thinking_mode_requested"])
        self.assertIsNone(diagnostics["thinking_control_method"])
        self.assertFalse(diagnostics["content_present"])
        self.assertEqual(diagnostics["content_length"], 0)
        self.assertTrue(diagnostics["reasoning_content_present"])
        self.assertEqual(diagnostics["reasoning_content_length"], len(secret_reasoning))
        self.assertEqual(diagnostics["finish_reason"], "length")
        self.assertEqual(diagnostics["reasoning_tokens"], 40)
        self.assertEqual(diagnostics["prompt_tokens"], 21)
        self.assertEqual(diagnostics["completion_tokens"], 40)
        self.assertEqual(diagnostics["total_tokens"], 61)
        self.assertEqual(diagnostics["max_tokens_sent"], 40)
        self.assertEqual(diagnostics["response_format_sent"], {"type": "json_object"})
        self.assertEqual(diagnostics["retry_count"], 0)
        self.assertEqual(diagnostics["latency_ms"], 12.5)
        self.assertNotIn(secret_reasoning, str(caught.exception))
        self.assertNotIn("reasoning_content", json.dumps(diagnostics).replace("reasoning_content_present", "").replace("reasoning_content_length", ""))

    def test_empty_content_and_empty_reasoning_has_safe_diagnostic(self):
        payload = self.response(
            choices=[{
                "message": {"content": "", "reasoning_content": ""},
                "finish_reason": "stop",
            }]
        )
        with self.assertRaises(GenerationResponseError) as caught:
            SiliconFlowGenerationProvider(FakeGenerationClient(payload), "m").generate(
                [{"role": "user", "content": "q"}], {"max_tokens": 10}
            )
        self.assertFalse(caught.exception.diagnostics["reasoning_content_present"])
        self.assertEqual(caught.exception.diagnostics["reasoning_content_length"], 0)

    def test_finish_reason_length_is_preserved_for_nonempty_content(self):
        payload = self.response(
            choices=[{"message": {"content": "partial"}, "finish_reason": "length"}]
        )
        result = SiliconFlowGenerationProvider(FakeGenerationClient(payload), "m").generate(
            [{"role": "user", "content": "q"}], {"max_tokens": 10}
        )
        self.assertEqual(result.content, "partial")
        self.assertEqual(result.finish_reason, "length")

    def test_top_level_reasoning_token_usage_is_parsed_in_diagnostic(self):
        payload = self.response(
            choices=[{"message": {"content": None}, "finish_reason": "length"}],
            usage={"prompt_tokens": 2, "completion_tokens": 3, "total_tokens": 5, "reasoning_tokens": 3},
        )
        with self.assertRaises(GenerationResponseError) as caught:
            SiliconFlowGenerationProvider(FakeGenerationClient(payload), "m").generate(
                [{"role": "user", "content": "q"}], {"max_tokens": 3}
            )
        self.assertEqual(caught.exception.diagnostics["reasoning_tokens"], 3)

    def test_invalid_usage_is_rejected(self):
        payload = self.response(usage={"prompt_tokens": -1})
        with self.assertRaises(ProviderResponseError):
            SiliconFlowGenerationProvider(FakeGenerationClient(payload), "m").generate(
                [{"role": "user", "content": "q"}], {"max_tokens": 10}
            )

    def test_config_resolution_sends_native_thinking_only_to_siliconflow(self):
        config = load_rag_config("config/rag_demo_config.yaml")
        client = FakeGenerationClient(self.response())
        remote = resolve_generation_provider(config, client=client)
        self.assertEqual(remote.backend_name, "siliconflow")
        request = build_generation_request_config(
            config, max_tokens=123, generation_backend=remote.backend_name
        )
        self.assertEqual(request["max_tokens"], 123)
        self.assertIs(request["enable_thinking"], False)
        self.assertNotIn("chat_template_kwargs", request)
        with patch("src.providers.generation_provider.LocalHFGenerationProvider") as local:
            local.return_value = MagicMock(backend_name="local_hf")
            selected = resolve_generation_provider(config, explicit_backend="local_hf")
            self.assertEqual(selected.backend_name, "local_hf")
            self.assertEqual(local.call_args.kwargs["model_name"], "Qwen/Qwen2.5-1.5B-Instruct")
            local_request = build_generation_request_config(
                config, max_tokens=123, generation_backend=selected.backend_name
            )
            self.assertNotIn("enable_thinking", local_request)
            self.assertNotIn("chat_template_kwargs", local_request)

    def test_smoke_requests_top_level_non_thinking_with_512_budget(self):
        config = load_rag_config("config/rag_demo_config.yaml")
        request = build_smoke_request(config)
        self.assertEqual(SMOKE_MAX_TOKENS, 512)
        self.assertEqual(request["max_tokens"], SMOKE_MAX_TOKENS)
        self.assertEqual(request["response_format"], {"type": "json_object"})
        self.assertIs(request["enable_thinking"], False)
        self.assertNotIn("chat_template_kwargs", request)
        self.assertEqual(config["generation"]["default_max_new_tokens"], 900)
        self.assertEqual(config["generation"]["comparison_max_new_tokens"], 1200)

    def test_chat_template_kwargs_is_never_emitted(self):
        config = load_rag_config("config/rag_demo_config.yaml")
        local_request = build_generation_request_config(
            config, max_tokens=20, generation_backend="local_hf"
        )
        self.assertNotIn("chat_template_kwargs", local_request)
        self.assertNotIn("enable_thinking", local_request)

        # Stale compatibility keys must not leak into current requests.
        config["generation"]["send_chat_template_kwargs"] = True
        config["generation"]["chat_template_enable_thinking"] = False
        siliconflow_request = build_generation_request_config(
            config, max_tokens=20, generation_backend="siliconflow"
        )
        self.assertIs(siliconflow_request["enable_thinking"], False)
        self.assertNotIn("chat_template_kwargs", siliconflow_request)

    def test_top_level_non_thinking_is_in_outgoing_json_and_safe_diagnostics(self):
        secret_reasoning = "never expose this reasoning"
        payload = self.response(
            choices=[{
                "message": {"content": None, "reasoning_content": secret_reasoning},
                "finish_reason": "length",
            }]
        )
        request = build_generation_request_config(
            load_rag_config("config/rag_demo_config.yaml"),
            max_tokens=512,
            generation_backend="siliconflow",
        )
        session = FakeSession([FakeResponse(200, payload)])
        client = SiliconFlowClient(api_key="test-placeholder", session=session)
        with self.assertRaises(GenerationResponseError) as caught:
            SiliconFlowGenerationProvider(
                client, "Qwen/Qwen3.6-27B"
            ).generate([{"role": "user", "content": "q"}], request)
        outgoing = session.last_request["json"]
        self.assertIs(outgoing["enable_thinking"], False)
        self.assertNotIn("chat_template_kwargs", outgoing)
        diagnostics = caught.exception.diagnostics
        self.assertIs(diagnostics["thinking_mode_requested"], False)
        self.assertEqual(diagnostics["thinking_control_method"], "enable_thinking")
        self.assertNotIn(secret_reasoning, str(caught.exception))

    def test_successful_siliconflow_observability_records_native_non_thinking(self):
        config = load_rag_config("config/rag_demo_config.yaml")
        request = build_generation_request_config(
            config, max_tokens=2048, generation_backend="siliconflow"
        )
        result = SiliconFlowGenerationProvider(
            FakeGenerationClient(self.response()), "Qwen/Qwen3.6-27B"
        ).generate([{"role": "user", "content": "q"}], request)
        metadata = result.observability()
        self.assertIs(metadata["thinking_mode_requested"], False)
        self.assertEqual(metadata["thinking_control_method"], "enable_thinking")

    def test_generation_budgets_resolve_by_backend_and_question_type(self):
        config = load_rag_config("config/rag_demo_config.yaml")
        normal = {
            "generation_config": {
                "question_type": "benchmark_overview",
                "recommended_max_new_tokens": 900,
            }
        }
        comparison = {
            "generation_config": {
                "question_type": "benchmark_comparison",
                "recommended_max_new_tokens": 1200,
            }
        }

        self.assertEqual(
            resolve_max_new_tokens(None, normal, config, generation_backend="local_hf")[0],
            900,
        )
        self.assertEqual(
            resolve_max_new_tokens(None, comparison, config, generation_backend="local_hf")[0],
            1200,
        )
        self.assertEqual(resolve_max_new_tokens(None, normal, config)[0], 2048)
        self.assertEqual(resolve_max_new_tokens(None, comparison, config)[0], 3072)

        # The CLI backend override must select its own budget, not the config backend's.
        local_budget, local_source = resolve_max_new_tokens(
            None, normal, config, generation_backend="local_hf"
        )
        self.assertEqual(local_budget, 900)
        self.assertEqual(local_source, "retrieval_generation_config")
        local_request = build_generation_request_config(
            config, max_tokens=local_budget, generation_backend="local_hf"
        )
        self.assertNotIn("enable_thinking", local_request)
        self.assertNotIn("chat_template_kwargs", local_request)

    def test_local_provider_remains_deterministic(self):
        class Tokenizer:
            pad_token_id = 0
            eos_token_id = 1
            chat_template = None
            model_max_length = 4096

            def __call__(self, text, **kwargs):
                return {"input_ids": torch.tensor([[1, 2]])}

            def decode(self, ids, **kwargs):
                return '{"local": true}'

        class Model:
            config = type("Config", (), {"max_position_embeddings": 4096})()

            def generate(self, **kwargs):
                return torch.tensor([[1, 2, 3, 4]])

        provider = LocalHFGenerationProvider(
            tokenizer=Tokenizer(), model=Model(), model_name="local", device="cpu"
        )
        result = provider.generate([{"role": "user", "content": "q"}], {"max_tokens": 20})
        self.assertEqual(result.content, '{"local": true}')
        self.assertEqual(result.output_tokens, 2)

    def test_chat_client_retry_permanent_failure_and_secret_redaction(self):
        ok = self.response()
        session = FakeSession([FakeResponse(429, {}), FakeResponse(503, {}), FakeResponse(200, ok)])
        client = SiliconFlowClient(
            api_key="secret-value", session=session, max_retries=2, sleep=lambda _: None
        )
        client.create_chat_completion("m", [{"role": "user", "content": "q"}], {})
        self.assertEqual(client.stats.retry_count, 2)
        permanent = FakeSession([FakeResponse(401, {"error": "secret-value"})])
        rejected = SiliconFlowClient(api_key="secret-value", session=permanent, max_retries=3)
        with self.assertRaises(ProviderAuthenticationError) as caught:
            rejected.create_chat_completion("m", [{"role": "user", "content": "q"}], {})
        self.assertEqual(permanent.calls, 1)
        self.assertNotIn("secret-value", str(caught.exception))


class FrozenRetrievalTests(unittest.TestCase):
    def test_valid_frozen_artifact_and_query_mismatch(self):
        payload = load_frozen_retrieval(
            FROZEN, expected_query="What is Humanity's Last Exam and what is its BHI profile?"
        )
        self.assertEqual(len(payload["results"]), 8)
        self.assertEqual(len(payload["retrieval_fingerprint"]), 64)
        with self.assertRaises(ValueError):
            load_frozen_retrieval(FROZEN, expected_query="wrong query")

    def test_generation_only_mode_never_calls_retrieval(self):
        with patch("src.rag.pipeline.run_retrieval_stage") as retrieval, patch(
            "src.rag.pipeline.resolve_generation_provider",
            return_value=StaticProvider("{}"),
        ):
            result = run_rag_pipeline(
                query="What is Humanity's Last Exam and what is its BHI profile?",
                config_path="config/rag_demo_config.yaml",
                frozen_retrieval_path=str(FROZEN),
                top_k=8,
                save_latest=False,
                save_history=False,
                no_history=True,
                disable_citation_repair=True,
            )
        retrieval.assert_not_called()
        self.assertTrue(result.retrieval_package["frozen_retrieval"])

    def test_demo_answer_eval_schema_matches_frozen_artifacts(self):
        cases = read_eval_cases(ROOT / "data/demo/demo_answer_eval_set.jsonl")
        self.assertEqual(len(cases), 23)
        frozen_dir = ROOT / "data/demo/rag_outputs/eval_runs"
        for case in cases:
            matches = list(frozen_dir.glob(f"*_{case['id']}.json"))
            self.assertEqual(len(matches), 1)
            load_frozen_retrieval(matches[0], expected_query=case["query"])

    def test_demo_eval_evidence_thresholds_match_semantic_coverage(self):
        cases = read_eval_cases(ROOT / "data/demo/demo_answer_eval_set.jsonl")
        single_bhi = [case for case in cases if case["id"].endswith("_bhi")]
        self.assertEqual(len(single_bhi), 20)
        for case in single_bhi:
            with self.subTest(case=case["id"]):
                self.assertEqual(case["min_claims"], 3)
                self.assertEqual(case["min_unique_evidence"], 2)
                self.assertIs(case["require_bhi_card_evidence"], True)
                self.assertIs(case["require_paper_or_readme_evidence"], True)

        comparisons = {case["id"]: case["min_unique_evidence"] for case in cases if case["id"].startswith("demo_compare_")}
        self.assertEqual(comparisons, {
            "demo_compare_mmlu": 3,
            "demo_compare_code": 2,
            "demo_compare_arc": 2,
        })

    def test_directory_reevaluation_is_zero_call_and_recomputes_current_thresholds(self):
        cases = read_eval_cases(ROOT / "data/demo/demo_answer_eval_set.jsonl")
        artifact_dir = ROOT / "data/demo/generation_eval_runs_qwen36"
        with patch("src.evaluation.evaluate_answer.run_rag_pipeline") as pipeline:
            reports = evaluate_generation_log_directory(artifact_dir, cases)
        pipeline.assert_not_called()
        self.assertEqual(len(reports), 23)
        self.assertTrue(all(item["passed"] for item in reports))

        diagnostics = build_aggregate_diagnostics(reports)
        self.assertEqual(
            diagnostics["raw_generation_pass_count"]
            + diagnostics["raw_generation_failure_count"],
            23,
        )
        self.assertEqual(diagnostics["repair_count"], sum(bool(item["repair_used"]) for item in reports))
        self.assertEqual(diagnostics["fallback_count"], sum(bool(item["fallback_used"]) for item in reports))
        self.assertEqual(diagnostics["final_failure_count"], 0)

        qwen_report = {
            "summary": {"total_cases": 23, "passed_cases": 23, "failed_cases": 0, "pass_rate": 1.0},
            "diagnostics": diagnostics,
            "cases": reports,
        }
        local_report = json.loads((ROOT / "data/demo/answer_eval_report_local.json").read_text(encoding="utf-8"))
        comparison = build_comparison_report(local_report, qwen_report)
        self.assertTrue(comparison["comparison_valid"])
        self.assertEqual(comparison["qwen_metrics"]["total_cases"], 23)
        self.assertEqual(comparison["qwen_metrics"]["final_pass_rate"], 1.0)

    def test_directory_reevaluation_rejects_duplicate_cases_and_query_mismatch(self):
        case = {"id": "case_one", "query": "expected"}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "001_case_one.json"
            path.write_text(json.dumps({"query": "wrong"}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "query mismatch"):
                evaluate_generation_log_directory(Path(directory), [case])
            with self.assertRaisesRegex(ValueError, "Duplicate eval case IDs"):
                evaluate_generation_log_directory(Path(directory), [case, dict(case)])
            path.unlink()
            with self.assertRaisesRegex(ValueError, "Expected exactly one generation artifact"):
                evaluate_generation_log_directory(Path(directory), [case])


class ValidationAndFailureTests(unittest.TestCase):
    def test_invalid_citation_rejection_and_valid_preservation(self):
        valid = validate_rendered_answer("Grounded statement [E1]", ["E1", "E2"])
        invalid = validate_rendered_answer("Invented statement [E9]", ["E1", "E2"])
        self.assertTrue(valid["passed"])
        self.assertFalse(invalid["passed"])
        self.assertEqual(invalid["invalid_citations"], ["E9"])

    def test_provider_error_is_not_silently_fallbacked(self):
        payload = load_frozen_retrieval(FROZEN)
        with self.assertRaises(ProviderResponseError):
            generate_grounded_answer(
                payload, StaticProvider(error=ProviderResponseError("remote failed")),
                {"max_tokens": 10}, {"max_tokens": 10}, 10, 1, False,
            )

    def test_answer_eval_reports_raw_repair_fallback_separately(self):
        log = {
            "final_answer": "Grounded benchmark statement [E1]",
            "structured_validation": {"passed": True, "errors": [], "quality_validation": {
                "errors": [], "claim_count": 1, "unique_evidence_count": 1,
                "used_evidence_ids": ["E1"], "has_bhi_card_evidence": False,
                "has_paper_or_readme_evidence": True,
            }},
            "final_validation": {"passed": True, "errors": [], "unique_citations": ["E1"], "invalid_citations": []},
            "evidence_manifest": [{"evidence_id": "E1", "doc_type": "paper", "content_category": "methodology"}],
            "raw_generation_pass": False, "post_repair_pass": True,
            "post_fallback_pass": True, "repair_used": True, "fallback_used": False,
        }
        result = evaluate_generation_log(log, {"id": "x", "query": "general"})
        self.assertTrue(result["passed"])
        self.assertFalse(result["raw_generation_pass"])
        self.assertTrue(result["post_repair_pass"])

    def test_fallback_never_cites_unrelated_benchmark_for_single_target(self):
        retrieval = {
            "query": "What is SimpleQA and what is its BHI profile?",
            "detected_benchmarks": ["SimpleQA"],
            "target_benchmarks": ["SimpleQA"],
            "raw_query_intents": ["bhi_metrics", "identity"],
            "preliminary_question_type": "single_benchmark_metric_values",
            "results": [
                {"evidence_id": "E1", "benchmark_name": "SimpleQA", "doc_type": "bhi_structured_card", "content_category": "bhi_metrics", "text": "SimpleQA metrics"},
                {"evidence_id": "E2", "benchmark_name": "LongBench-v2", "doc_type": "bhi_structured_card", "content_category": "bhi_metrics", "text": "LongBench metrics"},
                {"evidence_id": "E3", "benchmark_name": "SimpleQA", "doc_type": "paper", "content_category": "core_design", "text": "SimpleQA paper"},
            ],
        }
        record = build_deterministic_structured_answer(retrieval)
        used = {
            evidence_id
            for section in [record["conclusion"], *record["claims"]]
            for evidence_id in section.get("evidence_ids", [])
        }
        self.assertTrue(used)
        self.assertLessEqual(used, {"E1", "E3"})

    def test_two_complementary_sources_satisfy_single_target_bhi_coverage(self):
        retrieval = {
            "query": "What is BrowseComp and what is its BHI profile?",
            "detected_benchmarks": ["BrowseComp"],
            "target_benchmarks": ["BrowseComp"],
            "raw_query_intents": ["bhi_metrics", "identity"],
            "preliminary_question_type": "single_benchmark_metric_values",
            "results": [
                {"evidence_id": "E1", "benchmark_name": "BrowseComp", "doc_type": "bhi_structured_card", "content_category": "bhi_metrics"},
                {"evidence_id": "E8", "benchmark_name": "BrowseComp", "doc_type": "paper", "content_category": "results"},
            ],
        }
        record = {
            "answer_language": "English",
            "conclusion": {"text": "BrowseComp has a measured BHI profile.", "evidence_ids": ["E1"]},
            "claims": [
                {"role": "metric", "text": "Its BHI metrics are recorded.", "evidence_ids": ["E1"]},
                {"role": "design", "text": "The paper describes the benchmark.", "evidence_ids": ["E8"]},
                {"role": "summary", "text": "Together these sources cover health and identity.", "evidence_ids": ["E1", "E8"]},
            ],
        }
        validation = validate_structured_answer_record(record, ["E1", "E8"], retrieval)
        self.assertTrue(validation["passed"], validation["errors"])

        quality = validation["quality_validation"]
        log = {
            "final_answer": "BrowseComp has grounded BHI metrics [E1] and descriptive paper evidence [E8].",
            "detected_benchmarks": ["BrowseComp"],
            "structured_validation": validation,
            "final_validation": {"passed": True, "errors": [], "unique_citations": ["E1", "E8"], "invalid_citations": []},
            "evidence_manifest": retrieval["results"],
            "repair_used": False,
            "fallback_used": False,
        }
        evaluated = evaluate_generation_log(log, {
            "query": retrieval["query"], "min_claims": 3, "min_unique_evidence": 2,
            "require_bhi_card_evidence": True, "require_paper_or_readme_evidence": True,
        })
        self.assertTrue(evaluated["passed"], evaluated["failures"])


class ArtifactPreservationTests(unittest.TestCase):
    def test_b1_b2_artifacts_still_exist(self):
        paths = [
            "data/demo/index/qwen3_chunk_embeddings.npy",
            "data/demo/index/qwen3_chunk_index.jsonl",
            "data/demo/index/qwen3_embedding_build_report.json",
            "data/demo/retrieval_eval_report.json",
            "data/demo/retrieval_eval_report_qwen_reranker.json",
            "data/demo/reranker_ab_report.json",
        ]
        for value in paths:
            self.assertTrue((ROOT / value).is_file(), value)


if __name__ == "__main__":
    unittest.main()

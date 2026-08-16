from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.run_qualitative_evaluation import REVIEW_FIELDS, load_cases, main, run_cases
from src.rag.pipeline import RagPipelineResult


ROOT = Path(__file__).resolve().parents[1]
EVAL_SET = ROOT / "data/demo/demo_qualitative_eval_set.jsonl"


class QualitativeEvaluationTests(unittest.TestCase):
    def test_cli_refuses_live_run_without_explicit_confirmation(self):
        with patch.object(sys, "argv", ["run_qualitative_evaluation.py"]):
            with self.assertRaisesRegex(SystemExit, "Refusing live qualitative evaluation"):
                main()

    def fake_result(self, query: str) -> RagPipelineResult:
        manifest = [
            {
                "evidence_id": f"E{index}",
                "benchmark_name": "Example",
                "doc_type": "paper",
                "content_category": "methodology",
                "source_title": f"Source {index}",
            }
            for index in range(1, 10)
        ]
        return RagPipelineResult(
            query=query,
            retrieval_package={
                "detected_benchmarks": ["Example"],
                "raw_query_intents": ["identity"],
                "preliminary_question_type": "general_evidence_question",
                "evidence_manifest": manifest,
            },
            prompt="prompt",
            answer="Grounded qualitative answer [E1]",
            answer_markdown="answer",
            generation_log={
                "structured_validation": {"passed": True, "errors": []},
                "final_validation": {
                    "passed": True,
                    "errors": [],
                    "unique_citations": ["E1"],
                    "invalid_citations": [],
                },
                "repair_used": False,
                "fallback_used": False,
                "metadata": {
                    "generation_backend": "siliconflow",
                    "generation_model": "Qwen/Qwen3.6-27B",
                    "generation_api_latency_ms": 12.5,
                    "generation_input_tokens": 100,
                    "generation_output_tokens": 20,
                    "generation_total_tokens": 120,
                    "thinking_mode_requested": False,
                    "thinking_control_method": "enable_thinking",
                },
            },
            paths={},
        )

    def test_exact_case_set_and_mocked_runner_output(self):
        cases = load_cases(EVAL_SET)
        self.assertEqual(len(cases), 15)
        self.assertEqual(cases[0]["id"], "qual_hle_strength")
        self.assertEqual(cases[-1]["id"], "qual_best_in_world")
        calls = []

        def fake_pipeline(**kwargs):
            calls.append(kwargs)
            return self.fake_result(kwargs["query"])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            artifacts = run_cases(
                cases,
                config_path="config/rag_demo_config.yaml",
                output_dir=root / "runs",
                review_path=root / "review.md",
                pipeline_runner=fake_pipeline,
            )
            self.assertEqual(len(artifacts), 15)
            self.assertEqual(len(list((root / "runs").glob("*.json"))), 15)
            saved = json.loads((root / "runs/qual_hle_strength.json").read_text(encoding="utf-8"))
            self.assertEqual(len(saved["evidence_manifest"]), 8)
            self.assertEqual(saved["generation"]["backend"], "siliconflow")
            self.assertIs(saved["structured_validation"]["passed"], True)
            review = (root / "review.md").read_text(encoding="utf-8")
            for field in REVIEW_FIELDS:
                self.assertIn(f"- {field}:\n", review)

        self.assertEqual(len(calls), 15)
        for call in calls:
            self.assertEqual(call["top_k"], 8)
            self.assertEqual(call["candidate_k"], 40)
            self.assertEqual(call["reranker_backend"], "local_hf")
            self.assertEqual(call["generation_backend"], "siliconflow")
            self.assertFalse(call["retrieval_only"])
            self.assertNotIn("frozen_retrieval_path", call)


if __name__ == "__main__":
    unittest.main()

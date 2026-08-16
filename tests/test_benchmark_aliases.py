from __future__ import annotations

import copy
import unittest
from unittest.mock import patch

from src.rag.pipeline import infer_preliminary_question_type, run_rag_pipeline
from src.retrieval.hybrid_search import (
    DEMO_BENCHMARK_ALIASES,
    ChunkRecord,
    SearchHit,
    build_query_profile,
    rerank_project_aware_hits,
)


class BenchmarkAliasTests(unittest.TestCase):
    def test_required_aliases_resolve_in_query_order(self):
        cases = {
            "HLE为什么得分这么高？": ["Humanity's Last Exam"],
            "Why does HLE have a high BHI score?": ["Humanity's Last Exam"],
            "HLE vs GPQA": ["Humanity's Last Exam", "GPQA-Diamond"],
            "MMLU vs MMLU Pro": ["MMLU", "MMLU-Pro"],
            "Human Eval vs SWE Bench": ["HumanEval", "SWE-Bench"],
            "ARC AGI 2": ["ARC-AGI-2"],
            "MMLUPro": ["MMLU-Pro"],
            "ARC-AGI2": ["ARC-AGI-2"],
            "GPQA Diamond": ["GPQA-Diamond"],
            "LCB": ["LiveCodeBench-V6"],
            "GSM-8K": ["GSM8K"],
        }
        for query, expected in cases.items():
            with self.subTest(query=query):
                self.assertEqual(build_query_profile(query, []).target_benchmarks, expected)

    def test_all_canonical_names_remain_exact_and_deduplicated(self):
        for canonical_name in DEMO_BENCHMARK_ALIASES:
            with self.subTest(canonical_name=canonical_name):
                profile = build_query_profile(canonical_name, [])
                self.assertEqual(profile.target_benchmarks, [canonical_name])

        duplicate = build_query_profile("HLE and Humanity's Last Exam and HLE", [])
        self.assertEqual(duplicate.target_benchmarks, ["Humanity's Last Exam"])

    def test_short_aliases_do_not_match_inside_unrelated_words(self):
        for query in ("shelled output", "a scalable browser", "mmluproduct roadmap"):
            with self.subTest(query=query):
                self.assertEqual(build_query_profile(query, []).target_benchmarks, [])

    def test_chinese_score_wording_is_bhi_but_model_score_wording_is_not(self):
        query = "HLE为什么得分这么高？"
        profile = build_query_profile(query, [])
        self.assertTrue({"bhi_metrics", "bhi_explain", "bhi_high"}.issubset(profile.intents))
        self.assertEqual(
            infer_preliminary_question_type(
                query, sorted(profile.intents), profile.target_benchmarks
            ),
            "single_benchmark_high_score",
        )

        model_query = "HLE模型为什么得分这么高？"
        model_profile = build_query_profile(model_query, [])
        self.assertFalse({"bhi_metrics", "bhi_explain"} & model_profile.intents)

    def test_alias_and_canonical_target_produce_identical_project_ranking(self):
        chunks = [
            ChunkRecord(0, "HLE card", {"benchmark_name": "Humanity's Last Exam", "content_category": "bhi_metrics", "doc_type": "bhi_structured_card"}, {}),
            ChunkRecord(1, "HLE paper", {"benchmark_name": "Humanity's Last Exam", "content_category": "methodology", "doc_type": "paper"}, {}),
            ChunkRecord(2, "Other paper", {"benchmark_name": "HumanEval", "content_category": "methodology", "doc_type": "paper"}, {}),
        ]
        hits = [SearchHit(index=index, score=1.0 - index * 0.1) for index in range(3)]
        alias_profile = build_query_profile("Why does HLE have a high BHI score?", chunks)
        canonical_profile = build_query_profile(
            "Why does Humanity's Last Exam have a high BHI score?", chunks
        )

        alias_results = rerank_project_aware_hits(
            copy.deepcopy(hits), chunks, alias_profile, top_k=3
        )
        canonical_results = rerank_project_aware_hits(
            copy.deepcopy(hits), chunks, canonical_profile, top_k=3
        )
        snapshot = lambda rows: [
            (row.index, row.final_score, row.boost_reasons) for row in rows
        ]
        self.assertEqual(snapshot(alias_results), snapshot(canonical_results))

    def test_original_query_reaches_generation_unchanged(self):
        query = "HLE为什么得分这么高？"
        retrieval_package = {
            "query": query,
            "results": [],
            "stage_timings": {},
        }
        generation_log = {"metadata": {}, "stage_timings": {}}
        with patch(
            "src.rag.pipeline.load_rag_config",
            return_value={"outputs": {"save_latest": False, "save_history": False}},
        ), patch(
            "src.rag.pipeline.run_retrieval_stage", return_value=retrieval_package
        ), patch(
            "src.rag.pipeline.run_generation_stage",
            return_value=("answer", "markdown", generation_log),
        ) as generation:
            result = run_rag_pipeline(
                query=query,
                config_path=None,
                save_latest=False,
                save_history=False,
            )

        self.assertEqual(generation.call_args.kwargs["retrieval_package"]["query"], query)
        self.assertEqual(result.query, query)


if __name__ == "__main__":
    unittest.main()

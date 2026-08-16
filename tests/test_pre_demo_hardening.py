from __future__ import annotations

import unittest

from src.config_loader import load_rag_config
from src.providers.reranker_provider import RerankScore
from src.rag.generate_answer import (
    build_answer_quality_requirements,
    build_qualitative_answer_rules,
    build_structured_generation_prompt,
    filter_single_benchmark_claim_evidence,
    normalize_structured_answer_record,
    render_structured_answer_to_markdown,
    validate_structured_answer_record,
)
from src.rag.pipeline import (
    infer_preliminary_question_type,
    load_and_rank_configured_bhi_cards,
    rank_configured_bhi_cards,
)
from src.retrieval.rerank_search import rerank_candidate_results_with_provider
from src.retrieval.hybrid_search import detect_query_intents


class FakeProvider:
    backend_name = "fake"
    model_name = "fake"

    def __init__(self, scores):
        self.scores = scores

    def rerank(self, query, documents):
        return [RerankScore(index, score) for index, score in enumerate(self.scores)]

    def observability(self):
        return {}


def evidence(chunk_id: str, benchmark: str, *, card: bool = False, text: str = "evidence"):
    return {
        "chunk_id": chunk_id,
        "text": text,
        "score": 0.0,
        "metadata": {
            "chunk_id": chunk_id,
            "benchmark_name": benchmark,
            "doc_type": "bhi_structured_card" if card else "paper",
            "content_category": "bhi_metrics" if card else "methodology",
            "chunk_type": "benchmark_card" if card else "text",
        },
    }


def package(query: str, question_type: str = "general_evidence_question"):
    item = {
        "evidence_id": "E1",
        "benchmark_name": "HumanEval",
        "doc_type": "bhi_structured_card",
        "content_category": "bhi_metrics",
        "text": "Measured BHI indicators.",
    }
    return {
        "query": query,
        "preliminary_question_type": question_type,
        "raw_query_intents": ["bhi_explain"],
        "target_benchmarks": ["HumanEval"],
        "results": [item],
        "evidence_manifest": [item],
    }


class MultiTargetCoverageTests(unittest.TestCase):
    def test_two_targets_receive_two_chunks_each_when_available(self):
        candidates = [
            evidence("a1", "A"), evidence("a2", "A"), evidence("a3", "A"),
            evidence("b1", "B"), evidence("b2", "B"),
        ]
        results, _ = rerank_candidate_results_with_provider(
            "Compare A and B", [], candidates, FakeProvider([5, 4, 3, -10, -11]),
            top_k=4, target_benchmarks=["A", "B"], disable_project_guardrails=True,
        )
        names = [item["metadata"]["benchmark_name"] for item in results]
        self.assertEqual(names.count("A"), 2)
        self.assertEqual(names.count("B"), 2)

    def test_three_targets_receive_coverage_when_available(self):
        candidates = [
            evidence("a1", "A"), evidence("a2", "A"),
            evidence("b1", "B"), evidence("c1", "C"),
        ]
        results, _ = rerank_candidate_results_with_provider(
            "Compare A, B, and C", [], candidates, FakeProvider([5, 4, -10, -11]),
            top_k=3, target_benchmarks=["A", "B", "C"], disable_project_guardrails=True,
        )
        self.assertEqual({item["metadata"]["benchmark_name"] for item in results}, {"A", "B", "C"})

    def test_selection_is_deduplicated_and_gracefully_handles_missing_target(self):
        candidates = [evidence("same", "A"), evidence("same", "A"), evidence("b1", "B")]
        results, _ = rerank_candidate_results_with_provider(
            "Compare A, B, and C", [], candidates, FakeProvider([3, 2, 1]),
            top_k=3, target_benchmarks=["A", "B", "C"], disable_project_guardrails=True,
        )
        ids = [item["chunk_id"] for item in results]
        self.assertEqual(ids, ["same", "b1"])


class QuestionTypeSafetyTests(unittest.TestCase):
    def test_exact_humaneval_weak_bhi_query_has_negative_polarity(self):
        actual = infer_preliminary_question_type(
            "HumanEval is very popular. Why might it still have a relatively weak BHI profile?",
            ["bhi_metrics", "bhi_explain"],
            ["HumanEval"],
        )
        self.assertEqual(actual, "single_benchmark_low_score")

    def test_popularity_does_not_override_explicit_weak_health(self):
        actual = infer_preliminary_question_type(
            "This impactful and widely used benchmark has a weak profile. Why?",
            ["bhi_explain"],
            ["ExampleBench"],
        )
        self.assertEqual(actual, "single_benchmark_low_score")

    def test_zero_target_never_becomes_single_high_or_low(self):
        high = infer_preliminary_question_type("Why is a BHI score high?", ["bhi_explain"], [])
        low = infer_preliminary_question_type("Why is a BHI score low?", ["bhi_explain"], [])
        self.assertNotIn(high, {"single_benchmark_high_score", "single_benchmark_low_score"})
        self.assertNotIn(low, {"single_benchmark_high_score", "single_benchmark_low_score"})

    def test_popularity_low_bhi_is_general_concept(self):
        actual = infer_preliminary_question_type(
            "A benchmark can be widely used and still have a low BHI score. How does that make sense?",
            ["bhi_explain"], [],
        )
        self.assertEqual(actual, "general_bhi_concept")

    def test_saturated_plural_is_global_bhi(self):
        intents = sorted(detect_query_intents("Which benchmarks are saturated?"))
        actual = infer_preliminary_question_type(
            "Which benchmarks are saturated?", intents, []
        )
        self.assertEqual(actual, "global_bhi_query")


class GlobalScopeAndPromptTests(unittest.TestCase):
    def test_global_bhi_selection_does_not_promote_external_paper_mentions(self):
        candidates = [
            evidence("paper", "SimpleQA", text="TriviaQA and NQ are saturated"),
            evidence("card-a", "SimpleQA", card=True),
            evidence("card-b", "MMLU", card=True),
        ]
        results, _ = rerank_candidate_results_with_provider(
            "Which benchmarks are saturated?", ["bhi_metrics"], candidates,
            FakeProvider([20, 0, -1]), top_k=2, target_benchmarks=[],
        )
        self.assertTrue(all(item["metadata"]["doc_type"] == "bhi_structured_card" for item in results))

    def test_global_bhi_quality_does_not_require_descriptive_source(self):
        value = package("Which benchmarks are healthiest?", "global_bhi_query")
        value["target_benchmarks"] = []
        requirements = build_answer_quality_requirements(value)
        self.assertTrue(requirements["require_bhi_card_evidence"])
        self.assertFalse(requirements["require_paper_or_readme_evidence"])

    def test_bhi_prompt_distinguishes_measurement_context_and_causality(self):
        prompt = build_structured_generation_prompt(
            package("Why does HumanEval have a weak BHI profile?", "single_benchmark_low_score")
        )
        self.assertIn("primary evidence for measured benchmark-health diagnoses", prompt)
        self.assertIn("design context", prompt)
        self.assertIn("Do not claim that a design feature caused", prompt)

    def test_english_render_has_no_chinese_conclusion_prefix(self):
        record = {
            "answer_language": "English",
            "conclusion": {"text": "Evidence supports a cautious answer.", "evidence_ids": ["E1"]},
            "claims": [],
        }
        rendered = render_structured_answer_to_markdown(record, package("Why is this useful?"))
        self.assertTrue(rendered.startswith("Conclusion:"))
        self.assertNotIn("结论", rendered)
        self.assertNotIn("缁撹", rendered)

    def test_plain_language_request_adds_analogy_and_jargon_guidance(self):
        rules = build_qualitative_answer_rules(
            package("I'm not an evaluation expert. Explain saturation in simple terms.")
        )
        joined = " ".join(rules)
        self.assertIn("everyday analogy", joined)
        self.assertIn("without specialist jargon", joined)

    def test_underspecified_recommendation_is_conditional(self):
        value = package("Which benchmark should I use for my model?")
        value["target_benchmarks"] = []
        rules = " ".join(build_qualitative_answer_rules(value))
        for capability in ("coding", "factuality", "long-context", "reasoning", "multimodal"):
            self.assertIn(capability, rules)
        self.assertIn("do not choose one arbitrary benchmark", rules)

    def test_absolute_best_is_calibrated(self):
        value = package("What is the best LLM benchmark in the world?")
        value["target_benchmarks"] = []
        rules = " ".join(build_qualitative_answer_rules(value))
        self.assertIn("no universal best benchmark", rules)


class CitationCleanupTests(unittest.TestCase):
    @staticmethod
    def citation_package():
        rows = []
        for index, benchmark in enumerate(("C-Eval", "Humanity's Last Exam", "MMLU"), start=1):
            rows.append({
                "evidence_id": f"E{index}",
                "benchmark_name": benchmark,
                "doc_type": "paper",
                "content_category": "core_design",
                "source_title": benchmark,
                "text": f"Evidence for {benchmark}",
            })
        return {
            "query": "Choose benchmarks",
            "preliminary_question_type": "general_evidence_question",
            "raw_query_intents": ["general"],
            "target_benchmarks": [],
            "results": rows,
            "evidence_manifest": rows,
        }

    def test_mmlu_claim_cannot_borrow_only_other_benchmark_evidence(self):
        value = self.citation_package()
        record = {
            "conclusion": {"text": "The choice depends on goals.", "evidence_ids": ["E1"]},
            "claims": [
                {"text": "MMLU covers broad knowledge.", "evidence_ids": ["E1", "E2"]},
                {"text": "Suitability depends on the objective.", "evidence_ids": ["E2"]},
            ],
        }
        validation = validate_structured_answer_record(record, ["E1", "E2", "E3"], value)
        self.assertIn("benchmark_evidence_mismatch", validation["errors"])
        self.assertEqual(validation["benchmark_evidence_mismatches"][0]["benchmark_name"], "mmlu")

    def test_generic_claim_remains_valid(self):
        value = self.citation_package()
        record = {
            "conclusion": {"text": "The choice depends on goals.", "evidence_ids": ["E1"]},
            "claims": [
                {"text": "Suitability depends on the evaluation objective.", "evidence_ids": ["E1"]},
                {"text": "Different tasks test different capabilities.", "evidence_ids": ["E2"]},
            ],
        }
        validation = validate_structured_answer_record(record, ["E1", "E2", "E3"], value)
        self.assertTrue(validation["passed"], validation)

    def test_inline_markers_are_removed_and_ids_render_once(self):
        value = self.citation_package()
        raw = {
            "answer_language": "English",
            "conclusion": {"text": "Choose by objective.", "evidence_ids": ["E1"]},
            "claims": [{
                "text": "A grounded claim [E1, E3] [ordinary note].",
                "evidence_ids": "[E1, E1, E3]",
            }],
        }
        record = normalize_structured_answer_record(raw)
        self.assertEqual(record["claims"][0]["evidence_ids"], ["E1", "E3"])
        rendered = render_structured_answer_to_markdown(record, value)
        claim_line = next(line for line in rendered.splitlines() if line.startswith("- A grounded"))
        self.assertEqual(claim_line.count("[E1]"), 1)
        self.assertEqual(claim_line.count("[E3]"), 1)
        self.assertNotIn("[E1, E3]", claim_line)
        self.assertIn("[ordinary note]", claim_line)

    def test_single_benchmark_claim_filters_other_benchmarks(self):
        value = self.citation_package()
        record = {
            "claims": [{
                "text": "MMLU covers broad academic knowledge.",
                "evidence_ids": ["E1", "E2", "E3"],
            }]
        }
        filtered = filter_single_benchmark_claim_evidence(record, value)
        self.assertEqual(filtered["claims"][0]["evidence_ids"], ["E3"])

    def test_matching_evidence_order_is_preserved(self):
        value = self.citation_package()
        extra = dict(value["results"][2], evidence_id="E4", text="More MMLU evidence")
        value["results"].append(extra)
        value["evidence_manifest"].append(extra)
        record = {
            "claims": [{
                "text": "MMLU covers broad academic knowledge.",
                "evidence_ids": ["E4", "E1", "E3", "E4"],
            }]
        }
        filtered = filter_single_benchmark_claim_evidence(record, value)
        self.assertEqual(filtered["claims"][0]["evidence_ids"], ["E4", "E3"])

    def test_generic_claim_citations_are_unchanged(self):
        value = self.citation_package()
        record = {
            "claims": [{
                "text": "Benchmark suitability depends on the evaluation objective.",
                "evidence_ids": ["E2", "E1", "E3"],
            }]
        }
        filtered = filter_single_benchmark_claim_evidence(record, value)
        self.assertEqual(filtered["claims"][0]["evidence_ids"], ["E2", "E1", "E3"])

    def test_multi_benchmark_claim_citations_are_unchanged(self):
        value = self.citation_package()
        record = {
            "claims": [{
                "text": "MMLU and C-Eval cover broad academic knowledge.",
                "evidence_ids": ["E2", "E1", "E3"],
            }]
        }
        filtered = filter_single_benchmark_claim_evidence(record, value)
        self.assertEqual(filtered["claims"][0]["evidence_ids"], ["E2", "E1", "E3"])


class FullUniverseRankingTests(unittest.TestCase):
    @staticmethod
    def card(name, bhi, saturation, discrimination, semantic_score=0.0):
        return {
            "chunk_id": f"{name}-card",
            "benchmark_name": name,
            "doc_type": "bhi_structured_card",
            "content_category": "bhi_metrics",
            "text": f"BHI card for {name}",
            "score": semantic_score,
            "metadata": {
                "benchmark_name": name,
                "doc_type": "bhi_structured_card",
                "content_category": "bhi_metrics",
                "metrics": {
                    "final_bhi_rankings.BHI": str(bhi),
                    "final_bhi_rankings.S_Sat": str(saturation),
                    "final_bhi_rankings.S_Disc": str(discrimination),
                },
            },
        }

    def test_healthiest_considers_full_configured_universe_and_ignores_semantic_score(self):
        cards = [
            self.card("A", 0.2, 0.8, 0.3, 100.0),
            self.card("B", 0.9, 0.5, 0.4, -100.0),
            self.card("C", 0.5, 0.2, 0.7, 10.0),
        ]
        selected, info = rank_configured_bhi_cards(
            "Which benchmarks currently look the healthiest overall?",
            cards, ["A", "B", "C"], top_k=2,
        )
        self.assertEqual(info["universe_size"], 3)
        self.assertEqual([item["benchmark_name"] for item in selected], ["B", "C"])
        self.assertEqual(info["ranked_universe"][0]["benchmark_name"], "B")

    def test_demo_config_loads_every_configured_bhi_card(self):
        config = load_rag_config("config/rag_demo_config.yaml")
        selected, info = load_and_rank_configured_bhi_cards(
            "Which benchmarks currently look the healthiest overall?",
            config,
            top_k=8,
        )
        self.assertEqual(info["universe_size"], 20)
        self.assertEqual(len(info["ranked_universe"]), 20)
        self.assertEqual(len(selected), 8)

    def test_saturation_uses_s_sat_ascending(self):
        cards = [
            self.card("A", 0.9, 0.7, 0.3),
            self.card("B", 0.2, 0.1, 0.4),
            self.card("C", 0.5, 0.4, 0.7),
        ]
        selected, info = rank_configured_bhi_cards(
            "Which benchmarks are becoming saturated or outdated?",
            cards, ["A", "B", "C"], top_k=3,
        )
        self.assertEqual(info["metric"], "final_bhi_rankings.S_Sat")
        self.assertEqual(info["direction"], "ascending")
        self.assertEqual([item["benchmark_name"] for item in selected], ["B", "C", "A"])

    def test_normal_single_target_typing_is_unchanged(self):
        actual = infer_preliminary_question_type(
            "Why does HumanEval have a high BHI?",
            ["bhi_metrics", "bhi_explain"], ["HumanEval"],
        )
        self.assertEqual(actual, "single_benchmark_high_score")


if __name__ == "__main__":
    unittest.main()

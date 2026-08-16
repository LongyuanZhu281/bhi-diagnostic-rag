from __future__ import annotations

import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRONTEND = ROOT / "frontend"
DEMO_RESPONSES = FRONTEND / "demo_responses"
PAGES_WORKFLOW = ROOT / ".github" / "workflows" / "pages.yml"
STATIC_EXAMPLES = {
    "Why is Humanity's Last Exam considered a strong benchmark?": "hle-strength.json",
    "MMLU and MMLU-Pro sound very similar. Why would I choose one over the other?": "mmlu-vs-mmlu-pro.json",
    "I want to evaluate a model's coding ability. Should I use HumanEval, SWE-Bench, or LiveCodeBench-V6?": "coding-benchmarks.json",
    "Which benchmarks look like they are becoming outdated or saturated?": "outdated-saturated.json",
}


class StaticFrontendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (FRONTEND / "index.html").read_text(encoding="utf-8")
        cls.css = (FRONTEND / "styles.css").read_text(encoding="utf-8")
        cls.app = (FRONTEND / "app.js").read_text(encoding="utf-8")
        cls.config = (FRONTEND / "config.js").read_text(encoding="utf-8")
        cls.pages_config = (FRONTEND / "config.pages.js").read_text(encoding="utf-8")
        cls.pages_workflow = PAGES_WORKFLOW.read_text(encoding="utf-8")
        cls.demo_payloads = {
            name: json.loads((DEMO_RESPONSES / filename).read_text(encoding="utf-8"))
            for name, filename in STATIC_EXAMPLES.items()
        }

    def test_required_frontend_files_exist(self):
        for name in ("index.html", "styles.css", "app.js", "config.js", "config.pages.js"):
            self.assertTrue((FRONTEND / name).is_file(), name)
        self.assertTrue(PAGES_WORKFLOW.is_file())
        self.assertEqual(
            sorted(path.name for path in DEMO_RESPONSES.glob("*.json")),
            sorted(STATIC_EXAMPLES.values()),
        )

    def test_live_mode_remains_default_and_posts_only_query(self):
        self.assertIn('mode: "live"', self.config)
        self.assertIn('apiBaseUrl: "http://127.0.0.1:8000"', self.config)
        self.assertIn('apiBaseUrl + "/public/rag/query"', self.app)
        self.assertIn('method: "POST"', self.app)
        self.assertIn('JSON.stringify(buildRequestBody(trimmed))', self.app)

    def test_pages_config_is_static_and_contains_no_backend_or_secret(self):
        self.assertIn('mode: "static"', self.pages_config)
        for forbidden in (
            "apiBaseUrl", "http://", "https://", "SILICONFLOW", "API_KEY",
            "Authorization", "Bearer ",
        ):
            self.assertNotIn(forbidden, self.pages_config)

    def test_pages_workflow_publishes_frontend_with_deterministic_config(self):
        workflow = self.pages_workflow
        self.assertIn("push:", workflow)
        self.assertRegex(workflow, r"branches:\s*\n\s*- main")
        self.assertIn("workflow_dispatch:", workflow)
        for permission in ("contents: read", "pages: write", "id-token: write"):
            self.assertIn(permission, workflow)
        self.assertIn("actions/configure-pages@v5", workflow)
        self.assertIn("cp -R frontend/. _site/", workflow)
        replacement = "cp frontend/config.pages.js _site/config.js"
        self.assertEqual(workflow.count(replacement), 1)
        self.assertIn("rm _site/config.pages.js", workflow)
        self.assertNotIn("frontend/config.js frontend/config", workflow)
        self.assertIn("actions/upload-pages-artifact@v3", workflow)
        self.assertRegex(workflow, r"path:\s*_site")
        self.assertIn("actions/deploy-pages@v4", workflow)

    def test_html_references_assets_in_safe_order(self):
        self.assertIn('href="styles.css"', self.html)
        self.assertLess(self.html.index('src="config.js"'), self.html.index('src="app.js"'))
        self.assertIn('maxlength="500"', self.html)
        self.assertIn('id="loading-state"', self.html)
        self.assertIn('aria-live="polite"', self.html)

    def test_frontend_contains_no_credentials(self):
        demo_text = "\n".join(
            path.read_text(encoding="utf-8") for path in DEMO_RESPONSES.glob("*.json")
        )
        combined = "\n".join(
            (self.html, self.css, self.app, self.config, self.pages_config, demo_text)
        )
        for forbidden in (
            "SILICONFLOW_API_KEY", "Authorization:", "Bearer ", "api_key", "secret_key"
        ):
            self.assertNotIn(forbidden, combined)

    def test_request_body_contains_only_query(self):
        self.assertRegex(
            self.app,
            r"function buildRequestBody\(query\)\s*\{\s*return \{ query:",
        )
        self.assertIn('JSON.stringify(buildRequestBody(trimmed))', self.app)
        for forbidden in ("top_k", "candidate_k", "include_debug", "config_path", "model_name"):
            self.assertNotIn(forbidden, self.app)

    def test_safe_dom_rendering_and_citation_controls(self):
        self.assertNotIn("innerHTML", self.app)
        self.assertIn("document.createTextNode", self.app)
        self.assertIn('document.createElement("button")', self.app)
        self.assertIn('citation.className = "citation-pill"', self.app)
        self.assertIn("focusSource(evidenceId)", self.app)

    def test_source_links_require_http_url_and_safe_rel(self):
        self.assertIn('parsed.protocol === "http:" || parsed.protocol === "https:"', self.app)
        self.assertIn("if (sourceUrl)", self.app)
        self.assertIn('link.rel = "noopener noreferrer"', self.app)

    def test_four_examples_map_to_relative_static_files(self):
        for query, filename in STATIC_EXAMPLES.items():
            self.assertIn(
                f'{json.dumps(query)}: "demo_responses/{filename}"',
                self.app,
            )
        self.assertNotIn('"/demo_responses/', self.app)

    def test_static_mode_never_uses_public_query_endpoint(self):
        self.assertIn('const staticPath = STATIC_DEMO_RESPONSES[trimmed];', self.app)
        self.assertIn('if (isStaticMode && !staticPath)', self.app)
        self.assertRegex(
            self.app,
            r"const response = isStaticMode\s*\? await window\.fetch\(staticPath, \{ method: \"GET\" \}\)\s*:\s*await window\.fetch\(apiBaseUrl \+ \"/public/rag/query\"",
        )

    def test_static_arbitrary_query_is_honest_and_examples_load_immediately(self):
        self.assertIn(
            "Live arbitrary queries require the local RAG backend. Try one of the four interactive examples above.",
            self.app,
        )
        self.assertRegex(
            self.app,
            r"if \(isStaticMode\) \{\s*submitQuery\(input\.value\);",
        )
        self.assertIn("Static demo &middot; Precomputed outputs from the full RAG pipeline", self.html)
        self.assertIn('staticDemoLabel.hidden = !isStaticMode;', self.app)

    def test_static_responses_use_only_public_contract_and_cited_sources(self):
        public_keys = {"ok", "query", "answer", "sources", "meta"}
        source_keys = {
            "evidence_id", "benchmark_name", "source_title", "source_url",
            "doc_type", "category", "page",
        }
        for query, payload in self.demo_payloads.items():
            self.assertEqual(set(payload), public_keys)
            self.assertTrue(payload["ok"])
            self.assertEqual(payload["query"], query)
            self.assertEqual(set(payload["meta"]), {"request_id", "model", "latency_ms", "status"})
            cited = set(re.findall(r"\[(E\d+)\]", payload["answer"]))
            source_ids = {source["evidence_id"] for source in payload["sources"]}
            self.assertEqual(source_ids, cited)
            for source in payload["sources"]:
                self.assertEqual(set(source), source_keys)
                url = source["source_url"]
                self.assertTrue(url is None or url.startswith(("http://", "https://")))

    def test_static_responses_contain_no_internal_or_debug_fields(self):
        forbidden_keys = {
            "local_path", "score", "reranker_score", "retrieval_score", "prompt",
            "debug", "evidence_text", "text", "provider_payload", "stage_timings",
        }
        for payload in self.demo_payloads.values():
            serialized = json.dumps(payload)
            self.assertNotRegex(serialized, r"(?i)[A-Z]:\\\\|/Users/|/home/")
            self.assertTrue(forbidden_keys.isdisjoint(payload))
            for source in payload["sources"]:
                self.assertTrue(forbidden_keys.isdisjoint(source))

    def test_static_and_live_modes_reuse_safe_renderer_and_static_hides_latency(self):
        self.assertEqual(self.app.count("showAnswer(payload);"), 1)
        self.assertNotIn("innerHTML", self.app)
        self.assertIn("!isStaticMode && Number.isFinite(latencyMs)", self.app)

    def test_loading_and_safe_error_states_are_present(self):
        for message in (
            "Searching benchmark evidence...",
            "Reranking relevant sources...",
            "Generating a grounded answer...",
            "Please check your question and try again.",
            "Too many requests. Please wait a few minutes and try again.",
            "The demo is currently busy. Please try again shortly.",
            "The request took too long. Please try again.",
            "Unable to reach the benchmark assistant.",
        ):
            self.assertIn(message, self.app)

    def test_pipeline_sources_section_is_suppressed_in_presentation(self):
        self.assertIn("function stripTrailingSources(answer)", self.app)
        self.assertRegex(self.app, re.escape("##") + r"\\s\+Sources")
        self.assertIn("stripTrailingSources(answer)", self.app)

    def test_accessibility_and_responsive_rules_exist(self):
        self.assertIn("prefers-reduced-motion", self.css)
        self.assertIn(":focus-visible", self.css)
        self.assertIn("@media (max-width: 680px)", self.css)
        self.assertIn("<main", self.html)
        self.assertIn("<footer", self.html)


if __name__ == "__main__":
    unittest.main()

(function () {
  "use strict";

  const MAX_QUERY_LENGTH = 500;
  const STATIC_DEMO_RESPONSES = Object.freeze({
    "Why is Humanity's Last Exam considered a strong benchmark?": "demo_responses/hle-strength.json",
    "MMLU and MMLU-Pro sound very similar. Why would I choose one over the other?": "demo_responses/mmlu-vs-mmlu-pro.json",
    "I want to evaluate a model's coding ability. Should I use HumanEval, SWE-Bench, or LiveCodeBench-V6?": "demo_responses/coding-benchmarks.json",
    "Which benchmarks look like they are becoming outdated or saturated?": "demo_responses/outdated-saturated.json"
  });
  const STATIC_QUERY_MESSAGE = "Live arbitrary queries require the local RAG backend. Try one of the four interactive examples above.";

  function stripTrailingSources(answer) {
    const normalized = String(answer || "").replace(/\r/g, "");
    return normalized.split(/\n\s*##\s+Sources\s*(?:\n|$)/i)[0].trim();
  }

  function safeHttpUrl(value) {
    if (!value) return null;
    try {
      const parsed = new URL(String(value));
      return parsed.protocol === "http:" || parsed.protocol === "https:" ? parsed.href : null;
    } catch (_error) {
      return null;
    }
  }

  function buildRequestBody(query) {
    return { query: String(query).trim() };
  }

  function errorMessageForStatus(status, backendMessage) {
    const messages = {
      422: "Please check your question and try again.",
      429: "Too many requests. Please wait a few minutes and try again.",
      503: "The demo is currently busy. Please try again shortly.",
      504: "The request took too long. Please try again."
    };
    if (messages[status]) return messages[status];
    if (typeof backendMessage === "string" && backendMessage.length > 0 && backendMessage.length <= 200) {
      return backendMessage;
    }
    return "The benchmark assistant is temporarily unavailable.";
  }

  function friendlyLabel(value) {
    return String(value || "")
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, function (letter) { return letter.toUpperCase(); });
  }

  function friendlyDocType(value) {
    const labels = {
      paper: "Original Paper",
      github_readme: "Official README",
      project_page: "Official Project Page",
      dataset_card: "Official Dataset Card",
      bhi_structured_card: "BHI Structured Metrics"
    };
    return labels[value] || friendlyLabel(value) || "Evidence";
  }

  window.BHI_FRONTEND_UTILS = {
    stripTrailingSources: stripTrailingSources,
    safeHttpUrl: safeHttpUrl,
    buildRequestBody: buildRequestBody,
    errorMessageForStatus: errorMessageForStatus
  };

  document.addEventListener("DOMContentLoaded", function () {
    const config = window.BHI_CONFIG || {};
    const mode = config.mode === "static" ? "static" : "live";
    const isStaticMode = mode === "static";
    const apiBaseUrl = String(config.apiBaseUrl || "http://127.0.0.1:8000").replace(/\/$/, "");

    const form = document.getElementById("query-form");
    const input = document.getElementById("query-input");
    const askButton = document.getElementById("ask-button");
    const retryButton = document.getElementById("retry-button");
    const characterCount = document.getElementById("character-count");
    const exampleButtons = Array.from(document.querySelectorAll(".example-chip"));
    const loadingState = document.getElementById("loading-state");
    const loadingMessage = document.getElementById("loading-message");
    const errorState = document.getElementById("error-state");
    const errorMessage = document.getElementById("error-message");
    const answerSection = document.getElementById("answer-section");
    const answerContent = document.getElementById("answer-content");
    const answerMeta = document.getElementById("answer-meta");
    const sourceList = document.getElementById("source-list");
    const sourceCount = document.getElementById("source-count");
    const staticDemoLabel = document.getElementById("static-demo-label");
    const staticDemoNote = document.getElementById("static-demo-note");

    let active = false;
    let lastQuery = "";
    let loadingTimers = [];

    function updateCharacterCount() {
      characterCount.textContent = input.value.length + " / " + MAX_QUERY_LENGTH;
    }

    function setControlsDisabled(disabled) {
      input.disabled = disabled;
      askButton.disabled = disabled;
      exampleButtons.forEach(function (button) { button.disabled = disabled; });
    }

    function clearLoadingTimers() {
      loadingTimers.forEach(function (timer) { window.clearTimeout(timer); });
      loadingTimers = [];
    }

    function showLoading() {
      clearLoadingTimers();
      if (isStaticMode) {
        loadingMessage.textContent = "Loading a precomputed RAG response...";
        loadingState.hidden = false;
        errorState.hidden = true;
        answerSection.hidden = true;
        return;
      }
      loadingMessage.textContent = "Searching benchmark evidence...";
      loadingState.hidden = false;
      errorState.hidden = true;
      answerSection.hidden = true;
      loadingTimers.push(window.setTimeout(function () {
        loadingMessage.textContent = "Reranking relevant sources...";
      }, 3000));
      loadingTimers.push(window.setTimeout(function () {
        loadingMessage.textContent = "Generating a grounded answer...";
      }, 7500));
    }

    function hideLoading() {
      clearLoadingTimers();
      loadingState.hidden = true;
    }

    function showError(message) {
      hideLoading();
      answerSection.hidden = true;
      errorMessage.textContent = message;
      errorState.hidden = false;
      errorState.scrollIntoView({ behavior: "smooth", block: "center" });
    }

    function focusSource(evidenceId) {
      const card = document.getElementById("source-" + evidenceId);
      if (!card) return;
      document.querySelectorAll(".source-card.is-focused").forEach(function (item) {
        item.classList.remove("is-focused");
      });
      card.classList.add("is-focused");
      card.focus({ preventScroll: true });
      card.scrollIntoView({ behavior: "smooth", block: "center" });
      window.setTimeout(function () { card.classList.remove("is-focused"); }, 1800);
    }

    function appendCitationAwareText(parent, text, availableSourceIds) {
      const citationPattern = /\[(E\d+)\]/gi;
      let cursor = 0;
      let match;
      while ((match = citationPattern.exec(text)) !== null) {
        if (match.index > cursor) {
          parent.appendChild(document.createTextNode(text.slice(cursor, match.index)));
        }
        const evidenceId = match[1].toUpperCase();
        const citation = document.createElement("button");
        citation.type = "button";
        citation.className = "citation-pill";
        citation.textContent = evidenceId;
        citation.setAttribute("aria-label", "View source " + evidenceId);
        if (availableSourceIds.has(evidenceId)) {
          citation.addEventListener("click", function () { focusSource(evidenceId); });
        } else {
          citation.disabled = true;
        }
        parent.appendChild(citation);
        cursor = citationPattern.lastIndex;
      }
      if (cursor < text.length) {
        parent.appendChild(document.createTextNode(text.slice(cursor)));
      }
    }

    function renderAnswer(answer, sourceIds) {
      answerContent.replaceChildren();
      const lines = stripTrailingSources(answer).split("\n");
      let bulletList = null;

      lines.forEach(function (rawLine) {
        const line = rawLine.trim();
        if (!line) {
          bulletList = null;
          return;
        }
        if (/^-\s+/.test(line)) {
          if (!bulletList) {
            bulletList = document.createElement("ul");
            answerContent.appendChild(bulletList);
          }
          const item = document.createElement("li");
          appendCitationAwareText(item, line.replace(/^-\s+/, ""), sourceIds);
          bulletList.appendChild(item);
          return;
        }
        bulletList = null;
        const paragraph = document.createElement("p");
        if (/^Conclusion\s*:/i.test(line) || /^结论\s*[：:]/.test(line)) {
          paragraph.className = "conclusion";
        }
        appendCitationAwareText(paragraph, line, sourceIds);
        answerContent.appendChild(paragraph);
      });
    }

    function renderSources(sources) {
      sourceList.replaceChildren();
      sourceCount.textContent = sources.length + (sources.length === 1 ? " source" : " sources");

      sources.forEach(function (source) {
        const evidenceId = String(source.evidence_id || "").toUpperCase();
        const card = document.createElement("article");
        card.className = "source-card";
        card.id = "source-" + evidenceId;
        card.tabIndex = -1;

        const id = document.createElement("span");
        id.className = "source-id";
        id.textContent = evidenceId;

        const benchmark = document.createElement("h3");
        benchmark.textContent = source.benchmark_name || "Benchmark evidence";

        const title = document.createElement("p");
        title.className = "source-title";
        title.textContent = source.source_title || "Source";

        const details = [friendlyDocType(source.doc_type)];
        if (source.category) details.push(friendlyLabel(source.category));
        if (source.page !== null && source.page !== undefined) details.push("Page " + source.page);
        const detailLine = document.createElement("p");
        detailLine.className = "source-details";
        detailLine.textContent = details.join(" · ");

        card.append(id, benchmark, title, detailLine);

        const sourceUrl = safeHttpUrl(source.source_url);
        if (sourceUrl) {
          const link = document.createElement("a");
          link.className = "source-link";
          link.href = sourceUrl;
          link.target = "_blank";
          link.rel = "noopener noreferrer";
          link.textContent = "View source →";
          card.appendChild(link);
        }
        sourceList.appendChild(card);
      });
    }

    function showAnswer(payload) {
      hideLoading();
      errorState.hidden = true;
      const sources = Array.isArray(payload.sources) ? payload.sources : [];
      const sourceIds = new Set(sources.map(function (source) {
        return String(source.evidence_id || "").toUpperCase();
      }));
      renderSources(sources);
      renderAnswer(payload.answer, sourceIds);

      const latencyMs = Number(payload.meta && payload.meta.latency_ms);
      const seconds = !isStaticMode && Number.isFinite(latencyMs) ? (latencyMs / 1000).toFixed(1) : null;
      answerMeta.textContent = seconds
        ? "Answered in " + seconds + "s · " + sources.length + (sources.length === 1 ? " source" : " sources")
        : sources.length + (sources.length === 1 ? " source" : " sources");
      answerSection.hidden = false;
      answerSection.scrollIntoView({ behavior: "smooth", block: "start" });
    }

    async function submitQuery(query) {
      const trimmed = String(query || "").trim();
      if (active || !trimmed) {
        if (!trimmed) input.focus();
        return;
      }
      if (trimmed.length > MAX_QUERY_LENGTH) {
        showError("Please keep your question to 500 characters or fewer.");
        return;
      }

      active = true;
      lastQuery = trimmed;
      setControlsDisabled(true);
      showLoading();

      try {
        const staticPath = STATIC_DEMO_RESPONSES[trimmed];
        if (isStaticMode && !staticPath) {
          showError(STATIC_QUERY_MESSAGE);
          return;
        }
        const response = isStaticMode
          ? await window.fetch(staticPath, { method: "GET" })
          : await window.fetch(apiBaseUrl + "/public/rag/query", {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify(buildRequestBody(trimmed))
            });

        let payload = null;
        try {
          payload = await response.json();
        } catch (_jsonError) {
          payload = null;
        }

        if (!response.ok) {
          showError(errorMessageForStatus(response.status, payload && payload.message));
          return;
        }
        if (!payload || payload.ok !== true || typeof payload.answer !== "string") {
          showError("The benchmark assistant returned an unexpected response.");
          return;
        }
        showAnswer(payload);
      } catch (_networkError) {
        showError("Unable to reach the benchmark assistant.");
      } finally {
        active = false;
        setControlsDisabled(false);
      }
    }

    input.addEventListener("input", updateCharacterCount);
    input.addEventListener("keydown", function (event) {
      if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
        event.preventDefault();
        form.requestSubmit();
      }
    });
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      submitQuery(input.value);
    });
    retryButton.addEventListener("click", function () { submitQuery(lastQuery); });
    exampleButtons.forEach(function (button) {
      button.addEventListener("click", function () {
        input.value = button.textContent.trim();
        updateCharacterCount();
        if (isStaticMode) {
          submitQuery(input.value);
        } else {
          input.focus();
        }
      });
    });

    staticDemoLabel.hidden = !isStaticMode;
    staticDemoNote.hidden = !isStaticMode;
    updateCharacterCount();
  });
}());

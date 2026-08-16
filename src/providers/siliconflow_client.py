"""Reusable secret-safe SiliconFlow HTTP client foundation."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Any, Callable

import requests
from dotenv import load_dotenv

from .errors import (
    ProviderAuthenticationError,
    ProviderConfigurationError,
    ProviderRateLimitError,
    ProviderRequestError,
    ProviderResponseError,
    ProviderTransientError,
)


DEFAULT_BASE_URL = "https://api.siliconflow.cn/v1"


@dataclass
class ClientStats:
    request_count: int = 0
    retry_count: int = 0
    latency_ms: float = 0.0


class SiliconFlowClient:
    """Small requests-based client used by provider-specific adapters."""

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 90.0,
        max_retries: int = 3,
        backoff_base_seconds: float = 1.0,
        max_backoff_seconds: float = 8.0,
        session: requests.Session | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        # Loads local runtime variables only when no explicit test/runtime key
        # was supplied, without printing or serializing their values.
        if api_key is None:
            load_dotenv()
        self.api_key = api_key or os.getenv("SILICONFLOW_API_KEY")
        if not self.api_key:
            raise ProviderConfigurationError(
                "SILICONFLOW_API_KEY is required for the SiliconFlow provider."
            )
        self.base_url = (base_url or os.getenv("SILICONFLOW_BASE_URL") or DEFAULT_BASE_URL).rstrip("/")
        self.timeout = (float(connect_timeout), float(read_timeout))
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_seconds = max(0.0, float(backoff_base_seconds))
        self.max_backoff_seconds = max(0.0, float(max_backoff_seconds))
        self.session = session or requests.Session()
        self.sleep = sleep
        self.stats = ClientStats()
        self.session.headers.update({
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "BHI-Diagnostic-RAG/Phase-B2",
        })

    def _delay(self, attempt: int, response: requests.Response | None = None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return min(float(retry_after), self.max_backoff_seconds)
                except ValueError:
                    pass
        return min(self.backoff_base_seconds * (2 ** attempt), self.max_backoff_seconds)

    def request_json(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        url = f"{self.base_url}/{path.lstrip('/')}"
        last_status: int | None = None
        for attempt in range(self.max_retries + 1):
            started = time.perf_counter()
            self.stats.request_count += 1
            try:
                response = self.session.request(
                    method=method,
                    url=url,
                    json=payload,
                    timeout=self.timeout,
                )
                self.stats.latency_ms += (time.perf_counter() - started) * 1000.0
            except (requests.ConnectionError, requests.Timeout) as exc:
                self.stats.latency_ms += (time.perf_counter() - started) * 1000.0
                if attempt >= self.max_retries:
                    raise ProviderTransientError(
                        f"SiliconFlow network request failed after {attempt} retries."
                    ) from exc
                self.stats.retry_count += 1
                self.sleep(self._delay(attempt))
                continue

            last_status = response.status_code
            transient = response.status_code == 429 or 500 <= response.status_code <= 599
            if transient and attempt < self.max_retries:
                self.stats.retry_count += 1
                self.sleep(self._delay(attempt, response))
                continue
            if response.status_code == 429:
                raise ProviderRateLimitError(
                    f"SiliconFlow rate limit persisted after {attempt} retries (HTTP 429)."
                )
            if 500 <= response.status_code <= 599:
                raise ProviderTransientError(
                    f"SiliconFlow server error persisted after {attempt} retries (HTTP {response.status_code})."
                )
            if response.status_code in {401, 403}:
                raise ProviderAuthenticationError(
                    f"SiliconFlow credentials were rejected (HTTP {response.status_code})."
                )
            if response.status_code in {400, 404}:
                raise ProviderRequestError(
                    f"SiliconFlow request was rejected (HTTP {response.status_code})."
                )
            if not response.ok:
                raise ProviderRequestError(
                    f"SiliconFlow request failed permanently (HTTP {response.status_code})."
                )
            try:
                parsed = response.json()
            except (ValueError, TypeError) as exc:
                raise ProviderResponseError("SiliconFlow returned invalid JSON.") from exc
            if not isinstance(parsed, dict):
                raise ProviderResponseError("SiliconFlow JSON response must be an object.")
            return parsed
        raise ProviderTransientError(
            f"SiliconFlow request failed after retries (last HTTP status: {last_status})."
        )

    def create_embeddings(self, model: str, texts: list[str], dimension: int) -> dict[str, Any]:
        return self.request_json(
            "POST",
            "/embeddings",
            {"model": model, "input": texts, "encoding_format": "float", "dimensions": dimension},
        )

    def create_rerank(
        self,
        model: str,
        query: str,
        documents: list[str],
        top_n: int,
        *,
        return_documents: bool = False,
    ) -> dict[str, Any]:
        """Call SiliconFlow's documented POST /rerank endpoint."""
        return self.request_json(
            "POST",
            "/rerank",
            {
                "model": model,
                "query": query,
                "documents": documents,
                "top_n": int(top_n),
                "return_documents": bool(return_documents),
            },
        )

    def create_chat_completion(
        self,
        model: str,
        messages: list[dict[str, str]],
        generation_config: dict[str, Any],
    ) -> dict[str, Any]:
        """Call SiliconFlow's OpenAI-compatible chat-completions endpoint."""
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            **generation_config,
        }
        return self.request_json("POST", "/chat/completions", payload)

    def list_models(self) -> dict[str, Any]:
        return self.request_json("GET", "/models")

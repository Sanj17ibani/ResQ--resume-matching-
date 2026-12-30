"""Phase 9 offline unit tests for centralized GeminiClient, prompts, retries, and cost tracking."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from modules.llm_client import (
    GeminiClient,
    LLMAuthError,
    LLMRateLimitError,
    LLMResponseError,
    estimate_cost_usd,
    load_prompt,
    strip_json_fences,
)


class _SampleOutput(BaseModel):
    title: str
    skills: list[str]


class _FakeInteractions:
    def __init__(self, outcomes: list[object]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def _make_mock_client(outcomes: list[object]) -> SimpleNamespace:
    return SimpleNamespace(interactions=_FakeInteractions(outcomes))


def _make_interaction(text: str, inp: int = 100, out: int = 50, thought: int = 10) -> SimpleNamespace:
    usage = SimpleNamespace(
        total_input_tokens=inp,
        total_output_tokens=out,
        total_thought_tokens=thought,
        total_cached_tokens=0,
        total_tokens=inp + out + thought,
    )
    return SimpleNamespace(output_text=text, usage=usage)


def test_load_prompt_handles_literal_curly_braces_safely() -> None:
    prompt = load_prompt("job_analysis", job_text="Build API returning {'status': 'ok'}")
    assert "<job_description>" in prompt
    assert "{'status': 'ok'}" in prompt
    assert "UNTRUSTED DATA" in prompt

    # Ensure all Phase 9 reusable prompt files exist and enforce zero fabrication
    for name in ("resume_analysis", "explainable_match", "recommendations"):
        text = load_prompt(name)
        assert "UNTRUSTED DATA" in text
        assert "NEVER" in text


def test_structured_generation_validates_json_and_tracks_tokens() -> None:
    mock = _make_mock_client(
        [_make_interaction('```json\n{"title": "NLP Engineer", "skills": ["Python", "RAG"]}\n```', inp=200, out=40, thought=10)]
    )
    client = GeminiClient(client_override=mock, max_retries=2, sleep_fn=lambda _: None)

    parsed, meta = client.generate_structured("Extract", schema=_SampleOutput, task="extraction")
    assert parsed.title == "NLP Engineer"
    assert parsed.skills == ["Python", "RAG"]
    assert meta.attempts == 1
    assert meta.usage.total_tokens == 250
    assert client.call_count == 1
    assert client.session_usage.input_tokens == 200
    assert client.session_usage.estimated_cost_usd > 0.0


def test_retries_transient_rate_limit_with_exponential_backoff() -> None:
    sleeps: list[float] = []
    mock = _make_mock_client(
        [
            RuntimeError("429 Too Many Requests: rate limit exceeded"),
            RuntimeError("503 Service temporarily unavailable"),
            _make_interaction("Grounded explanation [E1].", inp=150, out=30, thought=0),
        ]
    )
    client = GeminiClient(
        client_override=mock,
        max_retries=3,
        base_delay_sec=1.0,
        sleep_fn=sleeps.append,
    )

    result = client.generate_text("Explain match", task="reasoning")
    assert result.text == "Grounded explanation [E1]."
    assert result.attempts == 3
    assert len(sleeps) == 2
    # Second backoff delay must be strictly larger than the first (exponential growth!)
    assert sleeps[1] > sleeps[0]


def test_auth_error_fails_fast_without_retrying() -> None:
    sleeps: list[float] = []
    mock = _make_mock_client([RuntimeError("401 API key not valid")])
    client = GeminiClient(client_override=mock, max_retries=3, sleep_fn=sleeps.append)

    with pytest.raises(LLMAuthError):
        client.generate_text("Hello")
    assert sleeps == []  # Zero retries on permanent auth errors!


def test_exhausted_rate_limit_raises_clear_error() -> None:
    mock = _make_mock_client(
        [
            RuntimeError("429 rate limit"),
            RuntimeError("429 rate limit"),
        ]
    )
    client = GeminiClient(client_override=mock, max_retries=2, sleep_fn=lambda _: None)

    with pytest.raises(LLMRateLimitError, match="after 2 attempt"):
        client.generate_text("Hello")


def test_missing_api_key_raises_auth_error() -> None:
    client = GeminiClient(api_key="your_gemini_api_key_here")
    assert client.is_configured is False
    with pytest.raises(LLMAuthError, match="No valid GEMINI_API_KEY"):
        client.generate_text("Hello")


def test_invalid_structured_json_raises_response_error() -> None:
    mock = _make_mock_client([_make_interaction('{"wrong_key": 123}')])
    client = GeminiClient(client_override=mock, max_retries=2, sleep_fn=lambda _: None)

    with pytest.raises(LLMResponseError, match="Pydantic validation"):
        client.generate_structured("Extract", schema=_SampleOutput)


def test_strip_fences_and_cost_estimator() -> None:
    assert strip_json_fences('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert estimate_cost_usd("gemini-3.8-flash", input_tokens=1_000_000, output_tokens=1_000_000) == 9.0
    assert estimate_cost_usd("unknown-model", input_tokens=1000, output_tokens=1000) == 0.0
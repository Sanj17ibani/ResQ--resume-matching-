#centralized gemini api wrapper for: client initislisation,prompt template loader,exact token capture usage & session accumulator, smart retry classifier,cost estimation

from __future__ import annotations

import logging
import random
import re
import time
from pathlib import Path
from typing import Any, Callable, TypeVar

from pydantic import BaseModel, Field, ValidationError

from config.settings import PROJECT_ROOT, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

# Published reference paid-tier pricing (USD per 1M tokens) for cost awareness.
# Free Tier costs $0.00 (subject to rate limits and Google AI Studio terms).
# Always verify current pricing at: https://ai.google.dev/gemini-api/docs/pricing
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    # model_id: (input_usd_per_1m, output_including_thinking_usd_per_1m)
    "gemini-3.8-flash": (1.50, 7.50),       # Standard paid tier rate (effective Jan 1, 2027)
    "gemini-3.5-flash-lite": (0.30, 1.50),  # Approximate budget reference; verify live pricing
}

# Keywords used to classify transient vs. permanent API errors safely across SDK versions
_TRANSIENT_HINTS = ("429", "500", "502", "503", "504", "rate limit", "quota", "timeout", "temporarily unavailable")
_PERMANENT_HINTS = ("401", "403", "404", "400", "api key not valid", "invalid argument", "permission denied")


class LLMClientError(Exception):
    """Base exception for Gemini client errors."""


class LLMAuthError(LLMClientError):
    """Raised when GEMINI_API_KEY is missing or rejected (never retried)."""


class LLMRateLimitError(LLMClientError):
    """Raised when retries are exhausted due to rate limiting or transient server errors."""


class LLMResponseError(LLMClientError):
    """Raised when Gemini returns an empty or schema-invalid response."""


class TokenUsage(BaseModel):
    """Token usage and estimated cost recorded for one or more Gemini calls."""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    thought_tokens: int = Field(default=0, ge=0)
    cached_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    estimated_cost_usd: float = Field(default=0.0, ge=0.0)

    def add(self, other: TokenUsage) -> None:
        """Accumulate another call's token usage into this session total."""
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.thought_tokens += other.thought_tokens
        self.cached_tokens += other.cached_tokens
        self.total_tokens += other.total_tokens
        self.estimated_cost_usd = round(self.estimated_cost_usd + other.estimated_cost_usd, 6)


class LLMCallResult(BaseModel):
    """Standardized response envelope returned by GeminiClient."""

    text: str
    model: str
    usage: TokenUsage = Field(default_factory=TokenUsage)
    attempts: int = Field(default=1, ge=1)
    latency_ms: float = Field(default=0.0, ge=0.0)


def load_prompt(prompt_name: str, **variables: Any) -> str:
    """Load a reusable prompt template from `prompts/<prompt_name>` and format variables.

    Uses plain string replacement per placeholder instead of `str.format()` so literal
    curly braces `{}` inside uploaded resumes or JSON snippets never raise KeyError!
    """
    filename = prompt_name if prompt_name.endswith(".txt") else f"{prompt_name}.txt"
    path = PROJECT_ROOT / "prompts" / filename
    if not path.exists():
        raise FileNotFoundError(f"Prompt template not found: {path}")

    template = path.read_text(encoding="utf-8")
    for key, value in variables.items():
        template = template.replace(f"{{{key}}}", str(value))
    return template


def strip_json_fences(raw_text: str) -> str:
    """Remove optional markdown code fences (```json ... ```) around JSON output."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    return cleaned


def estimate_cost_usd(
    model_name: str,
    input_tokens: int,
    output_tokens: int,
    thought_tokens: int = 0,
) -> float:
    """Estimate paid-tier USD cost using published reference rates (0.0 if unknown model)."""
    rates = MODEL_PRICING_PER_1M.get(model_name)
    if not rates:
        return 0.0
    in_rate, out_rate = rates
    billable_out = output_tokens + thought_tokens
    cost = (input_tokens / 1_000_000) * in_rate + (billable_out / 1_000_000) * out_rate
    return round(cost, 6)


def _extract_usage(interaction: Any, model_name: str) -> TokenUsage:
    """Safely read official Interactions API `usage` token counts."""
    raw_usage = getattr(interaction, "usage", None)
    if raw_usage is None:
        return TokenUsage()

    def _get_int(field: str) -> int:
        val = getattr(raw_usage, field, None)
        if val is None and isinstance(raw_usage, dict):
            val = raw_usage.get(field)
        return int(val or 0)

    input_toks = _get_int("total_input_tokens")
    output_toks = _get_int("total_output_tokens")
    thought_toks = _get_int("total_thought_tokens")
    cached_toks = _get_int("total_cached_tokens")
    total_toks = _get_int("total_tokens") or (input_toks + output_toks + thought_toks)

    return TokenUsage(
        input_tokens=input_toks,
        output_tokens=output_toks,
        thought_tokens=thought_toks,
        cached_tokens=cached_toks,
        total_tokens=total_toks,
        estimated_cost_usd=estimate_cost_usd(
            model_name=model_name,
            input_tokens=input_toks,
            output_tokens=output_toks,
            thought_tokens=thought_toks,
        ),
    )


def _is_permanent_error(exc: Exception) -> bool:
    """Return True for errors that will never succeed on retry (bad key, invalid input)."""
    msg = str(exc).lower()
    return any(hint in msg for hint in _PERMANENT_HINTS)


def _is_transient_error(exc: Exception) -> bool:
    """Return True for retryable rate-limit, quota, timeout, or 5xx server errors."""
    msg = str(exc).lower()
    return any(hint in msg for hint in _TRANSIENT_HINTS)


class GeminiClient:
    """Reusable, testable Google Gemini Interactions API client with retries and telemetry."""

    def __init__(
        self,
        api_key: str | None = None,
        extraction_model: str | None = None,
        reasoning_model: str | None = None,
        max_retries: int = 3,
        base_delay_sec: float = 1.0,
        client_override: Any | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        settings = get_settings()
        self.api_key = (api_key if api_key is not None else settings.gemini_api_key).strip()
        self.extraction_model = extraction_model or settings.gemini_extraction_model
        self.reasoning_model = reasoning_model or settings.gemini_reasoning_model
        self.max_retries = max(1, max_retries)
        self.base_delay_sec = max(0.0, base_delay_sec)
        self._client = client_override
        self._sleep = sleep_fn
        self.session_usage = TokenUsage()
        self.call_count = 0

    @property
    def is_configured(self) -> bool:
        """True if a mock client is injected or a non-placeholder API key exists."""
        if self._client is not None:
            return True
        return bool(self.api_key) and self.api_key != "your_gemini_api_key_here"

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.is_configured:
            raise LLMAuthError(
                "No valid GEMINI_API_KEY configured. Add your key to `.env` "
                "(get a free key at https://aistudio.google.com/apikey)."
            )
        from google import genai

        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _invoke_with_retry(
        self,
        model: str,
        prompt: str,
        response_format: dict[str, Any] | None = None,
    ) -> LLMCallResult:
        """Call `client.interactions.create` with exponential backoff + jitter."""
        client = self._get_client()
        kwargs: dict[str, Any] = {"model": model, "input": prompt}
        if response_format is not None:
            kwargs["response_format"] = response_format

        start_time = time.perf_counter()
        last_error: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            try:
                interaction = client.interactions.create(**kwargs)
                output_text = (getattr(interaction, "output_text", "") or "").strip()
                if not output_text:
                    raise LLMResponseError(f"Gemini model '{model}' returned an empty response.")

                usage = _extract_usage(interaction, model_name=model)
                latency_ms = round((time.perf_counter() - start_time) * 1000, 1)

                self.session_usage.add(usage)
                self.call_count += 1
                logger.info(
                    "Gemini call ok | model=%s | attempts=%d | tokens=%d | latency_ms=%.1f",
                    model,
                    attempt,
                    usage.total_tokens,
                    latency_ms,
                )
                return LLMCallResult(
                    text=output_text,
                    model=model,
                    usage=usage,
                    attempts=attempt,
                    latency_ms=latency_ms,
                )

            except LLMResponseError:
                raise
            except Exception as exc:
                last_error = exc
                if _is_permanent_error(exc):
                    raise LLMAuthError(
                        f"Permanent Gemini API error ({exc.__class__.__name__}): {exc}"
                    ) from exc

                if attempt < self.max_retries and _is_transient_error(exc):
                    jitter = random.uniform(0.0, 0.25 * self.base_delay_sec)
                    delay = self.base_delay_sec * (2 ** (attempt - 1)) + jitter
                    logger.warning(
                        "Transient Gemini error (attempt %d/%d), retrying in %.2fs: %s",
                        attempt,
                        self.max_retries,
                        delay,
                        exc.__class__.__name__,
                    )
                    self._sleep(delay)
                    continue

                raise LLMRateLimitError(
                    f"Gemini call failed after {attempt} attempt(s): {exc.__class__.__name__}: {exc}"
                ) from exc

        raise LLMRateLimitError(f"Gemini call failed after {self.max_retries} attempts: {last_error}")

    def generate_text(
        self,
        prompt: str,
        task: str = "reasoning",
        model_override: str | None = None,
    ) -> LLMCallResult:
        """Generate grounded plain-text output (uses reasoning model by default)."""
        model = model_override or (
            self.extraction_model if task == "extraction" else self.reasoning_model
        )
        return self._invoke_with_retry(model=model, prompt=prompt)

    def generate_structured(
        self,
        prompt: str,
        schema: type[T],
        task: str = "extraction",
        model_override: str | None = None,
    ) -> tuple[T, LLMCallResult]:
        """Generate JSON strictly constrained to a Pydantic schema and validate it."""
        model = model_override or (
            self.extraction_model if task == "extraction" else self.reasoning_model
        )
        response_format = {
            "type": "text",
            "mime_type": "application/json",
            "schema": schema.model_json_schema(),
        }
        result = self._invoke_with_retry(
            model=model,
            prompt=prompt,
            response_format=response_format,
        )
        cleaned_json = strip_json_fences(result.text)
        try:
            parsed = schema.model_validate_json(cleaned_json)
        except ValidationError as exc:
            raise LLMResponseError(
                f"Gemini output failed Pydantic validation for {schema.__name__}: {exc}"
            ) from exc
        return parsed, result

    def reset_usage(self) -> None:
        """Reset session token counters and call count."""
        self.session_usage = TokenUsage()
        self.call_count = 0
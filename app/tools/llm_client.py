"""OpenAI-compatible NVIDIA NIM client wrapper."""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from collections.abc import Generator, Iterable
from typing import Any, TypeVar

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

from app.core.config import Settings, get_settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_CALL_LOCK = threading.Lock()
_LAST_CALL_AT = 0.0


class LLMCallError(RuntimeError):
    """Raised when the LLM API remains unavailable after retries."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        original_error: Exception | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.original_error = original_error

    @property
    def is_rate_limited(self) -> bool:
        return self.status_code == 429 or "429" in str(self)


class LLMClient:
    """Reusable wrapper around NVIDIA NIM's OpenAI-compatible API."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.client = OpenAI(
            api_key=self.settings.require_nvidia_key(),
            base_url=self.settings.nvidia_base_url,
            timeout=self.settings.request_timeout_seconds,
            max_retries=0,
        )
        self.model = self.settings.nvidia_model

    def complete(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, str] | None = None,
    ) -> str:
        """Run a non-streaming chat completion with retry handling."""

        retries = self.settings.llm_max_retries
        last_error: Exception | None = None
        last_status: int | None = None
        for attempt in range(retries + 1):
            try:
                self._respect_rate_limit()
                kwargs: dict[str, Any] = {
                    "model": self.model,
                    "messages": messages,
                    "temperature": self.settings.llm_temperature
                    if temperature is None
                    else temperature,
                    "max_tokens": self.settings.llm_max_tokens
                    if max_tokens is None
                    else max_tokens,
                }
                if response_format:
                    kwargs["response_format"] = response_format

                response = self.client.chat.completions.create(**kwargs)
                content = response.choices[0].message.content or ""
                return content.strip()
            except OpenAIError as exc:
                last_error = exc
                last_status = getattr(exc, "status_code", None)
                sleep_seconds = self._retry_sleep_seconds(attempt, exc)
                logger.warning(
                    "LLM call failed on attempt %s/%s status=%s; retrying in %.1fs: %s",
                    attempt + 1,
                    retries + 1,
                    last_status,
                    sleep_seconds if attempt < retries else 0,
                    exc,
                )
                if attempt < retries:
                    time.sleep(sleep_seconds)

        raise LLMCallError(
            f"LLM call failed after {retries + 1} attempts: {last_error}",
            status_code=last_status,
            original_error=last_error,
        )

    def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> Generator[str, None, None]:
        """Stream response text chunks."""

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.settings.llm_temperature if temperature is None else temperature,
            max_tokens=self.settings.llm_max_tokens if max_tokens is None else max_tokens,
            stream=True,
        )
        for chunk in response:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            if delta and delta.content:
                yield delta.content

    def complete_json(
        self,
        messages: list[dict[str, str]],
        *,
        schema: type[T] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> T | dict[str, Any]:
        """Ask for JSON and parse the response into a dict or Pydantic model."""

        response_format = {"type": "json_object"} if self.settings.llm_use_response_format else None
        try:
            text = self.complete(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                response_format=response_format,
            )
        except LLMCallError as exc:
            if exc.is_rate_limited or not response_format:
                raise
            logger.info("Retrying JSON request without response_format after status=%s.", exc.status_code)
            text = self.complete(messages, temperature=temperature, max_tokens=max_tokens)

        data = parse_json_object(text)
        if schema is None:
            return data

        try:
            return schema.model_validate(data)
        except ValidationError as exc:
            logger.warning("JSON response failed schema validation: %s", exc)
            raise

    @staticmethod
    def messages(system_prompt: str, user_prompt: str) -> list[dict[str, str]]:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

    def _respect_rate_limit(self) -> None:
        global _LAST_CALL_AT

        if self.settings.llm_min_interval_seconds <= 0:
            return

        with _CALL_LOCK:
            now = time.monotonic()
            elapsed = now - _LAST_CALL_AT
            wait_seconds = self.settings.llm_min_interval_seconds - elapsed
            if wait_seconds > 0:
                time.sleep(wait_seconds)
            _LAST_CALL_AT = time.monotonic()

    def _retry_sleep_seconds(self, attempt: int, exc: OpenAIError) -> float:
        retry_after = self._retry_after_seconds(exc)
        if retry_after is not None:
            return min(retry_after, self.settings.llm_retry_max_seconds)

        status_code = getattr(exc, "status_code", None)
        base = self.settings.llm_retry_base_seconds if status_code == 429 else 1.0
        jitter = random.uniform(0.0, 0.75)
        return min(base * (2**attempt) + jitter, self.settings.llm_retry_max_seconds)

    @staticmethod
    def _retry_after_seconds(exc: OpenAIError) -> float | None:
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", None)
        if not headers:
            return None
        value = headers.get("retry-after") or headers.get("Retry-After")
        if not value:
            return None
        try:
            return float(value)
        except ValueError:
            return None


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object, tolerating accidental prose around it."""

    try:
        value = json.loads(text)
        if isinstance(value, dict):
            return value
    except json.JSONDecodeError:
        pass

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"Model response did not contain a JSON object: {text[:500]}")

    return json.loads(text[start : end + 1])


def compact_json(value: Any) -> str:
    """Serialize prompt context without noisy whitespace."""

    def default(obj: Any) -> Any:
        if isinstance(obj, BaseModel):
            return obj.model_dump()
        if isinstance(obj, set):
            return sorted(obj)
        raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")

    return json.dumps(value, ensure_ascii=True, default=default, separators=(",", ":"))


def first_non_empty(items: Iterable[str]) -> str:
    for item in items:
        cleaned = item.strip()
        if cleaned:
            return cleaned
    return ""

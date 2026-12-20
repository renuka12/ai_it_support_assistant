"""Thin wrapper around the OpenAI SDK used for intent parsing and grounded response writing."""

from __future__ import annotations

import logging
from typing import Any, TypeVar

import openai
from pydantic import BaseModel

from ..config import Settings

logger = logging.getLogger(__name__)
ModelT = TypeVar("ModelT", bound=BaseModel)


class LLMError(RuntimeError):
    """Error raised for any problem talking to the AI model (no key, no internet, quota, refusal...)."""


class OpenAIClient:
    """Small helper that talks to OpenAI's AI models."""
    def __init__(self, settings: Settings, client: openai.OpenAI | None = None) -> None:
        """Connect to OpenAI using the API key from the environment (OPENAI_API_KEY)."""
        self._settings = settings
        # Reads OPENAI_API_KEY (and optionally OPENAI_BASE_URL / OPENAI_ORG_ID) from the environment.
        self._client = client or openai.OpenAI(timeout=settings.llm_timeout_seconds, max_retries=2)

    def _request_options(self) -> dict[str, Any]:
        """The settings sent with every request: which model, maximum answer length and (optionally) temperature."""
        options: dict[str, Any] = {
            "model": self._settings.openai_model,
            "max_completion_tokens": self._settings.llm_max_tokens,
        }
        if self._settings.llm_temperature is not None:
            options["temperature"] = self._settings.llm_temperature
        return options

    @staticmethod
    def _messages(system: str, prompt: str) -> list[dict[str, str]]:
        """Package the instructions ('system') and the question ('user') in the format OpenAI expects."""
        return [{"role": "system", "content": system}, 
                {"role": "user", "content": prompt}]

    def _call(self, method: Any, **kwargs: Any) -> Any:
        """Send a request to OpenAI and translate any failure into a clear, friendly LLMError."""
        try:
            return method(**self._request_options(), **kwargs)
        except openai.AuthenticationError as exc:
            raise LLMError("OpenAI credentials are missing or invalid.") from exc
        except openai.RateLimitError as exc:
            raise LLMError("The language model is rate limited or out of quota right now.") from exc
        except openai.NotFoundError as exc:
            raise LLMError(f"Model '{self._settings.openai_model}' was not found or is not available.") from exc
        except openai.LengthFinishReasonError as exc:
            raise LLMError("The language model response was cut off.") from exc
        except openai.ContentFilterFinishReasonError as exc:
            raise LLMError("The language model's content filter blocked this request.") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"The language model returned an error ({exc.status_code}).") from exc
        except openai.APIConnectionError as exc:
            raise LLMError("Could not reach the language model service.") from exc

    def parse(self, *, system: str, prompt: str, output_model: type[ModelT]) -> ModelT:
        """Ask the AI to fill in a fixed form (structured output) instead of writing free text."""
        completion = self._call(self._client.chat.completions.parse,
                                messages=self._messages(system, prompt), response_format=output_model)
        message = completion.choices[0].message
        if message.refusal:
            raise LLMError("The language model declined this request.")
        if message.parsed is None:
            raise LLMError("The language model returned no structured output.")
        return message.parsed

    def complete(self, *, system: str, prompt: str) -> str:
        """Ask the AI for a normal written answer and return its text."""
        completion = self._call(self._client.chat.completions.create, messages=self._messages(system, prompt))
        choice = completion.choices[0]
        if choice.finish_reason == "length":
            raise LLMError("The language model response was cut off.")
        text = (choice.message.content or "").strip()
        if not text:
            raise LLMError("The language model returned an empty response.")
        return text

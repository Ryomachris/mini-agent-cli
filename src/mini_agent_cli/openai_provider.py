"""Synchronous text generation with the OpenAI Responses API."""

from collections.abc import Sequence

import openai
from openai.types.responses import ResponseInputParam

from .config import Config
from .llm import (
    LLMAPIError,
    LLMAuthenticationError,
    LLMResponse,
    LLMTimeoutError,
    Message,
)


class OpenAIProvider:
    def __init__(self, config: Config, *, client: openai.OpenAI | None = None) -> None:
        self._model = config.model
        if client is None:
            client = openai.OpenAI(
                api_key=config.api_key,
                # Passing None would let the SDK re-read OPENAI_BASE_URL.
                base_url=config.base_url or "https://api.openai.com/v1",
                timeout=60.0,
                max_retries=0,
            )
        self._client = client

    def generate(self, messages: Sequence[Message]) -> LLMResponse:
        if not messages or any(not message.content.strip() for message in messages):
            raise ValueError("Provide at least one message and use nonblank content.")

        request_input: ResponseInputParam = [
            {"role": message.role, "content": message.content} for message in messages
        ]
        try:
            response = self._client.responses.create(
                model=self._model,
                input=request_input,
                stream=False,
                store=False,
            )
        except openai.AuthenticationError:
            raise LLMAuthenticationError(
                "Authentication failed. Check OPENAI_API_KEY."
            ) from None
        except openai.APITimeoutError:
            raise LLMTimeoutError("The LLM request timed out. Try again.") from None
        except openai.APIConnectionError:
            raise LLMAPIError(
                "Connection failed. Check your network and OPENAI_BASE_URL."
            ) from None
        except openai.RateLimitError:
            raise LLMAPIError("Rate limit reached. Try again later.") from None
        except (openai.NotFoundError, openai.PermissionDeniedError):
            raise LLMAPIError(
                "Check OPENAI_MODEL, model access and OPENAI_BASE_URL."
            ) from None
        except openai.APIError:
            raise LLMAPIError("The LLM request failed.") from None

        if response.status != "completed":
            raise LLMAPIError("The LLM response did not complete.")
        text = response.output_text
        if not text.strip():
            raise LLMAPIError("The LLM response did not contain usable text.")
        return LLMResponse(text=text)

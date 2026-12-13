"""Synchronous text and tool requests with the OpenAI Responses API."""

import json
from collections.abc import Sequence
from copy import deepcopy
from typing import Never

import openai
from openai.types.responses import FunctionToolParam, Response, ResponseInputParam

from .config import Config
from .llm import (
    LLMAPIError,
    LLMAuthenticationError,
    LLMResponse,
    LLMTimeoutError,
    Message,
    ToolCall,
)
from .tool_types import ToolDefinition


def _to_function_tool(definition: ToolDefinition) -> FunctionToolParam:
    parameters = deepcopy(definition["parameters"])
    properties = parameters["properties"]
    for field in properties.values():
        field.pop("default", None)
    if definition["name"] == "execute" and "argv" in properties:
        argv = properties["argv"]
        if "prefixItems" in argv:
            # Only the program name must be nonblank. Later arguments may be empty.
            del argv["prefixItems"]
            argv["description"] = "The first item must be a nonblank program name."
    return {
        "type": "function",
        "name": definition["name"],
        "description": definition["description"],
        "parameters": dict(parameters),
        "strict": False,
    }


def _reject_constant(value: str) -> Never:
    # Python's JSON decoder accepts NaN and infinities by default.
    raise ValueError("Invalid JSON constant.")


def _parse_tool_calls(
    response: Response, advertised_names: set[str]
) -> tuple[ToolCall, ...]:
    calls: list[ToolCall] = []
    seen_ids: set[str] = set()
    for item in response.output:
        if item.type != "function_call":
            continue
        if item.status not in (None, "completed"):
            raise LLMAPIError("The tool call did not complete.")
        # The SDK can construct output items with missing required fields.
        call_id = getattr(item, "call_id", None)
        name = getattr(item, "name", None)
        raw = getattr(item, "arguments", None)
        if not isinstance(call_id, str) or not call_id.strip():
            raise LLMAPIError("Tool call requires a nonblank call_id.")
        if call_id in seen_ids:
            raise LLMAPIError("Duplicate tool call ID.")
        seen_ids.add(call_id)
        if not isinstance(name, str) or not name.strip():
            raise LLMAPIError("Tool call requires a nonblank name.")
        if name not in advertised_names:
            raise LLMAPIError("The model requested an unadvertised tool.")
        if not isinstance(raw, str):
            raise LLMAPIError("Tool call arguments must be a JSON string.")
        try:
            arguments = json.loads(raw, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            raise LLMAPIError("Tool call arguments contain invalid JSON.") from None
        if not isinstance(arguments, dict):
            raise LLMAPIError("Tool call arguments must be a JSON object.")
        calls.append(ToolCall(call_id, name, arguments))
    return tuple(calls)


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

    def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] | None = None,
    ) -> LLMResponse:
        if not messages or any(not message.content.strip() for message in messages):
            raise ValueError("Provide at least one message and use nonblank content.")

        request_input: ResponseInputParam = [
            {"role": message.role, "content": message.content} for message in messages
        ]
        functions = [_to_function_tool(tool) for tool in tools or ()]
        advertised_names = {function["name"] for function in functions}
        try:
            response = self._client.responses.create(
                model=self._model,
                input=request_input,
                tools=functions or openai.omit,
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
        calls = _parse_tool_calls(response, advertised_names)
        if not text.strip() and not calls:
            raise LLMAPIError("The LLM response did not contain usable text.")
        return LLMResponse(text=text, tool_calls=calls)

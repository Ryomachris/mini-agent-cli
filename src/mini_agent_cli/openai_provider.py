"""Synchronous text and tool requests with the OpenAI Responses API."""

import json
from collections.abc import Sequence
from copy import deepcopy
from typing import Never, cast

import openai
from openai.types.responses import FunctionToolParam, Response, ResponseStreamEvent
from openai.types.responses.response_input_param import ResponseInputItemParam

from .config import Config
from .llm import (
    AgentStep,
    HistoryItem,
    LLMAPIError,
    LLMAuthenticationError,
    LLMResponse,
    LLMTimeoutError,
    Message,
    TextDeltaHandler,
    TokenUsage,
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


def _append_step(request_input: list[ResponseInputItemParam], step: AgentStep) -> None:
    # Replay our SDK output snapshots in order, including reasoning and phase.
    for item in step.response.provider_items:
        request_input.append(cast(ResponseInputItemParam, item))
    for output in step.outputs:
        request_input.append(
            {
                "type": "function_call_output",
                "call_id": output.call_id,
                "output": output.output,
            }
        )


def _parse_usage(response: Response) -> TokenUsage | None:
    usage = response.usage
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    if (
        type(input_tokens) is int
        and type(output_tokens) is int
        and input_tokens >= 0
        and output_tokens >= 0
    ):
        return TokenUsage(input_tokens, output_tokens)
    return None


def _consume_stream(
    stream: openai.Stream[ResponseStreamEvent],
    on_text_delta: TextDeltaHandler,
) -> Response:
    completed: Response | None = None
    with stream:
        for event in stream:
            event_type = getattr(event, "type", None)
            if event_type == "response.output_text.delta":
                delta = getattr(event, "delta", None)
                if not isinstance(delta, str):
                    raise LLMAPIError("The LLM stream was malformed.")
                if delta:
                    try:
                        on_text_delta(delta)
                    except Exception:
                        # Stream observers must never abort generation or corrupt state.
                        pass
            elif event_type == "response.completed":
                response = getattr(event, "response", None)
                if completed is not None or not isinstance(response, Response):
                    raise LLMAPIError("The LLM stream was malformed.")
                completed = response
            elif event_type in ("response.failed", "response.incomplete", "error"):
                raise LLMAPIError("The LLM response did not complete.")
    if completed is None:
        raise LLMAPIError("The LLM response did not complete.")
    return completed


def _parse_response(response: Response, advertised_names: set[str]) -> LLMResponse:
    # The SDK can return partially populated models even after HTTP 200.
    # Its output_text accessor traverses message content and joins text blocks.
    try:
        if response.status != "completed":
            raise LLMAPIError("The LLM response did not complete.")
        text = response.output_text
        calls = _parse_tool_calls(response, advertised_names)
    except (AttributeError, TypeError):
        raise LLMAPIError("The LLM response was malformed.") from None
    if not text.strip() and not calls:
        raise LLMAPIError("The LLM response did not contain usable text.")
    items = (
        tuple(
            item.model_dump(mode="json", by_alias=True, exclude_unset=True)
            for item in response.output
        )
        if calls
        else ()
    )
    return LLMResponse(
        text=text,
        tool_calls=calls,
        provider_items=items,
        usage=_parse_usage(response),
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

    def generate(
        self,
        messages: Sequence[HistoryItem],
        *,
        tools: Sequence[ToolDefinition] | None = None,
        steps: Sequence[AgentStep] = (),
        on_text_delta: TextDeltaHandler | None = None,
    ) -> LLMResponse:
        if (
            not messages
            or not any(isinstance(item, Message) for item in messages)
            or any(
                isinstance(item, Message) and not item.content.strip()
                for item in messages
            )
        ):
            raise ValueError("Provide at least one message and use nonblank content.")

        request_input: list[ResponseInputItemParam] = []
        for entry in messages:
            if isinstance(entry, Message):
                request_input.append({"role": entry.role, "content": entry.content})
            else:
                _append_step(request_input, entry)
        for step in steps:
            _append_step(request_input, step)
        functions = [_to_function_tool(tool) for tool in tools or ()]
        advertised_names = {function["name"] for function in functions}
        try:
            if on_text_delta is None:
                response = self._client.responses.create(
                    model=self._model,
                    input=request_input,
                    tools=functions or openai.omit,
                    stream=False,
                    store=False,
                )
            else:
                stream = self._client.responses.create(
                    model=self._model,
                    input=request_input,
                    tools=functions or openai.omit,
                    stream=True,
                    store=False,
                )
                try:
                    response = _consume_stream(stream, on_text_delta)
                except (ValueError, TypeError, AttributeError):
                    raise LLMAPIError("The LLM stream was malformed.") from None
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

        return _parse_response(response, advertised_names)

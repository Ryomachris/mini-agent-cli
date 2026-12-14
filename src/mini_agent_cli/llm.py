"""Provider-independent model generation contract."""

from __future__ import annotations

import inspect
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol, TypeGuard

from .tool_types import ToolDefinition

type MessageRole = Literal["system", "user", "assistant"]
type TextDeltaHandler = Callable[[str], None]


@dataclass(frozen=True)
class Message:
    role: MessageRole
    content: str


@dataclass(frozen=True)
class ToolCall:
    """An untrusted request from the model, with decoded JSON arguments."""

    call_id: str
    name: str
    arguments: dict[str, object]


@dataclass(frozen=True)
class TokenUsage:
    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def __add__(self, other: TokenUsage) -> TokenUsage:
        return TokenUsage(
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
        )


@dataclass(frozen=True)
class LLMResponse:
    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    # Opaque replay data owned by the provider that produced this response.
    provider_items: tuple[dict[str, object], ...] = field(
        default=(), repr=False, compare=False
    )
    usage: TokenUsage | None = None


@dataclass(frozen=True)
class ToolOutput:
    """A JSON string correlated with one model request for a tool."""

    call_id: str
    output: str


@dataclass(frozen=True)
class AgentStep:
    response: LLMResponse
    outputs: tuple[ToolOutput, ...]


type HistoryItem = Message | AgentStep


class LLMError(Exception):
    """Base class for model provider failures."""


class LLMAuthenticationError(LLMError):
    """The service rejected the credentials."""


class LLMTimeoutError(LLMError):
    """The request timed out."""


class LLMAPIError(LLMError):
    """The request failed or returned an unusable response."""


class LLMProvider(Protocol):
    def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] | None = None,
    ) -> LLMResponse:
        """Generate text or tool requests synchronously without running tools."""
        ...


class AgentProvider(Protocol):
    def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition],
        steps: Sequence[AgentStep],
    ) -> LLMResponse:
        """Continue the original task using all completed steps in order."""
        ...


class SessionProvider(Protocol):
    def generate(
        self,
        messages: Sequence[HistoryItem],
        *,
        tools: Sequence[ToolDefinition],
        steps: Sequence[AgentStep],
    ) -> LLMResponse:
        """Continue a session using committed history and current-turn steps."""
        ...


class StreamingLLMProvider(Protocol):
    def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] | None = None,
        on_text_delta: TextDeltaHandler | None = None,
    ) -> LLMResponse:
        """Generate text or tool requests, optionally streaming text deltas."""
        ...


class StreamingAgentProvider(Protocol):
    def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition],
        steps: Sequence[AgentStep],
        on_text_delta: TextDeltaHandler | None = None,
    ) -> LLMResponse:
        """Continue a task in order, optionally streaming text deltas."""
        ...


class StreamingSessionProvider(Protocol):
    def generate(
        self,
        messages: Sequence[HistoryItem],
        *,
        tools: Sequence[ToolDefinition],
        steps: Sequence[AgentStep],
        on_text_delta: TextDeltaHandler | None = None,
    ) -> LLMResponse:
        """Continue a session in order, optionally streaming text deltas."""
        ...


def _supports_text_delta(provider: object) -> bool:
    generate = getattr(provider, "generate", None)
    if not callable(generate):
        return False
    try:
        parameters = inspect.signature(generate).parameters
    except (TypeError, ValueError):
        return False
    return "on_text_delta" in parameters or any(
        parameter.kind is inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )


def supports_streaming_llm(provider: LLMProvider) -> TypeGuard[StreamingLLMProvider]:
    return _supports_text_delta(provider)


def supports_streaming_agent(
    provider: AgentProvider,
) -> TypeGuard[StreamingAgentProvider]:
    return _supports_text_delta(provider)


def supports_streaming_session(
    provider: SessionProvider,
) -> TypeGuard[StreamingSessionProvider]:
    return _supports_text_delta(provider)

"""Provider-independent model generation contract."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal, Protocol

from .tool_types import ToolDefinition

type MessageRole = Literal["system", "user", "assistant"]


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
class LLMResponse:
    text: str
    tool_calls: tuple[ToolCall, ...] = ()
    # Opaque replay data owned by the provider that produced this response.
    provider_items: tuple[dict[str, object], ...] = field(
        default=(), repr=False, compare=False
    )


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

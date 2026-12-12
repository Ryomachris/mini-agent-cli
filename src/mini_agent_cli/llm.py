"""Provider-independent text generation contract."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

type MessageRole = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    role: MessageRole
    content: str


@dataclass(frozen=True)
class LLMResponse:
    text: str


class LLMError(Exception):
    """Base class for model provider failures."""


class LLMAuthenticationError(LLMError):
    """The service rejected the credentials."""


class LLMTimeoutError(LLMError):
    """The request timed out."""


class LLMAPIError(LLMError):
    """The request failed or returned no usable text."""


class LLMProvider(Protocol):
    def generate(self, messages: Sequence[Message]) -> LLMResponse:
        """Generate text synchronously from a nonempty sequence of messages."""
        ...

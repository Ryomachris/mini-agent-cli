"""In-memory conversation with a synchronous model provider."""

from collections.abc import Sequence

from .llm import (
    LLMProvider,
    LLMResponse,
    Message,
    TextDeltaHandler,
    TokenUsage,
    supports_streaming_llm,
)


class Conversation:
    def __init__(
        self,
        provider: LLMProvider,
        *,
        system_message: str | None = None,
        initial_messages: Sequence[Message] | None = None,
        initial_usage: TokenUsage | None = None,
    ) -> None:
        if system_message is not None and initial_messages is not None:
            raise ValueError("Cannot specify both system_message and initial_messages.")
        if system_message is not None and not system_message.strip():
            raise ValueError("System message must not be blank.")
        self._provider = provider
        self._system_message = (
            Message("system", system_message) if system_message is not None else None
        )
        self._messages: list[Message] = []
        self._total_usage: TokenUsage | None = None
        if initial_messages is not None:
            loaded: list[Message] = []
            for index, message in enumerate(initial_messages):
                if not message.content.strip():
                    raise ValueError("Initial messages must not be blank.")
                if message.role == "system":
                    if index != 0:
                        raise ValueError(
                            "System message is only allowed at the start of history."
                        )
                    self._system_message = message
                loaded.append(message)
            self._messages = loaded
            self._total_usage = initial_usage
        else:
            self.clear()
            self._total_usage = initial_usage

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    @property
    def total_usage(self) -> TokenUsage | None:
        return self._total_usage

    def turn_count(self) -> int:
        return sum(1 for message in self._messages if message.role == "user")

    def send(
        self, text: str, *, on_text_delta: TextDeltaHandler | None = None
    ) -> LLMResponse:
        if not text.strip():
            raise ValueError("Message must not be blank.")

        user = Message("user", text)
        provider = self._provider
        if on_text_delta is not None and supports_streaming_llm(provider):
            response = provider.generate(
                (*self._messages, user), on_text_delta=on_text_delta
            )
        else:
            response = provider.generate((*self._messages, user))
        self._messages.extend((user, Message("assistant", response.text)))
        if response.usage is not None:
            self._total_usage = (
                response.usage
                if self._total_usage is None
                else self._total_usage + response.usage
            )
        return response

    def clear(self) -> None:
        self._messages.clear()
        if self._system_message is not None:
            self._messages.append(self._system_message)
        self._total_usage = None

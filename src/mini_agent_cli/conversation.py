"""In-memory conversation with a synchronous model provider."""

from .llm import LLMProvider, LLMResponse, Message


class Conversation:
    def __init__(
        self, provider: LLMProvider, *, system_message: str | None = None
    ) -> None:
        if system_message is not None and not system_message.strip():
            raise ValueError("System message must not be blank.")
        self._provider = provider
        self._system_message = (
            Message("system", system_message) if system_message is not None else None
        )
        self._messages: list[Message] = []
        self.clear()

    @property
    def messages(self) -> tuple[Message, ...]:
        return tuple(self._messages)

    def send(self, text: str) -> LLMResponse:
        if not text.strip():
            raise ValueError("Message must not be blank.")

        user = Message("user", text)
        response = self._provider.generate((*self._messages, user))
        self._messages.extend((user, Message("assistant", response.text)))
        return response

    def clear(self) -> None:
        self._messages.clear()
        if self._system_message is not None:
            self._messages.append(self._system_message)

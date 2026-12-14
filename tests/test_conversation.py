from collections.abc import Sequence

import pytest

from mini_agent_cli.conversation import Conversation
from mini_agent_cli.llm import (
    LLMError,
    LLMResponse,
    LLMTimeoutError,
    Message,
    TextDeltaHandler,
)
from mini_agent_cli.tool_types import ToolDefinition


class FakeProvider:
    def __init__(self, *results: LLMResponse | LLMError) -> None:
        self.results = iter(results)
        self.calls: list[tuple[Message, ...]] = []

    def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] | None = None,
    ) -> LLMResponse:
        assert tools is None
        self.calls.append(tuple(messages))
        result = next(self.results)
        if isinstance(result, LLMError):
            raise result
        return result


def test_turns_and_snapshots() -> None:
    answer = LLMResponse("[bold]\n    code\x1b")
    provider = FakeProvider(answer, LLMResponse("Done"))
    chat = Conversation(provider, system_message="Help")
    other = Conversation(provider)
    system = Message("system", "Help")
    initial = chat.messages
    assert initial == (system,)
    assert chat.send("    first") == answer
    snapshot = chat.messages
    chat.send("second")

    first = (system, Message("user", "    first"))
    assert snapshot == (*first, Message("assistant", answer.text))
    second = (*snapshot, Message("user", "second"))
    assert provider.calls == [first, second]
    assert chat.messages == (*second, Message("assistant", "Done"))
    assert other.messages == ()


@pytest.mark.parametrize("system", [None, "Help"])
def test_clear(system: str | None) -> None:
    provider = FakeProvider(LLMResponse("A"), LLMResponse("B"))
    chat = Conversation(provider, system_message=system)
    initial = chat.messages
    chat.send("first")
    chat.clear()
    chat.clear()
    assert chat.messages == initial
    chat.send("next")
    assert provider.calls[-1] == (*initial, Message("user", "next"))


def test_failed_turns_never_enter_history() -> None:
    provider = FakeProvider(
        LLMError(), LLMResponse("A"), LLMTimeoutError(), LLMResponse("B")
    )
    chat = Conversation(provider)
    for prompt in ("first", "next"):
        before = chat.messages
        with pytest.raises(LLMError):
            chat.send("failed")
        assert chat.messages == before
        chat.send(prompt)
        assert provider.calls[-1] == (*before, Message("user", prompt))


@pytest.mark.parametrize("blank", ["", " \t "])
def test_reject_blank_messages(blank: str) -> None:
    provider = FakeProvider()
    with pytest.raises(ValueError):
        Conversation(provider, system_message=blank)
    chat = Conversation(provider)
    with pytest.raises(ValueError):
        chat.send(blank)
    assert chat.messages == ()
    assert provider.calls == []


class StreamingFakeProvider:
    def __init__(
        self, chunks: tuple[str, ...], error: BaseException | None = None
    ) -> None:
        self._chunks = chunks
        self._error = error

    def generate(
        self,
        messages: Sequence[Message],
        *,
        tools: Sequence[ToolDefinition] | None = None,
        on_text_delta: TextDeltaHandler | None = None,
    ) -> LLMResponse:
        assert tools is None and messages
        for chunk in self._chunks:
            if on_text_delta is not None:
                on_text_delta(chunk)
        if self._error is not None:
            raise self._error
        return LLMResponse("".join(self._chunks))


def test_send_streaming_and_non_streaming_fallback() -> None:
    deltas: list[str] = []
    chat = Conversation(StreamingFakeProvider(("Hello ", "world")))
    response = chat.send("hi", on_text_delta=deltas.append)
    assert response == LLMResponse("Hello world")
    assert deltas == ["Hello ", "world"]
    assert chat.messages == (
        Message("user", "hi"),
        Message("assistant", "Hello world"),
    )

    failing = Conversation(StreamingFakeProvider(("part",), LLMTimeoutError("late")))
    failed_deltas: list[str] = []
    with pytest.raises(LLMTimeoutError):
        failing.send("hi", on_text_delta=failed_deltas.append)
    assert failed_deltas == ["part"]
    assert failing.messages == ()

    non_streaming = Conversation(FakeProvider(LLMResponse("Fallback")))
    fallback_deltas: list[str] = []
    assert non_streaming.send(
        "hi", on_text_delta=fallback_deltas.append
    ) == LLMResponse("Fallback")
    assert fallback_deltas == []

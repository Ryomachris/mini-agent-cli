import json
import traceback
from collections.abc import Iterator, Sequence
from unittest.mock import Mock, patch

import httpx2
import pytest
from openai import OpenAI

from mini_agent_cli.config import Config
from mini_agent_cli.llm import (
    LLMAPIError,
    LLMAuthenticationError,
    LLMError,
    LLMProvider,
    LLMResponse,
    LLMTimeoutError,
    Message,
)
from mini_agent_cli.openai_provider import OpenAIProvider

CONFIG = Config("test-placeholder", "test-model")
MESSAGES = [
    Message("system", "Write Python."),
    Message("assistant", "Ready."),
    Message("user", "Show an example."),
]


@pytest.fixture
def transport() -> Mock:
    return Mock()


@pytest.fixture
def provider(transport: Mock, monkeypatch: pytest.MonkeyPatch) -> Iterator[LLMProvider]:
    for name in ("OPENAI_API_KEY", "OPENAI_BASE_URL", "OPENAI_CUSTOM_HEADERS"):
        monkeypatch.delenv(name, raising=False)
    with OpenAI(
        api_key=CONFIG.api_key,
        base_url="https://example.org/v1",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(transport)),
    ) as client:
        yield OpenAIProvider(CONFIG, client=client)


@pytest.mark.parametrize("url", [None, "https://example.org/v1"])
def test_client_uses_validated_settings(
    monkeypatch: pytest.MonkeyPatch, url: str | None
) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://unvalidated.invalid")
    with patch("mini_agent_cli.openai_provider.openai.OpenAI") as constructor:
        OpenAIProvider(Config(CONFIG.api_key, CONFIG.model, url))
        constructor.assert_called_once_with(
            api_key=CONFIG.api_key,
            base_url=url or "https://api.openai.com/v1",
            timeout=60.0,
            max_retries=0,
        )


def text_response(status: str, text: str) -> httpx2.Response:
    return httpx2.Response(
        200,
        json={
            "status": status,
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
        },
    )


def test_generate(provider: LLMProvider, transport: Mock) -> None:
    text = "def answer():\n    return 42\n"
    transport.return_value = text_response("completed", text)
    assert provider.generate(MESSAGES) == LLMResponse(text)
    transport.assert_called_once()
    request = transport.call_args.args[0]
    assert request.method == "POST"
    assert str(request.url) == "https://example.org/v1/responses"
    assert json.loads(request.content) == {
        "model": CONFIG.model,
        "input": [{"role": m.role, "content": m.content} for m in MESSAGES],
        "stream": False,
        "store": False,
    }


@pytest.mark.parametrize("messages", [[], [*MESSAGES, Message("user", " ")]])
def test_invalid_input(
    provider: LLMProvider, transport: Mock, messages: list[Message]
) -> None:
    with pytest.raises(ValueError):
        provider.generate(messages)
    transport.assert_not_called()


@pytest.mark.parametrize(
    ("status", "text", "reason"),
    [("incomplete", "partial", "did not complete"), ("completed", "  ", "usable text")],
)
def test_invalid_output(
    provider: LLMProvider, transport: Mock, status: str, text: str, reason: str
) -> None:
    transport.return_value = text_response(status, text)
    with pytest.raises(LLMAPIError, match=reason):
        provider.generate(MESSAGES)


@pytest.mark.parametrize(
    ("failure", "error", "hint"),
    [
        (401, LLMAuthenticationError, "OPENAI_API_KEY"),
        (403, LLMAPIError, "OPENAI_MODEL"),
        (404, LLMAPIError, "OPENAI_MODEL"),
        (429, LLMAPIError, "Rate limit"),
        (500, LLMAPIError, "request failed"),
        (httpx2.ReadTimeout, LLMTimeoutError, "timed out"),
        (httpx2.ConnectError, LLMAPIError, "OPENAI_BASE_URL"),
    ],
)
def test_safe_errors(
    provider: LLMProvider,
    transport: Mock,
    failure: int | type[httpx2.TransportError],
    error: type[LLMError],
    hint: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    if isinstance(failure, int):
        transport.return_value = httpx2.Response(
            failure, json={"error": {"message": CONFIG.api_key}}
        )
    else:
        transport.side_effect = failure(CONFIG.api_key)
    with pytest.raises(error, match=hint) as caught:
        provider.generate(MESSAGES)
    assert CONFIG.api_key not in "".join(traceback.format_exception(caught.value))
    assert CONFIG.api_key not in caplog.text


def test_replace_provider() -> None:
    class FakeProvider:
        def generate(self, messages: Sequence[Message]) -> LLMResponse:
            return LLMResponse("Fake response")

    provider: LLMProvider = FakeProvider()
    assert provider.generate(MESSAGES).text == "Fake response"

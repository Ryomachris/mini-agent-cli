import json
import traceback
from collections.abc import Iterator, Sequence
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock, patch

import httpx2
import pytest
from openai import OpenAI

from mini_agent_cli.agent import Agent, AgentSession, AgentStopReason
from mini_agent_cli.config import Config
from mini_agent_cli.llm import (
    AgentStep,
    LLMAPIError,
    LLMAuthenticationError,
    LLMError,
    LLMProvider,
    LLMResponse,
    LLMTimeoutError,
    Message,
    TokenUsage,
    ToolCall,
)
from mini_agent_cli.openai_provider import OpenAIProvider
from mini_agent_cli.tool_executor import ExecutionStatus, ToolExecutor
from mini_agent_cli.tool_registry import ToolRegistry
from mini_agent_cli.tool_types import ToolDefinition
from mini_agent_cli.tools import WorkspaceTools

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
def provider(
    transport: Mock, monkeypatch: pytest.MonkeyPatch
) -> Iterator[OpenAIProvider]:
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


def text_response(status: str, text: str, **fields: object) -> httpx2.Response:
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
            **fields,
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


@pytest.mark.parametrize(
    ("usage", "expected"),
    [
        (
            {"input_tokens": 23, "output_tokens": 5, "total_tokens": 28},
            TokenUsage(23, 5),
        ),
        ({"input_tokens": 0, "output_tokens": 0}, TokenUsage(0, 0)),
        ({"input_tokens": 23}, None),
        ({"input_tokens": True, "output_tokens": 5}, None),
        ({"input_tokens": -1, "output_tokens": 5}, None),
        (None, None),
    ],
)
def test_generate_with_optional_usage(
    provider: LLMProvider, transport: Mock, usage: object, expected: TokenUsage | None
) -> None:
    transport.return_value = text_response("completed", "Ready.", usage=usage)
    assert provider.generate(MESSAGES) == LLMResponse("Ready.", usage=expected)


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
        def generate(
            self,
            messages: Sequence[Message],
            *,
            tools: Sequence[ToolDefinition] | None = None,
        ) -> LLMResponse:
            return LLMResponse("Fake response")

    provider: LLMProvider = FakeProvider()
    assert provider.generate(MESSAGES).text == "Fake response"


@pytest.fixture
def definitions() -> list[ToolDefinition]:
    return ToolRegistry(Mock(spec=WorkspaceTools)).list_tools()


def function_call(
    name: str = "read", arguments: str = '{"path":"README.md"}', call_id: str = "call_1"
) -> dict[str, object]:
    return {
        "type": "function_call",
        "id": f"fc_{call_id}",
        "call_id": call_id,
        "name": name,
        "arguments": arguments,
    }


def completed(*items: dict[str, object]) -> httpx2.Response:
    return httpx2.Response(200, json={"status": "completed", "output": items})


@pytest.mark.parametrize("tools", [None, []])
def test_omit_empty_tools(
    provider: LLMProvider, transport: Mock, tools: list[ToolDefinition] | None
) -> None:
    transport.return_value = text_response("completed", "Hello")
    assert provider.generate(MESSAGES, tools=tools) == LLMResponse("Hello")
    assert "tools" not in json.loads(transport.call_args.args[0].content)


@pytest.mark.parametrize("read_only", [False, True])
def test_advertised_tools(
    provider: LLMProvider,
    transport: Mock,
    definitions: list[ToolDefinition],
    read_only: bool,
) -> None:
    offered = (
        [
            tool
            for tool in definitions
            if tool["name"] in {"read", "list_dir", "glob", "grep"}
        ]
        if read_only
        else definitions
    )
    original = deepcopy(offered)
    transport.return_value = text_response("completed", "Hello")
    assert provider.generate(MESSAGES, tools=offered) == LLMResponse("Hello")
    assert offered == original
    assert definitions == ToolRegistry(Mock(spec=WorkspaceTools)).list_tools()
    expected = deepcopy(original)
    if not read_only:
        del expected[1]["parameters"]["properties"]["overwrite"]["default"]
        execute = expected[3]["parameters"]["properties"]
        del execute["timeout"]["default"]
        execute["argv"] = {
            "type": "array",
            "items": {"type": "string"},
            "minItems": 1,
            "description": "The first item must be a nonblank program name.",
        }
    assert json.loads(transport.call_args.args[0].content)["tools"] == [
        {"type": "function", **definition, "strict": False} for definition in expected
    ]


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("read", {"path": "README.md"}),
        ("execute", {"argv": ["python", "--version"]}),
        ("write", {"path": "notes.txt", "content": "Hello"}),
        ("list_dir", {"path": "."}),
        ("glob", {"pattern": "**/*.txt"}),
        ("grep", {"query": "def main"}),
    ],
)
def test_request_only(
    provider: LLMProvider,
    transport: Mock,
    tmp_path: Path,
    name: str,
    arguments: dict[str, object],
) -> None:
    registry = ToolRegistry(WorkspaceTools(tmp_path))
    offered = [tool for tool in registry.list_tools() if tool["name"] == name]
    transport.return_value = completed(function_call(name, json.dumps(arguments)))
    with (
        patch.object(ToolRegistry, "invoke") as invoke,
        patch.object(WorkspaceTools, "execute") as execute,
        patch.object(WorkspaceTools, "list_dir") as list_dir,
        patch.object(WorkspaceTools, "glob") as glob,
        patch.object(WorkspaceTools, "grep") as grep,
        patch.object(Path, "open") as open_file,
        patch("mini_agent_cli.tools.run_bounded") as run,
    ):
        result = provider.generate(MESSAGES, tools=offered)
    assert result == LLMResponse("", (ToolCall("call_1", name, arguments),))
    invoke.assert_not_called()
    execute.assert_not_called()
    list_dir.assert_not_called()
    glob.assert_not_called()
    grep.assert_not_called()
    open_file.assert_not_called()
    run.assert_not_called()
    assert list(tmp_path.iterdir()) == []
    transport.assert_called_once()


@pytest.mark.parametrize("text", ["", "  Checking files.\n"])
def test_ordered_calls(
    provider: LLMProvider, transport: Mock, definitions: list[ToolDefinition], text: str
) -> None:
    transport.return_value = completed(
        function_call(),
        {"type": "reasoning", "summary": []},
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": text}],
        },
        function_call("read", '{"path":"pyproject.toml"}', "call_2"),
        function_call("execute", '{"argv":["example",""],"timeout":5}', "call_3"),
    )
    assert provider.generate(MESSAGES, tools=definitions) == LLMResponse(
        text,
        (
            ToolCall("call_1", "read", {"path": "README.md"}),
            ToolCall("call_2", "read", {"path": "pyproject.toml"}),
            ToolCall("call_3", "execute", {"argv": ["example", ""], "timeout": 5}),
        ),
    )
    transport.assert_called_once()


def test_tool_specific_validation_is_deferred(
    provider: LLMProvider, transport: Mock, definitions: list[ToolDefinition]
) -> None:
    arguments: dict[str, object] = {"unexpected": {"values": [None, True]}}
    transport.return_value = completed(function_call(arguments=json.dumps(arguments)))
    assert provider.generate(MESSAGES, tools=definitions).tool_calls == (
        ToolCall("call_1", "read", arguments),
    )


@pytest.mark.parametrize("count", [0, 1])
def test_unadvertised_call(
    provider: LLMProvider,
    transport: Mock,
    definitions: list[ToolDefinition],
    count: int,
) -> None:
    transport.return_value = completed(function_call("execute", "{}"))
    with pytest.raises(LLMAPIError, match="unadvertised"):
        provider.generate(MESSAGES, tools=definitions[:count] or None)


def test_call_id_can_recur_in_separate_responses(
    provider: LLMProvider, transport: Mock, definitions: list[ToolDefinition]
) -> None:
    transport.side_effect = [
        completed({**function_call(), "status": "completed"}),
        completed(function_call()),
    ]
    expected = (ToolCall("call_1", "read", {"path": "README.md"}),)
    for _ in range(2):
        assert provider.generate(MESSAGES, tools=definitions).tool_calls == expected


@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("read", '{"path":"pyproject.toml"}'),
        ("execute", '{"argv":["example"]}'),
    ],
)
def test_reject_duplicate_call_id(
    provider: LLMProvider,
    transport: Mock,
    definitions: list[ToolDefinition],
    name: str,
    arguments: str,
) -> None:
    second = function_call(name, arguments, "call_2")
    second["call_id"] = "call_1"
    transport.return_value = completed(function_call(), second)
    with pytest.raises(LLMAPIError, match="Duplicate tool call ID"):
        provider.generate(MESSAGES, tools=definitions)
    transport.assert_called_once()


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("status", "incomplete", "did not complete"),
        ("status", "in_progress", "did not complete"),
        ("call_id", None, "call_id"),
        ("call_id", "", "call_id"),
        ("call_id", "  ", "call_id"),
        ("call_id", 42, "call_id"),
        ("name", None, "name"),
        ("name", " ", "name"),
        ("name", [], "name"),
        ("arguments", None, "JSON string"),
        ("arguments", {}, "JSON string"),
        ("arguments", "private-payload", "invalid JSON"),
        ("arguments", "", "invalid JSON"),
        ("arguments", '{"x": NaN}', "invalid JSON"),
        ("arguments", '{"x": Infinity}', "invalid JSON"),
        ("arguments", "[]", "JSON object"),
        ("arguments", "null", "JSON object"),
        ("arguments", "true", "JSON object"),
        ("arguments", "123", "JSON object"),
        ("arguments", '"text"', "JSON object"),
    ],
)
def test_reject_entire_malformed_response(
    provider: LLMProvider,
    transport: Mock,
    definitions: list[ToolDefinition],
    field: str,
    value: object,
    reason: str,
) -> None:
    bad = function_call(call_id="call_2")
    if value is None:
        del bad[field]
    else:
        bad[field] = value
    transport.return_value = completed(
        function_call(),
        {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "Hello"}],
        },
        bad,
    )
    with pytest.raises(LLMAPIError, match=reason) as caught:
        provider.generate(MESSAGES, tools=definitions)
    assert "private-payload" not in "".join(traceback.format_exception(caught.value))
    transport.assert_called_once()


def test_no_text_or_calls(
    provider: LLMProvider, transport: Mock, definitions: list[ToolDefinition]
) -> None:
    transport.return_value = completed()
    with pytest.raises(LLMAPIError, match="usable text"):
        provider.generate(MESSAGES, tools=definitions)


@pytest.mark.parametrize("multiple_rounds", [False, True])
def test_stateless_agent_replay(
    provider: OpenAIProvider, transport: Mock, tmp_path: Path, multiple_rounds: bool
) -> None:
    (tmp_path / "README.md").write_text("Run pytest.", encoding="utf-8")
    registry = ToolRegistry(WorkspaceTools(tmp_path))
    executor = Mock(wraps=ToolExecutor(registry))
    first: list[dict[str, object]] = [
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [],
            "encrypted_content": "opaque",
        },
        function_call(arguments='{"path": "README.md"}'),
        {
            "type": "message",
            "id": "msg_1",
            "role": "assistant",
            "phase": "commentary",
            "status": "completed",
            "content": [{"type": "output_text", "text": "Checking", "annotations": []}],
        },
    ]
    second = [
        function_call(arguments='{"path":"missing"}', call_id="call_2"),
        function_call(arguments='{"path":".env"}', call_id="call_3"),
    ]
    responses = [completed(*first)]
    if multiple_rounds:
        responses.append(completed(*second))
    transport.side_effect = [*responses, text_response("completed", "Run pytest.")]
    agent = Agent(provider, tools=registry.list_tools()[:1], executor=executor)
    result = agent.run("How to test?")
    assert result.stop_reason is AgentStopReason.COMPLETED
    assert result.answer == "Run pytest."
    assert result.request_count == transport.call_count == len(responses) + 1
    assert (
        executor.execute.call_count
        == len(result.outcomes)
        == (3 if multiple_rounds else 1)
    )

    bodies = [json.loads(c.args[0].content) for c in transport.call_args_list]
    original = [{"role": "user", "content": "How to test?"}]
    assert bodies[0]["input"] == original
    assert [t["name"] for t in bodies[0]["tools"]] == ["read"]
    for body in bodies:
        assert body["tools"] == bodies[0]["tools"]
        assert body["store"] is False and body["stream"] is False
        assert "previous_response_id" not in body
    history = bodies[1]["input"]
    assert history[:-1] == original + first
    output = history[-1]
    assert output["type"] == "function_call_output" and output["call_id"] == "call_1"
    assert json.loads(output["output"])["result"]["content"] == "Run pytest."
    if multiple_rounds:
        final = bodies[2]["input"]
        assert final[:-2] == history + second
        for item, call_id, status in zip(
            final[-2:], ["call_2", "call_3"], ["failed", "denied"], strict=True
        ):
            assert item["type"] == "function_call_output"
            assert item["call_id"] == call_id
            assert json.loads(item["output"])["status"] == status


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"output": None},
        {"output": [{"type": "message", "role": "assistant"}]},
        {
            "output": [
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": 42}],
                }
            ]
        },
        {"output": [None]},
    ],
    ids=[
        "missing-output",
        "null-output",
        "missing-content",
        "invalid-text",
        "null-item",
    ],
)
def test_malformed_followup_preserves_write(
    provider: OpenAIProvider, transport: Mock, tmp_path: Path, fields: dict[str, object]
) -> None:
    registry = ToolRegistry(WorkspaceTools(tmp_path))
    executor = Mock(wraps=ToolExecutor(registry, approval_handler=lambda _: True))
    tools = [tool for tool in registry.list_tools() if tool["name"] == "write"]
    arguments: dict[str, object] = {"path": "notes.txt", "content": "saved"}
    transport.side_effect = [
        completed(function_call("write", json.dumps(arguments))),
        httpx2.Response(
            200, json={"status": "completed", "id": "private-payload", **fields}
        ),
    ]

    result = Agent(provider, tools=tools, executor=executor).run("Write a note.")

    assert result.stop_reason is AgentStopReason.PROVIDER_ERROR
    assert result.request_count == transport.call_count == 2
    assert result.answer is None and result.error
    assert "private-payload" not in repr(result)
    executor.execute.assert_called_once_with(ToolCall("call_1", "write", arguments))
    (outcome,) = result.outcomes
    assert outcome.call_id == "call_1" and outcome.status is ExecutionStatus.EXECUTED
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "saved"


def test_malformed_output_is_safe_provider_error(
    provider: LLMProvider, transport: Mock
) -> None:
    transport.return_value = httpx2.Response(
        200, json={"status": "completed", "output": ["private-payload"]}
    )
    with pytest.raises(LLMAPIError, match="malformed") as caught:
        provider.generate(MESSAGES)
    message = "".join(traceback.format_exception(caught.value))
    assert "private-payload" not in message
    assert "AttributeError" not in message and "TypeError" not in message


def test_step_only_input_is_rejected(provider: OpenAIProvider, transport: Mock) -> None:
    step = AgentStep(LLMResponse("Checking"), ())
    with pytest.raises(ValueError, match="at least one message"):
        provider.generate([step])
    transport.assert_not_called()


def test_stateless_session_replay_rollback_and_clear(
    provider: OpenAIProvider, transport: Mock, tmp_path: Path
) -> None:
    (tmp_path / "README.md").write_text("Run pytest.", encoding="utf-8")
    registry = ToolRegistry(WorkspaceTools(tmp_path))
    executor = ToolExecutor(registry, approval_handler=lambda _: True)
    tools = [t for t in registry.list_tools() if t["name"] in {"read", "write"}]

    turn1_step: list[dict[str, object]] = [
        {
            "type": "reasoning",
            "id": "rs_1",
            "summary": [],
            "encrypted_content": "opaque",
        },
        function_call("read", '{"path": "README.md"}', "call_1"),
    ]
    turn2_write = function_call(
        "write", '{"path": "notes.txt", "content": "saved"}', "call_2"
    )
    turn3_read = function_call("read", '{"path": "notes.txt"}', "call_2")

    transport.side_effect = [
        completed(*turn1_step),
        text_response("completed", "Run pytest."),
        completed(turn2_write),
        httpx2.Response(500, json={"error": {"message": "boom"}}),
        completed(turn3_read),
        text_response("completed", "Saved note."),
        text_response("completed", "Fresh answer."),
    ]

    session = AgentSession(
        provider,
        tools=tools,
        executor=executor,
        max_requests=3,
        system_message="Be concise.",
    )

    first = session.send("How to test?")
    assert first.stop_reason is AgentStopReason.COMPLETED
    assert first.answer == "Run pytest."

    failed = session.send("Write a note.")
    assert failed.stop_reason is AgentStopReason.PROVIDER_ERROR
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "saved"

    third = session.send("Read the note.")
    assert third.stop_reason is AgentStopReason.COMPLETED
    assert third.answer == "Saved note."

    session.clear()
    fourth = session.send("Fresh start.")
    assert fourth.stop_reason is AgentStopReason.COMPLETED
    assert fourth.answer == "Fresh answer."

    bodies = [json.loads(c.args[0].content) for c in transport.call_args_list]
    system_item = {"role": "system", "content": "Be concise."}
    turn1_user = {"role": "user", "content": "How to test?"}
    turn1_assistant = {"role": "assistant", "content": "Run pytest."}

    # Request index 4 is the start of Turn 3: must exclude failed Turn 2 completely.
    turn3_initial = bodies[4]["input"]
    assert turn3_initial[:4] == [system_item, turn1_user, *turn1_step]
    assert turn3_initial[4]["type"] == "function_call_output"
    assert turn3_initial[4]["call_id"] == "call_1"
    assert turn3_initial[5:] == [
        turn1_assistant,
        {"role": "user", "content": "Read the note."},
    ]

    # Request index 5 is step 2 of Turn 3: replays Turn 1 + Turn 3 step in order.
    turn3_followup = bodies[5]["input"]
    assert turn3_followup[:-2] == turn3_initial
    assert turn3_followup[-2] == turn3_read
    assert turn3_followup[-1]["type"] == "function_call_output"
    assert turn3_followup[-1]["call_id"] == "call_2"
    assert json.loads(turn3_followup[-1]["output"])["result"]["content"] == "saved"

    # Request index 6 is after clear(): keeps only system message + new user prompt.
    assert bodies[6]["input"] == [
        system_item,
        {"role": "user", "content": "Fresh start."},
    ]


def sse_response(*events: dict[str, object] | str) -> httpx2.Response:
    chunks: list[str] = []
    for event in events:
        if isinstance(event, str):
            chunks.append(event)
        else:
            event_type = event.get("type")
            if isinstance(event_type, str):
                chunks.append(f"event: {event_type}\n")
            chunks.append(f"data: {json.dumps(event)}\n\n")
    return httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        content="".join(chunks).encode("utf-8"),
    )


def _completed_payload(
    output: list[dict[str, object]],
    *,
    status: str = "completed",
    usage: dict[str, object] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": "resp_1",
        "object": "response",
        "created_at": 0,
        "model": CONFIG.model,
        "status": status,
        "output": output,
    }
    if usage is not None:
        payload["usage"] = usage
    return payload


def test_stream_text_deltas_and_usage(
    provider: OpenAIProvider, transport: Mock
) -> None:
    completed_body = _completed_payload(
        [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Hello world!"}],
            }
        ],
        usage={"input_tokens": 11, "output_tokens": 4, "total_tokens": 15},
    )
    transport.return_value = sse_response(
        {"type": "response.output_text.delta", "delta": "Hello "},
        {"type": "response.output_text.delta", "delta": ""},
        {"type": "response.output_text.delta", "delta": "world!"},
        {"type": "response.completed", "response": completed_body},
    )
    deltas: list[str] = []

    result = provider.generate(MESSAGES, on_text_delta=deltas.append)

    assert deltas == ["Hello ", "world!"]
    assert result == LLMResponse("Hello world!", usage=TokenUsage(11, 4))
    request = transport.call_args.args[0]
    assert json.loads(request.content)["stream"] is True
    assert json.loads(request.content)["store"] is False


def test_stream_tool_calls_preserves_replay_items(
    provider: OpenAIProvider, transport: Mock, tmp_path: Path
) -> None:
    registry = ToolRegistry(WorkspaceTools(tmp_path))
    tools = [t for t in registry.list_tools() if t["name"] == "read"]
    call_item = function_call("read", '{"path": "README.md"}', "call_1")
    message_item: dict[str, object] = {
        "type": "message",
        "id": "msg_1",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": "Checking README."}],
    }
    transport.return_value = sse_response(
        {"type": "response.output_text.delta", "delta": "Checking "},
        {"type": "response.output_text.delta", "delta": "README."},
        {
            "type": "response.completed",
            "response": _completed_payload([message_item, call_item]),
        },
    )
    deltas: list[str] = []

    result = provider.generate(MESSAGES, tools=tools, on_text_delta=deltas.append)

    assert deltas == ["Checking ", "README."]
    assert result.text == "Checking README."
    assert result.tool_calls == (ToolCall("call_1", "read", {"path": "README.md"}),)
    assert len(result.provider_items) == 2
    assert result.provider_items[1]["call_id"] == "call_1"


def test_stream_observer_error_isolated_and_interrupt_closes_stream(
    provider: OpenAIProvider, transport: Mock
) -> None:
    completed_body = _completed_payload(
        [
            {
                "type": "message",
                "id": "msg_1",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "Done"}],
            }
        ]
    )
    transport.return_value = sse_response(
        {"type": "response.output_text.delta", "delta": "Do"},
        {"type": "response.output_text.delta", "delta": "ne"},
        {"type": "response.completed", "response": completed_body},
    )

    def broken(_: str) -> None:
        raise OSError("broken stdout")

    assert provider.generate(MESSAGES, on_text_delta=broken) == LLMResponse("Done")

    closed = False

    class TrackedStream(httpx2.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield (
                b"event: response.output_text.delta\n"
                b'data: {"type":"response.output_text.delta","delta":"Hi"}\n\n'
            )
            yield (
                b"event: response.output_text.delta\n"
                b'data: {"type":"response.output_text.delta","delta":"!"}\n\n'
            )

        def close(self) -> None:
            nonlocal closed
            closed = True

    transport.return_value = httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=TrackedStream(),
    )

    def interrupt(_: str) -> None:
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        provider.generate(MESSAGES, on_text_delta=interrupt)
    assert closed


@pytest.mark.parametrize(
    "events",
    [
        [
            {
                "type": "response.failed",
                "response": _completed_payload([], status="failed"),
            }
        ],
        [
            {
                "type": "response.incomplete",
                "response": _completed_payload([], status="incomplete"),
            }
        ],
        [{"type": "error", "message": "secret-backend-error"}],
        [{"type": "response.output_text.delta", "delta": "partial"}],
        [
            {
                "type": "response.completed",
                "response": _completed_payload(
                    [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "ok"}],
                        }
                    ]
                ),
            },
            {
                "type": "response.completed",
                "response": _completed_payload(
                    [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "dup"}],
                        }
                    ]
                ),
            },
        ],
        ["event: response.output_text.delta\ndata: {invalid-json\n\n"],
        [{"type": "response.output_text.delta", "delta": 123}],
        [{"type": "response.completed"}],
        [
            {
                "type": "response.completed",
                "response": _completed_payload(
                    [
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{"type": "output_text", "text": "   "}],
                        }
                    ]
                ),
            }
        ],
        [
            {
                "type": "response.completed",
                "response": _completed_payload([], status="incomplete"),
            }
        ],
    ],
)
def test_stream_malformed_or_incomplete_events_fail(
    provider: OpenAIProvider, transport: Mock, events: list[dict[str, object] | str]
) -> None:
    transport.return_value = sse_response(*events)
    with pytest.raises(LLMAPIError) as exc_info:
        provider.generate(MESSAGES, on_text_delta=lambda _: None)
    assert "secret-backend-error" not in str(exc_info.value)


def test_stream_midstream_timeout_and_connection_error(
    provider: OpenAIProvider, transport: Mock
) -> None:
    class FailingStream(httpx2.SyncByteStream):
        def __init__(self, exc: Exception) -> None:
            self._exc = exc

        def __iter__(self) -> Iterator[bytes]:
            yield (
                b"event: response.output_text.delta\n"
                b'data: {"type":"response.output_text.delta","delta":"Hi"}\n\n'
            )
            raise self._exc

    transport.return_value = httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=FailingStream(httpx2.ReadTimeout("timed out")),
    )
    with pytest.raises(LLMTimeoutError):
        provider.generate(MESSAGES, on_text_delta=lambda _: None)

    transport.return_value = httpx2.Response(
        200,
        headers={"content-type": "text/event-stream"},
        stream=FailingStream(httpx2.ReadError("reset")),
    )
    with pytest.raises(LLMAPIError):
        provider.generate(MESSAGES, on_text_delta=lambda _: None)

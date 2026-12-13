from collections.abc import Iterator
from unittest.mock import Mock, call, patch

import pytest
from rich.text import Text
from typer.testing import CliRunner

from mini_agent_cli.cli import app
from mini_agent_cli.config import Config
from mini_agent_cli.llm import LLMResponse, LLMTimeoutError, Message

runner = CliRunner()


@pytest.fixture(autouse=True)
def provider(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    with patch("mini_agent_cli.cli.OpenAIProvider") as constructor:
        yield constructor


@pytest.mark.parametrize(
    "args", [["--help"], ["chat", "--help"], ["run", "--help"], []]
)
def test_without_config(args: list[str], provider: Mock) -> None:
    with patch.object(Config, "from_env") as load:
        result = runner.invoke(app, args)

    assert result.exit_code == 0
    load.assert_not_called()
    provider.assert_not_called()
    output = Text.from_ansi(result.output).plain
    if args:
        assert "Usage" in output
        commands = ["chat", "run"] if args == ["--help"] else args[:1]
        for command in commands:
            assert command in output
    else:
        assert "mini-agent is ready" in output
        assert "mini-agent run" in output and "coming soon" not in output


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("OPENAI_API_KEY", ""),
        ("OPENAI_MODEL", ""),
        ("OPENAI_BASE_URL", "https://example.org?key=test-placeholder"),
    ],
)
def test_config_error(
    name: str, value: str, monkeypatch: pytest.MonkeyPatch, provider: Mock
) -> None:
    monkeypatch.setenv(name, value)
    result = runner.invoke(app, ["chat"])
    assert result.exit_code == 1
    assert name in result.stderr
    assert "test-placeholder" not in result.output
    assert "You>" not in result.output
    provider.assert_not_called()


def test_blank_system(provider: Mock) -> None:
    result = runner.invoke(app, ["chat", "--system", "  "])
    assert result.exit_code == 2
    provider.assert_not_called()


def test_chat_with_system_and_clear(provider: Mock) -> None:
    generate = provider.return_value.generate
    generate.side_effect = [LLMResponse(s) for s in ("A", "B", "C")]
    result = runner.invoke(
        app,
        ["chat", "--system", "Help"],
        input="  first\n/help\nsecond\n /clear \nthird\n/exit\n",
    )
    assert result.exit_code == 0
    assert "Conversation history cleared" in result.output
    provider.assert_called_once_with(Config("test-placeholder", "test-model"))
    system = Message("system", "Help")
    first = (system, Message("user", "  first"))
    assert generate.call_args_list == [
        call(first),
        call((*first, Message("assistant", "A"), Message("user", "second"))),
        call((system, Message("user", "third"))),
    ]


def test_local_commands_and_blank_input(provider: Mock) -> None:
    result = runner.invoke(
        app,
        ["chat"],
        input="\n \t\n/help\n/unknown\n/clear abc\n/clear\n/exit\nignored\n",
    )
    assert result.exit_code == 0
    assert "Available commands" in result.output
    assert result.stderr.count("Unknown command") == 2
    assert result.output.count("Conversation history cleared") == 1
    provider.return_value.generate.assert_not_called()


def test_recover_after_error_and_render_safely(provider: Mock) -> None:
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMTimeoutError("Timed out"),
        LLMResponse("[red]answer[/red]\x1b[2J"),
    ]
    result = runner.invoke(app, ["chat"], input="failed\nnext\n/exit\n")
    assert result.exit_code == 0
    assert "Timed out" in result.stderr
    assert r"[red]answer[/red]\x1b[2J" in result.output
    assert "\x1b[2J" not in result.output
    generate.assert_called_with((Message("user", "next"),))


def test_eof(provider: Mock) -> None:
    result = runner.invoke(app, ["chat"], input="")
    assert result.exit_code == 0
    assert "Goodbye!" in result.output
    provider.return_value.generate.assert_not_called()


@pytest.mark.parametrize("during_request", [False, True])
def test_interrupt(provider: Mock, during_request: bool) -> None:
    provider.return_value.generate.side_effect = KeyboardInterrupt
    with patch(
        "builtins.input",
        side_effect=["hello" if during_request else KeyboardInterrupt()],
    ):
        result = runner.invoke(app, ["chat"])
    assert result.exit_code == 0
    assert "Goodbye!" in result.output
    assert "Traceback" not in result.output
    assert provider.return_value.generate.call_count == int(during_request)

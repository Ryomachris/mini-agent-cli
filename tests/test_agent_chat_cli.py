import json
from collections.abc import Iterator
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

import pytest
from rich.text import Text
from typer.testing import CliRunner

from mini_agent_cli.cli import app
from mini_agent_cli.llm import (
    AgentStep,
    LLMResponse,
    LLMTimeoutError,
    Message,
    ToolCall,
)

runner = CliRunner()
PROMPT = "Approve this action? [y/N]"
WRITE_CALL = ToolCall("w1", "write", {"path": "notes.txt", "content": "secret-note"})


@pytest.fixture(autouse=True)
def provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr("subprocess.run", Mock(side_effect=AssertionError))
    with patch("mini_agent_cli.cli.OpenAIProvider") as constructor:
        yield constructor


@pytest.fixture
def terminal() -> Iterator[Mock]:
    with patch("mini_agent_cli.approval.terminal_input", autospec=True) as terminal:
        terminal.is_interactive_terminal.return_value = True
        yield terminal.read_terminal_line


def test_help_and_status_mention_tools(provider: Mock) -> None:
    with patch("mini_agent_cli.cli.Config.from_env") as load:
        help_result = runner.invoke(app, ["chat", "--help"])
        status_result = runner.invoke(app, [])
    assert help_result.exit_code == 0
    help_text = Text.from_ansi(help_result.output).plain
    for flag in ("--tools", "--workspace", "--max-requests", "--system"):
        assert flag in help_text
    assert status_result.exit_code == 0
    assert "mini-agent chat --tools" in status_result.output
    load.assert_not_called()
    provider.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["--workspace", "."],
        ["--max-requests", "3"],
        ["--workspace", ".", "--max-requests", "3"],
        ["--tools", "--workspace", ""],
        ["--tools", "--workspace", "missing"],
        ["--tools", "--workspace", "regular-file"],
        ["--tools", "--max-requests", "0"],
        ["--tools", "--max-requests", "-1"],
        ["--tools", "--system", "  "],
    ],
)
def test_invalid_chat_options(args: list[str], provider: Mock) -> None:
    Path("regular-file").touch()
    with patch("mini_agent_cli.cli.Config.from_env") as load:
        result = runner.invoke(app, ["chat", *args])
    assert result.exit_code == 2
    assert result.stderr and not result.stdout
    load.assert_not_called()
    provider.assert_not_called()


def test_provider_and_startup_failures(provider: Mock) -> None:
    provider.side_effect = RuntimeError("private-key-leak")
    result = runner.invoke(app, ["chat", "--tools"])
    assert result.exit_code == 1
    assert "initialize" in result.stderr
    assert "private-key-leak" not in result.output

    provider.side_effect = None
    with patch(
        "mini_agent_cli.rendering.show_agent_chat_start",
        side_effect=OSError("private-io"),
    ):
        startup = runner.invoke(app, ["chat", "--tools"])
    assert startup.exit_code == 1
    assert "session information" in startup.stderr
    assert "private-io" not in startup.output


def test_multi_turn_session_approvals_and_clear(
    provider: Mock, terminal: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path("demo")
    root.mkdir()
    (root / "README.md").write_text("run pytest", encoding="utf-8")
    (root / ".env").write_text("SECRET=1", encoding="utf-8")
    run_cmd = Mock(return_value=CompletedProcess(["prog"], 7, stdout="out", stderr=""))
    monkeypatch.setattr("subprocess.run", run_cmd)

    read_ok = ToolCall("r1", "read", {"path": "README.md"})
    read_env = ToolCall("r2", "read", {"path": ".env"})
    write_ok = ToolCall("w1", "write", {"path": "out.txt", "content": "hello"})
    write_deny = ToolCall("w2", "write", {"path": "denied.txt", "content": "nope"})
    exec_ok = ToolCall("x1", "execute", {"argv": ["prog"]})

    terminal.side_effect = ["yes", "no", "y"]
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (read_ok, read_env)),
        LLMResponse("Read answer\u202e"),
        LLMResponse("", (write_ok, write_deny, exec_ok)),
        LLMResponse("Tools finished"),
        LLMResponse("Fresh after clear"),
    ]

    result = runner.invoke(
        app,
        [
            "chat",
            "--tools",
            "--workspace",
            "demo",
            "--max-requests",
            "3",
            "--system",
            "Guide",
        ],
        input="inspect files\nrun actions\n/help\n/unknown\n/clear\nafter clear\n/exit\n",
    )

    assert result.exit_code == 0
    assert json.dumps(str(root.resolve()), ensure_ascii=False) in result.stderr
    assert "1. read  executed" in result.stderr
    assert "2. read  denied" in result.stderr
    assert "1. write  executed" in result.stderr
    assert "2. write  denied" in result.stderr
    assert "3. execute  executed (exit 7)" in result.stderr
    assert "Unknown command" in result.stderr
    assert r"Read answer\u202e" in result.stdout
    assert "Tools finished" in result.stdout
    assert "Conversation history cleared." in result.stdout
    assert "Fresh after clear" in result.stdout
    assert "Goodbye!" in result.stdout
    assert (root / "out.txt").read_text(encoding="utf-8") == "hello"
    assert not (root / "denied.txt").exists()
    assert terminal.call_count == 3
    run_cmd.assert_called_once()

    # Verify Turn 2 received committed Turn 1 history (including AgentStep).
    turn2_messages = generate.call_args_list[2].args[0]
    assert turn2_messages[0] == Message("system", "Guide")
    assert turn2_messages[1] == Message("user", "inspect files")
    assert isinstance(turn2_messages[2], AgentStep)
    assert turn2_messages[3] == Message("assistant", "Read answer\u202e")
    assert turn2_messages[4] == Message("user", "run actions")

    # Verify /clear reset history while keeping --system.
    turn3_messages = generate.call_args_list[4].args[0]
    assert turn3_messages == (
        Message("system", "Guide"),
        Message("user", "after clear"),
    )


def test_piped_yes_is_denied_and_session_continues(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = Mock()
    monkeypatch.setattr("subprocess.run", command)
    execute = ToolCall("x1", "execute", {"argv": ["secret-prog"]})
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (WRITE_CALL, execute)),
        LLMResponse("Could not run"),
        LLMResponse("Follow-up reply"),
    ]
    result = runner.invoke(
        app,
        ["chat", "--tools"],
        input="try tools\nyes\n/exit\n",
    )
    assert result.exit_code == 0
    assert not Path("notes.txt").exists()
    assert "write  denied" in result.stderr and "execute  denied" in result.stderr
    assert PROMPT not in result.stderr
    assert "secret-note" not in result.stderr
    assert "secret-prog" not in result.stderr
    assert "Could not run" in result.stdout
    assert "Follow-up reply" in result.stdout
    assert "Goodbye!" in result.stdout
    # Piped "yes" was never consumed by approval; it became the next user message.
    assert generate.call_args_list[-1].args[0][-1] == Message("user", "yes")
    command.assert_not_called()


@pytest.mark.parametrize(
    ("second_step", "expected_marker"),
    [
        (
            LLMResponse("", (ToolCall("w2", "write", {"path": "b", "content": "2"}),)),
            "max_requests",
        ),
        (LLMTimeoutError("private-timeout"), "provider_error"),
        (LLMResponse("  "), "invalid_response"),
        (KeyboardInterrupt(), "Turn interrupted."),
        (RuntimeError("private-crash"), "Turn failed."),
    ],
)
def test_recover_after_incomplete_or_interrupted_turn(
    provider: Mock,
    terminal: Mock,
    second_step: object,
    expected_marker: str,
) -> None:
    terminal.return_value = "yes"
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (WRITE_CALL,)),
        second_step,
        LLMResponse("Clean turn"),
    ]
    limit = "2" if expected_marker == "max_requests" else "3"
    result = runner.invoke(
        app,
        ["chat", "--tools", "--max-requests", limit],
        input="first failing turn\nnext clean turn\n/exit\n",
    )

    assert result.exit_code == 0
    assert Path("notes.txt").read_text(encoding="utf-8") == "secret-note"
    assert "1. write  executed" in result.stderr
    assert expected_marker in result.stderr
    assert "Turn not saved to conversation history." in result.stderr
    assert "Earlier filesystem changes may persist." in result.stderr
    assert "private-timeout" not in result.output
    assert "private-crash" not in result.output
    assert "Traceback" not in result.output
    assert "Clean turn" in result.stdout
    assert "Goodbye!" in result.stdout
    # Failed turn was discarded before "next clean turn".
    assert generate.call_args_list[-1].args[0] == (Message("user", "next clean turn"),)


def test_interrupt_at_approval_cancels_batch_and_turn(
    provider: Mock, terminal: Mock
) -> None:
    terminal.side_effect = ["yes", KeyboardInterrupt()]
    second = ToolCall("w2", "write", {"path": "second.txt", "content": "stop"})
    read = ToolCall("r1", "read", {"path": "notes.txt"})
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (WRITE_CALL, second, read)),
        LLMResponse("Recovered"),
    ]

    result = runner.invoke(app, ["chat", "--tools"], input="first\nnext\n/exit\n")

    assert result.exit_code == 0
    assert "Turn interrupted." in result.stderr
    assert "1. write  executed" in result.stderr
    assert "Earlier filesystem changes may persist." in result.stderr
    assert Path("notes.txt").exists()
    assert not Path("second.txt").exists()
    assert "read  executed" not in result.stderr
    assert generate.call_count == 2
    assert generate.call_args.args[0] == (Message("user", "next"),)
    assert generate.call_args.kwargs["steps"] == ()
    assert "Recovered" in result.stdout


@pytest.mark.parametrize("trigger", ["eof", "interrupt"])
def test_exit_at_prompt(provider: Mock, trigger: str) -> None:
    if trigger == "eof":
        result = runner.invoke(app, ["chat", "--tools"], input="\n  \n")
    else:
        with patch("builtins.input", side_effect=KeyboardInterrupt):
            result = runner.invoke(app, ["chat", "--tools"])
    assert result.exit_code == 0
    assert "Goodbye!" in result.stdout
    provider.return_value.generate.assert_not_called()

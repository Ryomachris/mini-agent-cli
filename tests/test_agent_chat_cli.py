import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from rich.text import Text
from typer.testing import CliRunner

from mini_agent_cli.cli import app
from mini_agent_cli.command_capture import CapturedCommand
from mini_agent_cli.instructions import DEFAULT_CODING_PROMPT
from mini_agent_cli.llm import (
    AgentStep,
    HistoryItem,
    LLMResponse,
    LLMTimeoutError,
    Message,
    TextDeltaHandler,
    TokenUsage,
    ToolCall,
)
from mini_agent_cli.repl_input import HISTORY_FILENAME
from mini_agent_cli.tool_types import ToolDefinition

runner = CliRunner()
PROMPT = "Approve this action? [y/N]"
WRITE_CALL = ToolCall("w1", "write", {"path": "notes.txt", "content": "secret-note"})


@pytest.fixture(autouse=True)
def provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Mock]:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.setattr(
        "mini_agent_cli.tools.run_bounded", Mock(side_effect=AssertionError)
    )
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
    for flag in (
        "--tools",
        "--workspace",
        "--max-requests",
        "--read-only",
        "--system",
        "--stream",
        "--no-stream",
    ):
        assert flag in help_text
    assert status_result.exit_code == 0
    assert "mini-agent chat --tools" in status_result.output
    load.assert_not_called()
    provider.assert_not_called()


@pytest.mark.parametrize(
    "args",
    [
        ["--workspace", "."],
        ["--read-only"],
        ["--max-requests", "3"],
        ["--max-tool-calls", "3"],
        ["--max-context-bytes", "10000"],
        ["--tools", "--max-tool-calls", "0"],
        ["--tools", "--max-context-bytes", "-1"],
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


def test_chat_compacts_old_turn_and_resets_budgets(provider: Mock) -> None:
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse(
            "", (ToolCall("a", "list_dir", {"path": "."}),), usage=TokenUsage(9, 1)
        ),
        LLMResponse("x" * 20000, usage=TokenUsage(15, 50)),
        LLMResponse("", (ToolCall("b", "list_dir", {"path": "."}),)),
        LLMResponse("Done", usage=TokenUsage(8, 2)),
    ]
    result = runner.invoke(
        app,
        ["chat", "--tools", "--max-tool-calls", "1", "--max-context-bytes", "12000"],
        input="first\nsecond\n/exit\n",
    )
    assert result.exit_code == 0 and "Done" in result.stdout
    assert result.stderr.count("history was compacted") == 1
    assert "75 total" in result.stderr and "10 total" in result.stderr
    assert "Reported tokens" not in result.stdout
    assert generate.call_count == 4
    messages = generate.call_args.args[0]
    assert messages[0] == Message("system", DEFAULT_CODING_PROMPT)
    assert messages[-1] == Message("user", "second")
    assert all(isinstance(item, Message) for item in messages)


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


def test_plain_chat_ignores_workspace_instructions(provider: Mock) -> None:
    Path("AGENTS.md").mkdir()
    generate = provider.return_value.generate
    generate.return_value = LLMResponse("Answer")

    result = runner.invoke(app, ["chat", "--system", "Guide"], input="hello\n/exit\n")

    assert result.exit_code == 0
    assert "AGENTS.md" not in result.stderr
    assert generate.call_args.args[0] == (
        Message("system", "Guide"),
        Message("user", "hello"),
    )


def test_multi_turn_session_approvals_and_clear(
    provider: Mock, terminal: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = Path("demo")
    root.mkdir()
    (root / "AGENTS.md").write_text("Use project style.", encoding="utf-8")
    (root / "README.md").write_text("run pytest", encoding="utf-8")
    (root / ".env").write_text("SECRET=1", encoding="utf-8")
    run_cmd = Mock(return_value=CapturedCommand(stdout="out", exit_code=7))
    monkeypatch.setattr("mini_agent_cli.tools.run_bounded", run_cmd)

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
    system_message = turn2_messages[0]
    assert system_message.role == "system"
    assert system_message.content.startswith(DEFAULT_CODING_PROMPT)
    assert "Use project style." in system_message.content
    assert system_message.content.endswith("Explicit user system instructions:\nGuide")
    assert turn2_messages[1] == Message("user", "inspect files")
    assert isinstance(turn2_messages[2], AgentStep)
    assert turn2_messages[3] == Message("assistant", "Read answer\u202e")
    assert turn2_messages[4] == Message("user", "run actions")

    # Verify /clear reset history while keeping --system.
    turn3_messages = generate.call_args_list[4].args[0]
    assert turn3_messages == (
        system_message,
        Message("user", "after clear"),
    )


def test_piped_yes_is_denied_and_session_continues(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = Mock()
    monkeypatch.setattr("mini_agent_cli.tools.run_bounded", command)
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
    assert generate.call_args_list[-1].args[0] == (
        Message("system", DEFAULT_CODING_PROMPT),
        Message("user", "next clean turn"),
    )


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
    assert generate.call_args.args[0] == (
        Message("system", DEFAULT_CODING_PROMPT),
        Message("user", "next"),
    )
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


def test_live_progress_only_in_agent_chat_stderr(provider: Mock) -> None:
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (ToolCall("d1", "list_dir", {"path": "."}),)),
        LLMResponse("Tool answer"),
    ]
    agent_result = runner.invoke(
        app, ["chat", "--tools"], input="list workspace\n/exit\n"
    )
    assert agent_result.exit_code == 0
    assert "Tool answer" in agent_result.stdout
    assert "[Request 1/5] Waiting for model..." in agent_result.stderr
    assert "[Request 1/5] Received 1 tool call (" in agent_result.stderr
    assert "[Tool 1/20] Starting list_dir..." in agent_result.stderr
    assert "[Tool 1/20] list_dir: executed (" in agent_result.stderr
    assert "[Request 2/5] Completed (" in agent_result.stderr
    assert "[Request" not in agent_result.stdout
    assert "[Tool" not in agent_result.stdout

    generate.side_effect = None
    generate.return_value = LLMResponse("Plain answer")
    plain_result = runner.invoke(app, ["chat"], input="hello\n/exit\n")
    assert plain_result.exit_code == 0
    assert "Plain answer" in plain_result.stdout
    assert "[Request" not in plain_result.stderr
    assert "[Tool" not in plain_result.stderr


def test_agent_chat_streams_commentary_and_final_answer_without_duplication(
    provider: Mock,
) -> None:
    calls = 0

    def scripted_generate(
        messages: tuple[HistoryItem, ...],
        *,
        tools: tuple[ToolDefinition, ...],
        steps: tuple[AgentStep, ...],
        on_text_delta: TextDeltaHandler | None = None,
    ) -> LLMResponse:
        nonlocal calls
        assert messages and tools
        assert on_text_delta is not None
        calls += 1
        if calls == 1:
            on_text_delta("Checking ")
            on_text_delta("workspace...")
            return LLMResponse(
                "Checking workspace...", (ToolCall("d1", "list_dir", {"path": "."}),)
            )
        assert len(steps) == 1
        on_text_delta("All ")
        on_text_delta("done\u202e")
        return LLMResponse("All done\u202e")

    provider.return_value.generate.side_effect = scripted_generate
    result = runner.invoke(app, ["chat", "--tools"], input="list\n/exit\n")
    assert result.exit_code == 0
    assert result.stdout.count("Checking workspace...\n") == 1
    assert result.stdout.count(r"All done\u202e" + "\n") == 1
    assert "\u202e" not in result.stdout
    assert "[Request 1/5] Received 1 tool call (" in result.stderr
    assert "[Request 2/5] Completed (" in result.stderr
    assert "1. list_dir  executed" in result.stderr


def test_agent_chat_no_stream_and_midstream_interrupt(provider: Mock) -> None:
    provider.return_value.generate.return_value = LLMResponse("Buffered")
    no_stream = runner.invoke(
        app, ["chat", "--tools", "--no-stream"], input="hello\n/exit\n"
    )
    assert no_stream.exit_code == 0
    assert "Buffered" in no_stream.stdout
    assert "on_text_delta" not in provider.return_value.generate.call_args.kwargs

    calls = 0

    def interrupt_then_recover(
        messages: tuple[HistoryItem, ...],
        *,
        tools: tuple[ToolDefinition, ...],
        steps: tuple[AgentStep, ...],
        on_text_delta: TextDeltaHandler | None = None,
    ) -> LLMResponse:
        nonlocal calls
        assert tools and steps == ()
        assert on_text_delta is not None
        calls += 1
        if calls == 1:
            on_text_delta("Half")
            raise KeyboardInterrupt
        assert messages == (
            Message("system", DEFAULT_CODING_PROMPT),
            Message("user", "next"),
        )
        on_text_delta("Clean")
        return LLMResponse("Clean")

    provider.return_value.generate.side_effect = interrupt_then_recover
    recovered = runner.invoke(app, ["chat", "--tools"], input="first\nnext\n/exit\n")
    assert recovered.exit_code == 0
    assert "Half\n" in recovered.stdout
    assert recovered.stdout.count("Clean\n") == 1
    assert "Turn interrupted." in recovered.stderr
    assert "Turn not saved to conversation history." in recovered.stderr


def test_agent_chat_approval_answers_never_enter_input_history(
    provider: Mock, terminal: Mock, isolate_session_storage: Path
) -> None:
    deny_call = ToolCall("w2", "write", {"path": "denied.txt", "content": "nope"})
    terminal.side_effect = ["y", "n"]
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (WRITE_CALL, deny_call)),
        LLMResponse("Finished edits"),
    ]

    result = runner.invoke(
        app,
        ["chat", "--tools", "--no-stream"],
        input="update notes\n/history\n/exit\n",
    )
    assert result.exit_code == 0
    assert Path("notes.txt").read_text(encoding="utf-8") == "secret-note"
    assert not Path("denied.txt").exists()
    assert terminal.call_count == 2
    assert "Recent input history:" in result.stdout
    assert "1. update notes" in result.stdout
    assert "  2. " not in result.stdout

    history_file = isolate_session_storage / HISTORY_FILENAME
    entries = [
        json.loads(line)["text"]
        for line in history_file.read_text(encoding="utf-8").splitlines()
    ]
    assert entries == ["update notes"]


def test_agent_chat_multiline_block_interrupt_and_in_memory_history(
    provider: Mock, isolate_session_storage: Path
) -> None:
    generate = provider.return_value.generate
    generate.return_value = LLMResponse("Inspected path")
    scripted_inputs: list[object] = [
        "aborted draft\\",
        KeyboardInterrupt(),
        '"""',
        "/usr/bin/python",
        "",
        "    print('ok')",
        '"""',
        "/help",
        "/history extra",
        "/history",
        "/exit",
    ]
    with patch("builtins.input", side_effect=scripted_inputs):
        result = runner.invoke(app, ["chat", "--tools", "--no-save", "--no-stream"])
    assert result.exit_code == 0
    assert result.stderr.count("Multi-line input cancelled.") == 1
    assert result.stderr.count("Unknown command") == 1
    assert "/history" in result.stdout
    assert "Recent input history (in-memory only):" in result.stdout
    assert r"1. /usr/bin/python\n\n    print('ok')" in result.stdout
    assert "aborted draft" not in result.output
    assert not (isolate_session_storage / HISTORY_FILENAME).exists()
    assert generate.call_count == 1
    assert generate.call_args.args[0][-1] == Message(
        "user", "/usr/bin/python\n\n    print('ok')"
    )


def test_plain_chat_rejects_mode_and_permissions_commands(provider: Mock) -> None:
    result = runner.invoke(
        app,
        ["chat"],
        input="/mode\n/mode read-only\n/permissions\n/permissions clear\n/exit\n",
    )
    assert result.exit_code == 0
    assert result.stderr.count("chat --tools") == 4
    provider.return_value.generate.assert_not_called()


def test_agent_chat_read_only_mode_and_runtime_switching(
    provider: Mock, terminal: Mock, tmp_path: Path
) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (ToolCall("r1", "read", {"path": "README.md"}),)),
        LLMResponse("Read only works"),
        LLMResponse("", (WRITE_CALL,)),
        LLMResponse(
            "",
            (
                WRITE_CALL,
                ToolCall("w2", "write", {"path": "second.txt", "content": "ok"}),
            ),
        ),
        LLMResponse("Wrote both"),
    ]
    terminal.return_value = "a"

    result = runner.invoke(
        app,
        ["chat", "--tools", "--read-only", "--no-stream"],
        input=(
            "/status\n"
            "read readme\n"
            "try write\n"
            "/mode bogus\n"
            "/mode edit extra\n"
            "/mode edit\n"
            "write now\n"
            "/permissions\n"
            "/mode read-only\n"
            "/permissions\n"
            "/exit\n"
        ),
    )

    assert result.exit_code == 0
    assert "Mode: read-only" in result.stderr
    assert "Tool mode: read-only" in result.stdout
    assert "Session approvals: 0 active (in-memory only)" in result.stdout
    assert "Read only works" in result.stdout
    assert "unadvertised tool" in result.stderr
    assert "Usage: /mode [edit|read-only]" in result.stderr
    assert "Switched tool mode: edit" in result.stdout
    assert "Switched tool mode: read-only" in result.stdout
    assert "Cleared 1 in-memory session approval." in result.stdout
    assert "Session approvals (in-memory only): none." in result.stdout
    assert "Wrote both" in result.stdout
    assert "2. write  executed (session-approved)" in result.stderr
    assert (tmp_path / "notes.txt").read_text(encoding="utf-8") == "secret-note"
    assert (tmp_path / "second.txt").read_text(encoding="utf-8") == "ok"
    assert terminal.call_count == 1

    # Turn 1 (read-only) advertised only read/search tools; Turn 3 (edit) advertised all tools.
    turn1_tools = [t["name"] for t in generate.call_args_list[0].kwargs["tools"]]
    turn3_tools = [t["name"] for t in generate.call_args_list[3].kwargs["tools"]]
    assert turn1_tools == ["read", "list_dir", "glob", "grep"]
    assert "write" in turn3_tools and "execute" in turn3_tools


def test_agent_chat_session_approvals_sensitive_exact_argv_and_clear(
    provider: Mock, terminal: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run_cmd = Mock(return_value=CapturedCommand(stdout="ok", exit_code=0))
    monkeypatch.setattr("mini_agent_cli.tools.run_bounded", run_cmd)
    (tmp_path / ".env").write_text("SECRET=1", encoding="utf-8")

    write_a = ToolCall("w1", "write", {"path": "a.txt", "content": "one"})
    write_b = ToolCall("w2", "write", {"path": "b.txt", "content": "two"})
    write_env = ToolCall(
        "w3", "write", {"path": ".env", "content": "SECRET=2", "overwrite": True}
    )
    exec_q1 = ToolCall("x1", "execute", {"argv": ["pytest", "-q"]})
    exec_q2 = ToolCall("x2", "execute", {"argv": ["pytest", "-q"]})
    exec_v = ToolCall("x3", "execute", {"argv": ["pytest", "-v"]})

    # Answers:
    # - write_a -> "a" (session-approves write)
    # - write_b -> auto-approved by session (no prompt!)
    # - write_env -> "a" (DENIED because .env is not session-eligible!)
    # - exec_q1 -> "a" (session-approves exact ["pytest", "-q"])
    # - exec_q2 -> auto-approved by session (no prompt!)
    # - exec_v -> "n" (different argv prompts and is denied)
    terminal.side_effect = ["a", "a", "a", "n"]
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (write_a, write_b, write_env, exec_q1, exec_q2, exec_v)),
        LLMResponse("All handled"),
    ]

    result = runner.invoke(
        app,
        ["chat", "--tools", "--no-stream"],
        input=(
            "run batch\n"
            "/permissions bogus\n"
            "/permissions\n"
            "/clear\n"
            "/permissions clear\n"
            "/exit\n"
        ),
    )

    assert result.exit_code == 0
    assert terminal.call_count == 4
    assert result.stderr.count("Approve this action? [y/N/a]") == 3
    assert result.stderr.count("Approve this action? [y/N]") == 1
    assert "Usage: /permissions [clear]" in result.stderr
    assert "Session approvals (in-memory only, 2 active):" in result.stdout
    assert "1. write (non-sensitive workspace files)" in result.stdout
    assert '2. execute ["pytest", "-q"]' in result.stdout
    assert (
        "Conversation history cleared.\nCleared 2 in-memory session approvals."
        in result.stdout
    )
    assert "No active session approvals to clear." in result.stdout
    assert "2. write  executed (session-approved)" in result.stderr
    assert "3. write  denied" in result.stderr
    assert "5. execute  executed (exit 0, session-approved)" in result.stderr
    assert "6. execute  denied" in result.stderr
    assert (tmp_path / ".env").read_text(encoding="utf-8") == "SECRET=1"
    assert run_cmd.call_count == 2


def test_agent_chat_piped_always_is_denied(
    provider: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = Mock()
    monkeypatch.setattr("mini_agent_cli.tools.run_bounded", command)
    provider.return_value.generate.side_effect = [
        LLMResponse("", (WRITE_CALL,)),
        LLMResponse("Denied piped a"),
        LLMResponse("Next"),
    ]
    result = runner.invoke(
        app,
        ["chat", "--tools", "--no-stream"],
        input="try write\na\n/exit\n",
    )
    assert result.exit_code == 0
    assert not Path("notes.txt").exists()
    assert "1. write  denied" in result.stderr
    assert provider.return_value.generate.call_args_list[-1].args[0][-1] == Message(
        "user", "a"
    )
    command.assert_not_called()


def test_agent_chat_changes_and_undo_restore_and_delete(
    provider: Mock, terminal: Mock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "existing.txt").write_text("before\n", encoding="utf-8")
    run_cmd = Mock(return_value=CapturedCommand(stdout="ok", exit_code=0))
    monkeypatch.setattr("mini_agent_cli.tools.run_bounded", run_cmd)

    edit_call = ToolCall(
        "e1",
        "edit",
        {"path": "existing.txt", "old_text": "before", "new_text": "after"},
    )
    create_call = ToolCall(
        "w1",
        "write",
        {"path": "created.txt", "content": "brand new\n"},
    )
    exec_call = ToolCall("x1", "execute", {"argv": ["echo", "hi"]})

    terminal.side_effect = ["y", "y", "y"]
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (edit_call, create_call, exec_call)),
        LLMResponse("Updated files and ran command."),
        LLMResponse("History is still intact."),
    ]

    result = runner.invoke(
        app,
        ["chat", "--tools", "--no-stream"],
        input=(
            "/help\n"
            "/changes\n"
            "/changes a b\n"
            "/changes ../outside\n"
            "/undo extra\n"
            "apply changes\n"
            "/status\n"
            "/changes\n"
            "/changes created.txt\n"
            "/undo\n"
            "/changes\n"
            "/status\n"
            "follow up\n"
            "/exit\n"
        ),
    )

    assert result.exit_code == 0
    assert "/changes" in result.stdout
    assert "/undo" in result.stdout
    assert "No workspace file changes recorded in this session." in result.stdout
    assert "Usage: /changes [path]" in result.stderr
    assert "Usage: /undo" in result.stderr
    assert "Error:" in result.stderr
    assert "Undo checkpoints: 1 (in-memory only)" in result.stdout
    assert "Session file changes (2 files across 1 turn):" in result.stdout
    assert '"existing.txt"' in result.stdout
    assert '"created.txt"' in result.stdout
    assert "-before" in result.stdout and "+after" in result.stdout
    assert "Approved commands executed during those turns" in result.stdout
    assert "Session file changes (1 file across 1 turn):" in result.stdout
    assert "Undid file changes from turn 1:" in result.stdout
    assert '  Restored: "existing.txt"' in result.stdout
    assert '  Deleted: "created.txt"' in result.stdout
    assert "Conversation history was not modified." in result.stdout
    assert (
        "Warning: Commands executed during that turn cannot be automatically undone."
        in result.stderr
    )
    assert "Undo checkpoints: 0 (in-memory only)" in result.stdout
    assert (tmp_path / "existing.txt").read_text(encoding="utf-8") == "before\n"
    assert not (tmp_path / "created.txt").exists()
    assert "History is still intact." in result.stdout
    # Verify conversation history kept turn 1 after /undo.
    follow_up_messages = generate.call_args_list[-1].args[0]
    assert Message("user", "apply changes") in follow_up_messages
    assert Message("assistant", "Updated files and ran command.") in follow_up_messages
    assert follow_up_messages[-1] == Message("user", "follow up")


def test_agent_chat_undo_refuses_external_conflict(
    provider: Mock, terminal: Mock, tmp_path: Path
) -> None:
    target = tmp_path / "notes.txt"
    target.write_text("v1\n", encoding="utf-8")
    edit_call = ToolCall(
        "e1",
        "edit",
        {"path": "notes.txt", "old_text": "v1", "new_text": "v2"},
    )
    terminal.return_value = "y"
    provider.return_value.generate.side_effect = [
        LLMResponse("", (edit_call,)),
        LLMResponse("Edited notes."),
    ]

    def scripted_inputs() -> list[str]:
        return ["edit notes", "/undo", "/exit"]

    # Mutate file externally after turn completes and before /undo runs.
    inputs = iter(scripted_inputs())

    def read_next(_prompt: str = "") -> str:
        value = next(inputs)
        if value == "/undo":
            target.write_text("external edit\n", encoding="utf-8")
        return value

    with patch("builtins.input", side_effect=read_next):
        result = runner.invoke(app, ["chat", "--tools", "--no-stream"])

    assert result.exit_code == 0
    assert "Error:" in result.stderr
    assert '"notes.txt"' in result.stderr
    assert target.read_text(encoding="utf-8") == "external edit\n"


def test_agent_chat_undo_incomplete_turn_readonly_and_clear(
    provider: Mock, terminal: Mock, tmp_path: Path
) -> None:
    (tmp_path / "keep.txt").write_text("initial\n", encoding="utf-8")
    edit_call = ToolCall(
        "e1",
        "edit",
        {"path": "keep.txt", "old_text": "initial", "new_text": "changed"},
    )
    create_call = ToolCall(
        "w1",
        "write",
        {"path": "extra.txt", "content": "temp\n"},
    )
    terminal.side_effect = ["y", "y"]
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (edit_call,)),
        LLMResponse("Turn 1 done"),
        LLMResponse("", (create_call,)),
        KeyboardInterrupt(),
    ]

    result = runner.invoke(
        app,
        ["chat", "--tools", "--no-stream"],
        input=(
            "turn 1\n"
            "turn 2 interrupted\n"
            "/mode read-only\n"
            "/changes\n"
            "/undo\n"
            "/mode edit\n"
            "/undo\n"
            "/clear\n"
            "/changes\n"
            "/exit\n"
        ),
    )

    assert result.exit_code == 0
    assert "Turn interrupted." in result.stderr
    assert (
        "Cannot undo file changes in read-only mode. Switch with /mode edit first."
        in result.stderr
    )
    assert '"extra.txt"' in result.stdout
    assert "Undid file changes from incomplete turn 2:" in result.stdout
    assert '  Deleted: "extra.txt"' in result.stdout
    assert not (tmp_path / "extra.txt").exists()
    assert (tmp_path / "keep.txt").read_text(encoding="utf-8") == "changed\n"
    assert "Cleared 1 in-memory undo checkpoint." in result.stdout
    assert "No workspace file changes recorded in this session." in result.stdout

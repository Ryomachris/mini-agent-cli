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
    LLMResponse,
    LLMTimeoutError,
    Message,
    TokenUsage,
    ToolCall,
)

runner = CliRunner()
final = LLMResponse("Done")
write = ToolCall("w1", "write", {"path": "notes", "content": "hello"})
prompt = "Approve this action? [y/N]"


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


@pytest.mark.parametrize(
    "args",
    [
        [],
        [""],
        ["  "],
        ["task", "--workspace", ""],
        ["task", "--workspace", "missing"],
        ["task", "--workspace", "file"],
        ["task", "--max-requests", "0"],
        ["task", "--max-requests", "-1"],
        ["task", "--max-requests", "1.5"],
    ],
)
def test_invalid_args(args: list[str], provider: Mock) -> None:
    Path("file").touch()
    with patch("mini_agent_cli.cli.Config.from_env") as load:
        result = runner.invoke(app, ["run", *args])
    assert result.exit_code == 2
    assert result.stderr and not result.stdout
    load.assert_not_called()
    provider.assert_not_called()


@pytest.mark.parametrize("name", ["OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_BASE_URL"])
def test_config_error(
    name: str, monkeypatch: pytest.MonkeyPatch, provider: Mock
) -> None:
    monkeypatch.setenv(name, "")
    result = runner.invoke(app, ["run", "task"])
    assert result.exit_code == 1 and name in result.stderr
    assert not result.stdout and "test-placeholder" not in result.stderr
    provider.assert_not_called()


def test_direct_answer(provider: Mock, tmp_path: Path) -> None:
    generate = provider.return_value.generate
    generate.return_value = LLMResponse("[red]done[/red]\x1b[2J\u202e")
    result = runner.invoke(app, ["run", "task"])
    assert result.exit_code == 0
    assert result.stdout == r"[red]done[/red]\x1b[2J\u202e" + "\n"
    assert json.dumps(str(tmp_path.resolve()), ensure_ascii=False) in result.stderr
    assert "automatically" in result.stderr and "NOT sandboxed" in result.stderr
    assert "sent to the model provider" in result.stderr
    assert "Requests: 1" in result.stderr and "Tools: 0" in result.stderr
    assert "Stop: completed" in result.stderr
    generate.assert_called_once()
    assert generate.call_args.args == (
        (Message("system", DEFAULT_CODING_PROMPT), Message("user", "task")),
    )
    assert [t["name"] for t in generate.call_args.kwargs["tools"]] == [
        "read",
        "write",
        "edit",
        "execute",
        "list_dir",
        "glob",
        "grep",
    ]


def test_answer_encoding_failure(provider: Mock) -> None:
    provider.return_value.generate.return_value = final
    with patch("mini_agent_cli.rendering.show_run_answer", side_effect=UnicodeError):
        result = runner.invoke(app, ["run", "task"])
    assert result.exit_code == 1
    assert "Could not write" in result.stderr and "Stop: completed" in result.stderr
    assert "Traceback" not in result.stderr


def test_read_policy_and_custom_workspace(provider: Mock, terminal: Mock) -> None:
    root = Path("demo")
    root.mkdir()
    Path("AGENTS.md").write_text("parent-guidance", encoding="utf-8")
    (root / "AGENTS.md").write_text("project-guidance", encoding="utf-8")
    (root / "README.md").write_text("private result", encoding="utf-8")
    (root / ".env").write_text("hidden", encoding="utf-8")
    calls = (
        ToolCall("a", "read", {"path": "README.md"}),
        ToolCall("b", "read", {"path": ".env"}),
        ToolCall("c", "read", {"path": "missing"}),
        ToolCall("d", "write", {}),
    )
    generate = provider.return_value.generate
    generate.side_effect = [LLMResponse("intermediate", calls), final]
    result = runner.invoke(app, ["run", "task", "--workspace", "demo"])
    assert result.exit_code == 0 and result.stdout == "Done\n"
    assert "Requests: 2" in result.stderr
    assert "1. read  executed" in result.stderr
    assert "2. read  denied" in result.stderr
    assert "3. read  failed" in result.stderr
    assert "4. write  invalid" in result.stderr
    assert prompt not in result.stderr
    terminal.assert_not_called()
    for request in generate.call_args_list:
        system = request.args[0][0]
        assert system.role == "system"
        assert "project-guidance" in system.content
        assert "parent-guidance" not in system.content
    outputs = generate.call_args.kwargs["steps"][0].outputs
    assert json.loads(outputs[0].output)["result"]["content"] == "private result"
    assert json.loads(outputs[1].output)["result"] is None
    for value in ("hidden", "private result", "intermediate"):
        assert value not in result.output


def test_invalid_project_guidance_is_reported_without_content(provider: Mock) -> None:
    Path("AGENTS.md").write_bytes(b"private-guidance\xff")
    generate = provider.return_value.generate
    generate.return_value = final

    result = runner.invoke(app, ["run", "task"])

    assert result.exit_code == 0
    assert "AGENTS.md must be valid UTF-8" in result.stderr
    assert "private-guidance" not in result.output
    assert generate.call_args.args[0][0] == Message("system", DEFAULT_CODING_PROMPT)


def test_search_then_review_and_verify(
    provider: Mock, terminal: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    Path("AGENTS.md").write_bytes(b"Run the tests.")
    Path("app.py").write_bytes(b"value = 1\n")
    Path(".env").write_bytes(b"value = private")
    terminal.side_effect = ["y", "y"]
    command = Mock(return_value=CapturedCommand(stdout="passed", exit_code=0))
    monkeypatch.setattr("mini_agent_cli.tools.run_bounded", command)
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (ToolCall("s", "grep", {"query": "value"}),)),
        LLMResponse("", (ToolCall("r", "read", {"path": "app.py"}),)),
        LLMResponse(
            "",
            (
                ToolCall(
                    "e",
                    "edit",
                    {
                        "path": "app.py",
                        "old_text": "value = 1",
                        "new_text": "value = 2",
                    },
                ),
            ),
        ),
        LLMResponse("", (ToolCall("x", "execute", {"argv": ["pytest"]}),)),
        final,
    ]
    result = runner.invoke(app, ["run", "Update value and verify"])
    assert result.exit_code == 0 and result.stdout == "Done\n"
    assert "Run the tests." in generate.call_args.args[0][0].content
    output = generate.call_args.kwargs["steps"][0].outputs[0]
    assert json.loads(output.output)["result"]["matches"] == [
        {"path": "app.py", "line_number": 1, "text": "value = 1"}
    ]
    assert terminal.call_count == 2
    assert result.stderr.index("-value = 1") < result.stderr.index(prompt)
    assert result.stderr.index("+value = 2") < result.stderr.index(prompt)
    assert Path("app.py").read_bytes() == b"value = 2\n"
    command.assert_called_once()


def test_independent_reviews(
    provider: Mock, terminal: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = Mock(
        return_value=CapturedCommand("private out", "private err", exit_code=3)
    )
    monkeypatch.setattr("mini_agent_cli.tools.run_bounded", command)
    terminal.side_effect = ["yes", "n", "y"]
    edit = ToolCall(
        "e", "edit", {"path": "notes", "old_text": "hello", "new_text": "bye"}
    )
    execute = ToolCall("x", "execute", {"argv": ["prog", "a b", ""]})
    provider.return_value.generate.side_effect = [
        LLMResponse("", (write, edit)),
        LLMResponse("", (execute,)),
        final,
    ]
    result = runner.invoke(app, ["run", "task"])
    assert result.exit_code == 0 and result.stdout == "Done\n"
    assert terminal.call_count == result.stderr.count(prompt) == 3
    assert Path("notes").read_text(encoding="utf-8") == "hello"
    assert "1. write  executed" in result.stderr
    assert "2. edit  denied" in result.stderr
    assert "3. execute  executed (exit 3)" in result.stderr
    assert 'old_text: "hello"' in result.stderr and 'new_text: "bye"' in result.stderr
    assert 'argv[1]: "a b"' in result.stderr and 'argv[2]: ""' in result.stderr
    assert "timeout: 30 (default" in result.stderr
    command.assert_called_once()
    assert "private" not in result.output


def test_approved_edit_and_repeated_review(provider: Mock, terminal: Mock) -> None:
    Path("notes").write_text("hello", encoding="utf-8")
    args: dict[str, object] = {"path": "notes", "old_text": "hello", "new_text": "bye"}
    calls = (ToolCall("e1", "edit", args), ToolCall("e2", "edit", args))
    provider.return_value.generate.side_effect = [LLMResponse("", calls), final]
    terminal.side_effect = ["n", "y"]
    result = runner.invoke(app, ["run", "task"])
    assert result.exit_code == 0 and terminal.call_count == 2
    assert "1. edit  denied" in result.stderr and "2. edit  executed" in result.stderr
    assert Path("notes").read_text(encoding="utf-8") == "bye"


def test_piped_yes(provider: Mock, monkeypatch: pytest.MonkeyPatch) -> None:
    command = Mock()
    monkeypatch.setattr("mini_agent_cli.tools.run_bounded", command)
    execute = ToolCall("x", "execute", {"argv": ["prog"]})
    provider.return_value.generate.side_effect = [
        LLMResponse("", (write, execute)),
        final,
    ]
    result = runner.invoke(app, ["run", "task"], input="yes\nyes\n")
    assert result.exit_code == 0 and not Path("notes").exists()
    assert "write  denied" in result.stderr and "execute  denied" in result.stderr
    assert prompt not in result.stderr
    assert "hello" not in result.stderr and "prog" not in result.stderr
    assert "Arguments:" not in result.stderr
    command.assert_not_called()


@pytest.mark.parametrize(
    "answer", ["\n", "no\n", EOFError(), KeyboardInterrupt(), OSError(), RuntimeError()]
)
def test_failed_review(provider: Mock, terminal: Mock, answer: object) -> None:
    terminal.side_effect = [answer]
    provider.return_value.generate.side_effect = [LLMResponse("", (write,)), final]
    result = runner.invoke(app, ["run", "task"])
    assert result.exit_code == 0 and "write  denied" in result.stderr
    assert not Path("notes").exists()


@pytest.mark.parametrize(("limit", "count"), [([], 5), (["--max-requests", "2"], 2)])
def test_limit(provider: Mock, terminal: Mock, limit: list[str], count: int) -> None:
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (ToolCall(str(i), "read", {"path": "missing"}),))
        for i in range(count - 1)
    ] + [LLMResponse("", (write,))]
    result = runner.invoke(app, ["run", "task", *limit])
    assert result.exit_code == 1 and not result.stdout
    assert generate.call_count == count
    assert f"Requests: {count}" in result.stderr
    assert f"Tools: {count - 1}" in result.stderr
    assert "max_requests" in result.stderr
    terminal.assert_not_called()


@pytest.mark.parametrize(
    ("last", "reason"),
    [
        (LLMResponse(" "), "invalid_response"),
        (LLMTimeoutError("private"), "provider_error"),
        (LLMResponse("", (write,)), "max_requests"),
    ],
)
def test_incomplete_after_write(
    provider: Mock, terminal: Mock, last: object, reason: str
) -> None:
    terminal.return_value = "yes"
    provider.return_value.generate.side_effect = [LLMResponse("", (write,)), last]
    limit = "2" if reason == "max_requests" else "3"
    result = runner.invoke(app, ["run", "task", "--max-requests", limit])
    assert result.exit_code == 1 and not result.stdout
    assert Path("notes").read_text(encoding="utf-8") == "hello"
    assert "1. write  executed" in result.stderr and reason in result.stderr
    assert "changes may persist" in result.stderr and "Error:" in result.stderr
    assert "private" not in result.stderr


@pytest.mark.parametrize(
    ("error", "code"),
    [(KeyboardInterrupt(), 130), (EOFError(), 1), (RuntimeError("private"), 1)],
)
def test_interrupted_task(provider: Mock, error: BaseException, code: int) -> None:
    provider.return_value.generate.side_effect = error
    result = runner.invoke(app, ["run", "task"])
    assert result.exit_code == code and not result.stdout
    assert "changes may persist" in result.stderr
    assert "Traceback" not in result.stderr and "private" not in result.stderr


@pytest.mark.parametrize("stage", ["startup", "summary", "both", "stderr"])
def test_output_failure(provider: Mock, stage: str) -> None:
    from mini_agent_cli import rendering

    generate = provider.return_value.generate
    generate.return_value = final
    with (
        patch.object(rendering.errors, "print", wraps=rendering.errors.print) as err,
        patch.object(
            rendering, "show_run_start", wraps=rendering.show_run_start
        ) as start,
        patch.object(
            rendering, "show_run_summary", wraps=rendering.show_run_summary
        ) as summary,
        patch.object(
            rendering, "show_run_answer", wraps=rendering.show_run_answer
        ) as answer,
    ):
        failure = OSError("private")
        if stage == "stderr":
            err.side_effect = failure
        elif stage == "startup":
            start.side_effect = failure
        else:
            summary.side_effect = failure
        if stage == "both":
            answer.side_effect = UnicodeError("private")
        result = runner.invoke(app, ["run", "task"])
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert generate.call_count == int(stage in ("summary", "both"))
    assert "private" not in result.output


def test_provider_init_failure(provider: Mock) -> None:
    provider.side_effect = RuntimeError("private")
    result = runner.invoke(app, ["run", "task"])
    assert result.exit_code == 1 and "initialize" in result.stderr
    assert "private" not in result.output and "persist" not in result.output


def test_context_rejected_before_provider_request(provider: Mock) -> None:
    result = runner.invoke(app, ["run", "task", "--max-context-bytes", "1"])
    assert result.exit_code == 1 and not result.stdout
    assert "Requests: 0" in result.stderr and "Stop: context_limit" in result.stderr
    provider.return_value.generate.assert_not_called()


def test_cli_tool_budget_reports_usage_without_review(
    provider: Mock, terminal: Mock
) -> None:
    provider.return_value.generate.return_value = LLMResponse(
        "", (write, ToolCall("r", "read", {"path": "notes"})), usage=TokenUsage(100, 12)
    )
    result = runner.invoke(app, ["run", "task", "--max-tool-calls", "1"])
    assert result.exit_code == 1 and not result.stdout
    assert "Stop: max_tool_calls" in result.stderr and "112 total" in result.stderr
    terminal.assert_not_called()
    assert not Path("notes").exists()


def test_run_progress_order_and_failure_isolation(
    provider: Mock, terminal: Mock
) -> None:
    Path("app.py").write_text("value = 1\n", encoding="utf-8")
    edit = ToolCall(
        "e1",
        "edit",
        {"path": "app.py", "old_text": "value = 1", "new_text": "value = 2"},
    )
    terminal.return_value = "y"
    provider.return_value.generate.side_effect = [LLMResponse("", (edit,)), final]

    result = runner.invoke(app, ["run", "Update app"])

    assert result.exit_code == 0 and result.stdout == "Done\n"
    markers = [
        "[Request 1/5] Waiting for model...",
        "[Request 1/5] Received 1 tool call (",
        "[Tool 1/20] Starting edit...",
        prompt,
        "[Tool 1/20] edit: executed (",
        "[Request 2/5] Waiting for model...",
        "[Request 2/5] Completed (",
        "Summary",
    ]
    positions = [result.stderr.index(marker) for marker in markers]
    assert positions == sorted(positions)

    provider.return_value.generate.side_effect = None
    provider.return_value.generate.return_value = final
    with patch(
        "mini_agent_cli.rendering.show_agent_event",
        side_effect=OSError("private-progress"),
    ):
        isolated = runner.invoke(app, ["run", "Simple task"])
    assert isolated.exit_code == 0 and isolated.stdout == "Done\n"
    assert "private-progress" not in isolated.output
    assert "on_text_delta" not in provider.return_value.generate.call_args.kwargs


def test_run_help_mentions_read_only(provider: Mock) -> None:
    with patch("mini_agent_cli.cli.Config.from_env") as load:
        help_result = runner.invoke(app, ["run", "--help"])
    assert help_result.exit_code == 0
    assert "--read-only" in Text.from_ansi(help_result.output).plain
    load.assert_not_called()


def test_run_read_only_hides_and_denies_mutating_tools(
    provider: Mock, terminal: Mock, tmp_path: Path
) -> None:
    (tmp_path / "README.md").write_text("hello", encoding="utf-8")
    generate = provider.return_value.generate
    generate.side_effect = [
        LLMResponse("", (ToolCall("r1", "read", {"path": "README.md"}),)),
        final,
    ]

    result = runner.invoke(app, ["run", "inspect", "--read-only"])

    assert result.exit_code == 0
    assert result.stdout == "Done\n"
    assert "Mode: read-only" in result.stderr
    assert "Writes, edits and commands require approval." not in result.stderr
    assert "1. read  executed" in result.stderr
    terminal.assert_not_called()
    advertised = [t["name"] for t in generate.call_args_list[0].kwargs["tools"]]
    assert advertised == ["read", "list_dir", "glob", "grep"]

    generate.reset_mock()
    generate.side_effect = [
        LLMResponse("", (ToolCall("w1", "write", {"path": "out.txt", "content": "x"}),))
    ]
    blocked = runner.invoke(app, ["run", "write something", "--read-only"])
    assert blocked.exit_code == 1
    assert "unadvertised tool" in blocked.stderr
    assert not (tmp_path / "out.txt").exists()
    terminal.assert_not_called()


def test_run_never_offers_session_approval(provider: Mock, terminal: Mock) -> None:
    terminal.return_value = "a"
    provider.return_value.generate.side_effect = [LLMResponse("", (write,)), final]

    result = runner.invoke(app, ["run", "task"])

    assert result.exit_code == 0
    assert prompt in result.stderr
    assert "[y/N/a]" not in result.stderr
    assert "1. write  denied" in result.stderr
    assert not Path("notes").exists()

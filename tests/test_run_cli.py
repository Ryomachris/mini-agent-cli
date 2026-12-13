import json
from collections.abc import Iterator
from pathlib import Path
from subprocess import CompletedProcess
from unittest.mock import Mock, patch

import pytest
from typer.testing import CliRunner

from mini_agent_cli.cli import app
from mini_agent_cli.llm import LLMResponse, LLMTimeoutError, Message, ToolCall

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
    monkeypatch.setattr("subprocess.run", Mock(side_effect=AssertionError))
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
    assert generate.call_args.args == ((Message("user", "task"),),)
    assert [t["name"] for t in generate.call_args.kwargs["tools"]] == [
        "read",
        "write",
        "edit",
        "execute",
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
    outputs = generate.call_args.kwargs["steps"][0].outputs
    assert json.loads(outputs[0].output)["result"]["content"] == "private result"
    assert json.loads(outputs[1].output)["result"] is None
    for value in ("hidden", "private result", "intermediate"):
        assert value not in result.output


def test_independent_reviews(
    provider: Mock, terminal: Mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    command = Mock(
        return_value=CompletedProcess(["prog"], 3, "private out", "private err")
    )
    monkeypatch.setattr("subprocess.run", command)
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
    monkeypatch.setattr("subprocess.run", command)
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
            rendering, "show_run_answer", wraps=rendering.show_run_answer
        ) as answer,
    ):
        failure = OSError("private")
        if stage == "stderr":
            err.side_effect = failure
        elif stage == "startup":
            err.side_effect = [failure, None]
        else:
            err.side_effect = [None, failure, None]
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

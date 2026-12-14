import json
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest
from rich.text import Text
from typer.testing import CliRunner

from mini_agent_cli.cli import app
from mini_agent_cli.config import Config
from mini_agent_cli.llm import (
    LLMResponse,
    LLMTimeoutError,
    Message,
    TextDeltaHandler,
)
from mini_agent_cli.repl_input import (
    HISTORY_FILENAME,
    MAX_INPUT_BYTES,
    InputHistory,
    InputHistoryError,
)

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
    assert [c.args for c in generate.call_args_list] == [
        (first,),
        ((*first, Message("assistant", "A"), Message("user", "second")),),
        ((system, Message("user", "third")),),
    ]
    assert all(callable(c.kwargs["on_text_delta"]) for c in generate.call_args_list)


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
    assert generate.call_args.args == ((Message("user", "next"),),)
    assert callable(generate.call_args.kwargs["on_text_delta"])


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


def test_chat_streaming_and_no_stream(provider: Mock) -> None:
    def stream_reply(
        messages: tuple[Message, ...],
        *,
        on_text_delta: TextDeltaHandler | None = None,
    ) -> LLMResponse:
        assert messages[-1] == Message("user", "hello")
        assert on_text_delta is not None
        on_text_delta("He")
        on_text_delta("llo\x1b[2J")
        return LLMResponse("Hello\x1b[2J")

    provider.return_value.generate.side_effect = stream_reply
    streamed = runner.invoke(app, ["chat"], input="hello\n/exit\n")
    assert streamed.exit_code == 0
    assert streamed.stdout.count("Assistant>") == 1
    assert streamed.stdout.count(r"Hello\x1b[2J") == 1
    assert "\x1b[2J" not in streamed.stdout

    provider.return_value.generate.side_effect = None
    provider.return_value.generate.reset_mock()
    provider.return_value.generate.return_value = LLMResponse("Plain")
    no_stream = runner.invoke(app, ["chat", "--no-stream"], input="hello\n/exit\n")
    assert no_stream.exit_code == 0
    assert "Plain" in no_stream.stdout
    assert provider.return_value.generate.call_args_list == [
        call((Message("user", "hello"),))
    ]


def test_chat_midstream_error_and_interrupt_keep_clean_output(provider: Mock) -> None:
    calls = 0

    def fail_then_succeed(
        messages: tuple[Message, ...],
        *,
        on_text_delta: TextDeltaHandler | None = None,
    ) -> LLMResponse:
        nonlocal calls
        calls += 1
        assert on_text_delta is not None
        if calls == 1:
            on_text_delta("Partial")
            raise LLMTimeoutError("Timed out")
        assert messages == (Message("user", "next"),)
        on_text_delta("Recovered")
        return LLMResponse("Recovered")

    provider.return_value.generate.side_effect = fail_then_succeed
    result = runner.invoke(app, ["chat"], input="first\nnext\n/exit\n")
    assert result.exit_code == 0
    assert "Partial\n" in result.stdout
    assert "Timed out" in result.stderr
    assert "Recovered\n" in result.stdout

    def interrupt_midstream(
        messages: tuple[Message, ...],
        *,
        on_text_delta: TextDeltaHandler | None = None,
    ) -> LLMResponse:
        assert messages == (Message("user", "stop"),)
        assert on_text_delta is not None
        on_text_delta("Cut")
        raise KeyboardInterrupt

    provider.return_value.generate.side_effect = interrupt_midstream
    interrupted = runner.invoke(app, ["chat"], input="stop\n")
    assert interrupted.exit_code == 0
    assert "Cut\nGoodbye!" in interrupted.stdout
    assert "Traceback" not in interrupted.output


def test_chat_multiline_backslash_and_escaped_literal(provider: Mock) -> None:
    generate = provider.return_value.generate
    generate.side_effect = [LLMResponse("R1"), LLMResponse("R2"), LLMResponse("R3")]
    result = runner.invoke(
        app,
        ["chat", "--no-stream"],
        input="first line\\\nsecond line\nkeep slash\\\\\n/usr/bin/\\\npython\n/exit\n",
    )
    assert result.exit_code == 0
    assert "...> " in result.stdout
    assert "Unknown command" not in result.stderr
    assert [c.args[0][-1] for c in generate.call_args_list] == [
        Message("user", "first line\nsecond line"),
        Message("user", "keep slash\\"),
        Message("user", "/usr/bin/\npython"),
    ]


def test_chat_multiline_triple_quote_block_with_leading_slash(provider: Mock) -> None:
    block_lines = [
        "/usr/bin/python",
        "",
        "```python",
        "    def greet():",
        '        return "hi"',
        "```",
    ]
    expected = "\n".join(block_lines)
    generate = provider.return_value.generate
    generate.return_value = LLMResponse("Got block")
    result = runner.invoke(
        app,
        ["chat", "--no-stream"],
        input=f'"""\n{expected}\n"""\n/history\n/exit\n',
    )
    assert result.exit_code == 0
    assert "Unknown command" not in result.stderr
    assert generate.call_args_list == [call((Message("user", expected),))]
    assert "Recent input history:" in result.stdout
    assert r"1. /usr/bin/python\n\n```python" in result.stdout


def test_chat_mid_multiline_interrupt_cancels_draft_only(
    provider: Mock, isolate_session_storage: Path
) -> None:
    generate = provider.return_value.generate
    generate.return_value = LLMResponse("After cancel")
    scripted_inputs: list[object] = [
        "draft one\\",
        KeyboardInterrupt(),
        '"""',
        "draft two",
        KeyboardInterrupt(),
        "real prompt",
        "/history",
        "/exit",
    ]
    with patch("builtins.input", side_effect=scripted_inputs):
        result = runner.invoke(app, ["chat", "--no-stream"])
    assert result.exit_code == 0
    assert result.stderr.count("Multi-line input cancelled.") == 2
    assert generate.call_args_list == [call((Message("user", "real prompt"),))]
    assert "1. real prompt" in result.stdout
    assert "draft one" not in result.output
    assert "draft two" not in result.output
    history_file = isolate_session_storage / HISTORY_FILENAME
    lines = history_file.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["text"] for line in lines] == ["real prompt"]


@pytest.mark.parametrize("raw_input", ["dangling\\\n", '"""\nunclosed block\n'])
def test_chat_mid_multiline_eof_discards_draft_and_exits_cleanly(
    provider: Mock, isolate_session_storage: Path, raw_input: str
) -> None:
    result = runner.invoke(app, ["chat", "--no-stream"], input=raw_input)
    assert result.exit_code == 0
    assert "Goodbye!" in result.stdout
    assert "Multi-line input cancelled." not in result.stderr
    provider.return_value.generate.assert_not_called()
    assert not (isolate_session_storage / HISTORY_FILENAME).exists()


def test_chat_oversize_input_errors_without_crashing_or_recording(
    provider: Mock, isolate_session_storage: Path
) -> None:
    oversize = "a" * (MAX_INPUT_BYTES + 1)
    generate = provider.return_value.generate
    generate.return_value = LLMResponse("Accepted")
    result = runner.invoke(
        app,
        ["chat", "--no-stream"],
        input=f"{oversize}\nnormal prompt\n/history\n/exit\n",
    )
    assert result.exit_code == 0
    assert "Error:" in result.stderr
    assert str(MAX_INPUT_BYTES) in result.stderr
    assert generate.call_args_list == [call((Message("user", "normal prompt"),))]
    assert "1. normal prompt" in result.stdout
    history_file = isolate_session_storage / HISTORY_FILENAME
    lines = history_file.read_text(encoding="utf-8").splitlines()
    assert [json.loads(line)["text"] for line in lines] == ["normal prompt"]


def test_chat_input_history_persists_sanitizes_and_excludes_slash_commands(
    provider: Mock,
    isolate_session_storage: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    generate = provider.return_value.generate
    generate.side_effect = [LLMResponse("One"), LLMResponse("Two")]
    tricky = "hello [red]markup[/red]\x1b[2J\u202e"

    first = runner.invoke(
        app,
        ["chat", "--no-stream"],
        input=f"/help\n/status\n/history\n/history extra\n/clear\n{tricky}\n/history\n/exit\n",
    )
    assert first.exit_code == 0
    assert "No input history yet." in first.stdout
    assert "Unknown command" in first.stderr
    assert "Recent input history:" in first.stdout
    assert r"1. hello [red]markup[/red]\x1b[2J\u202e" in first.stdout
    assert "\x1b[2J" not in first.stdout
    assert "\u202e" not in first.stdout
    assert list(tmp_path.iterdir()) == []

    history_file = isolate_session_storage / HISTORY_FILENAME
    assert history_file.is_file()
    first_entries = [
        json.loads(line)["text"]
        for line in history_file.read_text(encoding="utf-8").splitlines()
    ]
    assert first_entries == [tricky]

    second = runner.invoke(
        app,
        ["chat", "--no-stream"],
        input="/history\nsecond msg\n/history\n/exit\n",
    )
    assert second.exit_code == 0
    assert r"1. hello [red]markup[/red]\x1b[2J\u202e" in second.stdout
    assert "2. second msg" in second.stdout
    assert list(tmp_path.iterdir()) == []
    second_entries = [
        json.loads(line)["text"]
        for line in history_file.read_text(encoding="utf-8").splitlines()
    ]
    assert second_entries == [tricky, "second msg"]


def test_chat_no_save_keeps_history_in_memory_without_writing_file(
    provider: Mock, isolate_session_storage: Path
) -> None:
    provider.return_value.generate.return_value = LLMResponse("OK")
    result = runner.invoke(
        app,
        ["chat", "--no-save", "--no-stream"],
        input="/history\nephemeral prompt\n/history\n/exit\n",
    )
    assert result.exit_code == 0
    assert "No input history yet (in-memory only)." in result.stdout
    assert "Recent input history (in-memory only):" in result.stdout
    assert "1. ephemeral prompt" in result.stdout
    assert not (isolate_session_storage / HISTORY_FILENAME).exists()


def test_chat_corrupted_history_degrades_safely_with_warning(
    provider: Mock, isolate_session_storage: Path
) -> None:
    history_file = isolate_session_storage / HISTORY_FILENAME
    history_file.write_text("{corrupt-json\n", encoding="utf-8")
    provider.return_value.generate.return_value = LLMResponse("Still works")

    result = runner.invoke(
        app,
        ["chat", "--no-stream"],
        input="hello after corrupt\n/history\n/exit\n",
    )
    assert result.exit_code == 0
    assert "Warning:" in result.stderr
    assert "invalid JSON" in result.stderr
    assert "Still works" in result.stdout
    assert "Recent input history (in-memory only):" in result.stdout
    assert "1. hello after corrupt" in result.stdout
    assert history_file.read_text(encoding="utf-8") == "{corrupt-json\n"


def test_chat_history_save_failure_warns_and_continues(provider: Mock) -> None:
    provider.return_value.generate.return_value = LLMResponse("Reply anyway")
    with patch.object(
        InputHistory, "record", side_effect=InputHistoryError("disk full")
    ):
        result = runner.invoke(
            app,
            ["chat", "--no-stream"],
            input="hello\n/exit\n",
        )
    assert result.exit_code == 0
    assert "Warning: Could not save input history: disk full" in result.stderr
    assert "Reply anyway" in result.stdout


def test_plain_chat_rejects_changes_and_undo(provider: Mock) -> None:
    result = runner.invoke(
        app,
        ["chat"],
        input="/changes\n/changes notes.txt\n/undo\n/undo extra\n/exit\n",
    )
    assert result.exit_code == 0
    assert (
        result.stderr.count("File change tracking is only available in chat --tools.")
        == 2
    )
    assert result.stderr.count("Undo is only available in chat --tools.") == 2
    provider.return_value.generate.assert_not_called()

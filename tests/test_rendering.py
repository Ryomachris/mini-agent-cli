import json
from collections.abc import Callable
from pathlib import Path

import pytest

from mini_agent_cli.agent import (
    AgentResult,
    AgentStopReason,
    RequestFinishedEvent,
    RequestStartedEvent,
    ToolFinishedEvent,
    ToolStartedEvent,
)
from mini_agent_cli.checkpoints import (
    ChangesSummary,
    FileChangeSummary,
    UndoResult,
)
from mini_agent_cli.llm import TokenUsage, ToolCall
from mini_agent_cli.permissions import (
    ExecutionMode,
    PermissionDecision,
    PermissionRequest,
    SessionApprovalRule,
)
from mini_agent_cli.rendering import (
    AgentStreamRenderer,
    StreamReplyWriter,
    sanitize_terminal_text,
    show_agent_chat_start,
    show_agent_event,
    show_agent_reply,
    show_approval_prompt,
    show_approval_request,
    show_changes,
    show_cleared,
    show_help,
    show_incomplete_turn,
    show_input_history,
    show_mode,
    show_multiline_cancelled,
    show_permissions,
    show_permissions_cleared,
    show_reply,
    show_run_start,
    show_run_summary,
    show_session_status,
    show_turn_outcomes,
    show_undo_result,
    show_usage,
)
from mini_agent_cli.sessions import SessionStatus
from mini_agent_cli.tool_executor import ExecutionStatus, ToolExecutionOutcome
from mini_agent_cli.tools import ExecuteResult


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("中文 😀\r\n    code\n\tend", "中文 😀\n    code\n\tend"),
        ("\x1b[2J\x1b[31m", r"\x1b[2J\x1b[31m"),
        ("\x1b]0;title\x07", r"\x1b]0;title\x07"),
        ("\r\b\x00\x7f\x9b", r"\x0d\x08\x00\x7f\x9b"),
    ],
)
def test_sanitize(text: str, expected: str) -> None:
    assert sanitize_terminal_text(text) == expected


def test_reply_is_literal_text(capsys: pytest.CaptureFixture[str]) -> None:
    show_reply("[bold]Hello[/bold][/bad]\n    code\x1b[2J")
    output = capsys.readouterr().out
    assert "[bold]Hello[/bold][/bad]\n    code\\x1b[2J" in output
    assert "\x1b[2J" not in output


def test_full_review(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    content = "[red]中文[/red]\r\n\t\\n\x1b[2J\x9b\u202e" + "x" * 5000 + "tail"
    call = ToolCall("id\n\x07", "write", {"path": "[bold]", "content": content})
    target = tmp_path / "[bold]"
    show_approval_request(PermissionRequest(call, tmp_path, target))
    out, err = capsys.readouterr()
    assert not out and 'Tool: "write"' in err
    assert r'Call ID: "id\n\u0007"' in err
    assert json.dumps(str(tmp_path), ensure_ascii=False) in err
    assert json.dumps(str(target), ensure_ascii=False) in err
    assert r"[red]中文[/red]\r\n\t\\n\u001b[2J\x9b\u202e" in err
    assert "x" * 5000 + "tail" in err
    assert "overwrite: false (default)" in err


def test_edit_review_previews_change_and_escapes_file_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "notes.txt"
    original = "first\r\n[red]before\x1b[2J\u202e\r\n"
    target.write_bytes(original.encode("utf-8"))
    call = ToolCall(
        "edit-1",
        "edit",
        {"path": target.name, "old_text": "before", "new_text": "after"},
    )

    show_approval_request(PermissionRequest(call, tmp_path, target))

    err = capsys.readouterr().err
    assert 'old_text: "before"' in err and 'new_text: "after"' in err
    assert "Diff preview:" in err
    assert r"    -[red]before\x1b[2J\u202e\r" in err
    assert r"    +[red]after\x1b[2J\u202e\r" in err
    assert "\x1b[2J" not in err and "\u202e" not in err
    assert target.read_bytes() == original.encode("utf-8")


def test_write_review_previews_creating_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "new.txt"
    call = ToolCall("write-1", "write", {"path": target.name, "content": "hello"})

    show_approval_request(PermissionRequest(call, tmp_path, target))

    err = capsys.readouterr().err
    assert "--- /dev/null" in err and "+++ proposed" in err
    assert "    +hello" in err
    assert "No newline at end of file" in err
    assert not target.exists()


def test_write_review_skips_sensitive_ancestor(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    private = tmp_path / ".env.backup"
    private.mkdir()
    target = private / "settings.txt"
    target.write_text("private-example", encoding="utf-8")
    call = ToolCall(
        "write-1",
        "write",
        {"path": ".env.backup/settings.txt", "content": "updated", "overwrite": True},
    )

    show_approval_request(PermissionRequest(call, tmp_path, target))

    err = capsys.readouterr().err
    assert "Unavailable. Target is a sensitive path." in err
    assert "private-example" not in err


def test_write_review_truncates_preview_and_keeps_complete_arguments(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    target = tmp_path / "new.txt"
    content = "x\n" * 100 + "tail"
    call = ToolCall("write-1", "write", {"path": target.name, "content": content})

    show_approval_request(PermissionRequest(call, tmp_path, target))

    err = capsys.readouterr().err
    assert json.dumps(content) in err
    assert "diff preview truncated" in err
    assert "    +tail" not in err


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (
            ToolCall("w", "write", {"path": "f", "content": "", "overwrite": True}),
            "overwrite: true",
        ),
        (
            ToolCall("x", "execute", {"argv": ["prog", "[red]\x1b"], "timeout": 2}),
            r'argv[1]: "[red]\u001b"',
        ),
    ],
)
def test_explicit_arguments(
    call: ToolCall, expected: str, capsys: pytest.CaptureFixture[str]
) -> None:
    show_approval_request(PermissionRequest(call, Path(".")))
    err = capsys.readouterr().err
    assert expected in err and "default" not in err
    if call.name == "execute":
        assert "timeout: 2" in err


def test_agent_chat_rendering(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    show_agent_chat_start(tmp_path)
    out, err = capsys.readouterr()
    assert not out
    assert "mini-agent chat --tools" in err
    assert json.dumps(str(tmp_path), ensure_ascii=False) in err
    assert "until /clear" in err and "NOT sandboxed" in err

    show_turn_outcomes(())
    assert capsys.readouterr() == ("", "")

    outcome = ToolExecutionOutcome(
        "c1",
        "execute",
        ExecutionStatus.EXECUTED,
        PermissionDecision.ASK,
        result=ExecuteResult(ok=True, argv=("prog",), exit_code=3),
    )
    show_turn_outcomes((outcome,))
    show_agent_reply("[red]ok[/red]\x1b[2J\u202e")
    out, err = capsys.readouterr()
    assert "Tools (1):" in err and "1. execute  executed (exit 3)" in err
    assert "Assistant>" in out and r"[red]ok[/red]\x1b[2J\u202e" in out

    incomplete = AgentResult(AgentStopReason.MAX_REQUESTS, 5, (outcome,))
    show_incomplete_turn(incomplete)
    out, err = capsys.readouterr()
    assert not out
    assert "Turn summary" in err and "Stop: max_requests" in err
    assert "Turn not saved to conversation history." in err
    assert "Earlier filesystem changes may persist." in err


@pytest.mark.parametrize("render", [show_run_summary, show_incomplete_turn])
def test_summary_shows_reported_usage_and_compaction(
    render: Callable[[AgentResult], None], capsys: pytest.CaptureFixture[str]
) -> None:
    result = AgentResult(
        AgentStopReason.MAX_REQUESTS,
        5,
        (),
        usage=TokenUsage(24, 6),
        context_compacted=True,
    )
    render(result)
    out, err = capsys.readouterr()
    assert not out
    assert "Reported tokens: 24 input, 6 output, 30 total" in err
    assert "Earlier conversation history was compacted." in err


def test_show_usage_omits_unreported_counts(capsys: pytest.CaptureFixture[str]) -> None:
    show_usage(None)
    assert capsys.readouterr() == ("", "")


def test_show_agent_event_formats_and_escapes_to_stderr(
    capsys: pytest.CaptureFixture[str],
) -> None:
    exec_outcome = ToolExecutionOutcome(
        "x1",
        "execute",
        ExecutionStatus.EXECUTED,
        PermissionDecision.ASK,
        result=ExecuteResult(ok=True, argv=("secret-cmd",), exit_code=2),
    )
    read_outcome = ToolExecutionOutcome(
        "r1",
        "[red]read\x1b[2J\u202e",
        ExecutionStatus.DENIED,
        PermissionDecision.DENY,
        error="Denied by policy.",
    )
    for event in (
        RequestStartedEvent(1, 5),
        RequestFinishedEvent(1, 5, tool_call_count=1, duration_seconds=0.42),
        RequestFinishedEvent(2, 5, tool_call_count=2, duration_seconds=1.25),
        RequestFinishedEvent(3, 5, tool_call_count=0, duration_seconds=0.1),
        RequestFinishedEvent(
            4, 5, tool_call_count=0, duration_seconds=0.5, failed=True
        ),
        ToolStartedEvent(1, 20, "x1", "execute"),
        ToolFinishedEvent(1, 20, exec_outcome, 1.03),
        ToolStartedEvent(2, 20, "r1", "[red]read\x1b[2J\u202e"),
        ToolFinishedEvent(2, 20, read_outcome, 0.01),
    ):
        show_agent_event(event)

    out, err = capsys.readouterr()
    assert not out
    assert "[Request 1/5] Waiting for model..." in err
    assert "[Request 1/5] Received 1 tool call (0.42s)" in err
    assert "[Request 2/5] Received 2 tool calls (1.25s)" in err
    assert "[Request 3/5] Completed (0.10s)" in err
    assert "[Request 4/5] Request failed (0.50s)" in err
    assert "[Tool 1/20] Starting execute..." in err
    assert "[Tool 1/20] execute: executed (exit 2, 1.03s)" in err
    assert r"[Tool 2/20] Starting [red]read\x1b[2J\u202e..." in err
    assert r"[Tool 2/20] [red]read\x1b[2J\u202e: denied (0.01s)" in err
    assert "secret-cmd" not in err
    assert "\x1b[2J" not in err and "\u202e" not in err


def test_stream_reply_writer_escapes_and_merges_split_crlf(
    capsys: pytest.CaptureFixture[str],
) -> None:
    writer = StreamReplyWriter(escape_format_chars=True)
    writer.write("")
    assert not writer.has_output
    writer.write("[red]a\r")
    writer.write("\nb\r")
    writer.write("c\r")
    writer.write("\r")
    writer.write("\n\x1b[2J\u202e\r")
    writer.finish()
    writer.finish()

    out, err = capsys.readouterr()
    assert not err
    assert writer.has_output
    assert out == "Assistant>\n[red]a\nb\\x0dc\\x0d\n\\x1b[2J\\u202e\\x0d\n"
    assert "\x1b[2J" not in out and "\u202e" not in out

    empty_writer = StreamReplyWriter()
    empty_writer.finish()
    assert capsys.readouterr() == ("", "")


def test_agent_stream_renderer_tracks_per_request_streaming(
    capsys: pytest.CaptureFixture[str],
) -> None:
    renderer = AgentStreamRenderer()
    renderer.on_event(RequestStartedEvent(1, 3))
    renderer.on_text_delta("Checking")
    assert renderer.streamed_last_request
    renderer.on_event(
        RequestFinishedEvent(1, 3, tool_call_count=1, duration_seconds=0.2)
    )
    out, err = capsys.readouterr()
    assert out == "Assistant>\nChecking\n"
    assert "[Request 1/3] Waiting for model..." in err
    assert "[Request 1/3] Received 1 tool call (0.20s)" in err

    renderer.on_event(RequestStartedEvent(2, 3))
    assert not renderer.streamed_last_request
    renderer.on_event(
        RequestFinishedEvent(2, 3, tool_call_count=0, duration_seconds=0.1)
    )
    out, err = capsys.readouterr()
    assert not out
    assert not renderer.streamed_last_request
    assert "[Request 2/3] Completed (0.10s)" in err


def test_show_help_includes_history_and_multiline_tips(
    capsys: pytest.CaptureFixture[str],
) -> None:
    show_help(tools=False)
    out, err = capsys.readouterr()
    assert not err
    assert "Available commands:" in out
    assert "/history" in out
    assert "/mode" not in out
    assert "/permissions" not in out
    assert "/changes" not in out
    assert "/undo" not in out
    assert "/compact" not in out
    assert "Input tips:" in out
    assert "\\" in out and "\\\\" in out and '"""' in out

    show_help(tools=True)
    out, err = capsys.readouterr()
    assert not err
    assert "/history" in out
    assert "/mode" in out
    assert "/permissions" in out
    assert "/changes" in out
    assert "/undo" in out
    assert "/compact" in out
    assert "Input tips:" in out
    assert '"""' in out


def test_show_input_history_empty_states(capsys: pytest.CaptureFixture[str]) -> None:
    show_input_history([], persisted=True)
    out, err = capsys.readouterr()
    assert not err
    assert "No input history yet." in out
    assert "in-memory only" not in out

    show_input_history([], persisted=False)
    out, err = capsys.readouterr()
    assert not err
    assert "No input history yet" in out
    assert "in-memory only" in out


def test_show_input_history_sanitizes_collapses_and_truncates(
    capsys: pytest.CaptureFixture[str],
) -> None:
    entries = [
        (1, "hello world"),
        (2, "line1\nline2\tindented\r\nline3"),
        (3, "[bold red]danger[/bold red]\x1b[2J\u202e\x07"),
    ]
    show_input_history(entries, persisted=True, max_preview_chars=120)
    out, err = capsys.readouterr()
    assert not err
    lines = out.strip().splitlines()
    assert len(lines) == 4
    assert lines[0] == "Recent input history:"
    assert lines[1] == "  1. hello world"
    assert lines[2] == r"  2. line1\nline2\tindented\nline3"
    assert lines[3] == r"  3. [bold red]danger[/bold red]\x1b[2J\u202e\x07"
    assert "\x1b[2J" not in out and "\u202e" not in out and "\x07" not in out

    show_input_history([(4, "abcdefghijklmno")], persisted=False, max_preview_chars=10)
    out, err = capsys.readouterr()
    assert not err
    lines = out.strip().splitlines()
    assert lines == [
        "Recent input history (in-memory only):",
        "  4. abcdefg...",
    ]

    show_input_history([(5, "abcdef")], persisted=True, max_preview_chars=3)
    out, err = capsys.readouterr()
    assert not err
    assert out.strip().splitlines() == ["Recent input history:", "  5. abc"]

    show_input_history([(6, "abcdef")], persisted=True, max_preview_chars=6)
    out, err = capsys.readouterr()
    assert not err
    assert out.strip().splitlines() == ["Recent input history:", "  6. abcdef"]


def test_show_multiline_cancelled_writes_to_stderr_only(
    capsys: pytest.CaptureFixture[str],
) -> None:
    show_multiline_cancelled()
    out, err = capsys.readouterr()
    assert not out
    assert "Multi-line input cancelled." in err


def test_read_only_start_banners(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    show_agent_chat_start(tmp_path, read_only=True)
    out, err = capsys.readouterr()
    assert not out
    assert "Mode: read-only" in err
    assert "Writes, edits and commands require approval." not in err

    show_run_start(tmp_path, read_only=True)
    out, err = capsys.readouterr()
    assert not out
    assert "Mode: read-only" in err
    assert "Writes, edits and commands require approval." not in err

    show_run_start(tmp_path)
    out, err = capsys.readouterr()
    assert not out
    assert "Writes, edits and commands require approval." in err
    assert "NOT sandboxed" in err


def test_approval_prompt_session_scope_and_escaping(
    capsys: pytest.CaptureFixture[str],
) -> None:
    show_approval_prompt()
    out, err = capsys.readouterr()
    assert not out
    assert err == "Approve this action? [y/N] "

    show_approval_prompt(session_scope='execute ["prog", "[red]\x1b[2J\u202e"]')
    out, err = capsys.readouterr()
    assert not out
    assert "Session scope if you answer 'a':" in err
    assert "Approve this action? [y/N/a] " in err
    assert "\x1b[2J" not in err and "\u202e" not in err
    assert r"\x1b[2J\u202e" in err


def test_session_approved_outcome_and_event_formatting(
    capsys: pytest.CaptureFixture[str],
) -> None:
    write_outcome = ToolExecutionOutcome(
        "w1",
        "write",
        ExecutionStatus.EXECUTED,
        PermissionDecision.ALLOW,
        approved_by_session=True,
    )
    exec_outcome = ToolExecutionOutcome(
        "x1",
        "execute",
        ExecutionStatus.EXECUTED,
        PermissionDecision.ALLOW,
        result=ExecuteResult(ok=True, argv=("prog",), exit_code=0),
        approved_by_session=True,
    )
    show_turn_outcomes((write_outcome, exec_outcome))
    out, err = capsys.readouterr()
    assert not out
    assert "1. write  executed (session-approved)" in err
    assert "2. execute  executed (exit 0, session-approved)" in err

    show_agent_event(ToolFinishedEvent(1, 20, write_outcome, 0.5))
    show_agent_event(ToolFinishedEvent(2, 20, exec_outcome, 0.5))
    out, err = capsys.readouterr()
    assert not out
    assert "[Tool 1/20] write: executed (session-approved, 0.50s)" in err
    assert "[Tool 2/20] execute: executed (exit 0, session-approved, 0.50s)" in err


def test_mode_permissions_status_and_cleared_rendering(
    capsys: pytest.CaptureFixture[str],
) -> None:
    show_mode(ExecutionMode.EDIT)
    out, err = capsys.readouterr()
    assert not err and "Tool mode: edit" in out

    show_mode(ExecutionMode.READ_ONLY, changed=True, cleared_approvals=2)
    out, err = capsys.readouterr()
    assert not err
    assert "Switched tool mode: read-only" in out
    assert "Cleared 2 in-memory session approvals." in out

    show_permissions(ExecutionMode.EDIT, ())
    out, err = capsys.readouterr()
    assert not err
    assert "Tool mode: edit" in out
    assert "Session approvals (in-memory only): none." in out

    rules = (
        SessionApprovalRule("write"),
        SessionApprovalRule("execute", argv=("echo", "[red]\x1b[2J\u202e")),
    )
    show_permissions(ExecutionMode.EDIT, rules)
    out, err = capsys.readouterr()
    assert not err
    assert "2 active" in out
    assert "write (non-sensitive workspace files)" in out
    assert "\x1b[2J" not in out and "\u202e" not in out
    assert r"\u001b[2J\u202e" in out

    show_permissions_cleared(0)
    assert "No active session approvals to clear." in capsys.readouterr().out
    show_permissions_cleared(1)
    assert "Cleared 1 in-memory session approval." in capsys.readouterr().out

    show_cleared()
    assert capsys.readouterr().out.strip() == "Conversation history cleared."
    show_cleared(cleared_approvals=2)
    assert capsys.readouterr().out.strip().splitlines() == [
        "Conversation history cleared.",
        "Cleared 2 in-memory session approvals.",
    ]
    show_cleared(cleared_checkpoints=1)
    assert capsys.readouterr().out.strip().splitlines() == [
        "Conversation history cleared.",
        "Cleared 1 in-memory undo checkpoint.",
    ]
    show_cleared(cleared_approvals=1, cleared_checkpoints=2)
    assert capsys.readouterr().out.strip().splitlines() == [
        "Conversation history cleared.",
        "Cleared 1 in-memory session approval.",
        "Cleared 2 in-memory undo checkpoints.",
    ]

    status = SessionStatus(
        session_id="20261214-070000-deadbeef",
        mode="tools",
        model="test-model",
        workspace_root=Path("."),
        auto_save=True,
        saved=False,
        path=Path("session.jsonl"),
        turn_count=0,
        history_items=0,
        usage=None,
        execution_mode="read-only",
        session_approval_count=2,
        checkpoint_turns=3,
    )
    show_session_status(status)
    out = capsys.readouterr().out
    assert "  Tool mode: read-only" in out
    assert "  Session approvals: 2 active (in-memory only)" in out
    assert "  Undo checkpoints: 3 (in-memory only)" in out


def test_show_changes_empty_and_escaping(capsys: pytest.CaptureFixture[str]) -> None:
    show_changes(ChangesSummary(turn_count=0, files=(), executed_commands=()))
    out, err = capsys.readouterr()
    assert not err
    assert out.strip() == "No workspace file changes recorded in this session."

    show_changes(
        ChangesSummary(
            turn_count=1,
            files=(),
            executed_commands=(("echo", "ok"),),
            path_filter="missing\x1b[2J\u202e.txt",
        )
    )
    out, err = capsys.readouterr()
    assert not err
    assert 'No recorded changes for "missing\\u001b[2J\\u202e.txt".' in out
    assert "\x1b[2J" not in out and "\u202e" not in out

    show_changes(
        ChangesSummary(
            turn_count=2,
            files=(
                FileChangeSummary(
                    relative_path="src/[red]bad\x1b[2J\u202e.py",
                    status="modified",
                    turns=(1, 2),
                    sensitive=False,
                    diff_text="--- a/file\n+++ b/file\n-[red]old\x1b[2J\n+[red]new\u202e",
                ),
                FileChangeSummary(
                    relative_path=".env",
                    status="modified",
                    turns=(2,),
                    sensitive=True,
                    diff_text="Unavailable. Target is a sensitive path.",
                ),
            ),
            executed_commands=(("pytest", "-q"),),
        )
    )
    out, err = capsys.readouterr()
    assert not err
    assert "Session file changes (2 files across 2 turns):" in out
    assert r'"src/[red]bad\u001b[2J\u202e.py" [modified] (turns 1, 2)' in out
    assert r"    -[red]old\x1b[2J" in out
    assert r"    +[red]new\u202e" in out
    assert '".env" [modified] (turn 2) [sensitive]' in out
    assert "    Unavailable. Target is a sensitive path." in out
    assert "Approved commands executed during those turns" in out
    assert "\x1b[2J" not in out and "\u202e" not in out


def test_show_undo_result_success_conflict_and_escaping(
    capsys: pytest.CaptureFixture[str],
) -> None:
    show_undo_result(
        UndoResult(
            ok=False,
            conflicts=("bad\x1b[2J\u202e.txt",),
            error="External modification detected for\x1b[2J.",
        )
    )
    out, err = capsys.readouterr()
    assert not out
    assert r"Error: External modification detected for\x1b[2J." in err
    assert r'"bad\u001b[2J\u202e.txt"' in err
    assert "\x1b[2J" not in err and "\u202e" not in err

    show_undo_result(
        UndoResult(
            ok=True,
            turn_index=2,
            committed=True,
            restored=("a\x1b[2J.txt",),
            deleted=("b\u202e.txt",),
            executed_commands=(),
        )
    )
    out, err = capsys.readouterr()
    assert not err
    assert "Undid file changes from turn 2:" in out
    assert r'  Restored: "a\u001b[2J.txt"' in out
    assert r'  Deleted: "b\u202e.txt"' in out
    assert "Conversation history was not modified." in out
    assert "\x1b[2J" not in out and "\u202e" not in out

    show_undo_result(
        UndoResult(
            ok=True,
            turn_index=3,
            committed=False,
            restored=("notes.txt",),
            executed_commands=(("pytest", "-q"),),
        )
    )
    out, err = capsys.readouterr()
    assert "Undid file changes from incomplete turn 3:" in out
    assert '  Restored: "notes.txt"' in out
    assert "Conversation history was not modified." in out
    assert (
        "Warning: Commands executed during that turn cannot be automatically undone."
        in err
    )

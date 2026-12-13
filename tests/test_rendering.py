import json
from pathlib import Path

import pytest

from mini_agent_cli.agent import AgentResult, AgentStopReason
from mini_agent_cli.llm import ToolCall
from mini_agent_cli.permissions import PermissionDecision, PermissionRequest
from mini_agent_cli.rendering import (
    sanitize_terminal_text,
    show_agent_chat_start,
    show_agent_reply,
    show_approval_request,
    show_incomplete_turn,
    show_reply,
    show_turn_outcomes,
)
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

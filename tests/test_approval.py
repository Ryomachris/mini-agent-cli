from pathlib import Path
from unittest.mock import Mock, call, patch

import pytest

from mini_agent_cli.approval import approve_action
from mini_agent_cli.llm import ToolCall
from mini_agent_cli.permissions import PermissionRequest

request_to_write = PermissionRequest(
    ToolCall("w", "write", {"path": "notes", "content": "hello"}),
    Path("."),
    Path("notes"),
)


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("Y", True),
        (" yes ", True),
        ("YES", True),
        ("y", True),
        ("", False),
        ("yes\x1c", False),
        ("\n", False),
        ("1", False),
        ("true", False),
        ("yes please", False),
        ("no", False),
    ],
)
def test_one_answer(answer: str, expected: bool) -> None:
    with patch("mini_agent_cli.approval.terminal_input", autospec=True) as terminal:
        terminal.is_interactive_terminal.return_value = True
        terminal.read_terminal_line.return_value = answer
        assert approve_action(request_to_write) is expected
        terminal.read_terminal_line.assert_called_once()


def test_interactive_terminal_required(capsys: pytest.CaptureFixture[str]) -> None:
    with patch("mini_agent_cli.approval.terminal_input", autospec=True) as terminal:
        terminal.is_interactive_terminal.return_value = False
        assert not approve_action(request_to_write)
        terminal.discard_pending_input.assert_not_called()
        terminal.read_terminal_line.assert_not_called()
    err = capsys.readouterr().err
    assert "denied" in err and "hello" not in err and "notes" not in err


def test_incomplete_display(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "mini_agent_cli.rendering.show_approval_request", Mock(side_effect=OSError)
    )
    with patch("mini_agent_cli.approval.terminal_input", autospec=True) as terminal:
        terminal.is_interactive_terminal.return_value = True
        assert not approve_action(request_to_write)
        terminal.read_terminal_line.assert_not_called()


def test_review_order_and_buffered_answers() -> None:
    events = Mock()
    pending = ["yes", "yes"]
    with (
        patch("mini_agent_cli.approval.terminal_input", autospec=True) as terminal,
        patch("mini_agent_cli.approval.rendering", autospec=True) as ui,
    ):
        events.attach_mock(terminal, "terminal")
        events.attach_mock(ui, "ui")
        terminal.is_interactive_terminal.return_value = True
        terminal.discard_pending_input.side_effect = pending.clear
        ui.show_approval_prompt.side_effect = [None, None]
        terminal.read_terminal_line.side_effect = lambda: (
            pending.pop(0) if pending else ""
        )
        assert not approve_action(request_to_write)
        pending.extend(["yes", "yes"])
        assert not approve_action(request_to_write)
    assert (
        events.mock_calls
        == [
            call.terminal.is_interactive_terminal(),
            call.ui.show_approval_request(request_to_write),
            call.terminal.discard_pending_input(),
            call.ui.show_approval_prompt(),
            call.terminal.read_terminal_line(),
        ]
        * 2
    )


def test_failed_flush_denies_without_reading() -> None:
    with patch("mini_agent_cli.approval.terminal_input", autospec=True) as terminal:
        terminal.is_interactive_terminal.return_value = True
        terminal.discard_pending_input.side_effect = OSError
        assert not approve_action(request_to_write)
        terminal.read_terminal_line.assert_not_called()

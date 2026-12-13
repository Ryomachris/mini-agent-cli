import os
import sys
from unittest.mock import Mock, patch

import pytest

from mini_agent_cli import terminal_input as terminal


@pytest.mark.parametrize(
    ("stdin", "stderr"), [(False, True), (True, False), (True, True)]
)
def test_tty_checks(stdin: bool, stderr: bool) -> None:
    with (
        patch.object(terminal, "sys") as streams,
        patch.object(os, "isatty", return_value=True),
    ):
        streams.stdin.isatty.return_value = stdin
        streams.stderr.isatty.return_value = stderr
        assert terminal.is_interactive_terminal() is (stdin and stderr)


@pytest.mark.parametrize("line", ["", "yes", "yes\nyes\n", "y\res\n", " " * 128])
def test_incomplete_or_multiple_answers(line: str) -> None:
    with (
        patch.object(terminal, "sys"),
        patch.object(terminal, "_read_line", return_value=line),
        pytest.raises((EOFError, ValueError)),
    ):
        terminal.read_terminal_line()


def test_bypass_python_buffer() -> None:
    with (
        patch.object(terminal, "sys") as streams,
        patch.object(terminal, "_read_line", return_value="n\r\n") as read,
    ):
        streams.stdin.readline.return_value = "yes\n"
        streams.stdin.fileno.return_value = 17
        assert terminal.read_terminal_line() == "n"
        read.assert_called_once_with(17)
        streams.stdin.readline.assert_not_called()


if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    def _line_mode(handle: int, mode: wintypes.LPDWORD) -> bool:
        mode[0] = 2
        return True

    @pytest.fixture
    def console(monkeypatch: pytest.MonkeyPatch) -> Mock:
        api = Mock()
        streams = Mock()
        streams.stdin.fileno.return_value = 0
        streams.stderr.fileno.return_value = 2
        monkeypatch.setattr(terminal, "sys", streams)
        api.mode.side_effect = _line_mode
        api.flush.return_value = True
        monkeypatch.setattr(msvcrt, "get_osfhandle", lambda fd: fd + 100)
        monkeypatch.setattr(terminal, "_mode", api.mode)
        monkeypatch.setattr(terminal, "_flush", api.flush)
        monkeypatch.setattr(terminal, "_read", api.read)
        return api

    @pytest.mark.parametrize("text", ["yes", "中文", "n", "y\x00"])
    def test_windows_read(console: Mock, text: str) -> None:
        def read(
            handle: int,
            buffer: ctypes.Array[ctypes.c_wchar],
            size: int,
            count: wintypes.LPDWORD,
            reserved: None,
        ) -> bool:
            data = text + "\r\n"
            for index, char in enumerate(data):
                buffer[index] = char
            count[0] = len(data)
            return True

        console.read.side_effect = read
        terminal.discard_pending_input()
        console.flush.assert_called_once_with(100)
        assert terminal.read_terminal_line() == text

    def test_overlong_line_cannot_supply_next_answer(console: Mock) -> None:
        with patch.object(
            terminal,
            "_read_chunk",
            side_effect=[" " * 128, " " * 128, "yes\r\n", "n\r\n"],
        ):
            with pytest.raises(ValueError):
                terminal.read_terminal_line()
            terminal.discard_pending_input()
            assert terminal.read_terminal_line() == "n"

    @pytest.mark.parametrize("stage", ["mode", "raw", "flush", "read"])
    def test_windows_failure(console: Mock, stage: str) -> None:
        if stage in ("mode", "raw"):
            console.mode.side_effect = None
            console.mode.return_value = stage == "raw"
        else:
            getattr(console, stage).return_value = False
        with pytest.raises(OSError):
            terminal.discard_pending_input()
            terminal.read_terminal_line()
        if stage != "read":
            console.read.assert_not_called()

elif os.name == "posix":
    import pty
    import select
    import tty

    def test_pty_discards_pending_answers() -> None:
        master, slave = pty.openpty()
        try:
            with (
                os.fdopen(slave, "r", closefd=False) as stream,
                patch.object(sys, "stdin", stream),
            ):
                os.write(master, b"yes\nyes\n")
                assert select.select([slave], [], [], 1)[0]
                terminal.discard_pending_input()
                assert not select.select([slave], [], [], 0)[0]
                os.write(master, b"n\nyes\n")
                assert select.select([slave], [], [], 1)[0]
                assert terminal.read_terminal_line() == "n"
                terminal.discard_pending_input()
                assert not select.select([slave], [], [], 0)[0]
                os.write(master, b"yes\n")
                assert select.select([slave], [], [], 1)[0]
                assert terminal.read_terminal_line() == "yes"
                tty.setraw(slave)
                with pytest.raises(OSError):
                    terminal.discard_pending_input()
        finally:
            os.close(master)
            os.close(slave)

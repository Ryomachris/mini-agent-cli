"""Read one approval line without consuming Python's buffered stdin."""

import os
import sys

_MAX_LINE = 128


def is_interactive_terminal() -> bool:
    """Require both a terminal input and a visible review channel."""
    return bool(
        sys.stdin
        and sys.stderr
        and sys.stdin.isatty()
        and sys.stderr.isatty()
        and os.isatty(sys.stdin.fileno())
        and os.isatty(sys.stderr.fileno())
    )


if sys.platform == "win32":
    import ctypes
    import msvcrt
    from ctypes import wintypes

    _kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    _mode = _kernel.GetConsoleMode
    _mode.argtypes = [wintypes.HANDLE, wintypes.LPDWORD]
    _mode.restype = wintypes.BOOL
    _flush = _kernel.FlushConsoleInputBuffer
    _flush.argtypes = [wintypes.HANDLE]
    _flush.restype = wintypes.BOOL
    _read = _kernel.ReadConsoleW
    _read.argtypes = [
        wintypes.HANDLE,
        wintypes.LPWSTR,
        wintypes.DWORD,
        wintypes.LPDWORD,
        wintypes.LPVOID,
    ]
    _read.restype = wintypes.BOOL

    def _console_handle(fd: int, *, line_input: bool = False) -> int:
        handle = msvcrt.get_osfhandle(fd)
        mode = wintypes.DWORD()
        if not _mode(handle, ctypes.pointer(mode)):
            raise ctypes.WinError(ctypes.get_last_error())
        if line_input and not mode.value & 0x0002:  # ENABLE_LINE_INPUT
            raise OSError("Console line input required.")
        return handle

    def _discard(fd: int) -> None:
        handle = _console_handle(fd, line_input=True)
        _console_handle(sys.stderr.fileno())
        if not _flush(handle):
            raise ctypes.WinError(ctypes.get_last_error())

    def _read_chunk(handle: int) -> str:
        buffer = ctypes.create_unicode_buffer(_MAX_LINE)
        count = wintypes.DWORD()
        if not _read(
            handle,
            buffer,
            _MAX_LINE,
            ctypes.pointer(count),
            None,
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        # Keep one character per UTF-16 unit for the full-buffer check below.
        return "".join(buffer[index] for index in range(count.value))

    def _read_line(fd: int) -> str:
        handle = _console_handle(fd, line_input=True)
        line = _read_chunk(handle)
        if len(line) == _MAX_LINE and not line.endswith("\n"):
            # ReadConsoleW retains the rest of a cooked line even across
            # FlushConsoleInputBuffer. Never let its tail answer another ASK.
            while line and not line.endswith("\n"):
                line = _read_chunk(handle)
            raise ValueError("Approval answer too long.")
        return line

elif os.name == "posix":
    import termios

    def _discard(fd: int) -> None:
        try:
            if not termios.tcgetattr(fd)[3] & termios.ICANON:
                raise OSError("Canonical terminal input required.")
            termios.tcflush(fd, termios.TCIFLUSH)
        except termios.error as exc:
            raise OSError("Terminal input unavailable.") from exc

    def _read_line(fd: int) -> str:
        # Canonical mode returns at most one line. Never read a second chunk
        # to complete a partial response (including EOF after a partial line).
        return os.read(fd, _MAX_LINE).decode("ascii")

else:

    def _discard(fd: int) -> None:
        raise OSError("Unsupported terminal.")

    def _read_line(fd: int) -> str:
        raise OSError("Unsupported terminal.")


def discard_pending_input() -> None:
    """Establish the review boundary on the original input descriptor."""
    sys.stderr.flush()
    _discard(sys.stdin.fileno())


def read_terminal_line() -> str:
    """Reject EOF, partial lines and multiple answers in one read."""
    line = _read_line(sys.stdin.fileno())
    if not line.endswith("\n"):
        raise EOFError
    answer = line.removesuffix("\n").removesuffix("\r")
    if "\r" in answer or "\n" in answer:
        raise ValueError("Expected a single line.")
    return answer

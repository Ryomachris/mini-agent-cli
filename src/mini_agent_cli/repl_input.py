"""Pure-stdlib REPL multiline prompt reader, persistent input history, and TTY bridge."""

from __future__ import annotations

import builtins
import importlib
import json
import os
import secrets
import stat
import sys
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from types import TracebackType
from typing import Any, Never, Protocol, Self

from .file_reads import is_link, is_regular_file, read_checked
from .sessions import SessionError, default_state_dir

PRIMARY_PROMPT = "You> "
CONTINUATION_PROMPT = "...> "
MULTILINE_DELIMITER = '"""'
MAX_INPUT_BYTES = 128 * 1024
MAX_HISTORY_ENTRIES = 500
MAX_HISTORY_BYTES = 256 * 1024
HISTORY_FILENAME = "input_history.jsonl"


class LineReader(Protocol):
    """Callable that displays a prompt string and returns one line of input."""

    def __call__(self, prompt: str, /) -> str: ...


def default_read_line(prompt: str) -> str:
    """Read one line dynamically through builtins.input."""
    return builtins.input(prompt)


class PromptStatus(Enum):
    """Outcome of reading one logical prompt submission."""

    SUBMITTED = "submitted"
    CANCELLED = "cancelled"
    EOF = "eof"
    TOO_LARGE = "too_large"


@dataclass(frozen=True, slots=True)
class PromptReadResult:
    """Structured result from reading a single- or multi-line REPL prompt."""

    status: PromptStatus
    text: str = ""
    allow_slash_command: bool = False
    error: str | None = None


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8", errors="surrogatepass"))


def _too_large_result(max_bytes: int) -> PromptReadResult:
    return PromptReadResult(
        status=PromptStatus.TOO_LARGE,
        error=f"Input exceeds the {max_bytes}-byte limit.",
    )


def _split_continuation(line: str) -> tuple[str, bool]:
    """Handle trailing backslash escape (`\\\\`) and line continuation (`\\`)."""
    if line.endswith("\\\\"):
        return line[:-1], False
    if line.endswith("\\"):
        return line[:-1], True
    return line, False


def read_prompt(
    read_line: LineReader | None = None,
    *,
    prompt: str = PRIMARY_PROMPT,
    continuation_prompt: str = CONTINUATION_PROMPT,
    max_bytes: int = MAX_INPUT_BYTES,
) -> PromptReadResult:
    """Read one logical REPL prompt supporting `\\` continuation and `\"\"\"` blocks."""
    if isinstance(max_bytes, bool) or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer.")

    reader: LineReader = read_line if read_line is not None else default_read_line
    try:
        first_raw = reader(prompt)
    except (EOFError, KeyboardInterrupt):
        return PromptReadResult(status=PromptStatus.EOF)

    first = first_raw.removesuffix("\r")

    if first.strip() == MULTILINE_DELIMITER:
        lines: list[str] = []
        total_bytes = 0
        while True:
            try:
                next_raw = reader(continuation_prompt)
            except KeyboardInterrupt:
                return PromptReadResult(status=PromptStatus.CANCELLED)
            except EOFError:
                return PromptReadResult(status=PromptStatus.EOF)

            next_line = next_raw.removesuffix("\r")
            if next_line.strip() == MULTILINE_DELIMITER:
                return PromptReadResult(
                    status=PromptStatus.SUBMITTED,
                    text="\n".join(lines),
                    allow_slash_command=False,
                )

            added = _utf8_len(next_line) + (1 if lines else 0)
            if total_bytes + added > max_bytes:
                return _too_large_result(max_bytes)
            lines.append(next_line)
            total_bytes += added

    segment, continues = _split_continuation(first)
    total_bytes = _utf8_len(segment)
    if total_bytes > max_bytes:
        return _too_large_result(max_bytes)

    if not continues:
        return PromptReadResult(
            status=PromptStatus.SUBMITTED,
            text=segment,
            allow_slash_command=True,
        )

    segments: list[str] = [segment]
    while True:
        try:
            next_raw = reader(continuation_prompt)
        except KeyboardInterrupt:
            return PromptReadResult(status=PromptStatus.CANCELLED)
        except EOFError:
            return PromptReadResult(status=PromptStatus.EOF)

        next_line = next_raw.removesuffix("\r")
        next_segment, continues = _split_continuation(next_line)
        added = 1 + _utf8_len(next_segment)
        if total_bytes + added > max_bytes:
            return _too_large_result(max_bytes)
        segments.append(next_segment)
        total_bytes += added
        if not continues:
            return PromptReadResult(
                status=PromptStatus.SUBMITTED,
                text="\n".join(segments),
                allow_slash_command=False,
            )


class InputHistoryError(Exception):
    """Error raised when persisting or validating local input history fails."""


def _reject_constant(value: str) -> Never:
    raise ValueError("Invalid JSON constant.")


def _encode_history_line(entry: str) -> bytes:
    try:
        encoded = (
            json.dumps(
                {"text": entry},
                ensure_ascii=False,
                separators=(",", ":"),
                allow_nan=False,
            )
            + "\n"
        )
        return encoded.encode("utf-8")
    except (TypeError, ValueError):
        raise InputHistoryError(
            "Input history entry could not be encoded as UTF-8 JSON."
        ) from None


def _parse_history_lines(text: str) -> list[str]:
    parsed_entries: list[str] = []
    for raw_line in text.split("\n"):
        line = raw_line.removesuffix("\r")
        if not line.strip():
            continue
        try:
            obj = json.loads(line, parse_constant=_reject_constant)
        except (ValueError, RecursionError):
            raise InputHistoryError(
                "Input history file contains invalid JSON."
            ) from None
        if not isinstance(obj, dict) or set(obj.keys()) != {"text"}:
            raise InputHistoryError("Input history file has an invalid entry schema.")
        value = obj["text"]
        if not isinstance(value, str):
            raise InputHistoryError("Input history entry text must be a string.")
        parsed_entries.append(value)
    return parsed_entries


def _inspect_existing_parent_dir(directory: Path) -> Path | None:
    """Validate nearest existing directory ancestor without creating directories."""
    cursor = directory
    exists_at_target = True
    while True:
        try:
            info = cursor.lstat()
        except FileNotFoundError:
            exists_at_target = False
            parent = cursor.parent
            if parent == cursor:
                raise InputHistoryError(
                    "Could not resolve input history directory."
                ) from None
            cursor = parent
            continue
        except OSError:
            raise InputHistoryError(
                "Could not inspect input history directory."
            ) from None
        if is_link(info) or not stat.S_ISDIR(info.st_mode):
            raise InputHistoryError(
                "Input history directory must be a real directory without links."
            )
        break
    if not exists_at_target:
        return None
    return directory.resolve()


def _ensure_safe_dir(directory: Path) -> Path:
    """Validate existing parent directory and safely create missing directories."""
    missing: list[Path] = []
    cursor = directory
    while True:
        try:
            info = cursor.lstat()
        except FileNotFoundError:
            missing.append(cursor)
            parent = cursor.parent
            if parent == cursor:
                raise InputHistoryError(
                    "Could not resolve input history directory."
                ) from None
            cursor = parent
            continue
        except OSError:
            raise InputHistoryError(
                "Could not inspect input history directory."
            ) from None
        if is_link(info) or not stat.S_ISDIR(info.st_mode):
            raise InputHistoryError(
                "Input history directory must be a real directory without links."
            )
        break

    for part in reversed(missing):
        try:
            part.mkdir(mode=0o700)
            if os.name != "nt":
                os.chmod(part, 0o700)
        except FileExistsError:
            pass
        except OSError:
            raise InputHistoryError(
                "Could not create input history directory."
            ) from None
        try:
            created = part.lstat()
        except OSError:
            raise InputHistoryError(
                "Could not inspect input history directory."
            ) from None
        if is_link(created) or not stat.S_ISDIR(created.st_mode):
            raise InputHistoryError(
                "Input history directory must be a real directory without links."
            )

    return directory.resolve()


def _trim_entries(
    entries: list[str], *, max_entries: int, max_bytes: int
) -> tuple[list[str], list[bytes], int]:
    kept_entries: list[str] = []
    kept_lines: list[bytes] = []
    total_bytes = 0
    for entry in reversed(entries):
        if len(kept_entries) >= max_entries:
            break
        encoded = _encode_history_line(entry)
        if total_bytes + len(encoded) > max_bytes:
            break
        kept_entries.append(entry)
        kept_lines.append(encoded)
        total_bytes += len(encoded)
    kept_entries.reverse()
    kept_lines.reverse()
    return kept_entries, kept_lines, total_bytes


class InputHistory:
    """Bounded, atomic JSONL persistence for REPL user input history."""

    def __init__(
        self,
        *,
        entries: list[str],
        encoded_lines: list[bytes],
        total_bytes: int,
        path: Path | None,
        persist: bool,
        max_entries: int,
        max_bytes: int,
        load_warning: str | None = None,
    ) -> None:
        self._entries = entries
        self._encoded_lines = encoded_lines
        self._total_bytes = total_bytes
        self._path = path
        self._persist = persist and path is not None
        self._max_entries = max_entries
        self._max_bytes = max_bytes
        self._load_warning = load_warning

    @classmethod
    def load(
        cls,
        *,
        path: Path | None = None,
        persist: bool = True,
        max_entries: int = MAX_HISTORY_ENTRIES,
        max_bytes: int = MAX_HISTORY_BYTES,
    ) -> InputHistory:
        """Load bounded JSONL input history, safely degrading on storage errors."""
        if isinstance(max_entries, bool) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer.")
        if isinstance(max_bytes, bool) or max_bytes < 1:
            raise ValueError("max_bytes must be a positive integer.")

        def _degraded(warning: str) -> InputHistory:
            return cls(
                entries=[],
                encoded_lines=[],
                total_bytes=0,
                path=None,
                persist=False,
                max_entries=max_entries,
                max_bytes=max_bytes,
                load_warning=warning,
            )

        if path is None:
            try:
                resolved_path = default_state_dir() / HISTORY_FILENAME
            except SessionError as exc:
                return _degraded(f"Could not resolve input history directory: {exc}")
        else:
            resolved_path = path

        name = resolved_path.name
        if not name or name in {".", ".."}:
            return _degraded("Invalid input history path.")

        try:
            resolved_dir = _inspect_existing_parent_dir(resolved_path.parent)
        except InputHistoryError as exc:
            return _degraded(str(exc))

        if resolved_dir is None:
            return cls(
                entries=[],
                encoded_lines=[],
                total_bytes=0,
                path=resolved_path,
                persist=persist,
                max_entries=max_entries,
                max_bytes=max_bytes,
            )

        target = resolved_dir / name
        if target.parent != resolved_dir:
            return _degraded("Invalid input history path.")

        try:
            info = target.lstat()
        except FileNotFoundError:
            return cls(
                entries=[],
                encoded_lines=[],
                total_bytes=0,
                path=resolved_path,
                persist=persist,
                max_entries=max_entries,
                max_bytes=max_bytes,
            )
        except OSError:
            return _degraded("Could not inspect input history file.")

        if not is_regular_file(info):
            return _degraded("Input history file must be a regular file without links.")
        if info.st_size > max_bytes:
            return _degraded(f"Input history file exceeds the {max_bytes}-byte limit.")

        try:
            raw = read_checked(target, info, max_bytes + 1)
        except OSError:
            return _degraded("Could not read input history file.")

        if len(raw) > max_bytes:
            return _degraded(f"Input history file exceeds the {max_bytes}-byte limit.")

        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError:
            return _degraded("Input history file must be valid UTF-8.")

        try:
            parsed = _parse_history_lines(decoded)
            entries, encoded_lines, total_bytes = _trim_entries(
                parsed,
                max_entries=max_entries,
                max_bytes=max_bytes,
            )
        except InputHistoryError as exc:
            return _degraded(str(exc))

        return cls(
            entries=entries,
            encoded_lines=encoded_lines,
            total_bytes=total_bytes,
            path=resolved_path,
            persist=persist,
            max_entries=max_entries,
            max_bytes=max_bytes,
        )

    @property
    def persisted(self) -> bool:
        return self._persist

    @property
    def load_warning(self) -> str | None:
        return self._load_warning

    @property
    def entries(self) -> tuple[str, ...]:
        return tuple(self._entries)

    @property
    def path(self) -> Path | None:
        return self._path

    def __len__(self) -> int:
        return len(self._entries)

    def record(self, text: str) -> bool:
        """Record one non-blank input entry, trimming and persisting if enabled."""
        stripped = text.strip()
        if not stripped or stripped == "/exit":
            return False
        if self._entries and self._entries[-1] == text:
            return False

        encoded = _encode_history_line(text)
        if len(encoded) > self._max_bytes:
            return False

        self._entries.append(text)
        self._encoded_lines.append(encoded)
        self._total_bytes += len(encoded)

        while (
            len(self._entries) > self._max_entries
            or self._total_bytes > self._max_bytes
        ):
            self._entries.pop(0)
            removed = self._encoded_lines.pop(0)
            self._total_bytes -= len(removed)

        if self._persist:
            self._save()
        return True

    def recent(self, limit: int = 20) -> list[tuple[int, str]]:
        """Return up to `limit` recent `(1_based_index, text)` pairs oldest-to-newest."""
        if limit <= 0 or not self._entries:
            return []
        start = max(0, len(self._entries) - limit)
        return [
            (index, entry)
            for index, entry in enumerate(self._entries[start:], start=start + 1)
        ]

    def _save(self) -> None:
        if self._path is None:
            raise InputHistoryError("Input history path is not configured.")
        resolved_dir = _ensure_safe_dir(self._path.parent)
        name = self._path.name
        if not name or name in {".", ".."}:
            raise InputHistoryError("Invalid input history path.")
        target = resolved_dir / name
        if target.parent != resolved_dir:
            raise InputHistoryError("Invalid input history path.")

        try:
            existing = target.lstat()
        except FileNotFoundError:
            existing = None
        except OSError:
            raise InputHistoryError(
                "Could not inspect target input history file."
            ) from None
        if existing is not None and not is_regular_file(existing):
            raise InputHistoryError(
                "Target input history path must be a regular file without links."
            )

        payload = b"".join(self._encoded_lines)
        temp_path = resolved_dir / f".{name}.{secrets.token_hex(4)}.tmp"
        flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_BINARY", 0)
            | getattr(os, "O_NOFOLLOW", 0)
        )
        fd: int | None = None
        try:
            fd = os.open(temp_path, flags, 0o600)
            with os.fdopen(fd, "wb") as stream:
                fd = None
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            if os.name != "nt":
                os.chmod(temp_path, 0o600)
            os.replace(temp_path, target)
        except OSError:
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
            try:
                temp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise InputHistoryError("Could not write input history file.") from None


def _default_is_tty() -> bool:
    if sys.platform == "win32":
        return False
    try:
        return bool(
            sys.stdin and sys.stdout and sys.stdin.isatty() and sys.stdout.isatty()
        )
    except (AttributeError, ValueError, OSError):
        return False


def _default_import_readline() -> Any:
    return importlib.import_module("readline")


def _is_readline_entry(text: str) -> bool:
    return (
        bool(text.strip())
        and "\n" not in text
        and "\r" not in text
        and "\x00" not in text
    )


class ReadlineBridge:
    """TTY-only POSIX readline history bridge that never touches disk or termios."""

    def __init__(
        self,
        history: InputHistory | None = None,
        *,
        is_tty: Callable[[], bool] | None = None,
        import_readline: Callable[[], Any] | None = None,
    ) -> None:
        self._history = history
        self._is_tty = is_tty if is_tty is not None else _default_is_tty
        self._import_readline = (
            import_readline if import_readline is not None else _default_import_readline
        )
        self._readline: Any = None
        self._active = False

    @property
    def active(self) -> bool:
        return self._active

    def __enter__(self) -> Self:
        self._active = False
        self._readline = None
        if not self._is_tty():
            return self
        try:
            module = self._import_readline()
        except (ImportError, OSError):
            return self

        try:
            set_auto_history = getattr(module, "set_auto_history", None)
            if callable(set_auto_history):
                set_auto_history(False)

            clear_history = getattr(module, "clear_history", None)
            if callable(clear_history):
                clear_history()
        except (OSError, ValueError):
            self._active = False
            self._readline = None
            return self

        self._readline = module
        self._active = True

        if self._history is not None:
            add_history = getattr(module, "add_history", None)
            if callable(add_history):
                for entry in self._history.entries:
                    if _is_readline_entry(entry):
                        try:
                            add_history(entry)
                        except (OSError, ValueError):
                            continue
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self._active = False
        self._readline = None

    def record(self, text: str) -> None:
        """Push one single-line non-blank entry to active readline history."""
        if not self._active or self._readline is None:
            return
        if not _is_readline_entry(text):
            return
        add_history = getattr(self._readline, "add_history", None)
        if callable(add_history):
            try:
                add_history(text)
            except (OSError, ValueError):
                pass

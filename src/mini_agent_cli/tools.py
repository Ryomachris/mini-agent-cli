"""Synchronous workspace-scoped file and command execution tools."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from . import search
from .command_capture import run_bounded
from .read_page import DEFAULT_READ_LIMIT, MAX_READ_LIMIT, read_page
from .search import DiscoveryResult, GrepResult


@dataclass(frozen=True)
class ReadResult:
    ok: bool
    path: str
    content: str | None = None
    error: str | None = None
    truncated: bool = False
    next_offset: int | None = None
    next_column: int | None = None


@dataclass(frozen=True)
class WriteResult:
    ok: bool
    path: str
    bytes_written: int = 0
    error: str | None = None


@dataclass(frozen=True)
class EditResult:
    ok: bool
    path: str
    replacements: int = 0
    error: str | None = None


@dataclass(frozen=True)
class ExecuteResult:
    ok: bool
    argv: tuple[str, ...]
    stdout: str = ""
    stderr: str = ""
    exit_code: int | None = None
    timed_out: bool = False
    error: str | None = None
    stdout_truncated: bool = False
    stderr_truncated: bool = False


def validate_path_text(raw: str) -> None:
    if not raw.strip() or "\x00" in raw:
        raise ValueError("Path must be a non-empty valid path.")


def validate_command_text(argv: Sequence[str]) -> None:
    if any("\x00" in arg for arg in argv):
        raise ValueError("argv must not contain NUL bytes.")


class WorkspaceTools:
    """Basic file and command tools confined to a workspace directory."""

    def __init__(self, workspace_root: Path | str) -> None:
        raw = str(workspace_root)
        if not raw or not raw.strip() or "\x00" in raw:
            raise ValueError("Workspace root must be an existing directory.")
        try:
            resolved = Path(raw).resolve(strict=True)
        except (OSError, RuntimeError):
            raise ValueError("Workspace root must be an existing directory.") from None
        if not resolved.is_dir():
            raise ValueError("Workspace root must be an existing directory.")
        self._workspace_root = resolved

    @property
    def workspace_root(self) -> Path:
        return self._workspace_root

    def list_dir(self, path: str) -> DiscoveryResult:
        return search.list_dir(self._workspace_root, path)

    def glob(self, pattern: str) -> DiscoveryResult:
        return search.glob(self._workspace_root, pattern)

    def grep(self, query: str, pattern: str = "**/*") -> GrepResult:
        return search.grep(self._workspace_root, query, pattern)

    def resolve_path(self, path: str) -> Path:
        """Check workspace boundaries without opening the target."""
        target = self._resolve_path(path)
        if isinstance(target, str):
            raise ValueError(target)
        return target[1]

    def _resolve_path(self, path: Path | str) -> tuple[Path, Path] | str:
        raw = str(path)
        try:
            validate_path_text(raw)
        except ValueError as exc:
            return str(exc)

        requested = Path(raw)
        if ".." in requested.parts:
            return "Parent directory traversal is not allowed."
        candidate = self._workspace_root / requested
        try:
            resolved = candidate.resolve(strict=False)
        except (OSError, RuntimeError):
            return "Path could not be resolved safely."

        if not resolved.is_relative_to(self._workspace_root):
            return "Path escapes the configured workspace."

        if resolved != self._workspace_root:
            try:
                candidate_parent = candidate.parent.resolve(strict=False)
            except (OSError, RuntimeError):
                return "Path could not be resolved safely."
            if not candidate_parent.is_relative_to(self._workspace_root):
                return "Path escapes the configured workspace."

        return candidate, resolved

    def read(
        self,
        path: Path | str,
        offset: int = 0,
        limit: int = DEFAULT_READ_LIMIT,
        *,
        column: int = 0,
    ) -> ReadResult:
        raw_path = str(path)
        if type(offset) is not int or offset < 0:
            return ReadResult(
                ok=False, path=raw_path, error="offset must be a non-negative integer."
            )
        if type(limit) is not int or not 1 <= limit <= MAX_READ_LIMIT:
            return ReadResult(
                ok=False,
                path=raw_path,
                error=f"limit must be an integer from 1 to {MAX_READ_LIMIT}.",
            )
        if type(column) is not int or column < 0:
            return ReadResult(
                ok=False, path=raw_path, error="column must be a non-negative integer."
            )

        target = self._resolve_path(path)
        if isinstance(target, str):
            return ReadResult(ok=False, path=raw_path, error=target)
        _, resolved = target

        try:
            if not resolved.exists():
                return ReadResult(ok=False, path=raw_path, error="File not found.")
            if resolved.is_dir():
                return ReadResult(
                    ok=False, path=raw_path, error="Cannot read a directory."
                )
            with resolved.open("r", encoding="utf-8", newline="") as handle:
                content, next_offset, next_column = read_page(
                    handle, offset, limit, column
                )
        except FileNotFoundError:
            return ReadResult(ok=False, path=raw_path, error="File not found.")
        except IsADirectoryError:
            return ReadResult(ok=False, path=raw_path, error="Cannot read a directory.")
        except UnicodeDecodeError:
            return ReadResult(
                ok=False, path=raw_path, error="File is not valid UTF-8 text."
            )
        except PermissionError:
            return ReadResult(ok=False, path=raw_path, error="Permission denied.")
        except OSError as exc:
            return ReadResult(
                ok=False,
                path=raw_path,
                error=f"Could not read file: {exc.strerror or exc}",
            )

        return ReadResult(
            ok=True,
            path=raw_path,
            content=content,
            truncated=next_offset is not None,
            next_offset=next_offset,
            next_column=next_column,
        )

    def write(
        self, path: Path | str, content: str, overwrite: bool = False
    ) -> WriteResult:
        raw_path = str(path)
        target = self._resolve_path(path)
        if isinstance(target, str):
            return WriteResult(ok=False, path=raw_path, error=target)
        candidate, resolved = target

        try:
            if resolved == self._workspace_root or resolved.is_dir():
                return WriteResult(
                    ok=False, path=raw_path, error="Cannot write to a directory."
                )
            candidate_parent = candidate.parent.resolve(strict=False)
            if not candidate_parent.is_dir() or not resolved.parent.is_dir():
                return WriteResult(
                    ok=False, path=raw_path, error="Parent directory does not exist."
                )

            if not overwrite and (candidate.is_symlink() or resolved.exists()):
                return WriteResult(
                    ok=False,
                    path=raw_path,
                    error="File already exists and overwrite is False.",
                )

            data = content.encode("utf-8")
            with resolved.open("wb" if overwrite else "xb") as handle:
                handle.write(data)
        except UnicodeEncodeError:
            return WriteResult(
                ok=False, path=raw_path, error="Content is not valid UTF-8 text."
            )
        except RuntimeError:
            return WriteResult(
                ok=False, path=raw_path, error="Parent directory could not be resolved."
            )
        except FileExistsError:
            return WriteResult(
                ok=False,
                path=raw_path,
                error="File already exists and overwrite is False.",
            )
        except IsADirectoryError:
            return WriteResult(
                ok=False, path=raw_path, error="Cannot write to a directory."
            )
        except FileNotFoundError:
            return WriteResult(
                ok=False, path=raw_path, error="Parent directory does not exist."
            )
        except PermissionError:
            return WriteResult(ok=False, path=raw_path, error="Permission denied.")
        except OSError as exc:
            return WriteResult(
                ok=False,
                path=raw_path,
                error=f"Could not write file: {exc.strerror or exc}",
            )

        return WriteResult(
            ok=True,
            path=raw_path,
            bytes_written=len(data),
        )

    def edit(self, path: Path | str, old_text: str, new_text: str) -> EditResult:
        raw_path = str(path)
        if old_text == "":
            return EditResult(
                ok=False, path=raw_path, error="old_text must not be empty."
            )

        target = self._resolve_path(path)
        if isinstance(target, str):
            return EditResult(ok=False, path=raw_path, error=target)
        _, resolved = target

        try:
            if not resolved.exists():
                return EditResult(ok=False, path=raw_path, error="File not found.")
            if resolved.is_dir():
                return EditResult(
                    ok=False, path=raw_path, error="Cannot edit a directory."
                )
            with resolved.open("r", encoding="utf-8", newline="") as handle:
                content = handle.read()
        except FileNotFoundError:
            return EditResult(ok=False, path=raw_path, error="File not found.")
        except IsADirectoryError:
            return EditResult(ok=False, path=raw_path, error="Cannot edit a directory.")
        except UnicodeDecodeError:
            return EditResult(
                ok=False, path=raw_path, error="File is not valid UTF-8 text."
            )
        except PermissionError:
            return EditResult(ok=False, path=raw_path, error="Permission denied.")
        except OSError as exc:
            return EditResult(
                ok=False,
                path=raw_path,
                error=f"Could not read file: {exc.strerror or exc}",
            )

        first = content.find(old_text)
        if first == -1:
            return EditResult(ok=False, path=raw_path, error="old_text was not found.")
        if content.find(old_text, first + 1) != -1:
            return EditResult(
                ok=False, path=raw_path, error="old_text matched multiple times."
            )

        updated = content[:first] + new_text + content[first + len(old_text) :]
        try:
            resolved.write_bytes(updated.encode("utf-8"))
        except UnicodeEncodeError:
            return EditResult(
                ok=False, path=raw_path, error="Replacement is not valid UTF-8 text."
            )
        except PermissionError:
            return EditResult(ok=False, path=raw_path, error="Permission denied.")
        except OSError as exc:
            return EditResult(
                ok=False,
                path=raw_path,
                error=f"Could not write file: {exc.strerror or exc}",
            )

        return EditResult(ok=True, path=raw_path, replacements=1)

    def execute(self, argv: Sequence[str], timeout: float = 30.0) -> ExecuteResult:
        if isinstance(argv, (str, bytes)):
            return ExecuteResult(
                ok=False,
                argv=(),
                error="argv must be a non-empty sequence of strings.",
            )

        args = tuple(argv)
        if not args:
            return ExecuteResult(ok=False, argv=(), error="argv must not be empty.")
        try:
            validate_command_text(args)
        except ValueError as exc:
            return ExecuteResult(ok=False, argv=(), error=str(exc))
        if not args[0].strip():
            return ExecuteResult(
                ok=False, argv=(), error="Executable name must not be blank."
            )

        if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0:
            return ExecuteResult(
                ok=False,
                argv=args,
                error="timeout must be a finite positive number.",
            )

        try:
            completed = run_bounded(args, self._workspace_root, timeout)
        except FileNotFoundError:
            return ExecuteResult(
                ok=False,
                argv=args,
                error=f"Executable not found: {args[0]}",
            )
        except PermissionError:
            return ExecuteResult(
                ok=False,
                argv=args,
                error=f"Permission denied: {args[0]}",
            )
        except OSError as exc:
            return ExecuteResult(
                ok=False,
                argv=args,
                error=f"Command execution failed: {exc.strerror or exc}",
            )

        timed_out = completed.exit_code is None
        return ExecuteResult(
            ok=not timed_out,
            argv=args,
            stdout=completed.stdout,
            stderr=completed.stderr,
            exit_code=completed.exit_code,
            timed_out=timed_out,
            error=f"Command timed out after {timeout} seconds." if timed_out else None,
            stdout_truncated=completed.stdout_truncated,
            stderr_truncated=completed.stderr_truncated,
        )

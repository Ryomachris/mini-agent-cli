"""In-memory per-turn workspace checkpoints, diffs, and safe rollback."""

import hashlib
import os
import stat
from collections.abc import Sequence
from dataclasses import dataclass
from difflib import unified_diff
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Literal, Never

from .file_reads import is_link, is_regular_file, read_checked
from .permissions import is_sensitive_path

MAX_SNAPSHOT_FILE_BYTES: int = 512 * 1024
MAX_STORE_BYTES: int = 8 * 1024 * 1024
_MAX_DIFF_BYTES = 32_768
_MAX_INPUT_LINES = 400
_MAX_DIFF_LINES = 80
_MAX_DIFF_CHARS = 6_000
_MAX_HASH_BYTES: int = 16 * 1024 * 1024


@dataclass(frozen=True)
class FileSnapshot:
    relative_path: str
    existed_before: bool
    before_bytes: bytes | None
    before_sha256: str | None
    after_sha256: str | None
    sensitive: bool
    untracked_reason: str | None = None


@dataclass(frozen=True)
class TurnCheckpoint:
    turn_index: int
    committed: bool
    files: tuple[FileSnapshot, ...]
    executed_commands: tuple[tuple[str, ...], ...]


@dataclass(frozen=True)
class FileChangeSummary:
    relative_path: str
    status: Literal["created", "modified", "deleted", "unchanged", "untracked"]
    turns: tuple[int, ...]
    sensitive: bool
    diff_text: str


@dataclass(frozen=True)
class ChangesSummary:
    turn_count: int
    files: tuple[FileChangeSummary, ...]
    executed_commands: tuple[tuple[str, ...], ...]
    path_filter: str | None = None


@dataclass(frozen=True)
class UndoResult:
    ok: bool
    turn_index: int | None = None
    committed: bool = True
    restored: tuple[str, ...] = ()
    deleted: tuple[str, ...] = ()
    conflicts: tuple[str, ...] = ()
    executed_commands: tuple[tuple[str, ...], ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class PendingMutation:
    relative_path: str
    resolved_path: Path
    existed_before: bool
    before_bytes: bytes | None
    before_sha256: str | None
    sensitive: bool
    untracked_reason: str | None = None


def _positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def _sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_path_filter(raw: str) -> str:
    if not raw or not raw.strip() or "\x00" in raw or ":" in raw:
        raise ValueError("Enter a valid workspace-relative file path.")
    normalized = raw.replace("\\", "/")
    while normalized.startswith("./"):
        normalized = normalized[2:]
    if (
        not normalized
        or normalized.startswith("/")
        or PurePosixPath(normalized).is_absolute()
        or PureWindowsPath(normalized).anchor
    ):
        raise ValueError("Enter a valid workspace-relative file path.")
    parts = normalized.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("Enter a valid workspace-relative file path.")
    return normalized


def _walk_workspace_target(
    workspace_root: Path, relative_path: str
) -> tuple[Path, os.stat_result | None]:
    if (
        not relative_path
        or "\x00" in relative_path
        or ":" in relative_path
        or "\\" in relative_path
    ):
        raise ValueError("Invalid workspace-relative path.")
    posix = PurePosixPath(relative_path)
    if posix.is_absolute() or posix.anchor or PureWindowsPath(relative_path).anchor:
        raise ValueError("Path must be workspace-relative.")
    parts = relative_path.split("/")
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError("Invalid workspace-relative path.")

    current = workspace_root
    for index, part in enumerate(parts):
        current = current / part
        is_target = index == len(parts) - 1
        try:
            info = current.lstat()
        except FileNotFoundError:
            if is_target:
                return current, None
            raise
        if is_link(info):
            raise ValueError("Target uses a symbolic link or reparse point.")
        if is_target:
            if not is_regular_file(info):
                if stat.S_ISDIR(info.st_mode):
                    raise ValueError("Target is a directory.")
                if stat.S_ISREG(info.st_mode) and info.st_nlink != 1:
                    raise ValueError("Target has multiple hard links.")
                raise ValueError("Target is not a regular file.")
            return current, info
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("Parent is not a directory.")
    raise ValueError("Invalid workspace-relative path.")


def _read_regular_bytes(
    path: Path,
    info: os.stat_result,
    limit: int,
    *,
    too_large_message: str,
) -> bytes:
    if info.st_size > limit:
        raise ValueError(too_large_message)
    data = read_checked(path, info, limit + 1)
    if len(data) > limit:
        raise ValueError(too_large_message)
    return data


def _restore_regular_file(
    workspace_root: Path,
    relative_path: str,
    expected_stat: os.stat_result,
    content: bytes,
) -> None:
    target, info = _walk_workspace_target(workspace_root, relative_path)
    if info is None or not os.path.samestat(expected_stat, info):
        raise OSError("Target changed before restore.")
    flags = (
        os.O_WRONLY
        | os.O_TRUNC
        | getattr(os, "O_BINARY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
    )
    fd = os.open(target, flags)
    try:
        opened = os.fstat(fd)
        if not is_regular_file(opened) or not os.path.samestat(expected_stat, opened):
            raise OSError("Target changed during restore.")
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(content)
            stream.flush()
    finally:
        os.close(fd)


def _delete_created_file(
    workspace_root: Path,
    relative_path: str,
    expected_stat: os.stat_result,
) -> None:
    target, info = _walk_workspace_target(workspace_root, relative_path)
    if info is None or not os.path.samestat(expected_stat, info):
        raise OSError("Target changed before delete.")
    target.unlink()


def _diff_lines(text: str, *, label: str) -> list[str]:
    if len(text) > _MAX_DIFF_BYTES or len(text.encode("utf-8")) > _MAX_DIFF_BYTES:
        raise ValueError(f"{label} is too large to diff.")
    *complete, tail = text.split("\n")
    if len(complete) + bool(tail) > _MAX_INPUT_LINES:
        raise ValueError(f"{label} has too many lines to diff.")
    return [line + "\n" for line in complete] + ([tail] if tail else [])


def _format_unified_diff(
    before_bytes: bytes | None,
    current_bytes: bytes | None,
    *,
    existed_before: bool,
    exists_now: bool,
) -> str:
    try:
        before_text = ""
        if existed_before:
            if before_bytes is None:
                raise ValueError("Original file snapshot is unavailable.")
            if len(before_bytes) > _MAX_DIFF_BYTES:
                raise ValueError("Original file is too large to diff.")
            before_text = before_bytes.decode("utf-8")

        current_text = ""
        if exists_now:
            if current_bytes is None:
                raise ValueError("Current file contents are unavailable.")
            if len(current_bytes) > _MAX_DIFF_BYTES:
                raise ValueError("Current file is too large to diff.")
            current_text = current_bytes.decode("utf-8")

        diff = unified_diff(
            _diff_lines(before_text, label="Original file"),
            _diff_lines(current_text, label="Current file"),
            fromfile="before" if existed_before else "/dev/null",
            tofile="current" if exists_now else "/dev/null",
        )
        lines: list[str] = []
        chars = 0
        for line in diff:
            display = line.removesuffix("\n").replace("\r", r"\r")
            if not line.endswith("\n"):
                display += "\n\\ No newline at end of file"
            chars += len(display) + 1
            if len(lines) == _MAX_DIFF_LINES or chars > _MAX_DIFF_CHARS:
                lines.append("... (diff preview truncated)")
                break
            lines.append(display)
        if lines:
            return "\n".join(lines)
        if not existed_before and exists_now:
            return "Creates an empty file."
        if existed_before and not exists_now:
            return "Deletes an empty file."
        return "No text changes."
    except UnicodeError:
        return "Unavailable. Diff requires valid UTF-8 text."
    except ValueError as exc:
        return f"Unavailable. {exc}"


class WorkspaceCheckpointStore:
    """In-memory per-turn checkpoint store for workspace mutations."""

    def __init__(
        self,
        workspace_root: Path,
        *,
        max_file_bytes: int = MAX_SNAPSHOT_FILE_BYTES,
        max_store_bytes: int = MAX_STORE_BYTES,
    ) -> None:
        try:
            resolved = workspace_root.resolve(strict=True)
        except (OSError, RuntimeError):
            raise ValueError("Workspace root must be an existing directory.") from None
        if not resolved.is_dir():
            raise ValueError("Workspace root must be an existing directory.")
        self._workspace_root = resolved
        self._max_file_bytes = _positive_int("max_file_bytes", max_file_bytes)
        self._max_store_bytes = _positive_int("max_store_bytes", max_store_bytes)
        self._checkpoints: list[TurnCheckpoint] = []
        self._total_bytes = 0
        self._next_turn_index = 1
        self._active_files: dict[str, FileSnapshot] | None = None
        self._active_commands: list[tuple[str, ...]] | None = None

    def __getstate__(self) -> Never:
        raise TypeError(
            "WorkspaceCheckpointStore is in-memory only and cannot be serialized."
        )

    def __reduce__(self) -> Never:
        raise TypeError(
            "WorkspaceCheckpointStore is in-memory only and cannot be serialized."
        )

    @property
    def workspace_root(self) -> Path:
        return self._workspace_root

    @property
    def turn_count(self) -> int:
        return len(self._checkpoints)

    @property
    def has_changes(self) -> bool:
        return bool(self._checkpoints)

    @property
    def checkpoints(self) -> tuple[TurnCheckpoint, ...]:
        return tuple(self._checkpoints)

    def __len__(self) -> int:
        return len(self._checkpoints)

    def begin_turn(self) -> None:
        self._active_files = {}
        self._active_commands = []

    def capture_before_mutation(
        self, requested_path: str, resolved_path: Path
    ) -> PendingMutation:
        if (
            not resolved_path.is_relative_to(self._workspace_root)
            or resolved_path == self._workspace_root
        ):
            raise ValueError("Target must be a file inside the workspace.")

        relative_path = resolved_path.relative_to(self._workspace_root).as_posix()
        sensitive = is_sensitive_path(
            requested_path, resolved_path, self._workspace_root
        )
        already_tracked = (
            self._active_files is not None and relative_path in self._active_files
        )

        existed_before = False
        before_bytes: bytes | None = None
        before_sha256: str | None = None
        untracked_reason: str | None = None

        try:
            target, info = _walk_workspace_target(self._workspace_root, relative_path)
            if info is not None:
                existed_before = True
                data = _read_regular_bytes(
                    target,
                    info,
                    self._max_file_bytes,
                    too_large_message=(
                        f"File exceeds the {self._max_file_bytes}-byte snapshot limit."
                    ),
                )
                if (
                    not already_tracked
                    and self._total_bytes + len(data) > self._max_store_bytes
                ):
                    untracked_reason = "In-memory checkpoint storage limit exceeded."
                else:
                    before_bytes = data
                    before_sha256 = _sha256_hex(data)
        except ValueError as exc:
            untracked_reason = str(exc) or "Could not inspect target safely."
        except OSError:
            untracked_reason = "Could not read target safely."

        return PendingMutation(
            relative_path=relative_path,
            resolved_path=resolved_path,
            existed_before=existed_before,
            before_bytes=before_bytes,
            before_sha256=before_sha256,
            sensitive=sensitive,
            untracked_reason=untracked_reason,
        )

    def record_after_mutation(self, pending: PendingMutation) -> None:
        after_sha256: str | None = None
        after_error: str | None = None
        try:
            target, info = _walk_workspace_target(
                self._workspace_root, pending.relative_path
            )
            if info is None:
                after_error = "Modified file is missing after tool execution."
            else:
                after_bytes = _read_regular_bytes(
                    target,
                    info,
                    _MAX_HASH_BYTES,
                    too_large_message=(
                        f"File exceeds the {_MAX_HASH_BYTES}-byte hash limit."
                    ),
                )
                after_sha256 = _sha256_hex(after_bytes)
        except ValueError as exc:
            after_error = str(exc) or "Could not inspect modified file safely."
        except OSError:
            after_error = "Could not read modified file safely."

        if self._active_files is not None:
            existing = self._active_files.get(pending.relative_path)
            if existing is not None:
                untracked_reason = existing.untracked_reason
                if untracked_reason is None and after_sha256 is None:
                    untracked_reason = after_error
                self._active_files[pending.relative_path] = FileSnapshot(
                    relative_path=existing.relative_path,
                    existed_before=existing.existed_before,
                    before_bytes=existing.before_bytes,
                    before_sha256=existing.before_sha256,
                    after_sha256=after_sha256,
                    sensitive=existing.sensitive or pending.sensitive,
                    untracked_reason=untracked_reason,
                )
                return

        untracked_reason = pending.untracked_reason
        if untracked_reason is None and after_sha256 is None:
            untracked_reason = after_error

        snapshot = FileSnapshot(
            relative_path=pending.relative_path,
            existed_before=pending.existed_before,
            before_bytes=pending.before_bytes,
            before_sha256=pending.before_sha256,
            after_sha256=after_sha256,
            sensitive=pending.sensitive,
            untracked_reason=untracked_reason,
        )
        if pending.before_bytes is not None:
            self._total_bytes += len(pending.before_bytes)

        if self._active_files is not None:
            self._active_files[pending.relative_path] = snapshot
            return

        checkpoint = TurnCheckpoint(
            turn_index=self._next_turn_index,
            committed=True,
            files=(snapshot,),
            executed_commands=(),
        )
        self._checkpoints.append(checkpoint)
        self._next_turn_index += 1

    def record_command(self, argv: Sequence[str]) -> None:
        if self._active_commands is not None:
            self._active_commands.append(tuple(argv))

    def finish_turn(self, *, committed: bool) -> TurnCheckpoint | None:
        active_files = self._active_files
        active_commands = self._active_commands
        self._active_files = None
        self._active_commands = None
        if not active_files:
            return None

        files = tuple(active_files[path] for path in sorted(active_files))
        commands = tuple(active_commands) if active_commands else ()
        checkpoint = TurnCheckpoint(
            turn_index=self._next_turn_index,
            committed=committed,
            files=files,
            executed_commands=commands,
        )
        self._checkpoints.append(checkpoint)
        self._next_turn_index += 1
        return checkpoint

    def build_changes_summary(self, path_filter: str | None = None) -> ChangesSummary:
        normalized_filter = (
            _normalize_path_filter(path_filter) if path_filter is not None else None
        )

        earliest: dict[str, FileSnapshot] = {}
        turns_by_file: dict[str, set[int]] = {}
        sensitive_by_file: dict[str, bool] = {}
        untracked_by_file: dict[str, str] = {}
        executed_commands: list[tuple[str, ...]] = []

        for checkpoint in self._checkpoints:
            executed_commands.extend(checkpoint.executed_commands)
            for snapshot in checkpoint.files:
                if (
                    normalized_filter is not None
                    and snapshot.relative_path != normalized_filter
                ):
                    continue
                path = snapshot.relative_path
                if path not in earliest:
                    earliest[path] = snapshot
                turns_by_file.setdefault(path, set()).add(checkpoint.turn_index)
                sensitive_by_file[path] = (
                    sensitive_by_file.get(path, False) or snapshot.sensitive
                )
                if (
                    snapshot.untracked_reason is not None
                    and path not in untracked_by_file
                ):
                    untracked_by_file[path] = snapshot.untracked_reason

        summaries: list[FileChangeSummary] = []
        for path in sorted(earliest):
            first = earliest[path]
            turns = tuple(sorted(turns_by_file[path]))
            sensitive = sensitive_by_file[path]
            untracked_reason = untracked_by_file.get(path)

            if untracked_reason is not None:
                summaries.append(
                    FileChangeSummary(
                        relative_path=path,
                        status="untracked",
                        turns=turns,
                        sensitive=sensitive,
                        diff_text=f"Unavailable. {untracked_reason}",
                    )
                )
                continue

            summaries.append(
                self._summarize_tracked_file(
                    path=path,
                    first=first,
                    turns=turns,
                    sensitive=sensitive,
                )
            )

        return ChangesSummary(
            turn_count=len(self._checkpoints),
            files=tuple(summaries),
            executed_commands=tuple(executed_commands),
            path_filter=normalized_filter,
        )

    def _summarize_tracked_file(
        self,
        *,
        path: str,
        first: FileSnapshot,
        turns: tuple[int, ...],
        sensitive: bool,
    ) -> FileChangeSummary:
        try:
            target, info = _walk_workspace_target(self._workspace_root, path)
        except FileNotFoundError:
            info = None
            target = self._workspace_root / path
        except ValueError as exc:
            return FileChangeSummary(
                relative_path=path,
                status="untracked",
                turns=turns,
                sensitive=sensitive,
                diff_text=f"Unavailable. {exc}",
            )
        except OSError:
            return FileChangeSummary(
                relative_path=path,
                status="untracked",
                turns=turns,
                sensitive=sensitive,
                diff_text="Unavailable. Could not inspect the current file safely.",
            )

        if info is None:
            status: Literal["created", "modified", "deleted", "unchanged", "untracked"]
            status = "deleted" if first.existed_before else "unchanged"
            if sensitive:
                diff_text = "Diff omitted for sensitive file."
            elif status == "unchanged":
                diff_text = "No text changes."
            else:
                diff_text = _format_unified_diff(
                    first.before_bytes,
                    None,
                    existed_before=first.existed_before,
                    exists_now=False,
                )
            return FileChangeSummary(
                relative_path=path,
                status=status,
                turns=turns,
                sensitive=sensitive,
                diff_text=diff_text,
            )

        try:
            current_bytes = _read_regular_bytes(
                target,
                info,
                _MAX_HASH_BYTES,
                too_large_message=(
                    f"Current file exceeds the {_MAX_HASH_BYTES}-byte limit."
                ),
            )
        except ValueError as exc:
            return FileChangeSummary(
                relative_path=path,
                status="untracked",
                turns=turns,
                sensitive=sensitive,
                diff_text=f"Unavailable. {exc}",
            )
        except OSError:
            return FileChangeSummary(
                relative_path=path,
                status="untracked",
                turns=turns,
                sensitive=sensitive,
                diff_text="Unavailable. Could not read the current file safely.",
            )

        if not first.existed_before:
            status = "created"
        elif (
            first.before_bytes is not None
            and len(current_bytes) == len(first.before_bytes)
            and _sha256_hex(current_bytes) == first.before_sha256
        ):
            status = "unchanged"
        else:
            status = "modified"

        if sensitive:
            diff_text = "Diff omitted for sensitive file."
        elif status == "unchanged":
            diff_text = "No text changes."
        else:
            diff_text = _format_unified_diff(
                first.before_bytes,
                current_bytes,
                existed_before=first.existed_before,
                exists_now=True,
            )

        return FileChangeSummary(
            relative_path=path,
            status=status,
            turns=turns,
            sensitive=sensitive,
            diff_text=diff_text,
        )

    def undo_last_turn(self) -> UndoResult:
        if not self._checkpoints:
            return UndoResult(ok=False, error="No file changes to undo.")

        checkpoint = self._checkpoints[-1]
        untracked_paths: list[str] = []
        untracked_reasons: list[str] = []
        conflicts: list[str] = []
        plan: list[tuple[FileSnapshot, os.stat_result]] = []

        for snapshot in checkpoint.files:
            if (
                snapshot.untracked_reason is not None
                or snapshot.after_sha256 is None
                or (snapshot.existed_before and snapshot.before_bytes is None)
            ):
                untracked_paths.append(snapshot.relative_path)
                untracked_reasons.append(
                    snapshot.untracked_reason or "File snapshot is incomplete."
                )
                continue

            try:
                target, info = _walk_workspace_target(
                    self._workspace_root, snapshot.relative_path
                )
                if info is None:
                    conflicts.append(snapshot.relative_path)
                    continue
                current_bytes = _read_regular_bytes(
                    target,
                    info,
                    _MAX_HASH_BYTES,
                    too_large_message=(
                        f"File exceeds the {_MAX_HASH_BYTES}-byte hash limit."
                    ),
                )
                if _sha256_hex(current_bytes) != snapshot.after_sha256:
                    conflicts.append(snapshot.relative_path)
                    continue
                plan.append((snapshot, info))
            except (ValueError, OSError):
                conflicts.append(snapshot.relative_path)

        if untracked_paths or conflicts:
            if conflicts and not untracked_paths:
                error = (
                    "Cannot undo turn because files were modified or removed "
                    "outside the turn."
                )
            elif untracked_paths and not conflicts:
                error = f"Cannot undo turn: {untracked_reasons[0]}"
            else:
                error = (
                    "Cannot undo turn due to untracked changes and external file "
                    "conflicts."
                )
            return UndoResult(
                ok=False,
                turn_index=checkpoint.turn_index,
                committed=checkpoint.committed,
                conflicts=tuple(untracked_paths + conflicts),
                executed_commands=checkpoint.executed_commands,
                error=error,
            )

        restored: list[str] = []
        deleted: list[str] = []
        for snapshot, expected_stat in reversed(plan):
            try:
                if snapshot.existed_before:
                    assert snapshot.before_bytes is not None
                    _restore_regular_file(
                        self._workspace_root,
                        snapshot.relative_path,
                        expected_stat,
                        snapshot.before_bytes,
                    )
                    restored.append(snapshot.relative_path)
                else:
                    _delete_created_file(
                        self._workspace_root,
                        snapshot.relative_path,
                        expected_stat,
                    )
                    deleted.append(snapshot.relative_path)
            except (ValueError, OSError):
                return UndoResult(
                    ok=False,
                    turn_index=checkpoint.turn_index,
                    committed=checkpoint.committed,
                    restored=tuple(sorted(restored)),
                    deleted=tuple(sorted(deleted)),
                    conflicts=(snapshot.relative_path,),
                    executed_commands=checkpoint.executed_commands,
                    error="Cannot undo turn because workspace files changed during rollback.",
                )

        self._checkpoints.pop()
        self._recompute_total_bytes()
        return UndoResult(
            ok=True,
            turn_index=checkpoint.turn_index,
            committed=checkpoint.committed,
            restored=tuple(sorted(restored)),
            deleted=tuple(sorted(deleted)),
            executed_commands=checkpoint.executed_commands,
        )

    def _recompute_total_bytes(self) -> None:
        total = sum(
            len(snapshot.before_bytes)
            for checkpoint in self._checkpoints
            for snapshot in checkpoint.files
            if snapshot.before_bytes is not None
        )
        if self._active_files is not None:
            total += sum(
                len(snapshot.before_bytes)
                for snapshot in self._active_files.values()
                if snapshot.before_bytes is not None
            )
        self._total_bytes = total

    def clear(self) -> int:
        count = len(self._checkpoints)
        self._checkpoints.clear()
        self._total_bytes = 0
        self._active_files = None
        self._active_commands = None
        self._next_turn_index = 1
        return count

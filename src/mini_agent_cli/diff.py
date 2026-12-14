"""Read-only unified diffs for write and edit approval."""

import os
import stat
from difflib import unified_diff
from pathlib import Path

from .file_reads import is_link, read_checked
from .permissions import PermissionRequest, is_sensitive

_MAX_BYTES = 32_768
_MAX_INPUT_LINES = 400
_MAX_DIFF_LINES = 80
_MAX_DIFF_CHARS = 6_000


def _read_preview_file(path: Path, expected: os.stat_result) -> str:
    if expected.st_size > _MAX_BYTES:
        raise ValueError("Existing file is too large.")
    data = read_checked(path, expected, _MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError("Existing file is too large.")
    return data.decode("utf-8")


def _preview_target(request: PermissionRequest) -> tuple[str, bool]:
    raw = request.call.arguments.get("path")
    target = request.resolved_path
    root = request.workspace_root
    if not isinstance(raw, str) or target is None:
        raise ValueError("No verified target is available.")
    candidate = root / raw
    if not candidate.is_relative_to(root) or not target.is_relative_to(root):
        raise ValueError("Target is outside the workspace.")

    parts = candidate.relative_to(root).parts
    if not parts or any(part == ".." or ":" in part for part in parts):
        raise ValueError("Target path is unsuitable for a preview.")
    if any(
        is_sensitive(Path(part)) for part in (*parts, *target.relative_to(root).parts)
    ):
        raise ValueError("Target is a sensitive path.")
    if candidate != target:
        raise ValueError("Target does not match the requested path.")

    current = root
    for index, part in enumerate(parts):
        current /= part
        is_target = index == len(parts) - 1
        try:
            info = current.lstat()
        except FileNotFoundError:
            if is_target and request.call.name == "write":
                return "", False
            raise
        if is_link(info):
            raise ValueError("Target uses a symbolic link or reparse point.")
        if is_target:
            if not stat.S_ISREG(info.st_mode):
                raise ValueError("Target is not a regular file.")
            if request.call.name == "write" and not request.call.arguments.get(
                "overwrite"
            ):
                raise ValueError("Target exists and overwrite is false.")
            return _read_preview_file(current, info), True
        if not stat.S_ISDIR(info.st_mode):
            raise ValueError("Parent is not a directory.")
    raise ValueError("No file target is available.")


def _proposed_text(request: PermissionRequest, original: str) -> str:
    arguments = request.call.arguments
    if request.call.name == "write":
        content = arguments.get("content")
        if isinstance(content, str):
            return content
    else:
        old_text = arguments.get("old_text")
        new_text = arguments.get("new_text")
        if isinstance(old_text, str) and old_text and isinstance(new_text, str):
            first = original.find(old_text)
            if first < 0 or original.find(old_text, first + 1) >= 0:
                raise ValueError("Edit text must match exactly once.")
            return original[:first] + new_text + original[first + len(old_text) :]
    raise ValueError("No valid proposed text is available.")


def _diff_lines(text: str) -> list[str]:
    if len(text) > _MAX_BYTES or len(text.encode("utf-8")) > _MAX_BYTES:
        raise ValueError("Proposed text is too large.")
    *complete, tail = text.split("\n")
    if len(complete) + bool(tail) > _MAX_INPUT_LINES:
        raise ValueError("File has too many lines to preview.")
    return [line + "\n" for line in complete] + ([tail] if tail else [])


def preview_diff(request: PermissionRequest) -> str:
    try:
        original, exists = _preview_target(request)
        proposed = _proposed_text(request, original)
        diff = unified_diff(
            _diff_lines(original),
            _diff_lines(proposed),
            fromfile="current" if exists else "/dev/null",
            tofile="proposed",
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
        return "No text changes." if exists else "Creates an empty file."
    except UnicodeError:
        return "Unavailable. Preview requires valid UTF-8 text."
    except ValueError as exc:
        return f"Unavailable. {exc}"
    except OSError:
        return "Unavailable. Could not read the target safely."
